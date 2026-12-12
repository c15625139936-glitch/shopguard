#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""RAG 最小闭环（检索层真做，生成层可插拔）。

设计三条铁律：
  1. 切块按 markdown 标题，保证「一条回答能指回一个小节」，不做固定字数硬切。
  2. 检索用 BM25 + 中文字二元组（不依赖 jieba，避免为演示引入分词依赖）。
  3. 生成必须带引用；检索不达阈值就拒答，不许编。

生成层：
  - stub（默认）：抽取式，返回 Top-k 原文片段 + 小节号，`verified=False`
  - real：需要 SHOPGUARD_LLM_KEY，缺凭证抛 RAGNotConfigured（与云端适配层同一铁律）
"""
from __future__ import annotations

import math
import os
import re
from dataclasses import dataclass, field
from typing import Any


class RAGNotConfigured(RuntimeError):
    """real 模式缺凭证时抛出，绝不静默降级。"""


# ---------------------------------------------------------------- 切块与检索

def _tokens(text: str) -> list[str]:
    """中文按字二元组切片，去标点。短句场景比单字更稳（与模型侧口径一致）。"""
    s = re.sub(r"[^\u4e00-\u9fffA-Za-z0-9]", "", text)
    if len(s) < 2:
        return [s] if s else []
    return [s[i:i + 2] for i in range(len(s) - 1)]


@dataclass
class Chunk:
    doc: str
    section: str          # 例如「2.1 贬损词边界」
    text: str
    tok: list[str] = field(default_factory=list)


def load_chunks(path: str) -> list[Chunk]:
    with open(path, encoding="utf-8") as f:
        raw = f.read()
    parts = re.split(r"(?m)^## ", raw)
    chunks: list[Chunk] = []
    for p in parts[1:]:
        head, _, body = p.partition("\n")
        sec = head.strip()
        text = f"{sec}\n{body.strip()}"
        chunks.append(Chunk(doc=os.path.basename(path), section=sec, text=text, tok=_tokens(text)))
    return chunks


class BM25:
    """朴素 BM25（k1=1.2, b=0.75），够 30 个块的规模用，不引第三方库。"""

    def __init__(self, chunks: list[Chunk], k1: float = 1.2, b: float = 0.75):
        self.chunks = chunks
        self.k1, self.b = k1, b
        self.N = len(chunks)
        self.df: dict[str, int] = {}
        self.tf: list[dict[str, int]] = []
        lens = []
        for c in chunks:
            tf: dict[str, int] = {}
            for t in c.tok:
                tf[t] = tf.get(t, 0) + 1
            self.tf.append(tf)
            lens.append(len(c.tok))
            for t in tf:
                self.df[t] = self.df.get(t, 0) + 1
        self.avg = sum(lens) / max(1, len(lens))

    def _idf(self, t: str) -> float:
        n = self.df.get(t, 0)
        return math.log(1 + (self.N - n + 0.5) / (n + 0.5))

    def score(self, query: str, i: int) -> float:
        tf, dl = self.tf[i], len(self.chunks[i].tok)
        s = 0.0
        for t in _tokens(query):
            f = tf.get(t, 0)
            if not f:
                continue
            s += self._idf(t) * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * dl / self.avg))
        return s

    def search(self, query: str, topk: int = 3) -> list[tuple[float, Chunk]]:
        scored = [(self.score(query, i), c) for i, c in enumerate(self.chunks)]
        scored.sort(key=lambda x: x[0], reverse=True)
        return scored[:topk]


# ---------------------------------------------------------------- 生成

class StubGenerator:
    """抽取式：不给结论，只把最相关小节原文摆出来，并要求调用方自己判档。

    这样做的理由是诚实的：没有 LLM 时，任何「自动给出档位」都是规则换皮。
    """

    name = "extractive-stub"
    verified = False

    def generate(self, query: str, hits: list[tuple[float, Chunk]]) -> dict[str, Any]:
        top_score, top_chunk = hits[0]
        cites = [f"{c.doc}#{c.section}" for _, c in hits]
        answer = (
            f"【未接入 LLM，以下为抽取结果，不作最终判定】\n"
            f"最相关小节：{top_chunk.section}\n"
            f"原文：{top_chunk.text[:400]}\n"
            f"引用：{'；'.join(cites)}"
        )
        return dict(answer=answer, citations=cites, generator=self.name, verified=self.verified)


class RealGenerator:
    """接真实 LLM 的占位。缺 key 直接抛错，不返回「看起来像成功」的结果。"""

    name = "llm"
    verified = True

    def __init__(self, model: str = "hunyuan-lite"):
        self.key = os.environ.get("SHOPGUARD_LLM_KEY", "")
        if not self.key:
            raise RAGNotConfigured("SHOPGUARD_LLM_KEY 未设置：real 模式需要密钥，不允许静默降级到 stub")
        self.model = model

    def generate(self, query: str, hits: list[tuple[float, Chunk]]) -> dict[str, Any]:  # pragma: no cover
        raise NotImplementedError("接入具体 LLM SDK 后实现；本轮只验证接口与拒答逻辑")


@dataclass
class RAGAnswer:
    answered: bool
    answer: str
    citations: list[str]
    top_score: float
    reason: str = ""


class RAG:
    def __init__(self, chunks_path: str, min_score: float = 4.0, topk: int = 3, generator=None):
        self.chunks = load_chunks(chunks_path)
        self.bm25 = BM25(self.chunks)
        self.min_score = min_score
        self.topk = topk
        self.gen = generator or StubGenerator()

    def ask(self, query: str) -> RAGAnswer:
        hits = self.bm25.search(query, self.topk)
        if not hits or hits[0][0] < self.min_score:
            return RAGAnswer(answered=False, answer="规范未覆盖，建议转人工判定。", citations=[],
                             top_score=hits[0][0] if hits else 0.0,
                             reason=f"最高相关度 {hits[0][0]:.2f} < 阈值 {self.min_score}")
        out = self.gen.generate(query, hits)
        # 引用护栏：没有引用就不许当回答返回
        if not out.get("citations"):
            return RAGAnswer(answered=False, answer="生成结果缺少引用，已拦截。", citations=[],
                             top_score=hits[0][0], reason="no-citation")
        return RAGAnswer(answered=True, answer=out["answer"], citations=out["citations"],
                         top_score=hits[0][0], reason=f"generator={out['generator']} verified={out['verified']}")
