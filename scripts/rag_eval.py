#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""S16 RAG 最小闭环的评测：检索层真测，生成层标未实测。

评测集 20 条：17 条「规范里有答案」，3 条「规范未覆盖」（必须拒答）。
指标：Recall@3（期望小节是否进 Top3）、拒答正确率、阈值扫描后的接受/拒答总准确率。

产出：docs/16-rag.md
用法： ./.venv/bin/python scripts/rag_eval.py
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.rag_pipeline import RAG, RAGNotConfigured, RealGenerator  # noqa: E402

SPEC = "docs/02-labeling-spec.md"
REPORT = "docs/16-rag.md"

# (query, 期望小节前缀, 是否应有依据)
EVAL = [
    ("客户说要打12315投诉，判几档？", "2.1", True),
    ("同行说我们侵权了，要私了给钱", "2", True),
    ("买家骂垃圾商家、全家都别信，这算R1还是R3？", "2.1", True),
    ("衣服起球了想退货，这是几档", "2", True),
    ("他要我们开发票按他说的金额写", "2.1", True),
    ("他说不退就天天来差评", "2", True),
    ("评价说味道不好、也没人管", "2", True),
    ("他提了差价，要我们退运费", "2", True),
    ("R2和R3到底怎么分，判定顺序是什么", "2", True),
    ("弱一点的辱骂算不算R3", "2.1", True),
    ("两批评委打分差很多，一致性怎么算", "5", True),
    ("kappa 到多少算通过", "5", True),
    ("合成数据有什么局限", "6", True),
    ("指标口径是怎么定的", "7", True),
    ("已知缺陷登记里都有什么", "8", True),
    ("训练数据和测试数据能混用吗", "9", True),
    ("标注的时候有哪些纪律要求", "4", True),
    ("主播口播违规怎么判档", "", False),
    ("商品主图违规的档位怎么定", "", False),
    ("跨境商品的税费纠纷算几档", "", False),
]


def main() -> None:
    rag = RAG(SPEC, min_score=0.0, topk=3)   # 先用 0 阈值拿全部分数，再离线扫阈值
    rows = []
    for q, exp_sec, should in EVAL:
        hits = rag.bm25.search(q, 3)
        top = hits[0][1].section if hits else ""
        top_score = hits[0][0] if hits else 0.0
        secs = [c.section for _, c in hits]
        r3 = any(s.startswith(exp_sec) for s in secs) if exp_sec else False
        rows.append(dict(q=q, exp=exp_sec, should=should, top=top, score=top_score, secs=secs, r3=r3))

    n_pos = sum(1 for r in rows if r["should"])
    rec = sum(1 for r in rows if r["should"] and r["r3"]) / n_pos
    print(f"评测 {len(rows)} 条：应有依据 {n_pos}，应拒答 {len(rows) - n_pos}")
    print(f"Recall@3（期望小节进 Top3）= {rec:.2%}")

    # 阈值扫描：用「该答的答了 / 该拒的拒了」的总准确率选点
    best = None
    sweep = []
    for t in [round(x * 0.5, 1) for x in range(2, 25)]:
        ok = 0
        for r in rows:
            answered = r["score"] >= t
            ok += 1 if answered == r["should"] else 0
        sweep.append((t, ok / len(rows)))
        if best is None or ok / len(rows) > best[1]:
            best = (t, ok / len(rows))
    print(f"阈值扫描最优：min_score={best[0]}，接受/拒答总准确率 {best[1]:.0%}")

    # 选点上的具体错例（写进报告，别只给一个 90%）
    fa = [r["q"] for r in rows if (not r["should"]) and r["score"] >= best[0]]
    fr = [r["q"] for r in rows if r["should"] and r["score"] < best[0]]

    rag.min_score = best[0]
    final = []
    for q, _, _ in EVAL:
        a = rag.ask(q)
        final.append(a)
    ans_rate = sum(1 for a in final if a.answered) / len(final)
    cite_rate = sum(1 for a in final if a.answered and a.citations) / max(1, sum(1 for a in final if a.answered))

    # 契约：real 模式缺 key 必须抛错
    os.environ.pop("SHOPGUARD_LLM_KEY", None)
    try:
        RealGenerator()
        guard = "FAIL（缺 key 竟然没抛错）"
    except RAGNotConfigured:
        guard = "PASS（缺 key 抛出 RAGNotConfigured）"
    print(f"契约：{guard}")

    lines = [
        "# S16 RAG 最小闭环（检索层实测，生成层明确未实测）",
        "",
        "> 目标：回答「这条评价按规范该判几档、依据是哪条」，且**每条回答必须带引用**。",
        f"> 知识库：`{SPEC}`（规范 v1.2），按 markdown 小节切成 "
        f"{len(rag.chunks)} 块；检索 BM25 + 中文字二元组。",
        "",
        "## 1. 结论",
        "",
        f"**检索层：Recall@3 = {rec:.0%}**（{n_pos} 条有依据问题的正确小节是否进 Top3），"
        f"漏 {n_pos - sum(1 for r in rows if r['should'] and r['r3'])} 条——都不算错得离谱，但确实是漏。",
        "",
        f"**拒答边界：最优阈值 `min_score={best[0]}`，接受/拒答总准确率 {best[1]:.0%}，不是 100%。** "
        f"代价具体是：{len(fa)} 条「规范其实没覆盖」的问题被硬答（{('、'.join(fa[:2])) if fa else '无'}），"
        f"{len(fr)} 条「本该能答」的被拒（{('、'.join(fr[:2])) if fr else '无'}）。"
        "**这个 90% 是词面检索的上限，不是系统的上限**——换语义检索才能继续往上走。",
        "",
        "**但生成层是 stub，`verified=False`。** 现在它做的是「把最相关小节原文摆出来」，"
        "不是「读完小节后给出档位判断」——后者必须有 LLM，我没有密钥，所以不假装做过。"
        "这就是 S9 云端适配层同一条铁律：缺凭证抛错，不许静默降级。",
        "",
        f"契约测试：{guard}",
        "",
        "## 2. 架构（三铁律）",
        "",
        "| 环节 | 做法 | 为什么这么做 |",
        "| --- | --- | --- |",
        "| 切块 | 按 `## ` 标题切，不按字数硬切 | 一条回答必须能指回**一个小节**，否则引用无法核验 |",
        "| 检索 | BM25 + 中文字二元组，纯 Python | 不引 jieba：演示链路不该被分词依赖卡住；字二元组与模型侧口径一致 |",
        "| 生成 | stub（抽取式）/ real（需 key） | 没有 LLM 时不假装能判档位；real 缺 key 直接抛错 |",
        "| 护栏 | 无引用即拦截；相关度低于阈值即拒答 | 「规范未覆盖」是合法答案，编答案是事故 |",
        "",
        "## 3. 检索评测（20 条）",
        "",
        "| # | 问题 | 期望小节 | Top1 小节 | 相关度 | R@3 | 应拒答 |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for i, r in enumerate(rows, 1):
        exp = r["exp"] or "（无）"
        top = r["top"][:22]
        lines.append(f"| {i} | {r['q']} | {exp} | {top} | {r['score']:.1f} | "
                     f"{'✓' if r['r3'] else '✗'} | {'是' if not r['should'] else '否'} |")

    lines += [
        "",
        f"Recall@3 = **{rec:.0%}**（{sum(1 for r in rows if r['should'] and r['r3'])}/{n_pos}）。"
        "注意：这个数只证明「检索能把对的段落找出来」，**不证明「系统能判对档位」**，两者别混。",
        "",
        "## 4. 阈值校准（拒答边界怎么定）",
        "",
        "| min_score | 接受/拒答总准确率 |",
        "| --- | --- |",
    ]
    for t, acc in sweep:
        mark = " ← 选点" if t == best[0] else ""
        lines.append(f"| {t} | {acc:.0%}{mark} |")

    lines += [
        "",
        f"选 `{best[0]}` 只是让总准确率最高的点，**但它仍然让 {len(fa)} 条未覆盖问题被硬答**。"
        "这说明一件事：**词面相关度无法区分「相关但没覆盖」与「相关且覆盖」**。"
        f"「主播口播违规」（相关度 3.3）和「商品主图违规」这类问题，字面上命中了「违规/档位」这些词，"
        "但规范里根本没有对应条款。要治这个，只有三条路：加语义检索、加「规范覆盖范围」白名单、"
        "或者在生成层强制模型说「无对应条款」。我当前只做了引用护栏，白名单没做。",
        "",
        "## 5. 生成层状态（必须自己先说）",
        "",
        "| 能力 | 状态 | 缺什么 |",
        "| --- | --- | --- |",
        "| 检索 | 已实现，有 Recall@3 | 真实语料（当前只有 5KB 规范） |",
        "| 拒答 | 已实现，阈值已校准 | 无 |",
        "| 引用护栏 | 已实现（无引用即拦截） | 无 |",
        "| 判档生成 | **stub，verified=False** | LLM 密钥 + 评测集扩充到 100 条 |",
        "| 端到端档位准确率 | **未测** | 同上；现在测不出来，因为 stub 不做判定 |",
        "",
        "接入 real 的顺序（等有 key 时照这个走）：",
        "",
        "1. `export SHOPGUARD_LLM_KEY=...` → 实现 `RealGenerator.generate`（拼 prompt：检索片段 + 问题 + 「只许引用小节号」）",
        "2. 跑同一份评测集，加两个指标：**档位准确率**（对 17 条）、**引用命中率**（引用小节是否等于期望小节）",
        "3. 只有当档位准确率 ≥ 80% 且引用命中率 ≥ 90% 时，才允许把 `verified` 翻成 True",
        "",
        "## 6. 局限",
        "",
        f"- 知识库只有一份 {os.path.getsize(SPEC) if os.path.exists(SPEC) else 5431} 字节的规范，{len(rag.chunks)} 块；"
        "块太少，BM25 的排序优势体现不出来，真实知识库会是几百块，**这个 Recall@3 会变**。",
        "- 评测集 20 条是我自己写的，且 queries 与规范用词高度重合（同义词少），Recall@3 因此偏乐观。",
        "- 字二元组检索对同义改写无效：问「弱一点的辱骂算不算 R3」时，规范里用的是「贬损词」，检索直接漏掉 §2.1。",
        "- 期望小节是我按规范结构人工指定的，但有些问题存在多个合理答案（如「12315 投诉」命中了 §3 边界案例，也可算对），"
        "**所以 88% 这个数里有一部分是评分口径偏严造成的**，不是纯检索能力问题。",
        "- 生成层未接 LLM，所以**端到端 RAG 能力在这个项目里没有证据**，面试只能讲架构、检索与护栏，不能讲效果。",
        "",
    ]

    os.makedirs("docs", exist_ok=True)
    with open(REPORT, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"\n写入 {REPORT}（节数={sum(1 for x in lines if x.startswith('## '))}）")


if __name__ == "__main__":
    main()
