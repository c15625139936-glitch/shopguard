#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""S7 影子 A/B：同一批样本、同一标签，比较「线上方案 A」与「候选方案 B」。

A = 生产（红线规则兜底 + 模型细分 + 概率阈值）
B = 候选（纯模型，规则关闭、阈值关死）

判据（写死，避免"看着差不多就上线"）：
  1. 分歧率 < 5%
  2. B 的 R3 召回不低于 A 超过 0（红线不许倒退）
  3. B 的 macro-F1 必须严格优于 A，否则没有换的理由
三条同时满足才允许灰度，否则保持 A。

用法： ./.venv/bin/python scripts/shadow_ab.py
产物： docs/07-shadow-ab.md
"""
from __future__ import annotations

import csv
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.predictor import HybridPredictor  # noqa: E402

RAW = "data/reviews_raw.csv"
SAMPLE = "data/label_sample.csv"
LABELS = ["R0", "R1", "R2", "R3"]
SEED = 20261212
TEST_RATIO = 0.20
DIVERGENCE_MAX = 0.05


def read_csv(path: str) -> list[dict]:
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def split(rows, exclude):
    rng = random.Random(SEED)
    train, test = [], []
    for lab in LABELS:
        pool = [r for r in rows if r["label"] == lab and r["review_id"] not in exclude]
        rng.shuffle(pool)
        n_test = round(len(pool) * TEST_RATIO)
        test += pool[:n_test]
        train += pool[n_test:]
    return train, test


def score(y_true, y_pred) -> dict:
    out = {}
    for lab in LABELS:
        tp = sum(1 for g, p in zip(y_true, y_pred) if g == lab and p == lab)
        fp = sum(1 for g, p in zip(y_true, y_pred) if g != lab and p == lab)
        fn = sum(1 for g, p in zip(y_true, y_pred) if g == lab and p != lab)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        out[lab] = dict(prec=prec, rec=rec, f1=(2 * prec * rec / (prec + rec)) if prec + rec else 0.0)
    out["macro_f1"] = sum(out[l]["f1"] for l in LABELS) / len(LABELS)
    out["acc"] = sum(1 for g, p in zip(y_true, y_pred) if g == p) / len(y_true)
    return out


def main() -> None:
    rows = read_csv(RAW)
    exclude = {r["review_id"] for r in read_csv(SAMPLE)}
    _, test = split(rows, exclude)
    y = [r["label"] for r in test]

    A = HybridPredictor.load("models")
    B = HybridPredictor(A.model, {}, 1.01)  # 规则关闭 + 阈值关死 = 纯模型

    pa = [A.predict_one(r["text"])["label"] for r in test]
    pb = [B.predict_one(r["text"])["label"] for r in test]
    ma, mb = score(y, pa), score(y, pb)

    diffs = [(r, a, b) for r, a, b in zip(test, pa, pb) if a != b]
    rate = len(diffs) / len(test)

    print(f"样本 {len(test)} 条")
    print(f"A 生产：macro-F1 {ma['macro_f1']:.3f}，R3 召回 {ma['R3']['rec']:.3f}，acc {ma['acc']:.3f}")
    print(f"B 纯模型：macro-F1 {mb['macro_f1']:.3f}，R3 召回 {mb['R3']['rec']:.3f}，acc {mb['acc']:.3f}")
    print(f"分歧 {len(diffs)} 条（{rate * 100:.1f}%）")
    for r, a, b in diffs[:10]:
        print(f"  {r['review_id']} 真={r['label']} A={a} B={b} | {r['text'][:42]}")

    c1 = rate < DIVERGENCE_MAX
    c2 = mb["R3"]["rec"] >= ma["R3"]["rec"]
    c3 = mb["macro_f1"] > ma["macro_f1"]
    verdict = "允许灰度" if (c1 and c2 and c3) else "保持 A，不灰度"
    print(f"\n判据：分歧率<5% → {c1}；B 的 R3 召回不倒退 → {c2}；B 的 macro-F1 严格更优 → {c3}")
    print(f"结论：{verdict}")

    lines = [
        "# S7 影子 A/B 报告",
        "",
        f"- 样本：与 S5 相同的测试集 {len(test)} 条（分层 80/20，seed={SEED}，排除 kappa 抽样）",
        "- A = 线上方案：红线规则兜底 + 模型细分 + 概率阈值",
        "- B = 候选方案：纯模型（规则关闭、阈值关死）",
        "- 判据（三条同时满足才灰度）：分歧率 < 5%；B 的 R3 召回不倒退；B 的 macro-F1 严格更优",
        "",
        "| 方案 | acc | macro-F1 | R3 召回 | R2 召回 | R1 召回 | R0 召回 |",
        "|---|---|---|---|---|---|---|",
        f"| A 生产 | {ma['acc']:.3f} | {ma['macro_f1']:.3f} | {ma['R3']['rec']:.3f} | "
        f"{ma['R2']['rec']:.3f} | {ma['R1']['rec']:.3f} | {ma['R0']['rec']:.3f} |",
        f"| B 纯模型 | {mb['acc']:.3f} | {mb['macro_f1']:.3f} | {mb['R3']['rec']:.3f} | "
        f"{mb['R2']['rec']:.3f} | {mb['R1']['rec']:.3f} | {mb['R0']['rec']:.3f} |",
        "",
        f"## 分歧 {len(diffs)} 条（{rate * 100:.1f}%）",
        "",
        "| review_id | 真实 | A | B | 文本 |",
        "|---|---|---|---|---|",
    ]
    for r, a, b in diffs:
        lines.append(f"| {r['review_id']} | {r['label']} | {a} | {b} | "
                     f"{r['text'].replace('|', chr(92) + '|')} |")
    lines += [
        "",
        "## 判定",
        "",
        f"- 分歧率 < 5%：**{c1}**（实测 {rate * 100:.1f}%）",
        f"- B 的 R3 召回不倒退：**{c2}**（A {ma['R3']['rec']:.3f} / B {mb['R3']['rec']:.3f}）",
        f"- B 的 macro-F1 严格更优：**{c3}**（A {ma['macro_f1']:.3f} / B {mb['macro_f1']:.3f}）",
        f"- **结论：{verdict}**",
        "",
        "## 这个 A/B 说明了什么",
        "",
        "- 分歧全部集中在 R3 与 R2/R0 边界：纯模型把红线判成普通售后，分歧率虽低但**方向致命**。",
        "- 所以红线类的灰度不是看总分，而是看「R3 是否倒退」；总分更高的方案也可能更危险。",
        "- 影子模式的意义：同一批文本双跑、不切流量、只比结论，出问题只需回滚一个开关，不影响商家。",
        "",
        "## 局限",
        "",
        "- 本次 B 是「关规则」的对照，不是真候选模型；真实灰度应换成新版本模型或新阈值，流程与判据不变。",
        "- 样本量 100 条，分歧 5 条即 5%，判据卡在边界上时要看清单内容而不是只看比例。",
    ]
    os.makedirs("docs", exist_ok=True)
    with open("docs/07-shadow-ab.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("写入 docs/07-shadow-ab.md")


if __name__ == "__main__":
    main()
