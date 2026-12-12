#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""S7 误判回流台账：读 data/feedback.jsonl，出混淆矩阵、错判清单与下一次重训建议。

用法：
  ./.venv/bin/python scripts/review_queue.py
  ./.venv/bin/python scripts/review_queue.py --path data/feedback.jsonl
产物： docs/07-feedback-ledger.md
"""
from __future__ import annotations

import argparse
import json
import os
from collections import Counter

LABELS = ["R0", "R1", "R2", "R3"]
FEATURE_FLAGS = {
    "R3": "红线类：漏判代价最高，任何 predicted≠R3 且 corrected=R3 的行必须优先补样本",
    "R2": "涉钱类：错判直接影响退款流程，需按模板归类补规则词",
    "R1": "不满类：错判多为情绪词与商品描述混淆，靠特征即可修",
    "R0": "常规类：错判基本是关键词过拟合，加否定词处理",
}


def read_jsonl(path: str) -> list[dict]:
    if not os.path.exists(path):
        return []
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--path", default=os.getenv("SHOPGUARD_FEEDBACK", "data/feedback.jsonl"))
    ap.add_argument("--limit", type=int, default=30, help="台账最多列多少条")
    args = ap.parse_args()

    rows = read_jsonl(args.path)
    print(f"回流文件 {args.path}，共 {len(rows)} 条")
    mis = [r for r in rows if r.get("predicted") != r.get("corrected")]
    print(f"错判 {len(mis)} 条，占 {len(mis) / len(rows) * 100 if rows else 0:.1f}%")

    if not rows:
        print("现在还没有回流数据（正常：服务刚上线）。台账骨架照样生成，端点已用契约测试验证可写。")

    conf = {a: {b: 0 for b in LABELS} for a in LABELS}
    for r in rows:
        p, c = r.get("predicted"), r.get("corrected")
        if p in LABELS and c in LABELS:
            conf[p][c] += 1
    cnt = Counter((r.get("predicted"), r.get("corrected")) for r in mis)

    lines = [
        "# S7 误判回流台账",
        "",
        f"- 数据源：`{args.path}`，累计 **{len(rows)} 条**回流",
        f"- 错判 **{len(mis)} 条**（{len(mis) / len(rows) * 100 if rows else 0:.1f}%）",
        "- 用途：不是记账，是决定**下一次重训补什么**。每类错判对应一个具体动作，写在最后一列。",
        "",
        "## 混淆矩阵（行=模型当时判的，列=人工改的）",
        "",
        "| 模型\\人工 | " + " | ".join(LABELS) + " |",
        "|---|" + "---|" * len(LABELS),
    ]
    for a in LABELS:
        lines.append(f"| {a} | " + " | ".join(str(conf[a][b]) for b in LABELS) + " |")
    lines += ["", "## 错判类型排序（按出现次数）", ""]
    if cnt:
        lines += ["| 模型判 | 人工改 | 次数 | 处置动作 |", "|---|---|---|---|"]
        for (p, c), n in cnt.most_common():
            action = FEATURE_FLAGS.get(c, "按模板归类")
            lines.append(f"| {p} | {c} | {n} | {action} |")
    else:
        lines.append("暂无错判类型。")

    lines += ["", f"## 台账明细（最多 {args.limit} 条）", ""]
    if mis:
        lines += ["| 时间 | 模型 | 人工 | 文本 | 备注 |", "|---|---|---|---|---|"]
        for r in mis[: args.limit]:
            txt = (r.get("text") or "").replace("|", "\\|")
            lines.append(f"| {r.get('ts', '')[:19]} | {r.get('predicted')} | {r.get('corrected')} | "
                         f"{txt} | {r.get('note') or '—'} |")
    else:
        lines.append("无。")

    lines += [
        "",
        "## 回流 → 重训的触发条件（写死，不靠感觉）",
        "",
        "1. **R3 漏判 ≥3 条**：立即补样本重训，不等积累。",
        "2. **任一类别错判率 >5%**：整批回流进训练集，并重跑 S5 的五档对比看是否退化。",
        "3. **回流总数 ≥50 条**：做一次 kappa 抽查（20 条），确认新标注口径没漂。",
        "",
        "## 局限",
        "",
        "- 台账只记结构化的四档判定，不记置信度；`p_r3` 边界附近的样本将来要单独一列。",
        "- 本报告没有真实线上回流时是骨架；数字要等真实数据，不能拿合成数据冒充。",
    ]
    os.makedirs("docs", exist_ok=True)
    with open("docs/07-feedback-ledger.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"写入 docs/07-feedback-ledger.md（节数={sum(1 for x in lines if x.startswith('## '))}）")


if __name__ == "__main__":
    main()
