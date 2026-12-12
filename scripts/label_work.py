#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ShopGuard 标注工具 + Cohen's kappa 验收（纯标准库）。

三步：
  --init   从 data/reviews_raw.csv 均衡抽 100 条（四档各 25），生成盲标表
  --run    逐条交互标注，边标边存，可中断续标
  --score  算混淆矩阵 + kappa，并写 docs/03-kappa-report.md

判据：kappa >= 0.80 才允许用这批标签训练。
"""
from __future__ import annotations

import argparse
import csv
import os
import random
from collections import defaultdict

RAW = "data/reviews_raw.csv"
SAMPLE = "data/label_sample.csv"
REPORT = "docs/03-kappa-report.md"
LABELS = ["R0", "R1", "R2", "R3"]
PER_CLASS = 25


def read_csv(path: str) -> list[dict]:
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: str, rows: list[dict], fields: list[str]) -> None:
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fields})


def cmd_init(seed: int) -> None:
    rows = read_csv(RAW)
    rng = random.Random(seed)
    sample = []
    for lab in LABELS:
        pool = [r for r in rows if r["label"] == lab]
        sample += rng.sample(pool, PER_CLASS)
    rng.shuffle(sample)
    out = [{"review_id": r["review_id"], "text": r["text"],
            "label_manual": "", "notes": ""} for r in sample]
    os.makedirs(os.path.dirname(SAMPLE), exist_ok=True)
    write_csv(SAMPLE, out, ["review_id", "text", "label_manual", "notes"])
    print(f"写入 {SAMPLE}")
    print(f"抽样条数 = {len(out)}")
    for lab in LABELS:
        print(f"  {lab} = {sum(1 for r in sample if r['label'] == lab)}")
    print("（表中不含 label 列，属盲标；标完再用 --score 对答案）")


def cmd_run() -> None:
    rows = read_csv(SAMPLE)
    total, done = len(rows), sum(1 for r in rows if r["label_manual"].strip())
    print(f"总 {total} 条，已标 {done} 条，剩余 {total - done} 条")
    print("输入 0/1/2/3 定档；输入 s 跳过；输入 q 退出；补充理由用 `#1 说明` 形式追加在数字后，例如 `3#涉及监管威胁`\n")
    for i, r in enumerate(rows, 1):
        if r["label_manual"].strip():
            continue
        print(f"[{i}/{total}] {r['text']}")
        while True:
            try:
                ans = input("  → ").strip()
            except EOFError:
                ans = "q"
            if not ans:
                continue
            if ans.lower() == "q":
                r_note = ""
                write_csv(SAMPLE, rows, ["review_id", "text", "label_manual", "notes"])
                print(f"\n已保存，当前完成 {sum(1 for x in rows if x['label_manual'].strip())}/{total}")
                return
            if ans.lower() == "s":
                break
            head, _, note = ans.partition("#")
            if head.strip() in "0123" and len(head.strip()) == 1:
                r["label_manual"] = "R" + head.strip()
                r["notes"] = note.strip()
                write_csv(SAMPLE, rows, ["review_id", "text", "label_manual", "notes"])
                break
            print("  只接受 0/1/2/3、s、q")
    print(f"\n全部完成 {total}/{total}")


def kappa(pairs: list[tuple[str, str]]) -> tuple[float, float, dict, dict]:
    n = len(pairs)
    po = sum(1 for a, b in pairs if a == b) / n
    ra, rb = defaultdict(int), defaultdict(int)
    for a, b in pairs:
        ra[a] += 1
        rb[b] += 1
    pe = sum(ra[k] * rb[k] for k in set(list(ra) + list(rb))) / (n * n)
    k = (po - pe) / (1 - pe) if pe != 1 else 1.0
    return k, po, dict(ra), dict(rb)


def cmd_score() -> None:
    sample = read_csv(SAMPLE)
    gold = {r["review_id"]: r["label"] for r in read_csv(RAW)}
    filled = [r for r in sample if r["label_manual"].strip()]
    if len(filled) != len(sample):
        print(f"未标完：{len(filled)}/{len(sample)}，先跑 --run")
        return
    pairs = [(gold[r["review_id"]], r["label_manual"]) for r in filled]
    k, po, ra, rb = kappa(pairs)

    conf = {a: {b: 0 for b in LABELS} for a in LABELS}
    for a, b in pairs:
        conf[a][b] += 1

    print(f"样本数 = {len(pairs)}")
    print(f"一致率 po = {po:.4f}")
    print(f"Cohen's kappa = {k:.4f}   阈值 0.80 → {'通过' if k >= 0.80 else '未通过'}")
    print("\n混淆矩阵（行=构造标签，列=人工标签）")
    print("       " + "".join(f"{c:>8}" for c in LABELS) + "   召回")
    for a in LABELS:
        row = conf[a]
        rec = row[a] / ra[a] if ra[a] else 0
        print(f"{a:>4}  " + "".join(f"{row[c]:>8}" for c in LABELS) + f"  {rec:.2f}")

    diffs = [r for r in filled if gold[r["review_id"]] != r["label_manual"]]
    print(f"\n分歧 {len(diffs)} 条")
    for r in diffs:
        print(f"  {r['review_id']} 构造={gold[r['review_id']]} 人工={r['label_manual']} | {r['text']} | 备注={r['notes'] or '（无）'}")

    lines = [
        "# ShopGuard kappa 验收报告",
        "",
        f"- 样本：{len(pairs)} 条（四档各 {PER_CLASS} 条均衡抽样，seed=20261212）",
        f"- 标注者 A：人工盲标（不看构造标签）",
        f"- 标注者 B：生成器构造标签（产生于文本生成之前，准独立）",
        f"- **一致率 po = {po:.4f}**",
        f"- **Cohen's kappa = {k:.4f}**（门槛 0.80 → {'通过' if k >= 0.80 else '未通过'}）",
        "",
        "## 混淆矩阵（行=构造标签，列=人工标签）",
        "",
        "| 构造\\人工 | " + " | ".join(LABELS) + " | 召回 |",
        "|---|" + "---|" * len(LABELS) + "---|",
    ]
    for a in LABELS:
        row = conf[a]
        rec = row[a] / ra[a] if ra[a] else 0
        lines.append(f"| {a} | " + " | ".join(str(row[c]) for c in LABELS) + f" | {rec:.2f} |")
    lines += ["", f"## 分歧清单（{len(diffs)} 条）", ""]
    if diffs:
        lines += ["| review_id | 构造 | 人工 | 文本 | 标注理由 |", "|---|---|---|---|---|"]
        for r in diffs:
            txt = r["text"].replace("|", "\\|")
            lines.append(f"| {r['review_id']} | {gold[r['review_id']]} | {r['label_manual']} | {txt} | {r['notes'] or '（未填）'} |")
    else:
        lines.append("无分歧。")
    lines += [
        "",
        "## 局限",
        "",
        "- 数据全部为模板+槽位合成，句式多样性有限，模型分数会偏高；上线前须用真实脱敏数据复测。",
        "- 标注者 B 是程序构造标签而非真人，kappa 只证明「生成逻辑与人工判读口径一致」，不能替代真人双标。",
        "- R2（平台介入）与 R3（威胁监管）字面接近，是本报告最需要看的一对。",
    ]
    os.makedirs("docs", exist_ok=True)
    with open(REPORT, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\n写入 {REPORT}（节数={sum(1 for x in lines if x.startswith('## '))}）")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--score", action="store_true")
    ap.add_argument("--seed", type=int, default=20261212)
    a = ap.parse_args()
    if a.init:
        cmd_init(a.seed)
    elif a.run:
        cmd_run()
    elif a.score:
        cmd_score()
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
