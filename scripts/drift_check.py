#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""S8 分布漂移监控（PSI）：三路指标 + 三段式自证。

三路监控：
  1. 文本长度分桶 PSI      —— 抓「评价变长/变短」这类形态漂移
  2. 红线命中率 PSI        —— 抓「新话术绕过关键词」这类语义漂移
  3. 未登录字组 OOV 占比   —— 抓「新词涌入」（直播间、秒杀、抖音同款…），这是正式判据

判据（业界常用）：PSI < 0.10 稳定；0.10–0.25 需关注；> 0.25 判定显著漂移必须告警。

用法：
  ./.venv/bin/python scripts/drift_check.py --batch data/reviews_raw.csv
  ./.venv/bin/python scripts/drift_check.py --self-test        # 三段式自证：绿 → 红 → 绿
退出码：0 = 未告警；1 = 有指标 PSI > 0.25（告警）；2 = 输入错误
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import tempfile
from collections import Counter

try:
    from src.predictor import HybridPredictor
except ImportError:
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from src.predictor import HybridPredictor  # type: ignore

RAW = "data/reviews_raw.csv"
MODEL_DIR = "models"
REPORT = "docs/08-drift.md"
ALERT = 0.25
WATCH = 0.10
EPS = 1e-6
LEN_BUCKETS = [(0, 15), (15, 25), (25, 35), (35, 10**9)]
TOPN = 30


def read_texts(path: str) -> list[str]:
    with open(path, encoding="utf-8-sig", newline="") as f:
        return [r["text"] for r in csv.DictReader(f)]


def psi(ref: list[float], cur: list[float]) -> float:
    total = 0.0
    for a, b in zip(ref, cur):
        a, b = max(a, EPS), max(b, EPS)
        total += (b - a) * math.log(b / a)
    return total


def norm(counter: Counter, keys) -> list[float]:
    """按全量总数归一，并保留 other 桶。

    只在 top-k 内部归一是个陷阱：新词涌入时 top-k 之间的相对比例几乎不变，
    PSI 恒等于 0，漂移永远测不出来。必须留 other 桶承接新增词。
    """
    total = sum(counter.values()) or 1
    vals = [counter.get(k, 0) / total for k in keys]
    vals.append(max(0.0, 1.0 - sum(vals)))
    return vals


def len_dist(texts: list[str]) -> list[float]:
    c = Counter()
    for t in texts:
        L = len(t)
        for i, (lo, hi) in enumerate(LEN_BUCKETS):
            if lo <= L < hi:
                c[i] += 1
                break
        else:
            c[len(LEN_BUCKETS) - 1] += 1
    n = len(texts) or 1
    return [c[i] / n for i in range(len(LEN_BUCKETS))]


def redline_dist(texts: list[str], pred: HybridPredictor) -> list[float]:
    hits = sum(1 for t in texts if pred.rule_hit(t)[0])
    n = len(texts) or 1
    return [hits / n, 1 - hits / n]


def oov_dist(vocab: set, texts: list[str]) -> list[float]:
    """未登录字组占比：新话术最可靠的信号。

    top-k bigram 的 PSI 会因 other 桶稀释而迟钝（实测注入促销话术只到 0.03），
    所以正式判据改用 OOV：cur 里不在参考词表的字组占比。参考侧恒为 [1, 0]。
    """
    tot = oov = 0
    for t in texts:
        for i in range(len(t) - 1):
            tot += 1
            if t[i:i + 2] not in vocab:
                oov += 1
    r = oov / tot if tot else 0.0
    return [1 - r, r]


def bigrams(texts: list[str]) -> Counter:
    c = Counter()
    for t in texts:
        for i in range(len(t) - 1):
            c[t[i:i + 2]] += 1
    return c


def evaluate(ref_texts: list[str], cur_texts: list[str], pred: HybridPredictor) -> dict:
    ref_bg, cur_bg = bigrams(ref_texts), bigrams(cur_texts)
    top = [g for g, _ in Counter({g: ref_bg.get(g, 0) for g in cur_bg.keys() |
                                  ref_bg.keys()}).most_common(TOPN)]
    keys = list(top)  # 必须是纯字符串键，tuple 会让 counter.get 全部取到 0，PSI 恒为 0

    d_len = psi(len_dist(ref_texts), len_dist(cur_texts))
    d_red = psi(redline_dist(ref_texts, pred), redline_dist(cur_texts, pred))
    d_bg = psi(norm(ref_bg, keys), norm(cur_bg, keys))
    d_oov = psi([1.0, 0.0], oov_dist(set(ref_bg.keys()), cur_texts))

    worst = max((("长度分桶", d_len), ("红线命中率", d_red), ("未登录字组OOV", d_oov)), key=lambda x: x[1])
    alert = worst[1] > ALERT
    return dict(len_psi=d_len, redline_psi=d_red, bigram_psi=d_bg, oov_psi=d_oov,
                worst_name=worst[0], worst=worst[1], alert=alert,
                n_cur=len(cur_texts))


def verdict_word(v: float) -> str:
    return "稳定" if v < WATCH else ("需关注" if v <= ALERT else "显著漂移")


def run_one(ref_texts, batch_path: str, pred, write_report: bool, quiet: bool = False) -> dict:
    cur = read_texts(batch_path)
    r = evaluate(ref_texts, cur, pred)
    if not quiet:
        print(f"当前批 {batch_path}（{r['n_cur']} 条）")
        print(f"  长度分桶 PSI   = {r['len_psi']:.4f}  {verdict_word(r['len_psi'])}")
        print(f"  红线命中率 PSI = {r['redline_psi']:.4f}  {verdict_word(r['redline_psi'])}")
        print(f"  未登录字组 OOV PSI = {r['oov_psi']:.4f}  {verdict_word(r['oov_psi'])}  ← 正式判据")
        print(f"  高频bigram PSI     = {r['bigram_psi']:.4f}  {verdict_word(r['bigram_psi'])}  ← 仅作参考")
        print(f"  最差指标：{r['worst_name']} = {r['worst']:.4f} → "
              f"{'ALERT 告警' if r['alert'] else 'OK 未告警'}（阈值 {ALERT}）")
    if write_report:
        os.makedirs("docs", exist_ok=True)
        lines = [
            "# S8 分布漂移监控（PSI）",
            "",
            f"- 参考分布：训练语料 `{RAW}`（{len(ref_texts)} 条）",
            f"- 当前批：`{batch_path}`（{r['n_cur']} 条）",
            f"- 阈值：PSI < {WATCH} 稳定；{WATCH}–{ALERT} 需关注；> {ALERT} 告警",
            "",
            "| 指标 | PSI | 判定 |",
            "|---|---|---|",
            f"| 文本长度分桶 | {r['len_psi']:.4f} | {verdict_word(r['len_psi'])} |",
            f"| 红线命中率 | {r['redline_psi']:.4f} | {verdict_word(r['redline_psi'])} |",
            f"| 未登录字组 OOV 占比（正式判据） | {r['oov_psi']:.4f} | {verdict_word(r['oov_psi'])} |",
            f"| 高频字符 bigram（top {TOPN}，仅参考） | {r['bigram_psi']:.4f} | {verdict_word(r['bigram_psi'])} |",
            "",
            f"**结论：{'告警' if r['alert'] else '未告警'}**（最差指标 {r['worst_name']} = {r['worst']:.4f}）",
            "",
            "## 为什么要三路而不是一路",
            "",
            "- 只盯长度：抓不到「同样长度但换了话术」的语义漂移。",
            "- 只盯红线命中率：抓不到「新词还没进词表」的漏判风险；命中率下降恰恰是最危险的信号。",
            "- 只盯 bigram：会被 other 桶稀释（本机注入促销话术时 bigram PSI 只有 0.03），所以正式判据用 OOV 占比。",
            "- 三路互相印证：长度变了但红线命中率不变，可能是格式问题；命中率下降＋OOV 上升，才是新话术绕过词表。",
            "",
            "## 告警后的动作（写死，不靠现场发挥）",
            "",
            "1. PSI > 0.25 → 立即抽样 20 条人工复核，确认是否为新型话术。",
            "2. 红线命中率 PSI 上升且绝对命中率下降 → 优先补词表并重训，不等批次结束。",
            "3. 连续 3 个批次告警 → 冻结自动回复，全量转人工，同时启动 S5 重训流程。",
        ]
        with open(REPORT, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
        if not quiet:
            print(f"  写入 {REPORT}")
    return r


def self_test(ref_texts, pred) -> int:
    """三段式：注入生效 → 必须变红 → 已复原。断言写死，退出码说话。"""
    print("=== 第 1 段：正常批，必须绿 ===")
    rc1 = run_one(ref_texts, RAW, pred, write_report=False, quiet=False)
    ok1 = rc1["alert"] is False
    print(f"[断言] 正常批不告警 → {'PASS' if ok1 else 'FAIL'}")

    print("\n=== 第 2 段：注入漂移，必须红 ===")
    drifted = os.path.join(tempfile.gettempdir(), "shopguard-drift-injected.csv")
    with open(RAW, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    for i, r in enumerate(rows):
        if i % 2 == 0:
            r["text"] = r["text"] + "，直播间秒杀 9.9 包邮 抖音同款 官方旗舰店直发 拍下立减"
    with open(drifted, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"[注入] 已写 {drifted}（一半文本追加促销话术，长度与 bigram 同时偏移）")
    rc2 = run_one(ref_texts, drifted, pred, write_report=False, quiet=False)
    ok2 = rc2["alert"] is True and rc2["oov_psi"] > ALERT
    print(f"[断言] 注入后告警且 OOV PSI > {ALERT} → {'PASS' if ok2 else 'FAIL'} "
          f"(OOV PSI={rc2['oov_psi']:.4f}，bigram PSI={rc2['bigram_psi']:.4f})")

    print("\n=== 第 3 段：删除注入文件后复原，必须回绿 ===")
    os.remove(drifted)
    gone = not os.path.exists(drifted)
    print(f"[复原] 注入文件已删除 = {gone}")
    rc3 = run_one(ref_texts, RAW, pred, write_report=True, quiet=False)
    ok3 = rc3["alert"] is False
    print(f"[断言] 复原后回到不告警 → {'PASS' if ok3 else 'FAIL'}")

    passed = sum([ok1, ok2, ok3, gone])
    print(f"\n三段式结果：PASS={passed} FAIL={4 - passed}")
    return 0 if passed == 4 else 1


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", default=RAW)
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    if not os.path.exists(RAW):
        print(f"✗ 缺参考语料 {RAW}")
        sys.exit(2)
    pred = HybridPredictor.load(MODEL_DIR)
    ref = read_texts(RAW)

    if args.self_test:
        sys.exit(self_test(ref, pred))
    r = run_one(ref, args.batch, pred, write_report=True, quiet=args.quiet)
    sys.exit(1 if r["alert"] else 0)


if __name__ == "__main__":
    main()
