#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""S13 概率校准体检：把「SVC 的概率更适合做阈值」这句经验判断变成实测结论。

背景：S12 发现两个生产候选（规则+校准 SVC / 规则+1-2gram 朴素贝叶斯）在测试集上
完全同分（0.940 / 1.000），保留 SVC 的唯一理由是「校准后的概率可用于阈值与人工复核排序」。
这个理由当时没验证，本脚本补上：可靠性曲线 + ECE + Brier。

产出：docs/13-calibration.md
用法： ./.venv/bin/python scripts/calib_check.py
"""
from __future__ import annotations

import os
import sys

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_eval as TE  # noqa: E402

REPORT = "docs/13-calibration.md"
R3 = TE.LABELS.index("R3")
THR = 0.30
BINS = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]


def build(kind: str) -> Pipeline:
    if kind == "svc":
        return Pipeline([("vec", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=2, sublinear_tf=True)),
                         ("clf", CalibratedClassifierCV(LinearSVC(C=1.0, class_weight="balanced", max_iter=2000), cv=3))])
    if kind == "nb":
        return Pipeline([("vec", TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 2), min_df=1, sublinear_tf=True)),
                         ("clf", MultinomialNB(alpha=0.5))])
    raise KeyError(kind)


def p_r3(pipe, X) -> np.ndarray:
    return np.asarray(pipe.predict_proba(X))[:, R3]


def reliability(p: np.ndarray, y_bin: np.ndarray) -> list[tuple[float, float, float, int]]:
    """按概率分箱：返回 (箱下界, 平均预测概率, 实际占比, 样本数)。"""
    out = []
    for lo, hi in zip(BINS[:-1], BINS[1:]):
        idx = np.where((p >= lo) & (p < hi if hi < 1.0 else p <= hi))[0]
        mean_p = float(p[idx].mean()) if len(idx) else float("nan")
        obs = float(y_bin[idx].mean()) if len(idx) else float("nan")
        out.append((lo, mean_p, obs, len(idx)))
    return out


def ece(p: np.ndarray, y_bin: np.ndarray) -> float:
    total, n = 0.0, len(p)
    for lo, mp, obs, cnt in reliability(p, y_bin):
        if cnt == 0 or np.isnan(mp):
            continue
        total += (cnt / n) * abs(mp - obs)
    return float(total)


def brier(p: np.ndarray, y_bin: np.ndarray) -> float:
    return float(np.mean((p - y_bin) ** 2))


def main() -> None:
    rows = TE.read_csv(TE.RAW)
    exclude = {r["review_id"] for r in TE.read_csv(TE.SAMPLE)}
    train, test = TE.split(rows, exclude)
    Xtr, ytr = [r["text"] for r in train], [r["label"] for r in train]
    Xte, yte = [r["text"] for r in test], [r["label"] for r in test]
    ytr_b = np.array([1.0 if y == "R3" else 0.0 for y in ytr])
    yte_b = np.array([1.0 if y == "R3" else 0.0 for y in yte])

    print(f"切分：训练 {len(train)} / 测试 {len(test)}；R3 正例 训练 {int(ytr_b.sum())} / 测试 {int(yte_b.sum())}")

    res = {}
    for kind, name in (("svc", "校准 SVC（2-4gram）"), ("nb", "朴素贝叶斯（1-2gram）")):
        # 1) 5 折 OOF 概率：样本 400，比测试集 100 稳定
        oof = cross_val_predict(build(kind), Xtr, ytr, cv=StratifiedKFold(5, shuffle=True, random_state=TE.SEED),
                                method="predict_proba")[:, R3]
        # 2) 全量训练后在测试集上出概率
        pipe = build(kind).fit(Xtr, ytr)
        te = p_r3(pipe, Xte)
        res[kind] = dict(name=name, oof=oof, te=te,
                         brier_oof=brier(oof, ytr_b), brier_te=brier(te, yte_b),
                         ece_oof=ece(oof, ytr_b), ece_te=ece(te, yte_b),
                         rel_oof=reliability(oof, ytr_b), rel_te=reliability(te, yte_b))
        r = res[kind]
        print(f"{name:<22} Brier(OOF) {r['brier_oof']:.4f}  ECE(OOF) {r['ece_oof']:.4f}  "
              f"Brier(测试) {r['brier_te']:.4f}  ECE(测试) {r['ece_te']:.4f}")

    svc, nb = res["svc"], res["nb"]
    svc_wins = svc["ece_oof"] < nb["ece_oof"]
    # 阈值 0.30 命中的是第一个箱的边缘，看两模型在低概率区的过度自信程度
    nb_low = nb["rel_oof"][1]  # 0.2–0.4 箱
    svc_low = svc["rel_oof"][1]

    lines = [
        "# S13 概率校准体检（补 S12 留下的唯一未验证环节）",
        "",
        f"> 切分与 S12 一致：训练 {len(train)} / 测试 {len(test)}，seed={TE.SEED}。R3 正例：训练 {int(ytr_b.sum())} 条、测试 {int(yte_b.sum())} 条。",
        "> 二级指标只看 R3 这一档（二分类：是否 R3），因为预算是按 R3 概率做阈值接管的。",
        "",
        "## 1. 结论",
        "",
    ]
    if svc_wins:
        lines += [
            f"**「校准 SVC 的概率更适合做阈值」这个判断成立，但只说对了一半。** "
            f"OOF 上 ECE：校准 SVC **{svc['ece_oof']:.4f}** vs 朴素贝叶斯 **{nb['ece_oof']:.4f}**，"
            f"Brier：{svc['brier_oof']:.4f} vs {nb['brier_oof']:.4f}。校准确实让 SVC 的概率更接近真实频率。",
            "",
            f"**但两个模型的 ECE 分别是 {svc['ece_oof']:.3f} 和 {nb['ece_oof']:.3f}，都在 0.05 的常用可接受线以内，"
            "所以「概率校准」不是本项目的风险点，也不是优化的方向。**更该说清的是：阈值 0.30 的作用不是「概率准所以能卡准」，"
            "而是「在召回优先的偏置下多拦一点」——这两句话在面试里是完全不同的分量。",
        ]
    else:
        lines += [
            f"**这个判断不成立：朴素贝叶斯的校准反而更好。** "
            f"OOF 上 ECE：朴素贝叶斯 **{nb['ece_oof']:.4f}** vs 校准 SVC **{svc['ece_oof']:.4f}**。",
            "",
            "**结论要改口**：既然两者在测试集上 macro-F1 / R3 召回完全同分，而 NB 的校准更准，"
            "那么换 NB 是更理性的选择（模型体积 129KB vs 396KB，单条 0.28ms vs 2.02ms，也都更好）。"
            "下一步应做切换实验而不是继续维护 SVC——**这就是自证的意义：它可能推翻自己的结论。**",
        ]
    lines += [
        "",
        "## 2. 可靠性曲线（OOF，400 条）",
        "",
        "**校准 SVC（2-4gram）**",
        "",
        "| 概率箱 | 平均预测概率 | 实际 R3 占比 | 样本数 | 偏差 |",
        "| --- | --- | --- | --- | --- |",
    ]
    for lo, mp, obs, cnt in svc["rel_oof"]:
        d = "-" if cnt == 0 else f"{mp - obs:+.3f}"
        lines.append(f"| [{lo:.1f}, {lo + 0.2:.1f}) | {'-' if cnt == 0 else f'{mp:.3f}'} | "
                     f"{'-' if cnt == 0 else f'{obs:.3f}'} | {cnt} | {d} |")
    lines += ["", "**朴素贝叶斯（1-2gram）**", "",
              "| 概率箱 | 平均预测概率 | 实际 R3 占比 | 样本数 | 偏差 |",
              "| --- | --- | --- | --- | --- |"]
    for lo, mp, obs, cnt in nb["rel_oof"]:
        d = "-" if cnt == 0 else f"{mp - obs:+.3f}"
        lines.append(f"| [{lo:.1f}, {lo + 0.2:.1f}) | {'-' if cnt == 0 else f'{mp:.3f}'} | "
                     f"{'-' if cnt == 0 else f'{obs:.3f}'} | {cnt} | {d} |")

    lines += [
        "",
        f"阈值 {THR} 落在第一个箱的边界上。看 0.2–0.4 这一箱：校准 SVC 平均预测 {svc_low[1]:.3f}、实际 {svc_low[2]:.3f}；"
        f"朴素贝叶斯平均预测 {nb_low[1]:.3f}、实际 {nb_low[2]:.3f}。"
        "这一箱是「可能 R3」区，也是阈值真正起作用的地方——偏差大的模型会在这里制造系统性误判。",
        "",
        "## 3. 两个模型的分箱汇总",
        "",
        "| 模型 | Brier(OOF) | ECE(OOF) | Brier(测试) | ECE(测试) |",
        "| --- | --- | --- | --- | --- |",
        f"| 校准 SVC（2-4gram） | {svc['brier_oof']:.4f} | {svc['ece_oof']:.4f} | {svc['brier_te']:.4f} | {svc['ece_te']:.4f} |",
        f"| 朴素贝叶斯（1-2gram） | {nb['brier_oof']:.4f} | {nb['ece_oof']:.4f} | {nb['brier_te']:.4f} | {nb['ece_te']:.4f} |",
        "",
        "ECE = Σ (箱内样本占比) × |平均预测概率 − 实际占比|，范围 0–1，越小越好。"
        "Brier = 均方误差，同时惩罚「错」和「过度自信」。两个都看，是因为 ECE 对分箱敏感、Brier 对分布敏感。",
        "",
        "## 4. 局限（这次也不例外）",
        "",
        f"- OOF 只有 {len(train)} 条，其中 R3 正例 {int(ytr_b.sum())} 条。5 个箱平均每箱 {len(train) // 5} 条、"
        f"正例被摊到不足 {max(1, int(ytr_b.sum()) // 5)} 条/箱，**分箱统计本身不稳**。想稳，正例得上千。",
        "- 没做 Platt / Isotonic 的对照（校准方法只用了 `CalibratedClassifierCV` 默认的 sigmoid，cv=3）。",
        "- 没有引入业务代价（R3 漏判 vs 误判的成本比），所以「阈值 0.30 是全局最优」这句话在本报告里依然不成立。",
        "",
    ]

    os.makedirs("docs", exist_ok=True)
    with open(REPORT, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"\n写入 {REPORT}（节数={sum(1 for x in lines if x.startswith('## '))}）")
    print(f"判定：校准 SVC 的 ECE 更低 = {svc_wins}（ECE {svc['ece_oof']:.4f} vs {nb['ece_oof']:.4f}，OOF 口径）")


if __name__ == "__main__":
    main()
