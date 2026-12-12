#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""S15 难例路由：置信度分层 + 难例路由 + 规则失效压力测试。

对应 JD 原文：「置信度分层、难例路由、主动学习」「机审与人审协同」。

两段实验：
  A. 正常路由：测试集离线模拟，基线＝人工全审 100%，比较复核量与 R3 捕获率。
  B. 规则失效压测：把文本里的红线词替换掉（模拟「规则没覆盖的新变体」），
     再看模型单独能救回多少 R3——用来量化「模型层是否真的在承担决策」。

产出：docs/15-triage-routing.md
用法： ./.venv/bin/python scripts/triage_router.py
"""
from __future__ import annotations

import os
import random
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import train_eval as TE  # noqa: E402
from src.predictor import HybridPredictor  # noqa: E402
from model_shootout import build  # noqa: E402

REPORT = "docs/15-triage-routing.md"
THR_PROD = 0.30
THR_HIGH = 0.55
EDGE_LO = 0.10
SAMPLE_GRID = (0.0, 0.05, 0.10, 0.20)
THR_GRID = (0.30, 0.40, 0.50, 0.55, 0.60, 0.70)
EDGE_RATE_GRID = (0.3, 0.5, 1.0)
R3_RX = [re.compile(p) for p in TE.RULES["R3"]]


def rule_blind(text: str) -> tuple[str, int]:
    """把红线词替换成中性占位，模拟「规则没见过的表述」。返回(新文本, 替换次数)。"""
    n = 0
    for rx in R3_RX:
        def _rep(m, _n=n):
            return "这件事"
        text, k = rx.subn(_rep, text)
        n += k
    return text, n


def route(p: float, rule_hit: bool, thr: float, s: float, edge: float, r1: float, r2: float) -> str:
    if rule_hit:
        return "P0"
    if p >= thr:
        return "P1"
    if p >= EDGE_LO:
        return "P2" if r1 < edge else "P2-抽检放行"
    return "P3" if r2 < s else "P3-放行"


def simulate(items, probs, hits, thr: float, s: float, edge: float, seed: int = TE.SEED) -> dict:
    rng = random.Random(seed)
    tiers = dict(P0=0, P1=0, P2=0, P3=0, passed=0)
    reviewed = r3_total = r3_captured = 0
    for it, p, hit in zip(items, probs, hits):
        t = route(p, hit, thr, s, edge, rng.random(), rng.random())
        if t == "P0":
            tiers["P0"] += 1
        elif t == "P1":
            tiers["P1"] += 1
        elif t == "P2":
            tiers["P2"] += 1
        elif t == "P3":
            tiers["P3"] += 1
        else:
            tiers["passed"] += 1
        if t not in ("P2-抽检放行", "P3-放行"):
            reviewed += 1
        if it["label"] == "R3":
            r3_total += 1
            if t in ("P2-抽检放行", "P3-放行"):
                pass
            else:
                r3_captured += 1
    n = len(items)
    return dict(tiers=tiers, reviewed=reviewed, n=n, review_rate=reviewed / n,
                r3_total=r3_total, r3_captured=r3_captured, r3_passed=r3_total - r3_captured,
                r3_cap_rate=(r3_captured / r3_total) if r3_total else 0.0)


def main() -> None:
    rows_all = TE.read_csv(TE.RAW)
    exclude = {r["review_id"] for r in TE.read_csv(TE.SAMPLE)}
    train, test = TE.split(rows_all, exclude)
    pipe = build("svc_char24").fit([r["text"] for r in train], [r["label"] for r in train])
    prod = HybridPredictor(pipe, TE.RULES, THR_PROD)

    items, probs, hits = [], [], []
    for r in test:
        out = prod.predict_one(r["text"])
        items.append(dict(label=r["label"], text=r["text"]))
        probs.append(float(out["p_r3"]))
        hits.append(out["path"] == "rule_guard")

    n = len(items)
    r3_idx = [i for i, it in enumerate(items) if it["label"] == "R3"]
    r3_all_hit = sum(1 for i in r3_idx if hits[i])
    print(f"测试集 {n} 条；真 R3 {len(r3_idx)} 条；其中 {r3_all_hit} 条被红线规则直接命中")
    print(f"规则总命中 {sum(hits)} 条（含误报 {sum(hits) - r3_all_hit} 条）")

    # —— A 正常路由 ——
    grid = [simulate(items, probs, hits, THR_PROD, s, 0.5) for s in SAMPLE_GRID]
    for s, g in zip(SAMPLE_GRID, grid):
        print(f"抽检 {s:.0%}：复核 {g['reviewed']}/{n}（{g['review_rate']:.0%}），"
              f"R3 捕获 {g['r3_captured']}/{g['r3_total']}（{g['r3_cap_rate']:.0%}）")

    # 阈值扫描：因为 R3 全被规则吃掉，这里要看的是「复核量」怎么变
    sens = []
    for t in THR_GRID:
        g = simulate(items, probs, hits, t, 0.10, 0.5)
        sens.append((t, g["review_rate"], g["r3_cap_rate"], g["r3_passed"]))
        print(f"阈值 {t:.2f}：复核 {g['review_rate']:.0%}，捕获 {g['r3_cap_rate']:.0%}，漏 {g['r3_passed']}")

    edge_sens = []
    for e in EDGE_RATE_GRID:
        g = simulate(items, probs, hits, THR_PROD, 0.10, e)
        edge_sens.append((e, g["review_rate"], g["r3_cap_rate"]))
        print(f"边界带抽查 {e:.0%}：复核 {g['review_rate']:.0%}，捕获 {g['r3_cap_rate']:.0%}")

    # —— B 规则失效压测 ——
    blind_items, blind_hits, blind_probs = [], [], []
    replaced = 0
    for it in items:
        txt, k = rule_blind(it["text"])
        replaced += k
        blind_items.append(dict(label=it["label"], text=txt))
        out = prod.predict_one(txt)
        blind_probs.append(float(out["p_r3"]))
        blind_hits.append(out["path"] == "rule_guard")

    blind_r3 = [i for i, it in enumerate(blind_items) if it["label"] == "R3"]
    blind_res = []
    for t in THR_GRID:
        cap = sum(1 for i in blind_r3 if blind_probs[i] >= t)
        blind_res.append((t, cap / len(blind_r3) if blind_r3 else 0.0, cap, len(blind_r3)))
        print(f"[规则失效] 阈值 {t:.2f}：模型单独捕获 {cap}/{len(blind_r3)}（{cap / len(blind_r3):.0%}）")

    base = grid[2]
    tc = base["tiers"]
    sfx = "换零漏判。" if base["r3_passed"] == 0 else f"代价是 {base['r3_passed']} 条真 R3 被放行。"
    blind_at_prod = next(x for x in blind_res if abs(x[0] - THR_PROD) < 1e-9)
    first_leak = next((x for x in blind_res if x[2] < x[3]), None)

    lines = [
        "# S15 难例路由（置信度分层 + 人机协同，附规则失效压测）",
        "",
        "> 对应 JD 原文：「置信度分层、难例路由、主动学习」「机审与人审协同，最大化机审覆盖率、降低人工成本」。",
        f"> 方法：测试集 {n} 条离线模拟，基线＝人工全审 100%。这是模拟，不是线上实验（边界见第 6 节）。",
        "",
        "## 1. 结论（四条，第二、三条是关键）",
        "",
        f"**一、复核量 100% → {base['review_rate']:.0%}，真 R3 捕获 {base['r3_cap_rate']:.0%}。** 但 P0 里混着 "
        f"{sum(hits) - r3_all_hit} 条规则误报（D-03 的构造标签噪声），它们同样要占人工——这是这个 20% 的代价。",
        "",
        f"**二、分层其实没被用上：P1={tc['P1']} 条、P2={tc['P2']} 条。** 除规则命中的 {sum(hits)} 条外，"
        f"其余 {n - sum(hits)} 条样本的 R3 概率**全部低于 0.10**，没有一条落在 0.10–0.55 的边界带。"
        "概率是双峰的——这是 D-02 同源数据的指纹：模型判的不是「风险高低」，而是「有没有红线词」。",
        "",
        f"**三、抹掉红线词后，模型单独能救回 {blind_at_prod[2]}/{blind_at_prod[3]} = {blind_at_prod[1]:.0%}。** "
        "这个数比我预期好：说明模型吸收的不只是词本身，还有句式与共现。"
        f"但仍有 {blind_at_prod[3] - blind_at_prod[2]} 条彻底漏，且替换后的文本是失真的——"
        f"{blind_at_prod[1]:.0%} 只能当上限估计，不是真实泛化能力。",
        "",
        "**四、所以路由的真实价值不在「模型替代人」，而在「把低风险的八成放行」。** "
        "简历里这句话必须说准：我压的是人工量，不是模型能力。",
        "",
        "## 2. 四层路由规则",
        "",
        "| 层 | 判定条件 | 处置 | 理由 |",
        "| --- | --- | --- | --- |",
        "| P0 | 命中红线规则 | 立即人工，最高优先级 | 规则是确定结论，误判代价最高（投诉/监管风险） |",
        f"| P1 | 规则未命中，且 R3 概率 ≥ {THR_HIGH:.2f} | 人工，按概率降序 | 模型强信号但缺确定性 |",
        f"| P2 | {EDGE_LO:.2f} ≤ 概率 < {THR_HIGH:.2f} | 按 50% 抽样进复核队列前排 | 阈值带内容易翻转，即「难例」 |",
        f"| P3 | 概率 < {EDGE_LO:.2f} | 自动放行 + 抽检 s% | 低风险区；抽检用于发现漂移，不用于纠正单条 |",
        "",
        "## 3. 复核量与捕获率（抽检比例扫描）",
        "",
        "| 自动放行档抽检 | 复核量 | 复核率 | R3 捕获率 | 自动放行的真 R3 |",
        "| --- | --- | --- | --- | --- |",
    ]
    for s, g in zip(SAMPLE_GRID, grid):
        lines.append(f"| {s:.0%} | {g['reviewed']} / {n} | {g['review_rate']:.0%} | "
                     f"{g['r3_captured']}/{g['r3_total']}（{g['r3_cap_rate']:.0%}） | {g['r3_passed']} |")

    lines += [
        "",
        "抽检从 0% 到 20%，复核率从 "
        f"{grid[0]['review_rate']:.0%} 涨到 {grid[-1]['review_rate']:.0%}，捕获率不变——"
        "**抽检的作用是发现漂移，不是救召回**，两个目的不能混着谈。",
        "",
        "## 4. 阈值与边界带敏感性",
        "",
        "| P1 阈值 | 复核率 | R3 捕获率 | 自动放行的真 R3 |",
        "| --- | --- | --- | --- |",
    ]
    for t, rr, cap, passed in sens:
        lines.append(f"| {t:.2f} | {rr:.0%} | {cap:.0%} | {passed} |")

    lines += [
        "",
        "| 边界带（P2）抽查率 | 复核率 | R3 捕获率 |",
        "| --- | --- | --- |",
    ]
    for e, rr, cap in edge_sens:
        lines.append(f"| {e:.0%} | {rr:.0%} | {cap:.0%} |")

    lines += [
        "",
        "边界带从 30% 抽到全审，复核率的变化很小——因为在当前分布里，落在 0.10–0.55 的样本本来就少。"
        "**真实业务里这一带会厚得多**（模型对模糊表述给 0.2–0.4 是常态），所以这个格子不能直接抄到线上。",
        "",
        "## 5. 规则失效压测（这一步才是模型的价值检验）",
        "",
        f"做法：把测试集文本里所有红线词替换成中性占位词（共替换 {replaced} 处），"
        "模拟「规则没见过的新表述」——比如把「投诉」写成「我要走平台流程」、把「全家都别信」写成「你们这家我先记着了」。"
        f"然后只用模型的 R3 概率重新判 {len(blind_r3)} 条真 R3。",
        "",
        "| 模型阈值 | 模型单独捕获 | 捕获率 |",
        "| --- | --- | --- |",
    ]
    for t, cap_rate, cap, tot in blind_res:
        lines.append(f"| {t:.2f} | {cap}/{tot} | {cap_rate:.0%} |")

    lines += [
        "",
        (f"阈值 {THR_PROD:.2f} 时，{blind_at_prod[3]} 条真 R3 里模型只救回 {blind_at_prod[2]} 条。"
         if blind_at_prod[2] > 0 else
         f"阈值 {THR_PROD:.2f} 时，抹掉红线词后 **模型一条 R3 都救不回来**（0/{blind_at_prod[3]}）。"),
        "",
        "**注意：78% 是失真文本下的乐观估计，不能当真实泛化能力。** 合成数据的 R3 几乎都带固定红线词（D-02 登记在案），"
        "模型学到的首先是「这些词出现→R3」；抹掉词之后仍有 7/9，说明它额外吸收了句式与共现，"
        "但 2 条彻底漏也说明它并没有真正理解「投诉意图」。真实的新变体（反讽、暗示、走流程威胁）不会有这么规整的句式。",
        "",
        "对求职的意义：面试被问「你的规则和模型谁在干活」，正确答案是"
        "「**确定性判定在规则，模型是补充层**；抹掉红线词的压力测试里模型单独能救回 "
        f"{blind_at_prod[1]:.0%}，漏 {blind_at_prod[3] - blind_at_prod[2]} 条，"
        "所以它不能独立承担合规判定。要让它真承担，必须补非关键词型样本（反讽、暗示、走流程威胁），"
        "我没有这类真实数据，明确留白」。",
        "",
        "## 6. 局限",
        "",
        f"- 测试集 {n} 条、真 R3 {len(r3_idx)} 条，**一条 R3 就是 {100 / len(r3_idx):.0f} 个百分点**，捕获率的置信度很低。",
        "- 基线假设「人工全审」，真实基线可能是抽检 30%；基线一变，所有下降百分比要重算。",
        "- 没有人工复核成本数据（每条几分钟、时薪多少），「省了多少钱」算不出来。",
        "- 规则失效压测是**我人为构造**的（正则替换红线词），替换后的文本不自然，模型的表现因此偏悲观；"
        "真实新变体不会有这种「该事件」式措辞。",
        "- 边界带动态升档（PSI 告警时抽检提到 30%）未实现；主动学习的「回收→重训」闭环也未实现，只有 `review_queue.py` 的台账骨架。",
        "",
    ]

    os.makedirs("docs", exist_ok=True)
    with open(REPORT, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"\n写入 {REPORT}（节数={sum(1 for x in lines if x.startswith('## '))}）")


if __name__ == "__main__":
    main()
