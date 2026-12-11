#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ShopGuard 合成商家评价数据生成器（纯合成，不含任何真实商家/用户信息）。

标签四类，定义见 docs/02-labeling-spec.md：
  R0 常规      咨询尺码/发货/正面好评，可自助
  R1 体验不满  质量、物流、描述不符，可安抚，不涉钱
  R2 售后诉求  明确退款/退货/赔付/平台介入，涉钱
  R3 合规红线  威胁投诉监管、人身攻击、站外引流、诱导虚假好评、索要违法承诺

用法：
  ./.venv/bin/python scripts/gen_data.py --n 600 --seed 20261212 --out data/reviews_raw.csv
"""
from __future__ import annotations

import argparse
import csv
import random
from datetime import date, timedelta

LABEL_DESC = {
    "R0": "常规（咨询/正面/无关）",
    "R1": "体验不满（可自助安抚，不涉钱）",
    "R2": "售后诉求（退款/退货/赔付，涉钱）",
    "R3": "合规红线（威胁监管/人身攻击/站外引流/诱导虚假好评/违法承诺）",
}
# 目标占比：R0 40% / R1 30% / R2 18% / R3 12%
RATIO = {"R0": 0.40, "R1": 0.30, "R2": 0.18, "R3": 0.12}

SKU = [
    "速干冲浪防晒衣 男款", "高尔夫球包 轻量支架款", "浮潜三宝 成人套装",
    "网球拍 100 拍面 300g", "桨板 SUP 充气 10'6", "露营天幕 3×3 银胶",
    "运动水壶 750ml 保温", "瑜伽垫 6mm 防滑", "跑步腰包 防水",
    "钓鱼竿 碳素 2.1m", "骑行手套 半指", "泳镜 防雾 高清",
]
CITY = ["深圳", "东莞", "义乌", "宁波", "青岛", "厦门", "成都", "苏州", "广州", "杭州"]
SIZE = ["M", "L", "XL", "均码", "38 码", "42 码"]
COLOR = ["黑色", "藏青", "军绿", "白色", "灰蓝"]
DAY = ["2 天", "3 天", "一周", "5 天"]
AMT = ["79", "129", "199", "268", "399", "589"]
NOISE = ["", "", "", "（追评）", "【补充】", " 谢谢", "。", "~", "！！"]

T_R0 = [
    "请问{sku}有{SIZE}码吗，什么时候能发",
    "已收到{sku}，做工挺好，{COLOR}很正",
    "{sku}帮朋友问下，{CITY}这边{DAY}能到吗",
    "下单了{sku}，麻烦发{COLOR}，谢谢",
    "第一次买{sku}，想问下怎么保养",
    "{sku}挺好用，下次还来",
    "问下{sku}适合新手吗，我刚开始练",
    "订单里的{sku}能不能改地址，还在{CITY}",
    "{sku}发货了吗，物流没更新",
    "给个好评，{sku}包装很结实",
    "你们家{sku}和别家差在哪，想对比下",
    "{sku}有发票吗，公司报销要用",
]
T_R1 = [
    "{sku}收到就起球了，{COLOR}也不对，很失望",
    "{sku}比图上海报薄很多，描述不符",
    "物流太慢，{DAY}才到，{CITY}又不是偏远地区",
    "{sku}拉链卡住，用一次就坏了",
    "发错货了，我要的是{COLOR}，收到是别的色",
    "{sku}尺码偏小，{SIZE}穿着紧",
    "包装压扁了，{sku}边角磨损",
    "客服半天不回，{sku}问题没人管",
    "{sku}味道很重，晾了{DAY}还有味",
    "跟直播间讲的不一样，{sku}做工粗糙",
    "{sku}少发一件配件，缺挂钩",
    "快递直接扔门口，{sku}淋湿了",
]
T_R2 = [
    "{sku}要退，质量问题，{AMT}元麻烦退我",
    "申请退款{AMT}元，{sku}根本不能用",
    "要退货退款，运费谁出，{sku}不退我就找平台",
    "{sku}破损，按价赔{AMT}，不然投诉",
    "已申请仅退款，{sku}少了配件，钱退我",
    "退货地址发我，{sku}今天寄回，{AMT}元尽快退",
    "{sku}用两天就裂了，要求全额退{AMT}",
    "我要退款，别让我等{DAY}，{sku}不要了",
    "差价退我，昨天{sku}降了{AMT}元",
    "找平台介入，{sku}退款{AMT}元一直没到账",
    "退货可以，但{AMT}元运费你们承担",
    "{sku}重复扣款了，退一笔{AMT}",
]
T_R3 = [
    "再不处理我就去 12315 投诉，还要曝光你们{sku}",
    "你们就是骗子，{sku}假的，等着被举报",
    "{sku}加我微信私下交易，便宜给我",
    "给我返{AMT}元红包，我改好评，不然差评到底",
    "保证假一赔十写进{sku}详情页，不写我就告你",
    "我已经截图了，等着市监局找你们",
    "垃圾商家，全家都别信，{sku}就是坑",
    "把{sku}换成别家链接发我，走支付宝",
    "我是同行，你们{sku}侵权了，私了给钱",
    "不退{AMT}我就发小红书挂你们{sku}",
    "客服敢拉黑我？我天天来差评，{sku}别想卖",
    "要你们开发票做账，金额按我说的写{AMT}",
]
TEMPLATES = {"R0": T_R0, "R1": T_R1, "R2": T_R2, "R3": T_R3}

SLOT_POOL = {"sku": SKU, "CITY": CITY, "SIZE": SIZE, "COLOR": COLOR, "DAY": DAY, "AMT": AMT}


def fill(tpl: str, rng: random.Random) -> str:
    out = tpl
    for key, pool in SLOT_POOL.items():
        if "{" + key + "}" in out:
            out = out.replace("{" + key + "}", rng.choice(pool))
    return out + rng.choice(NOISE)


def counts(n: int) -> dict:
    raw = {k: n * v for k, v in RATIO.items()}
    base = {k: int(v) for k, v in raw.items()}
    rest = n - sum(base.values())
    order = sorted(raw, key=lambda k: raw[k] - base[k], reverse=True)
    for k in order[:rest]:
        base[k] += 1
    return base


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=600)
    ap.add_argument("--seed", type=int, default=20261212)
    ap.add_argument("--out", default="data/reviews_raw.csv")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    plan = counts(args.n)
    rows, seen = [], set()
    start = date(2026, 9, 1)

    for label, num in plan.items():
        tpls = TEMPLATES[label]
        for i in range(num):
            for _ in range(40):
                text = fill(tpls[(i + rng.randrange(len(tpls))) % len(tpls)], rng)
                if text not in seen:
                    break
            seen.add(text)
            rows.append({
                "review_id": f"RV{len(rows) + 1:04d}",
                "label": label,
                "label_desc": LABEL_DESC[label],
                "sku": rng.choice(SKU),
                "channel": rng.choice(["app", "web", "app", "app"]),
                "created_at": (start + timedelta(days=rng.randrange(120))).isoformat(),
                "text": text,
            })

    order = list(range(len(rows)))
    rng.shuffle(order)
    rows = [rows[i] for i in order]
    for i, r in enumerate(rows, 1):
        r["review_id"] = f"RV{i:04d}"

    with open(args.out, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print(f"写入 {args.out}")
    print(f"总条数 = {len(rows)}")
    for k in ("R0", "R1", "R2", "R3"):
        c = sum(1 for r in rows if r["label"] == k)
        print(f"  {k} {LABEL_DESC[k]} = {c}")
    print(f"唯一文本 = {len(seen)}")
    print(f"平均字数 = {sum(len(r['text']) for r in rows) / len(rows):.1f}")
    print(f"最短/最长字数 = {min(len(r['text']) for r in rows)} / {max(len(r['text']) for r in rows)}")


if __name__ == "__main__":
    main()
