#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""S9 云端对齐的契约检查 + 六行映射表生成。

做两件事：
  1. 逐个适配器跑一次，断言返回字段齐全、类型正确（形状不齐就不许换真实现）。
  2. 生成 docs/09-cloud-mapping.md：六行映射表，每行写清「本地实现 → 腾讯云对应 → 替换点 → 状态」，
     未实测的一律标「未实测（stub）」，禁止含糊。

用法： ./.venv/bin/python scripts/cloud_contract_check.py
退出码：0 = 全部契约通过；1 = 有字段缺失
"""
from __future__ import annotations

import csv
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.cloud_adapters import (CONTRACTS, CLOUD_MODE, CloudNotConfigured,  # noqa: E402
                                DataTruthExport, TextModeration, TioneInference)
from src.predictor import HybridPredictor  # noqa: E402

SAMPLE = "data/label_sample.csv"
REPORT = "docs/09-cloud-mapping.md"

MAPPING = [
    ("① 标注数据", "data/label_sample.csv（100 条盲标 + 四档）", "TI-DataTruth 标注平台",
     "DataTruthExport.export() → 平台导入 JSON", "结构已对齐；真实导入未实测"),
    ("② 训练环境", "本地 `.venv` + scikit-learn 1.x（2 核 VM 与 Mac 均可跑）", "TI-ONE 训练任务 / Notebook",
     "把 scripts/train_eval.py 作为训练入口，产物存 models/", "本地已实测；平台训练未实测"),
    ("③ 在线推理", "`src/predictor.py` HybridPredictor（joblib + 规则兜底）", "TI-ONE 在线推理服务",
     "TioneInference.predict() 保持同一返回字段", "本地 P95 26.7ms 实测；云端未实测"),
    ("④ 内容安全", "本地 rule_guard（R3 正则兜底，命中词可解释）", "内容安全 TextModeration",
     "TextModeration.moderate() 作为第二道闸，与 rule_guard 交叉验证", "本地已实测；云端未实测"),
    ("⑤ 监控告警", "JSON 结构化日志 + PSI 三路（长度/OOV/红线命中率）", "云监控 + 日志服务 CLS",
     "日志格式已是单行 JSON，可直接采集；PSI 任务化后按批次跑", "本地已实测（PASS=4）；云端未实测"),
    ("⑥ 语音通道", "未实现（当前只处理文本评价）", "智能语音 ASR / TTS",
     "ASR 转文本后走 /predict；TTS 用于话术播报", "未实现，不在本期范围"),
]


def check(name: str, result: dict) -> tuple[bool, list[str]]:
    required = CONTRACTS[name]
    missing = [k for k in required if k not in result]
    return not missing, missing


def main() -> None:
    print(f"CLOUD_MODE = {CLOUD_MODE}")
    rows = []
    with open(SAMPLE, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))

    pred = HybridPredictor.load("models")
    results = {
        "TextModeration": TextModeration().moderate("再不处理我就去 12315 投诉"),
        "TioneInference": TioneInference(pred).predict("给我返129元红包，我改好评"),
        "DataTruthExport": DataTruthExport().export(rows[:3]),
    }

    fails = 0
    print("\n契约检查")
    for name, r in results.items():
        ok, missing = check(name, r)
        fails += 0 if ok else 1
        print(f"  {name}: {'PASS' if ok else 'FAIL 缺字段 ' + str(missing)}"
              f"  verified={r.get('verified')}  provider={r.get('provider', '-')}")

    print("\n铁律检查（缺凭证必须抛错，不许静默降级）")
    try:
        TextModeration(mode="real").moderate("测试")
        print("  ✗ real 模式缺凭证竟然没抛错 → 这是假绿")
        fails += 1
    except CloudNotConfigured as e:
        print(f"  ✓ 正确抛出 CloudNotConfigured：{str(e)[:48]}…")

    # 六行映射表
    lines = [
        "# S9 腾讯云能力对齐映射表",
        "",
        f"- 当前模式：`SHOPGUARD_CLOUD={CLOUD_MODE}`（默认 stub，不发起任何云端调用）",
        f"- 契约检查：{'全部通过' if fails == 0 else f'{fails} 项失败'}",
        "- **状态列必须如实：凡没在真实账号上跑过的，一律标「未实测」。** 认证考纲里 25% 的「腾讯云 AI 能力」",
        "  靠这张表证明「我知道每层能力在流水线的哪个位置、替换点长什么样」，而不是靠声称跑过。",
        "",
        "| 环节 | 本地实现（已实测） | 腾讯云对应能力 | 替换点 | 状态 |",
        "|---|---|---|---|---|",
    ]
    for a, b, c, d, e in MAPPING:
        lines.append(f"| {a} | {b} | {c} | `{d}` | {e} |")
    lines += [
        "",
        "## 为什么先做适配层而不是直接接 SDK",
        "",
        "1. 没有账号时必须能跑通全流程，否则「项目做不出来」；有了适配层，stub 让流水线完整、契约让替换无损。",
        "2. 契约测试锁住返回字段：将来换成官方 SDK，只要字段不变，上层 API、台账、漂移监控都不用改。",
        "3. 缺凭证时抛 `CloudNotConfigured` 而不是返回假结果——**假绿比未实测更有害**，这条在 merchant-desk 里已经付过学费。",
        "",
        "## 未实测清单（面试时必须主动说）",
        "",
        "| 能力 | 未实测的原因 | 接上需要什么 |",
        "|---|---|---|",
        "| 内容安全 TextModeration | 无腾讯云账号与 SecretId | 开通内容安全服务，填入两个环境变量 |",
        "| TI-ONE 在线推理 | 无平台服务实例 | 上传 models/ 产物建在线服务，拿到 endpoint |",
        "| TI-DataTruth 导入 | 无标注平台项目 | 建项目 → 导入 export() 的 JSON |",
        "| CLS / 云监控 | 未接日志采集 | 把单行 JSON 日志投递到 CLS，配 PSI 告警规则 |",
        "",
        "## 本轮真实产出",
        "",
        f"- 适配器 3 个，契约字段共 {sum(len(v) for v in CONTRACTS.values())} 项，全部通过字段断言",
        "- 六行映射表：每行指到具体函数或文件，不是写「用腾讯云」四个字了事",
        "- 一条铁律测试：real 模式缺凭证必须抛错（已验证）",
    ]
    os.makedirs("docs", exist_ok=True)
    with open(REPORT, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\n写入 {REPORT}")
    print(f"判据：契约 {3 - fails if fails <= 3 else 0}/3 通过 + 铁律测试 → {'PASS' if fails == 0 else 'FAIL'}")
    sys.exit(0 if fails == 0 else 1)


if __name__ == "__main__":
    main()
