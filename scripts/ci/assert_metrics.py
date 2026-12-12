#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""S11 CI 指标闸：把散落在各报告的结论变成可失败的门槛。

设计原则：只断言"必须成立"的少数几条，不做无意义的格式检查。
  1. kappa ≥ 0.80（docs/03）
  2. 生产方案 R3 召回 ≥ 0.90（models/model_meta.json）
  3. 生产方案 macro-F1 ≥ 0.75（同上）
  4. 压测 P95 ≤ 120ms（docs/06-loadtest.json；CI 冒烟档另见 workflow 注释）
  5. 云端契约 runs 通过（由 cloud_contract_check 自己的退出码保证，这里只看产物存在）

用法： ./.venv/bin/python scripts/ci/assert_metrics.py
退出码：0 全部达标；1 有任一项不达标
"""
from __future__ import annotations

import json
import os
import re
import sys


def read(path: str) -> str:
    with open(path, encoding="utf-8") as f:
        return f.read()


def check_kappa() -> tuple[bool, str]:
    p = "docs/03-kappa-report.md"
    if not os.path.exists(p):
        return False, f"{p} 不存在"
    m = re.search(r"kappa = ([0-9.]+)", read(p))
    if not m:
        return False, "报告里没找到 kappa 数值"
    v = float(m.group(1))
    return v >= 0.80, f"kappa = {v:.4f}（门槛 0.80）"


def check_model() -> tuple[bool, str]:
    p = "models/model_meta.json"
    if not os.path.exists(p):
        return False, f"{p} 不存在"
    meta = json.loads(read(p))
    m = meta.get("metrics", {})
    r3 = m.get("R3", {}).get("rec", 0.0)
    f1 = m.get("macro_f1", 0.0)
    ok = r3 >= 0.90 and f1 >= 0.75
    return ok, f"R3 召回 = {r3:.3f}（≥0.90），macro-F1 = {f1:.3f}（≥0.75）"


def check_loadtest() -> tuple[bool, str]:
    p = "docs/06-loadtest.json"
    if not os.path.exists(p):
        return False, f"{p} 不存在（本地跑一次 scripts/loadtest.py）"
    d = json.loads(read(p))
    p95 = d.get("p95_ms", 999.0)
    return p95 <= 120.0, (f"P95 = {p95}ms（门槛 120ms），并发 {d.get('concurrency')}，"
                         f"核数 {d.get('cores')}，判定 {d.get('verdict')}")


def check_docs() -> tuple[bool, str]:
    need = ["docs/04-baseline-rules.md", "docs/05-model-comparison.md", "docs/07-shadow-ab.md",
            "docs/07-feedback-ledger.md", "docs/08-drift.md", "docs/09-cloud-mapping.md"]
    missing = [p for p in need if not os.path.exists(p)]
    return not missing, ("全部产物在" if not missing else f"缺 {missing}")


def main() -> None:
    checks = [("一致性", check_kappa()), ("模型主指标", check_model()),
              ("服务时延", check_loadtest()), ("证据产物", check_docs())]
    bad = 0
    for name, (ok, msg) in checks:
        print(f"{'✓' if ok else '✗'} {name}：{msg}")
        bad += 0 if ok else 1
    print(f"\n闸门结果：通过 {len(checks) - bad}/{len(checks)}，失败 {bad}")
    sys.exit(0 if bad == 0 else 1)


if __name__ == "__main__":
    main()
