#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""workflow 结构测试：防止「YAML 能解析但 GitHub 判非法」这类静默故障。

背景：曾因漏写 `- name: 归档证据` 一行，`if/uses/with` 落到 job 层级，
本地 PyYAML 解析通过、GitHub 直接判 workflow 非法（run 0 秒 X）——这次教训写进测试。
"""
from __future__ import annotations

import os
import unittest

import yaml

CI = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   ".github", "workflows", "ci.yml")

JOB_KEYS = {"name", "runs-on", "timeout-minutes", "steps", "strategy", "env", "if",
            "needs", "permissions", "services", "container", "defaults", "outputs",
            "concurrency", "continue-on-error"}


class TestWorkflow(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with open(CI, encoding="utf-8") as f:
            cls.doc = yaml.safe_load(f)
        cls.job = cls.doc["jobs"]["verify"]

    def test_job_has_no_stray_keys(self):
        """`if/uses/with` 这类键只能出现在 step 里，落在 job 层就是漏写了 `- name:`。"""
        stray = sorted(set(self.job) - JOB_KEYS)
        self.assertEqual(stray, [], f"job 层出现非法键：{stray}")

    def test_all_steps_are_mappings(self):
        for i, s in enumerate(self.job["steps"], 1):
            self.assertIsInstance(s, dict, f"第 {i} 个 step 不是映射（可能漏写了 '-' 或缩进错）")
            self.assertTrue("run" in s or "uses" in s, f"第 {i} 个 step 既无 run 也无 uses")

    def test_thirteen_gates_in_order(self):
        names = [s.get("name", "") for s in self.job["steps"]]
        gates = [n.split()[1] for n in names if n.startswith("闸 ")]
        self.assertEqual(gates, [str(i) for i in range(1, 14)], f"闸编号不连续：{gates}")

    def test_every_run_step_is_named(self):
        for i, s in enumerate(self.job["steps"], 1):
            if "run" in s:
                self.assertIn("name", s, f"第 {i} 个 run step 缺 name（日志里无法定位）")

    def test_triggers_main(self):
        on = self.doc.get("on") or self.doc.get(True)
        self.assertIn("main", on["push"]["branches"])


if __name__ == "__main__":
    unittest.main()
