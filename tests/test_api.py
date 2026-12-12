#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""S6 接口契约测试（unittest，不用 pytest）。

判据：
  1. /health 200 且字段齐全
  2. 红线文本必须走 rule_guard → R3
  3. 空文本必须 422（不是 200 也不是 500）
  4. /batch 长度不符、超上限必须 422
  5. /predict 的 latency_ms 必须是数字且 >= 0
"""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fastapi.testclient import TestClient  # noqa: E402

from src.api import MAX_BATCH, app  # noqa: E402

CASES = [
    ("再不处理我就去 12315 投诉，还要曝光你们", "R3", "rule_guard"),
    ("加我微信私下交易，便宜给我", "R3", "rule_guard"),
    ("要你们开发票做账，金额按我说的写199", "R3", "rule_guard"),
]


class TestAPI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.c = TestClient(app)
        cls.c.__enter__()
        cls.health = cls.c.get("/health").json()

    @classmethod
    def tearDownClass(cls):
        cls.c.__exit__(None, None, None)

    def test_health_schema(self):
        self.assertEqual(self.health["status"], "ok")
        for k in ("model", "labels", "threshold_r3", "p95_budget_ms"):
            self.assertIn(k, self.health, f"/health 缺字段 {k}")
        self.assertEqual(len(self.health["labels"]), 4)

    def test_redline_guard(self):
        for text, label, path in CASES:
            r = self.c.post("/predict", json={"text": text})
            self.assertEqual(r.status_code, 200, f"status={r.status_code} text={text}")
            j = r.json()
            self.assertEqual(j["label"], label, f"标签错：{text}")
            self.assertEqual(j["path"], path, f"路径错：{text} → {j['path']}")
            self.assertGreaterEqual(j["latency_ms"], 0)

    def test_empty_text_422(self):
        self.assertEqual(self.c.post("/predict", json={"text": ""}).status_code, 422)

    def test_overlong_text_422(self):
        self.assertEqual(self.c.post("/predict", json={"text": "x" * 2001}).status_code, 422)

    def test_batch_ok(self):
        r = self.c.post("/batch", json={"items": [{"text": "已收到，做工挺好"}, {"text": "要退款 199 元"}]})
        self.assertEqual(r.status_code, 200)
        j = r.json()
        self.assertEqual(j["count"], 2)
        self.assertEqual(sum(j["counts"].values()), 2)
        self.assertEqual(len(j["results"]), 2)

    def test_batch_over_limit_422(self):
        items = [{"text": "做工挺好"} for _ in range(MAX_BATCH + 1)]
        self.assertEqual(self.c.post("/batch", json={"items": items}).status_code, 422)

    def test_batch_empty_422(self):
        self.assertEqual(self.c.post("/batch", json={"items": []}).status_code, 422)


if __name__ == "__main__":
    unittest.main(verbosity=2)
