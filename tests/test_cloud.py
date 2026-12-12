#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""S9 云端适配层契约测试（unittest）。

断言三件事：
  1. 三个适配器返回字段齐全（形状锁死，换真实现不换协议）
  2. stub 必须带 verified=False，不许冒充已实测
  3. real 模式缺凭证必须抛 CloudNotConfigured，不许静默降级
"""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.cloud_adapters import (CONTRACTS, CloudNotConfigured, DataTruthExport,  # noqa: E402
                                TextModeration, TioneInference)
from src.predictor import HybridPredictor  # noqa: E402

PRED = HybridPredictor.load("models")


class TestCloudContract(unittest.TestCase):
    def test_moderation_fields(self):
        r = TextModeration().moderate("再不处理我就去 12315")
        for k in CONTRACTS["TextModeration"]:
            self.assertIn(k, r, f"缺字段 {k}")
        self.assertFalse(r["verified"], "stub 不许标 verified=True")

    def test_tione_fields(self):
        r = TioneInference(PRED).predict("给我返129元红包，我改好评")
        for k in CONTRACTS["TioneInference"]:
            self.assertIn(k, r, f"缺字段 {k}")
        self.assertFalse(r["verified"])
        self.assertIn("local-stub", r["provider"])

    def test_datatruth_export(self):
        r = DataTruthExport().export([{"review_id": "RV0001", "text": "做工挺好", "label": "R0"}])
        for k in CONTRACTS["DataTruthExport"]:
            self.assertIn(k, r, f"缺字段 {k}")
        self.assertEqual(r["labels"], ["R0", "R1", "R2", "R3"])
        self.assertEqual(len(r["items"]), 1)
        self.assertFalse(r["verified"])

    def test_real_mode_without_creds_raises(self):
        for k in ("TENCENTCLOUD_SECRET_ID", "TENCENTCLOUD_SECRET_KEY"):
            os.environ.pop(k, None)
        with self.assertRaises(CloudNotConfigured):
            TextModeration(mode="real").moderate("测试")
        with self.assertRaises(CloudNotConfigured):
            TioneInference(PRED, mode="real").predict("测试")

    def test_stub_mode_never_network(self):
        # stub 走本地，返回值里必须自带「未实测」字样，防止被当成真实结论
        r = TextModeration().moderate("x")
        self.assertIn("stub", r["note"])
        self.assertEqual(r["suggestion"], "pass")


if __name__ == "__main__":
    unittest.main(verbosity=1)
