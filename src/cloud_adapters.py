#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""S9 腾讯云能力适配层：接口形状先对齐，实现分 stub / real 两态。

铁律（本文件存在的意义）：
  - 没有云端账号时，stub 必须如实返回 verified=False，禁止假装调用成功。
  - 切到 real 但缺凭证时，必须抛 CloudNotConfigured，不许静默降级成"看着像成功"。
  - 每个适配器都要能被契约测试断言字段形状，这样将来替换成官方 SDK 时，只改实现不改协议。

环境变量： SHOPGUARD_CLOUD=stub（默认）| real
"""
from __future__ import annotations

import os

CLOUD_MODE = os.getenv("SHOPGUARD_CLOUD", "stub")
REQUIRED_ENV = ("TENCENTCLOUD_SECRET_ID", "TENCENTCLOUD_SECRET_KEY")


class CloudNotConfigured(RuntimeError):
    """real 模式缺凭证：宁可报错，也不许伪造调用结果。"""


def _has_creds() -> bool:
    return all(os.getenv(k) for k in REQUIRED_ENV)


class TextModeration:
    """对应腾讯云「内容安全 · 文本内容审核」（TextModeration）。

    在 ShopGuard 里的定位：R3 的前置复核/兜底第二道闸，与本地 rule_guard 交叉验证。
    """

    provider = "腾讯云 内容安全 TextModeration"
    contract = ("suggestion", "label", "provider", "verified", "raw_hits")

    def __init__(self, mode: str | None = None):
        self.mode = mode or CLOUD_MODE

    def moderate(self, text: str) -> dict:
        if self.mode == "real":
            if not _has_creds():
                raise CloudNotConfigured(
                    "SHOPGUARD_CLOUD=real 但缺 TENCENTCLOUD_SECRET_ID/SECRET_KEY；"
                    "这不是可降级项，必须补凭证或留在 stub 模式")
            raise CloudNotConfigured("真实调用尚未实现：请在此处接入官方 SDK，并保留同一返回字段")
        return {"suggestion": "pass", "label": "stub-pass", "provider": self.provider,
                "verified": False, "raw_hits": [],
                "note": "stub：未调用云端，结果不可用于合规结论"}


class TioneInference:
    """对应腾讯云 TI-ONE 在线推理服务。

    在 ShopGuard 里的定位：把本地 joblib 模型换到平台在线服务，接口形状保持一致。
    """

    provider = "腾讯云 TI-ONE 在线推理"
    contract = ("label", "p_r3", "provider", "verified", "endpoint")

    def __init__(self, local_predictor=None, mode: str | None = None):
        self.mode = mode or CLOUD_MODE
        self.local = local_predictor

    def predict(self, text: str) -> dict:
        if self.mode == "real":
            if not _has_creds():
                raise CloudNotConfigured("TI-ONE 未配置：缺 SecretId/SecretKey 或服务 ID")
            raise CloudNotConfigured("真实调用尚未实现：接入 TI-ONE 在线服务后保留同一返回字段")
        if self.local is None:
            raise CloudNotConfigured("stub 模式需要注入本地 predictor 作为替身")
        r = self.local.predict_one(text)
        return {"label": r["label"], "p_r3": r["p_r3"], "provider": "local-stub（TI-ONE 替身）",
                "verified": False, "endpoint": "TI-ONE 在线服务（待接入）",
                "note": "stub：跑的是本地模型，不是云端服务"}


class DataTruthExport:
    """对应腾讯云 TI-DataTruth 数据标注平台。

    在 ShopGuard 里的定位：把四档标注任务与结果导出成平台可导入的结构。
    """

    provider = "腾讯云 TI-DataTruth 标注平台"
    contract = ("task", "labels", "items", "provider", "verified")

    def export(self, rows: list[dict]) -> dict:
        labels = ["R0", "R1", "R2", "R3"]
        items = [{"text": r["text"], "label": r.get("label_manual") or r.get("label") or "",
                  "review_id": r.get("review_id")} for r in rows]
        return {"task": "shopguard-review-4class", "labels": labels, "items": items,
                "provider": self.provider, "verified": False,
                "note": "stub：结构对齐，未在 TI-DataTruth 真实导入过"}


CONTRACTS = {
    "TextModeration": TextModeration.contract,
    "TioneInference": TioneInference.contract,
    "DataTruthExport": DataTruthExport.contract,
}
