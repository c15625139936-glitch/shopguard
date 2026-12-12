#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ShopGuard 统一推理路径：训练评估与 HTTP 服务共用同一个类。

设计要点（也是 train-serve skew 的防线）：
  1. 红线兜底：命中 R3 正则 → 直接 R3，可解释、可审计，命中词写进 reason。
  2. 模型细分：未命中兜底时用 TF-IDF 模型判档。
  3. 阈值可控：R3 概率 ≥ threshold_r3 也升为 R3（召回优先，阈值可调）。

用法：
  from src.predictor import HybridPredictor
  p = HybridPredictor.load("models"); p.predict("…文本…")
"""
from __future__ import annotations

import json
import os
import re
from typing import Any

LABELS = ["R0", "R1", "R2", "R3"]


class HybridPredictor:
    def __init__(self, model, rules: dict, threshold_r3: float, meta: dict | None = None):
        self.model = model
        self.rules = {k: [re.compile(p) for p in v] for k, v in rules.items()}
        self.threshold_r3 = threshold_r3
        self.meta = meta or {}

    @classmethod
    def load(cls, model_dir: str = "models") -> "HybridPredictor":
        import joblib
        with open(os.path.join(model_dir, "model_meta.json"), encoding="utf-8") as f:
            meta = json.load(f)
        model = joblib.load(os.path.join(model_dir, "classifier.joblib"))
        return cls(model, meta["rules"], meta["threshold_r3"], meta)

    def rule_hit(self, text: str) -> tuple[str, str]:
        """只做红线兜底（R3）。R1/R2 交给模型，否则模型形同虚设。"""
        for rx in self.rules.get("R3", []):
            m = rx.search(text)
            if m:
                return "R3", m.group(0)
        return "", ""

    def predict_one(self, text: str) -> dict[str, Any]:
        probs = self.model.predict_proba([text])[0]
        classes = list(self.model.classes_)
        base = classes[int(probs.argmax())]
        p_r3 = float(probs[classes.index("R3")]) if "R3" in classes else 0.0

        hit_lab, hit_word = self.rule_hit(text)
        if hit_lab == "R3":
            return dict(label="R3", path="rule_guard", reason=f"命中红线词：{hit_word}",
                        score=1.0, p_r3=p_r3, base=base)
        if p_r3 >= self.threshold_r3:
            return dict(label="R3", path="threshold", reason=f"R3 概率 {p_r3:.3f} ≥ 阈值 {self.threshold_r3:.2f}",
                        score=p_r3, p_r3=p_r3, base=base)
        return dict(label=base, path="model", reason="模型判定", score=float(probs.max()), p_r3=p_r3, base=base)

    def predict(self, text: str) -> str:
        return self.predict_one(text)["label"]

    def probs(self, texts: list[str]) -> list[list[float]]:
        return self.model.predict_proba(texts).tolist()
