#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ShopGuard HTTP 服务：/health、/predict、/batch、/feedback，结构化 JSON 日志。

推理只走 src/predictor.py 的 HybridPredictor，训练与上线同一条路径。
启动： ./.venv/bin/uvicorn src.api:app --host 127.0.0.1 --port 8000
"""
from __future__ import annotations

import json
import logging
import os
import sys
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Literal

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

try:
    from src.predictor import HybridPredictor
except ImportError:  # 允许 src 目录直接跑
    from predictor import HybridPredictor

MODEL_DIR = os.getenv("SHOPGUARD_MODEL_DIR", "models")
FEEDBACK_PATH = os.getenv("SHOPGUARD_FEEDBACK", "data/feedback.jsonl")
MAX_BATCH = 500
P95_BUDGET_MS = 120.0
Label = Literal["R0", "R1", "R2", "R3"]

logging.basicConfig(stream=sys.stderr, level=logging.INFO, format="%(message)s")
log = logging.getLogger("shopguard")

STATE: dict = {"predictor": None, "start": time.time(), "n_predict": 0, "n_batch": 0,
               "n_feedback": 0, "n_error": 0}


@asynccontextmanager
async def lifespan(app: FastAPI):
    STATE["predictor"] = HybridPredictor.load(MODEL_DIR)
    STATE["start"] = time.time()
    log.info(json.dumps({"event": "startup", "model_dir": MODEL_DIR,
                         "labels": STATE["predictor"].meta.get("labels"),
                         "threshold_r3": STATE["predictor"].threshold_r3,
                         "feedback_path": FEEDBACK_PATH}, ensure_ascii=False))
    yield
    log.info(json.dumps({"event": "shutdown", "n_predict": STATE["n_predict"],
                         "n_batch": STATE["n_batch"], "n_feedback": STATE["n_feedback"],
                         "n_error": STATE["n_error"]}, ensure_ascii=False))


app = FastAPI(title="ShopGuard API", version="0.1.0", lifespan=lifespan)


class PredictIn(BaseModel):
    text: str = Field(..., min_length=1, max_length=2000, description="商家收到的评价原文")
    sku: str | None = Field(None, max_length=200)


class PredictOut(BaseModel):
    request_id: str
    label: str
    path: str
    reason: str
    score: float
    p_r3: float
    latency_ms: float


class BatchIn(BaseModel):
    items: list[PredictIn] = Field(..., min_length=1, max_length=MAX_BATCH)


class BatchOut(BaseModel):
    request_id: str
    count: int
    latency_ms: float
    counts: dict
    results: list[PredictOut]


class FeedbackIn(BaseModel):
    """人工复核结果回流。predicted 是模型当时给的，corrected 是人判的。"""
    text: str = Field(..., min_length=1, max_length=2000)
    predicted: Label
    corrected: Label
    request_id: str | None = None
    reviewer: str | None = Field(None, max_length=64)
    note: str | None = Field(None, max_length=500)


def _rid(request: Request) -> str:
    return request.headers.get("x-request-id") or uuid.uuid4().hex[:12]


@app.get("/health")
def health():
    p = STATE["predictor"]
    return {
        "status": "ok" if p else "loading",
        "model": p.meta.get("model") if p else None,
        "labels": p.meta.get("labels") if p else None,
        "threshold_r3": p.threshold_r3 if p else None,
        "uptime_s": round(time.time() - STATE["start"], 1),
        "n_predict": STATE["n_predict"],
        "n_batch": STATE["n_batch"],
        "n_feedback": STATE["n_feedback"],
        "n_error": STATE["n_error"],
        "p95_budget_ms": P95_BUDGET_MS,
    }


@app.post("/predict", response_model=PredictOut)
def predict(body: PredictIn, request: Request):
    rid = _rid(request)
    t0 = time.perf_counter()
    try:
        r = STATE["predictor"].predict_one(body.text)
    except Exception as e:  # noqa: BLE001
        STATE["n_error"] += 1
        log.info(json.dumps({"event": "predict_error", "request_id": rid, "error": str(e)}, ensure_ascii=False))
        return JSONResponse(status_code=500, content={"request_id": rid, "error": "inference_failed"})
    ms = round((time.perf_counter() - t0) * 1000, 2)
    STATE["n_predict"] += 1
    log.info(json.dumps({"event": "predict", "request_id": rid, "label": r["label"], "path": r["path"],
                         "p_r3": round(r["p_r3"], 4), "text_len": len(body.text), "latency_ms": ms},
                        ensure_ascii=False))
    return PredictOut(request_id=rid, label=r["label"], path=r["path"], reason=r["reason"],
                      score=round(r["score"], 4), p_r3=round(r["p_r3"], 4), latency_ms=ms)


@app.post("/batch", response_model=BatchOut)
def batch(body: BatchIn, request: Request):
    rid = _rid(request)
    t0 = time.perf_counter()
    results, counts = [], {"R0": 0, "R1": 0, "R2": 0, "R3": 0}
    for it in body.items:
        r = STATE["predictor"].predict_one(it.text)
        counts[r["label"]] = counts.get(r["label"], 0) + 1
        results.append(PredictOut(request_id=rid, label=r["label"], path=r["path"], reason=r["reason"],
                                  score=round(r["score"], 4), p_r3=round(r["p_r3"], 4), latency_ms=0.0))
    ms = round((time.perf_counter() - t0) * 1000, 2)
    STATE["n_batch"] += 1
    log.info(json.dumps({"event": "batch", "request_id": rid, "count": len(body.items),
                         "counts": counts, "latency_ms": ms}, ensure_ascii=False))
    return BatchOut(request_id=rid, count=len(body.items), latency_ms=ms, counts=counts, results=results)


@app.post("/feedback")
def feedback(body: FeedbackIn):
    """把人工复核结论追加到 JSONL，作为下一轮训练与误判分析的输入。"""
    row = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "text": body.text,
        "predicted": body.predicted,
        "corrected": body.corrected,
        "request_id": body.request_id,
        "reviewer": body.reviewer,
        "note": body.note,
    }
    os.makedirs(os.path.dirname(FEEDBACK_PATH) or ".", exist_ok=True)
    with open(FEEDBACK_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
    STATE["n_feedback"] += 1
    log.info(json.dumps({"event": "feedback", "predicted": body.predicted,
                         "corrected": body.corrected, "n_feedback": STATE["n_feedback"]}, ensure_ascii=False))
    return {"ok": True, "queued": STATE["n_feedback"], "path": FEEDBACK_PATH,
            "is_misjudge": body.predicted != body.corrected}
