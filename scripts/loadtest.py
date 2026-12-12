#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""S6 压测：默认 20 并发 × 200 请求，报 P50/P95/P99，P95 > 120ms 退出码 1。

自己拉服务、自己收尾，不用另开终端：
  ./.venv/bin/python scripts/loadtest.py
  ./.venv/bin/python scripts/loadtest.py --concurrency 10 --requests 200
  ./.venv/bin/python scripts/loadtest.py --url http://127.0.0.1:8000 --no-spawn

三个已在真机上踩过的坑，脚本里已经修掉：
  1. uvicorn 多 worker 冷启动会让最初几十条请求吃掉几百毫秒 → 先预热，不计入统计
  2. 每次预测如果再开一队 BLAS/OpenMP 线程，线程超订会把 P95 拉到几百毫秒 → 环境变量锁成 1
  3. urllib 每请求新建 TCP 连接，客户端开销会被算进 P95 → 优先用 httpx 连接复用
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

try:
    import httpx
except ImportError:
    httpx = None

RAW = "data/reviews_raw.csv"
BUDGET_MS = 120.0


def wait_health(base: str, timeout: float = 30.0) -> bool:
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            with urllib.request.urlopen(base + "/health", timeout=2) as r:
                if r.status == 200:
                    return True
        except Exception:
            time.sleep(0.4)
    return False


_CLIENT = None


def one_httpx(base: str, text: str, idx: int) -> tuple[float, int, str]:
    t0 = time.perf_counter()
    try:
        with _CLIENT.stream("POST", base + "/predict", json={"text": text, "sku": "LOADTEST"},
                            headers={"x-request-id": f"lt{idx}"}) as r:
            r.read()
            return (time.perf_counter() - t0) * 1000, r.status_code, ""
    except Exception as e:  # noqa: BLE001
        return (time.perf_counter() - t0) * 1000, 0, str(e)[:60]


def one_urllib(base: str, text: str, idx: int) -> tuple[float, int, str]:
    body = json.dumps({"text": text, "sku": "LOADTEST"}).encode()
    req = urllib.request.Request(base + "/predict", data=body,
                                 headers={"content-type": "application/json", "x-request-id": f"lt{idx}"})
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            r.read()
            return (time.perf_counter() - t0) * 1000, r.status, ""
    except urllib.error.HTTPError as e:
        return (time.perf_counter() - t0) * 1000, e.code, f"http:{e.code}"
    except Exception as e:  # noqa: BLE001
        return (time.perf_counter() - t0) * 1000, 0, str(e)[:60]


def pct(xs: list[float], q: float) -> float:
    if not xs:
        return 0.0
    xs = sorted(xs)
    return xs[min(len(xs) - 1, max(0, int(round(q * (len(xs) - 1)))))]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8011")
    ap.add_argument("--concurrency", type=int, default=20)
    ap.add_argument("--requests", type=int, default=200)
    ap.add_argument("--port", type=int, default=8011)
    ap.add_argument("--workers", type=int, default=0, help="0 = 自动（核数的一半，最多 4）")
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--no-spawn", action="store_true")
    args = ap.parse_args()

    cores = os.cpu_count() or 1
    if args.workers == 0:
        args.workers = max(1, min(4, cores // 2))

    with open(RAW, encoding="utf-8-sig", newline="") as f:
        texts = [r["text"] for r in csv.DictReader(f)]
    print(f"机器核数 {cores}，uvicorn workers={args.workers}")
    if cores < 4:
        print("⚠ 核数 < 4：20 并发下 P95 很可能超标，这是硬件不是代码；报告里写实测容量，不要改预算凑数")

    rng = random.Random(7)
    payload = [rng.choice(texts) for _ in range(args.requests)]

    proc, logf = None, None
    if not args.no_spawn:
        os.makedirs("logs", exist_ok=True)
        logf = open("logs/uvicorn-loadtest.log", "w", encoding="utf-8")
        env = dict(os.environ)
        for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            env[k] = "1"
        proc = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "src.api:app", "--host", "127.0.0.1", "--port", str(args.port),
             "--log-level", "warning", "--workers", str(args.workers)],
            stdout=logf, stderr=logf, cwd=os.getcwd(), env=env)
        args.url = f"http://127.0.0.1:{args.port}"
        print(f"拉起服务 pid={proc.pid} → {args.url}")

    try:
        if not wait_health(args.url):
            print("✗ 服务未就绪（30s 超时），检查 logs/uvicorn-loadtest.log")
            sys.exit(2)

        global _CLIENT
        if httpx is not None:
            _CLIENT = httpx.Client(timeout=10, limits=httpx.Limits(max_connections=args.concurrency, max_keepalive_connections=args.concurrency))
            caller, client_kind = one_httpx, "httpx 连接复用"
        else:
            caller, client_kind = one_urllib, "urllib 短连接（P95 会偏高）"
        print(f"客户端：{client_kind}")

        if args.warmup:
            print(f"预热 {args.warmup} 条（不计入统计）")
            for i in range(args.warmup):
                caller(args.url, texts[i % len(texts)], 90000 + i)

        print(f"开始 {args.concurrency} 并发 × {args.requests} 请求")
        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=args.concurrency) as ex:
            out = list(ex.map(lambda t: caller(args.url, t[1], t[0]), enumerate(payload)))
        wall = time.perf_counter() - t0

        lat = [x[0] for x in out]
        errs = [x for x in out if x[1] != 200]
        p50, p95, p99 = pct(lat, 0.50), pct(lat, 0.95), pct(lat, 0.99)
        print(f"\n总耗时 {wall:.2f}s，吞吐 {args.requests / wall:.1f} req/s")
        print(f"P50 = {p50:.1f}ms   P95 = {p95:.1f}ms   P99 = {p99:.1f}ms   "
              f"max = {max(lat):.1f}ms   mean = {statistics.mean(lat):.1f}ms")
        print(f"错误 {len(errs)} 条")
        ok = p95 <= BUDGET_MS and not errs
        print(f"\n判据：P95 ≤ {BUDGET_MS:.0f}ms 且 0 错误 → {'PASS' if ok else 'FAIL'}（P95={p95:.1f}ms，错误={len(errs)}）")
        if not ok:
            print("下一条诊断：把 --concurrency 降到 ", max(1, args.concurrency // 2),
                  " 再跑一次，看是容量不足还是长尾抖动；报告里两个数都要写")

        os.makedirs("docs", exist_ok=True)
        with open("docs/06-loadtest.json", "w", encoding="utf-8") as f:
            json.dump({"cores": cores, "workers": args.workers, "concurrency": args.concurrency,
                       "requests": args.requests, "warmup": args.warmup, "client": client_kind,
                       "wall_s": round(wall, 3), "rps": round(args.requests / wall, 1),
                       "p50_ms": round(p50, 1), "p95_ms": round(p95, 1), "p99_ms": round(p99, 1),
                       "max_ms": round(max(lat), 1), "mean_ms": round(statistics.mean(lat), 1),
                       "errors": len(errs), "budget_ms": BUDGET_MS,
                       "verdict": "PASS" if ok else "FAIL"}, f, ensure_ascii=False, indent=2)
        print(f"写入 docs/06-loadtest.json")
        sys.exit(0 if ok else 1)
    finally:
        if proc:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
            if logf:
                logf.close()
            print("服务已停止")


if __name__ == "__main__":
    main()
