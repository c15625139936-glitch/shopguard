# ShopGuard · 商家评价风险分级与合规话术生成

[![shopguard-ci](https://github.com/c15625139936-glitch/shopguard/actions/workflows/ci.yml/badge.svg)](https://github.com/c15625139936-glitch/shopguard/actions/workflows/ci.yml)

把「商家收到的评价」拆成四档、把红线单独兜底、把回复话术做成带护栏的模板——一条能跑、能测、能上线、也能说清边界的服务。

一句话定位：**不是替代客服，是让客服一眼看出哪条会把店搞没。**

## 四个可复跑的数字

| 指标 | 数值 | 怎么复跑 |
|---|---|---|
| Cohen's kappa（人工盲标 100 条 vs 构造标签） | **0.9333**（一致率 0.95） | `scripts/label_work.py --score` |
| macro-F1（测试集 100 条，四类） | **0.940** | `scripts/train_eval.py` |
| 红线 R3 召回（主指标，门槛 0.90） | **1.000** | 同上 |
| P95 / 吞吐（20 并发 × 200 请求） | **26.7 ms / 1080 rps** | `scripts/loadtest.py` |

## 四档定义（判档顺序不可调换）

```
威胁/辱骂/站外/诱导评价/违法承诺 → R3 合规红线
        否则 明确提出涉钱诉求      → R2 售后诉求
        否则 表达质量/物流/描述不满 → R1 体验不满
        否则                        → R0 常规
```

顺序固定是因为 `"再不退钱我就去 12315"` 必须先命中威胁判 R3，不能因为「提了钱」掉到 R2。完整规范见 `docs/02-labeling-spec.md`（含贬损词边界：说货 → R1，骂人 → R3）。

## 六步跑法

```bash
# 0) 环境（Python 3.12，系统 3.15 装不上 sklearn 轮子）
uv venv --python 3.12 && uv pip install --python .venv/bin/python -r requirements.txt

# 1) 造数据：600 条合成评价（四档 240/180/108/72，纯合成、无真实商家信息）
./.venv/bin/python scripts/gen_data.py --n 600 --seed 20261212 --out data/reviews_raw.csv

# 2) 盲标 + 一致性验收（100 条，四档各 25；kappa < 0.80 不许往下训）
./.venv/bin/python scripts/label_work.py --init
./.venv/bin/python scripts/label_work.py --run      # 只敲 0/1/2/3，u 撤回，q 存盘退出
./.venv/bin/python scripts/label_work.py --score    # 出混淆矩阵 + docs/03-kappa-report.md

# 3) 规则基线（先立下限，规则同源，分数只用于对照）
./.venv/bin/python scripts/rule_baseline.py         # docs/04-baseline-rules.md

# 4) 模型对比 + 阈值调优 + 落盘产物
./.venv/bin/python scripts/train_eval.py             # docs/05-model-comparison.md、models/

# 5) 服务 + 压测（自己拉 uvicorn、自己收尾）
./.venv/bin/uvicorn src.api:app --host 127.0.0.1 --port 8000
./.venv/bin/python scripts/loadtest.py               # docs/06-loadtest.json

# 6) 运维三件 + 云端契约
./.venv/bin/python scripts/shadow_ab.py              # 影子 A/B，判据三条硬门槛
./.venv/bin/python scripts/review_queue.py           # 误判回流台账
./.venv/bin/python scripts/drift_check.py --self-test # PSI 三段式：绿 → 红 → 绿
./.venv/bin/python scripts/cloud_contract_check.py   # 腾讯云六行映射 + 契约

# 7) 测试（14 项，unittest，不用 pytest）
./.venv/bin/python -m unittest discover -s tests
```

## 证据表

| 阶段 | 产物 | 判据（能一眼验的） |
|---|---|---|
| S1 仓库与环境 | `requirements.txt`、`.venv`（Python 3.12） | `python --version` = 3.12.x |
| S2 数据与规范 | `data/reviews_raw.csv`、`docs/02-labeling-spec.md` | 600 条；240/180/108/72；唯一文本 600 |
| S3 一致性 | `data/label_sample.csv`、`docs/03-kappa-report.md` | kappa 0.9333；5 条分歧全列 |
| S4 规则基线 | `docs/04-baseline-rules.md` | R3 召回 1.000、R2 0.824（3 条标签漏判） |
| S5 模型 | `docs/05-model-comparison.md`、`models/classifier.joblib` | macro-F1 0.940、R3 召回 1.000、OOF 0.996 |
| S6 服务 | `src/api.py`、`tests/test_api.py`、`docs/06-loadtest.json` | 9 项接口测试 OK；P95 26.7ms |
| S7 运维 | `docs/07-shadow-ab.md`、`docs/07-feedback-ledger.md` | 分歧 5 条全部在红线，结论「不灰度」 |
| S8 漂移 | `docs/08-drift.md`、`scripts/drift_check.py` | 三段式 PASS=4 FAIL=0；OOV PSI 4.27 |
| S9 云端 | `src/cloud_adapters.py`、`docs/09-cloud-mapping.md` | 契约 3/3 PASS；real 模式缺凭证抛错 |
| S10 商业化 | `docs/10-pricing-roi.md`、`docs/10-pitch.md`、`docs/10-resume-bullets.md` | ROI 6.7×、毛利 79%、交叉点 666 条/日 |

## 已知缺陷（不是「已知问题」，是有编号、有处置的）

| 编号 | 缺陷 | 影响 | 处置 |
|---|---|---|---|
| D-01 | 模板「垃圾商家，全家都别信…就是坑」辱骂信号弱，盲标里 4 条被判成 R1 | R3 召回在 kappa 里只有 0.84 | 规范补 §2.1，训练仍用构造标签，上线前补真实辱骂样本 |
| D-02 | 600 条全为模板合成，规则词表与模板同源 | 规则基线 1.000 是同源作弊，模型分数偏乐观 | 上线前必须真实脱敏数据复测 |
| D-03 | 「按价赔 X，不然投诉」构造标签写成 R2，按阶梯应为 R3 | 3 条标签噪声，把规则 R2 召回压到 0.824 | 报告同时给原始与修正两个口径 |

## 未实测清单（必须在面试里主动说）

| 能力 | 现状 | 接上需要 |
|---|---|---|
| 内容安全 TextModeration | stub，`verified=False` | 两个环境变量 + 开通服务 |
| TI-ONE 在线推理 | stub，本地模型替身 | 上传 `models/` 建在线服务，拿 endpoint |
| TI-DataTruth 标注 | 仅导出结构对齐 | 建项目 + 导入 JSON |
| CLS / 云监控 | 日志已是单行 JSON，未接采集 | 配日志投递与 PSI 告警规则 |
| 智能语音 ASR/TTS | 未实现 | 不在本期范围 |
| RAG 生成层（判档） | 仅检索+拒答+引用护栏，生成是 stub（`verified=False`） | 一个 LLM 密钥 + 评测集扩到 100 条 |

**铁律**：缺凭证时抛 `CloudNotConfigured`，绝不返回「看着像成功」的结果。假绿比未实测更有害。

## 项目结构

```
data/      reviews_raw.csv（600 条合成）  label_sample.csv（100 条盲标）  feedback.jsonl（回流）
docs/      02 标注规范 · 03 kappa · 04 基线 · 05 模型 · 06 压测 · 07 影子A/B+台账 · 08 漂移 · 09 云端 · 10 商业化 · 11 考纲覆盖 · 12 表征横切 · 13 概率校准 · 14 岗位反推 · 15 难例路由 · 16 RAG · 17 数字清单 · 18 投递清单 · 19 复盘长文
models/    classifier.joblib（校准 LinearSVC）  model_meta.json（阈值与规则）
scripts/   gen_data · label_work · rule_baseline · train_eval · loadtest · shadow_ab · review_queue · drift_check · cloud_contract_check · model_shootout · calib_check · triage_router · rag_eval · ci/assert_metrics
src/       predictor.py（HybridPredictor，训练与上线共用一条路径）  api.py  cloud_adapters.py  rag_pipeline.py（BM25+拒答+引用护栏）
tests/     test_api.py（9 项）  test_cloud.py（5 项）
.github/   workflows/ci.yml（13 道闸：数据→一致性→基线→训练→测试→指标→漂移→云端→压测→横切→校准→路由→RAG）
```

## 没做的事（写出来，比装作做了更值钱）

- 没接真实数据：没有商家授权数据，全部合成。
- 没做大模型话术生成：`docs/02` 里的话术护栏是模板+槽位，生成质量未做人工评分（评估计划见 §7 指标口径）。
- 没做多租户与鉴权：`/predict` 无 API Key，仅本机验证用。
- 没做 GPU 与云端训练：全流程在 10 核 CPU 上完成，TI-ONE 未真跑；CI 里的压测是 2 核共享 runner 的冒烟，不能当 SLA。
