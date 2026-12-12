# S9 腾讯云能力对齐映射表

- 当前模式：`SHOPGUARD_CLOUD=stub`（默认 stub，不发起任何云端调用）
- 契约检查：全部通过
- **状态列必须如实：凡没在真实账号上跑过的，一律标「未实测」。** 认证考纲里 25% 的「腾讯云 AI 能力」
  靠这张表证明「我知道每层能力在流水线的哪个位置、替换点长什么样」，而不是靠声称跑过。

| 环节 | 本地实现（已实测） | 腾讯云对应能力 | 替换点 | 状态 |
|---|---|---|---|---|
| ① 标注数据 | data/label_sample.csv（100 条盲标 + 四档） | TI-DataTruth 标注平台 | `DataTruthExport.export() → 平台导入 JSON` | 结构已对齐；真实导入未实测 |
| ② 训练环境 | 本地 `.venv` + scikit-learn 1.x（2 核 VM 与 Mac 均可跑） | TI-ONE 训练任务 / Notebook | `把 scripts/train_eval.py 作为训练入口，产物存 models/` | 本地已实测；平台训练未实测 |
| ③ 在线推理 | `src/predictor.py` HybridPredictor（joblib + 规则兜底） | TI-ONE 在线推理服务 | `TioneInference.predict() 保持同一返回字段` | 本地 P95 26.7ms 实测；云端未实测 |
| ④ 内容安全 | 本地 rule_guard（R3 正则兜底，命中词可解释） | 内容安全 TextModeration | `TextModeration.moderate() 作为第二道闸，与 rule_guard 交叉验证` | 本地已实测；云端未实测 |
| ⑤ 监控告警 | JSON 结构化日志 + PSI 三路（长度/OOV/红线命中率） | 云监控 + 日志服务 CLS | `日志格式已是单行 JSON，可直接采集；PSI 任务化后按批次跑` | 本地已实测（PASS=4）；云端未实测 |
| ⑥ 语音通道 | 未实现（当前只处理文本评价） | 智能语音 ASR / TTS | `ASR 转文本后走 /predict；TTS 用于话术播报` | 未实现，不在本期范围 |

## 为什么先做适配层而不是直接接 SDK

1. 没有账号时必须能跑通全流程，否则「项目做不出来」；有了适配层，stub 让流水线完整、契约让替换无损。
2. 契约测试锁住返回字段：将来换成官方 SDK，只要字段不变，上层 API、台账、漂移监控都不用改。
3. 缺凭证时抛 `CloudNotConfigured` 而不是返回假结果——**假绿比未实测更有害**，这条在 merchant-desk 里已经付过学费。

## 未实测清单（面试时必须主动说）

| 能力 | 未实测的原因 | 接上需要什么 |
|---|---|---|
| 内容安全 TextModeration | 无腾讯云账号与 SecretId | 开通内容安全服务，填入两个环境变量 |
| TI-ONE 在线推理 | 无平台服务实例 | 上传 models/ 产物建在线服务，拿到 endpoint |
| TI-DataTruth 导入 | 无标注平台项目 | 建项目 → 导入 export() 的 JSON |
| CLS / 云监控 | 未接日志采集 | 把单行 JSON 日志投递到 CLS，配 PSI 告警规则 |

## 本轮真实产出

- 适配器 3 个，契约字段共 15 项，全部通过字段断言
- 六行映射表：每行指到具体函数或文件，不是写「用腾讯云」四个字了事
- 一条铁律测试：real 模式缺凭证必须抛错（已验证）
