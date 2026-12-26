# Phase 0 评测报告（协议 phase0-v1）

生成时间 2026-12-26 15:57:20 · 引擎 `sensevoice`（SenseVoiceSmall int8，sherpa-onnx） · 策略组合：`adaptive`

## 1. 冻结口径

- 文本归一化：`strip_punct -> lower -> 去空白（metrics.normalize）`（主口径 phase0-v2；本报告同时给 v1/v2 两列）
- ITN：`关`；v2 口径已把中文数字/百分数/摄氏度与阿拉伯写法对齐（三点=3点）
- 静音样本：参考为空的样本剔除出汇总并单列；空识别仍按删除计入 CER；纯噪/数字静音另算「误出字率」
- 评测参考口径：`adaptive`（不做端点裁剪，CER 不受 VAD 干扰）
- 产品默认：VAD `adaptive`、前端降噪 `off`、文本侧同音纠错 `exact`
- VAD 参数：none=不裁；energy=trim(margin=10dB, pad=0.12s, floor=-55dBFS)；adaptive=trim(噪声底+0.5×估计SNR，夹3~10dB，裁剪超40%则保留原段)；silero=Silero VAD(sherpa-onnx, threshold=0.5)
- 前端参数：顺序固定为 VAD 裁剪 -> 降噪干湿混合 y=(1-w)*dry+w*denoised -> 归一化；gtcrn=GTCRN（0.5 MB, Apache-2.0）/ dpdfnet=DPDFNet baseline（8.8 MB, MIT/Apache-2.0），sherpa-onnx 内置、CPU 单线程
- 文本侧修正：off（词库 0 条）
- 置信度（S5）：`rule`，拒识阈值 `0.89`（dev 子集选，约束：正确保留 ≥90%、T1 ≥98%、纯噪上屏 0），二遍触发阈值 `0.42`，自一致校准 `开`（+1 次解码）
- SNR 定义：语音活动帧 RMS（20ms 帧、噪声底 +10dB 以上）
- 确定性门限：同一 WAV 重复 1 次，CER 极差 < 0.3 pt

## 2. 环境与模型指纹

- Python 3.11.16 · Linux-6.18.5-x86_64-with-glibc2.41
- 仓库 commit `ed6c1ca95d6e`（未提交文件 10 个）
- 依赖：numpy=2.4.6、scipy=1.17.1、sherpa-onnx=2.0.3、faster-whisper=1.2.1、ctranslate2=4.5.0、huggingface_hub=1.33.0
- 模型：`/home/trae/.whispertype/models/sensevoice/model.int8.onnx`
- 模型 sha256：`c71f0ce00bec95b07744e116345e33d8cbbe08cef896382cf907bf4b51a2cd51`（239.2 MB）
- 配置：{"engine": "sensevoice", "model": null, "itn": false, "vad_margin_db": 10.0, "target_dbfs": -20.0, "compute_device": "cpu", "compute_type": "int8", "language": "zh"}
- 峰值 RSS：552.3 MB
- 模型加载耗时：1.08 s（所有策略共用一次加载）

## 3. 策略对照汇总

| 策略 | 句数 | CER(v1) | CER(v2) | SUB | DEL | INS | P50 ms | P95 ms | 文本 ms | 裁剪 | 空识别 | 纯噪误出字 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `adaptive`（参考） | 492 | 17.40% | 17.41% | 8.74% | 8.60% | 0.06% | 134 | 161 | 0.0 | 4% | 11 | 6/9 |

T1（正常朗读 clean）不退化检查：

| 策略 | T1 CER | 相对 energy | T1 裁剪 | 空识别 |
|---|---|---|---|---|
| `adaptive` | 0.00% | +0.00 pt | 3% | 0 |

## 4. 分档 A/B（CER）

| 组 | `adaptive` |
|---|---|
| normal / pink(tuning) / -5dB | 42.17% |
| normal / pink(tuning) / +0dB | 9.04% |
| normal / pink(tuning) / +5dB | 3.01% |
| normal / pink(tuning) / +10dB | 1.81% |
| normal / pink(tuning) / +20dB | 1.20% |
| normal / white(tuning) / -5dB | 7.23% |
| normal / white(tuning) / +0dB | 9.64% |
| normal / white(tuning) / +5dB | 3.61% |
| normal / white(tuning) / +10dB | 3.01% |
| normal / white(tuning) / +20dB | 0.00% |
| normal / babble(holdout) / -5dB | 2.41% |
| normal / babble(holdout) / +0dB | 1.20% |
| normal / babble(holdout) / +5dB | 0.00% |
| normal / babble(holdout) / +10dB | 0.00% |
| normal / babble(holdout) / +20dB | 0.00% |
| normal / brown(holdout) / -5dB | 0.00% |
| normal / brown(holdout) / +0dB | 0.00% |
| normal / brown(holdout) / +5dB | 0.00% |
| normal / brown(holdout) / +10dB | 0.00% |
| normal / brown(holdout) / +20dB | 0.00% |
| normal / clean ★ | 0.00% |
| whisper / pink(tuning) / -5dB | 94.58% |
| whisper / pink(tuning) / +0dB | 74.10% |
| whisper / pink(tuning) / +5dB | 32.53% |
| whisper / pink(tuning) / +10dB | 12.65% |
| whisper / pink(tuning) / +20dB | 4.82% |
| whisper / white(tuning) / -5dB | 95.78% |
| whisper / white(tuning) / +0dB | 87.95% |
| whisper / white(tuning) / +5dB | 51.20% |
| whisper / white(tuning) / +10dB | 24.70% |
| whisper / white(tuning) / +20dB | 4.22% |
| whisper / babble(holdout) / -5dB | 72.29% |
| whisper / babble(holdout) / +0dB | 36.14% |
| whisper / babble(holdout) / +5dB | 13.86% |
| whisper / babble(holdout) / +10dB | 5.42% |
| whisper / babble(holdout) / +20dB | 3.61% |
| whisper / brown(holdout) / -5dB | 4.22% |
| whisper / brown(holdout) / +0dB | 2.41% |
| whisper / brown(holdout) / +5dB | 2.41% |
| whisper / brown(holdout) / +10dB | 2.41% |
| whisper / brown(holdout) / +20dB | 2.41% |
| whisper / clean | 2.41% |

## 5. 裁剪与延迟（A/B）

| 组 | `adaptive` 裁剪 | `adaptive` P95 |
|---|---|---|
| normal / pink(tuning) / -5dB | 18% | 174 |
| normal / pink(tuning) / +0dB | 10% | 154 |
| normal / pink(tuning) / +5dB | 7% | 164 |
| normal / pink(tuning) / +10dB | 6% | 166 |
| normal / pink(tuning) / +20dB | 4% | 171 |
| normal / white(tuning) / -5dB | 0% | 158 |
| normal / white(tuning) / +0dB | 14% | 149 |
| normal / white(tuning) / +5dB | 8% | 154 |
| normal / white(tuning) / +10dB | 7% | 167 |
| normal / white(tuning) / +20dB | 3% | 160 |
| normal / babble(holdout) / -5dB | 0% | 155 |
| normal / babble(holdout) / +0dB | 1% | 167 |
| normal / babble(holdout) / +5dB | 3% | 152 |
| normal / babble(holdout) / +10dB | 4% | 172 |
| normal / babble(holdout) / +20dB | 4% | 154 |
| normal / brown(holdout) / -5dB | 3% | 170 |
| normal / brown(holdout) / +0dB | 3% | 156 |
| normal / brown(holdout) / +5dB | 3% | 158 |
| normal / brown(holdout) / +10dB | 3% | 157 |
| normal / brown(holdout) / +20dB | 3% | 154 |
| normal / clean | 3% | 164 |
| whisper / pink(tuning) / -5dB | 3% | 161 |
| whisper / pink(tuning) / +0dB | 16% | 148 |
| whisper / pink(tuning) / +5dB | 5% | 153 |
| whisper / pink(tuning) / +10dB | 4% | 158 |
| whisper / pink(tuning) / +20dB | 2% | 161 |
| whisper / white(tuning) / -5dB | 0% | 154 |
| whisper / white(tuning) / +0dB | 15% | 134 |
| whisper / white(tuning) / +5dB | 6% | 151 |
| whisper / white(tuning) / +10dB | 4% | 155 |
| whisper / white(tuning) / +20dB | 2% | 161 |
| whisper / babble(holdout) / -5dB | 0% | 160 |
| whisper / babble(holdout) / +0dB | 1% | 163 |
| whisper / babble(holdout) / +5dB | 1% | 155 |
| whisper / babble(holdout) / +10dB | 1% | 177 |
| whisper / babble(holdout) / +20dB | 1% | 158 |
| whisper / brown(holdout) / -5dB | 1% | 155 |
| whisper / brown(holdout) / +0dB | 1% | 164 |
| whisper / brown(holdout) / +5dB | 1% | 155 |
| whisper / brown(holdout) / +10dB | 1% | 161 |
| whisper / brown(holdout) / +20dB | 1% | 158 |
| whisper / clean | 1% | 158 |

## 6. 前端降噪开销（单核 CPU）

RTF=降噪 CPU 秒 / 音频秒（占单核比例）；vs ASR=降噪 CPU / 单次识别耗时；总 P95=识别 P95 + 降噪墙钟 P95。

| 组合 | 降噪 RTF | vs ASR | 降噪 CPU P95 ms | 降噪墙钟 P95 ms | 识别 P95 ms | 总 P95 ms |
|---|---|---|---|---|---|---|
| `adaptive` | — | — | — | — | 161 | 161 |

## 7. 纯噪/静音误出字

| 策略 | 片段 | 裸误出字 | 过产品门控后 | 总字数 | 示例 |
|---|---|---|---|---|---|
| `adaptive` | 9 | 6 (67%) | 0 (0%) | 6 | 我；我；我；我；我 |

## 8. 确定性复测

- `adaptive`：最大 CER 极差 0.000 pt（门限 0.3 pt）→ 通过，超限 0 条

## 9. 静音/空识别单列（参考口径）

| 句子 | 类型 | 参考 | 识别 |
|---|---|---|---|
| 001 | 空识别 | 今天天气不错，我们下午去公园走走吧。 | （空） |
| 001 | 空识别 | 今天天气不错，我们下午去公园走走吧。 | （空） |
| 001 | 空识别 | 今天天气不错，我们下午去公园走走吧。 | （空） |
| 001 | 空识别 | 今天天气不错，我们下午去公园走走吧。 | （空） |
| 002 | 空识别 | 我有点累了，想早点回家休息。 | （空） |
| 003 | 空识别 | 楼下新开了一家面包店，味道还不错。 | （空） |
| 003 | 空识别 | 楼下新开了一家面包店，味道还不错。 | （空） |
| 004 | 空识别 | 冰箱里还有鸡蛋和牛奶，记得买点水果。 | （空） |
| 004 | 空识别 | 冰箱里还有鸡蛋和牛奶，记得买点水果。 | （空） |
| 005 | 空识别 | 这个周末你有空吗，一起吃饭吧。 | （空） |
| 005 | 空识别 | 这个周末你有空吗，一起吃饭吧。 | （空） |
| silence_pink_s0 | 纯噪/静音 |  | 我 |
| silence_pink_s1 | 纯噪/静音 |  | 我 |
| silence_white_s0 | 纯噪/静音 |  | 我 |
| silence_white_s1 | 纯噪/静音 |  | 我 |

（共 20 条，这里只列前 15 条，全量见 JSON）

## 10. 最差 15 句明细（参考口径 `adaptive`）

| 句子 | 组 | 参考 | 识别 | CER |
|---|---|---|---|---|
| 001 | whisper / babble(holdout) / -5dB | 今天天气不错，我们下午去公园走走吧。 | 谁三三七二三五我二三五十二三你做完了 | 106.2% |
| 001 | whisper / pink(tuning) / -5dB | 今天天气不错，我们下午去公园走走吧。 | 吧杀 | 100.0% |
| 001 | whisper / pink(tuning) / +0dB | 今天天气不错，我们下午去公园走走吧。 | 放小四点 | 100.0% |
| 001 | whisper / white(tuning) / -5dB | 今天天气不错，我们下午去公园走走吧。 | （空） | 100.0% |
| 001 | whisper / white(tuning) / -5dB | 今天天气不错，我们下午去公园走走吧。 | （空） | 100.0% |
| 001 | whisper / white(tuning) / +0dB | 今天天气不错，我们下午去公园走走吧。 | （空） | 100.0% |
| 001 | whisper / white(tuning) / +0dB | 今天天气不错，我们下午去公园走走吧。 | （空） | 100.0% |
| 002 | whisper / white(tuning) / -5dB | 我有点累了，想早点回家休息。 | （空） | 100.0% |
| 003 | whisper / pink(tuning) / -5dB | 楼下新开了一家面包店，味道还不错。 | 相信天 | 100.0% |
| 003 | whisper / pink(tuning) / -5dB | 楼下新开了一家面包店，味道还不错。 | 三次同学节有吗 | 100.0% |
| 003 | whisper / white(tuning) / -5dB | 楼下新开了一家面包店，味道还不错。 | （空） | 100.0% |
| 003 | whisper / white(tuning) / -5dB | 楼下新开了一家面包店，味道还不错。 | （空） | 100.0% |
| 003 | whisper / white(tuning) / +0dB | 楼下新开了一家面包店，味道还不错。 | 小人团服 | 100.0% |
| 004 | whisper / pink(tuning) / -5dB | 冰箱里还有鸡蛋和牛奶，记得买点水果。 | 我 | 100.0% |
| 004 | whisper / pink(tuning) / -5dB | 冰箱里还有鸡蛋和牛奶，记得买点水果。 | 想 | 100.0% |

## 11. 分类 CER（S3 术语短板，v1 / v2 两口径）

| 分类 | 句数 | `adaptive` |
|---|---|---|
| silence | 0 | 0.0% / 0.0% |
| 日常 | 492 | 17.4% / 17.4% |

## 13. 置信度与拒识（S5）

`AUC` 正类=正确句（越大越好）；`错误上屏`只算 CER ≥ 20% 的句子（单个同音字错不算「错误上屏」）；`拒识`=过 VAD 门控后被置信度拦下、改走候选/重说的比例。

| 策略 | 阈值 | AUC(全部) | AUC(≥20%) | 错误上屏(无→有) | 相对 | 正确保留 | 拒识率 | 静音上屏 | 触发率 | 触发召回 |
|---|---|---|---|---|---|---|---|---|---|---|
| `adaptive` | 0.89 | 89.26% | 97.06% | 5/109（无置信度 20） | -75% | 100% | 6% | 0/9 | 4.5% | 20% |

### 13.1 分 SNR 档拒识率（参考口径 `adaptive`）

| SNR 档 | 句数 | 拒识率 | 不可用句上屏率 |
|---|---|---|---|
| +0dB | 96 | 77% | 0%（0/31） |
| +10dB | 96 | 19% | 27%（3/11） |
| +20dB | 96 | 0% | 0%（0/0） |
| +5dB | 96 | 74% | 0%（0/21） |
| -5dB | 96 | 67% | 4%（2/46） |
| clean | 12 | 0% | 0%（0/0） |

### 13.2 拒识后重说成功率（代理：同句干净气声重录）

- 重说集：`/home/trae/whisper-baseline/bench-local-whisper`；被拒识 227 句，重录后接受 227 句；完全正确 **190 句 → 84%**，可用（CER ≤10%）**190 句 → 84%**；重录后 CER 中位 0.0
- 容器里无法真的让人重说，这里用「同一句的干净气声录音」代替「再说一遍」；该录音自身 CER 约 12%，所以「完全正确」这一列偏悲观；真机需换成真实重录。

### 13.3 阈值曲线（dev 子集，用于核对阈值选择）

| 阈值 | 错误上屏 | 正确保留 | T1 保留 | 静音上屏 |
|---|---|---|---|---|
| 0.20 | 5 | 100% | 100% | 0 |
| 0.25 | 5 | 100% | 100% | 0 |
| 0.30 | 5 | 100% | 100% | 0 |
| 0.35 | 5 | 100% | 100% | 0 |
| 0.40 | 5 | 100% | 100% | 0 |
| 0.45 | 5 | 100% | 100% | 0 |
| 0.50 | 5 | 100% | 100% | 0 |
| 0.55 | 5 | 100% | 100% | 0 |
| 0.60 | 5 | 100% | 100% | 0 |
| 0.65 | 5 | 100% | 100% | 0 |
| 0.70 | 5 | 100% | 100% | 0 |
| 0.75 | 5 | 100% | 100% | 0 |
| 0.80 | 5 | 100% | 100% | 0 |
| 0.85 | 5 | 100% | 100% | 0 |
| 0.90 | 2 | 100% | 100% | 0 |
