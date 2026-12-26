# Phase 0 评测报告（协议 phase0-v1）

生成时间 2026-12-26 15:12:03 · 引擎 `sensevoice`（SenseVoiceSmall int8，sherpa-onnx） · 策略组合：`adaptive`

## 1. 冻结口径

- 文本归一化：`strip_punct -> lower -> 去空白（metrics.normalize）`（主口径 phase0-v2；本报告同时给 v1/v2 两列）
- ITN：`关`；v2 口径已把中文数字/百分数/摄氏度与阿拉伯写法对齐（三点=3点）
- 静音样本：参考为空的样本剔除出汇总并单列；空识别仍按删除计入 CER；纯噪/数字静音另算「误出字率」
- 评测参考口径：`adaptive`（不做端点裁剪，CER 不受 VAD 干扰）
- 产品默认：VAD `adaptive`、前端降噪 `off`、文本侧同音纠错 `exact`
- VAD 参数：none=不裁；energy=trim(margin=10dB, pad=0.12s, floor=-55dBFS)；adaptive=trim(噪声底+0.5×估计SNR，夹3~10dB，裁剪超40%则保留原段)；silero=Silero VAD(sherpa-onnx, threshold=0.5)
- 前端参数：顺序固定为 VAD 裁剪 -> 降噪干湿混合 y=(1-w)*dry+w*denoised -> 归一化；gtcrn=GTCRN（0.5 MB, Apache-2.0）/ dpdfnet=DPDFNet baseline（8.8 MB, MIT/Apache-2.0），sherpa-onnx 内置、CPU 单线程
- 文本侧修正：off（词库 0 条）
- SNR 定义：语音活动帧 RMS（20ms 帧、噪声底 +10dB 以上）
- 确定性门限：同一 WAV 重复 1 次，CER 极差 < 0.3 pt

## 2. 环境与模型指纹

- Python 3.11.16 · Linux-6.18.5-x86_64-with-glibc2.41
- 仓库 commit `9705984c5f5d`（未提交文件 3 个）
- 依赖：numpy=2.4.6、scipy=1.17.1、sherpa-onnx=2.0.3、faster-whisper=1.2.1、ctranslate2=4.5.0、huggingface_hub=1.33.0
- 模型：`/home/trae/.whispertype/models/sensevoice/model.int8.onnx`
- 模型 sha256：`c71f0ce00bec95b07744e116345e33d8cbbe08cef896382cf907bf4b51a2cd51`（239.2 MB）
- 配置：{"engine": "sensevoice", "model": null, "itn": false, "vad_margin_db": 10.0, "target_dbfs": -20.0, "compute_device": "cpu", "compute_type": "int8", "language": "zh"}
- 峰值 RSS：526.5 MB
- 模型加载耗时：1.14 s（所有策略共用一次加载）

## 3. 策略对照汇总

| 策略 | 句数 | CER(v1) | CER(v2) | SUB | DEL | INS | P50 ms | P95 ms | 文本 ms | 裁剪 | 空识别 | 纯噪误出字 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `adaptive`（参考） | 492 | 17.40% | 17.41% | 8.74% | 8.60% | 0.06% | 137 | 165 | 0.0 | 4% | 11 | 6/9 |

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
| normal / pink(tuning) / -5dB | 18% | 168 |
| normal / pink(tuning) / +0dB | 10% | 161 |
| normal / pink(tuning) / +5dB | 7% | 160 |
| normal / pink(tuning) / +10dB | 6% | 162 |
| normal / pink(tuning) / +20dB | 4% | 158 |
| normal / white(tuning) / -5dB | 0% | 165 |
| normal / white(tuning) / +0dB | 14% | 151 |
| normal / white(tuning) / +5dB | 8% | 156 |
| normal / white(tuning) / +10dB | 7% | 164 |
| normal / white(tuning) / +20dB | 3% | 166 |
| normal / babble(holdout) / -5dB | 0% | 163 |
| normal / babble(holdout) / +0dB | 1% | 160 |
| normal / babble(holdout) / +5dB | 3% | 168 |
| normal / babble(holdout) / +10dB | 4% | 175 |
| normal / babble(holdout) / +20dB | 4% | 164 |
| normal / brown(holdout) / -5dB | 3% | 188 |
| normal / brown(holdout) / +0dB | 3% | 163 |
| normal / brown(holdout) / +5dB | 3% | 177 |
| normal / brown(holdout) / +10dB | 3% | 167 |
| normal / brown(holdout) / +20dB | 3% | 156 |
| normal / clean | 3% | 171 |
| whisper / pink(tuning) / -5dB | 3% | 159 |
| whisper / pink(tuning) / +0dB | 16% | 149 |
| whisper / pink(tuning) / +5dB | 5% | 158 |
| whisper / pink(tuning) / +10dB | 4% | 156 |
| whisper / pink(tuning) / +20dB | 2% | 164 |
| whisper / white(tuning) / -5dB | 0% | 161 |
| whisper / white(tuning) / +0dB | 15% | 143 |
| whisper / white(tuning) / +5dB | 6% | 172 |
| whisper / white(tuning) / +10dB | 4% | 159 |
| whisper / white(tuning) / +20dB | 2% | 162 |
| whisper / babble(holdout) / -5dB | 0% | 163 |
| whisper / babble(holdout) / +0dB | 1% | 165 |
| whisper / babble(holdout) / +5dB | 1% | 161 |
| whisper / babble(holdout) / +10dB | 1% | 165 |
| whisper / babble(holdout) / +20dB | 1% | 186 |
| whisper / brown(holdout) / -5dB | 1% | 160 |
| whisper / brown(holdout) / +0dB | 1% | 167 |
| whisper / brown(holdout) / +5dB | 1% | 175 |
| whisper / brown(holdout) / +10dB | 1% | 162 |
| whisper / brown(holdout) / +20dB | 1% | 162 |
| whisper / clean | 1% | 159 |

## 6. 前端降噪开销（单核 CPU）

RTF=降噪 CPU 秒 / 音频秒（占单核比例）；vs ASR=降噪 CPU / 单次识别耗时；总 P95=识别 P95 + 降噪墙钟 P95。

| 组合 | 降噪 RTF | vs ASR | 降噪 CPU P95 ms | 降噪墙钟 P95 ms | 识别 P95 ms | 总 P95 ms |
|---|---|---|---|---|---|---|
| `adaptive` | — | — | — | — | 165 | 165 |

## 7. 纯噪/静音误出字

| 策略 | 片段 | 裸误出字 | 过产品门控后 | 总字数 | 示例 |
|---|---|---|---|---|---|
| `adaptive` | 9 | 6 (67%) | 1 (11%) | 6 | 我；我；我；我；我 |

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

（共 20 条，这里只列前 10 条，全量见 JSON）

## 10. 最差 10 句明细（参考口径 `adaptive`）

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

## 11. 分类 CER（S3 术语短板，v1 / v2 两口径）

| 分类 | 句数 | `adaptive` |
|---|---|---|
| silence | 0 | 0.0% / 0.0% |
| 日常 | 492 | 17.4% / 17.4% |
