# Phase 0 评测报告（协议 phase0-v1）

生成时间 2026-12-26 15:17:25 · 引擎 `sensevoice`（SenseVoiceSmall float32，sherpa-onnx） · 策略组合：`adaptive`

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
- 模型：`/home/trae/.whispertype/models/sensevoice/model.onnx`
- 模型 sha256：`977016bd9c79f9eb343430b5cc305e07ab64d5212dff41b0dcfa1694bee9a8cb`（937.6 MB）
- 配置：{"engine": "sensevoice", "model": null, "itn": false, "vad_margin_db": 10.0, "target_dbfs": -20.0, "compute_device": "cpu", "compute_type": "float32", "language": "zh"}
- 峰值 RSS：1712.3 MB
- 模型加载耗时：2.24 s（所有策略共用一次加载）

## 3. 策略对照汇总

| 策略 | 句数 | CER(v1) | CER(v2) | SUB | DEL | INS | P50 ms | P95 ms | 文本 ms | 裁剪 | 空识别 | 纯噪误出字 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `adaptive`（参考） | 492 | 17.01% | 17.04% | 8.42% | 8.55% | 0.04% | 141 | 169 | 0.0 | 4% | 12 | 9/9 |

T1（正常朗读 clean）不退化检查：

| 策略 | T1 CER | 相对 energy | T1 裁剪 | 空识别 |
|---|---|---|---|---|
| `adaptive` | 0.00% | +0.00 pt | 3% | 0 |

## 4. 分档 A/B（CER）

| 组 | `adaptive` |
|---|---|
| normal / pink(tuning) / -5dB | 39.16% |
| normal / pink(tuning) / +0dB | 8.43% |
| normal / pink(tuning) / +5dB | 3.01% |
| normal / pink(tuning) / +10dB | 1.81% |
| normal / pink(tuning) / +20dB | 1.20% |
| normal / white(tuning) / -5dB | 6.63% |
| normal / white(tuning) / +0dB | 9.64% |
| normal / white(tuning) / +5dB | 3.61% |
| normal / white(tuning) / +10dB | 3.01% |
| normal / white(tuning) / +20dB | 0.00% |
| normal / babble(holdout) / -5dB | 1.20% |
| normal / babble(holdout) / +0dB | 0.60% |
| normal / babble(holdout) / +5dB | 0.00% |
| normal / babble(holdout) / +10dB | 0.00% |
| normal / babble(holdout) / +20dB | 0.00% |
| normal / brown(holdout) / -5dB | 0.00% |
| normal / brown(holdout) / +0dB | 0.00% |
| normal / brown(holdout) / +5dB | 0.00% |
| normal / brown(holdout) / +10dB | 0.00% |
| normal / brown(holdout) / +20dB | 0.00% |
| normal / clean ★ | 0.00% |
| whisper / pink(tuning) / -5dB | 93.98% |
| whisper / pink(tuning) / +0dB | 74.10% |
| whisper / pink(tuning) / +5dB | 31.33% |
| whisper / pink(tuning) / +10dB | 12.65% |
| whisper / pink(tuning) / +20dB | 4.82% |
| whisper / white(tuning) / -5dB | 96.39% |
| whisper / white(tuning) / +0dB | 87.95% |
| whisper / white(tuning) / +5dB | 48.19% |
| whisper / white(tuning) / +10dB | 22.29% |
| whisper / white(tuning) / +20dB | 3.61% |
| whisper / babble(holdout) / -5dB | 72.29% |
| whisper / babble(holdout) / +0dB | 37.95% |
| whisper / babble(holdout) / +5dB | 12.05% |
| whisper / babble(holdout) / +10dB | 4.82% |
| whisper / babble(holdout) / +20dB | 2.41% |
| whisper / brown(holdout) / -5dB | 3.61% |
| whisper / brown(holdout) / +0dB | 2.41% |
| whisper / brown(holdout) / +5dB | 2.41% |
| whisper / brown(holdout) / +10dB | 2.41% |
| whisper / brown(holdout) / +20dB | 2.41% |
| whisper / clean | 2.41% |

## 5. 裁剪与延迟（A/B）

| 组 | `adaptive` 裁剪 | `adaptive` P95 |
|---|---|---|
| normal / pink(tuning) / -5dB | 18% | 186 |
| normal / pink(tuning) / +0dB | 10% | 156 |
| normal / pink(tuning) / +5dB | 7% | 158 |
| normal / pink(tuning) / +10dB | 6% | 158 |
| normal / pink(tuning) / +20dB | 4% | 168 |
| normal / white(tuning) / -5dB | 0% | 167 |
| normal / white(tuning) / +0dB | 14% | 148 |
| normal / white(tuning) / +5dB | 8% | 176 |
| normal / white(tuning) / +10dB | 7% | 156 |
| normal / white(tuning) / +20dB | 3% | 162 |
| normal / babble(holdout) / -5dB | 0% | 160 |
| normal / babble(holdout) / +0dB | 1% | 176 |
| normal / babble(holdout) / +5dB | 3% | 157 |
| normal / babble(holdout) / +10dB | 4% | 158 |
| normal / babble(holdout) / +20dB | 4% | 151 |
| normal / brown(holdout) / -5dB | 3% | 163 |
| normal / brown(holdout) / +0dB | 3% | 181 |
| normal / brown(holdout) / +5dB | 3% | 152 |
| normal / brown(holdout) / +10dB | 3% | 155 |
| normal / brown(holdout) / +20dB | 3% | 152 |
| normal / clean | 3% | 183 |
| whisper / pink(tuning) / -5dB | 3% | 160 |
| whisper / pink(tuning) / +0dB | 16% | 153 |
| whisper / pink(tuning) / +5dB | 5% | 163 |
| whisper / pink(tuning) / +10dB | 4% | 187 |
| whisper / pink(tuning) / +20dB | 2% | 161 |
| whisper / white(tuning) / -5dB | 0% | 161 |
| whisper / white(tuning) / +0dB | 15% | 144 |
| whisper / white(tuning) / +5dB | 6% | 155 |
| whisper / white(tuning) / +10dB | 4% | 177 |
| whisper / white(tuning) / +20dB | 2% | 165 |
| whisper / babble(holdout) / -5dB | 0% | 170 |
| whisper / babble(holdout) / +0dB | 1% | 172 |
| whisper / babble(holdout) / +5dB | 1% | 191 |
| whisper / babble(holdout) / +10dB | 1% | 184 |
| whisper / babble(holdout) / +20dB | 1% | 161 |
| whisper / brown(holdout) / -5dB | 1% | 162 |
| whisper / brown(holdout) / +0dB | 1% | 161 |
| whisper / brown(holdout) / +5dB | 1% | 162 |
| whisper / brown(holdout) / +10dB | 1% | 168 |
| whisper / brown(holdout) / +20dB | 1% | 169 |
| whisper / clean | 1% | 163 |

## 6. 前端降噪开销（单核 CPU）

RTF=降噪 CPU 秒 / 音频秒（占单核比例）；vs ASR=降噪 CPU / 单次识别耗时；总 P95=识别 P95 + 降噪墙钟 P95。

| 组合 | 降噪 RTF | vs ASR | 降噪 CPU P95 ms | 降噪墙钟 P95 ms | 识别 P95 ms | 总 P95 ms |
|---|---|---|---|---|---|---|
| `adaptive` | — | — | — | — | 169 | 169 |

## 7. 纯噪/静音误出字

| 策略 | 片段 | 裸误出字 | 过产品门控后 | 总字数 | 示例 |
|---|---|---|---|---|---|
| `adaptive` | 9 | 9 (100%) | 4 (44%) | 9 | 我；我；我；我；我 |

## 8. 确定性复测

- `adaptive`：最大 CER 极差 0.000 pt（门限 0.3 pt）→ 通过，超限 0 条

## 9. 静音/空识别单列（参考口径）

| 句子 | 类型 | 参考 | 识别 |
|---|---|---|---|
| 001 | 空识别 | 今天天气不错，我们下午去公园走走吧。 | （空） |
| 001 | 空识别 | 今天天气不错，我们下午去公园走走吧。 | （空） |
| 001 | 空识别 | 今天天气不错，我们下午去公园走走吧。 | （空） |
| 002 | 空识别 | 我有点累了，想早点回家休息。 | （空） |
| 002 | 空识别 | 我有点累了，想早点回家休息。 | （空） |
| 003 | 空识别 | 楼下新开了一家面包店，味道还不错。 | （空） |
| 003 | 空识别 | 楼下新开了一家面包店，味道还不错。 | （空） |
| 004 | 空识别 | 冰箱里还有鸡蛋和牛奶，记得买点水果。 | （空） |
| 004 | 空识别 | 冰箱里还有鸡蛋和牛奶，记得买点水果。 | （空） |
| 004 | 空识别 | 冰箱里还有鸡蛋和牛奶，记得买点水果。 | （空） |

（共 21 条，这里只列前 10 条，全量见 JSON）

## 10. 最差 10 句明细（参考口径 `adaptive`）

| 句子 | 组 | 参考 | 识别 | CER |
|---|---|---|---|---|
| 001 | whisper / pink(tuning) / -5dB | 今天天气不错，我们下午去公园走走吧。 | 话杀 | 100.0% |
| 001 | whisper / pink(tuning) / +0dB | 今天天气不错，我们下午去公园走走吧。 | 放小学 | 100.0% |
| 001 | whisper / white(tuning) / -5dB | 今天天气不错，我们下午去公园走走吧。 | （空） | 100.0% |
| 001 | whisper / white(tuning) / -5dB | 今天天气不错，我们下午去公园走走吧。 | （空） | 100.0% |
| 001 | whisper / white(tuning) / +0dB | 今天天气不错，我们下午去公园走走吧。 | （空） | 100.0% |
| 002 | whisper / white(tuning) / -5dB | 我有点累了，想早点回家休息。 | （空） | 100.0% |
| 002 | whisper / white(tuning) / -5dB | 我有点累了，想早点回家休息。 | （空） | 100.0% |
| 003 | whisper / pink(tuning) / -5dB | 楼下新开了一家面包店，味道还不错。 | 相信天 | 100.0% |
| 003 | whisper / white(tuning) / -5dB | 楼下新开了一家面包店，味道还不错。 | （空） | 100.0% |
| 003 | whisper / white(tuning) / -5dB | 楼下新开了一家面包店，味道还不错。 | （空） | 100.0% |

## 11. 分类 CER（S3 术语短板，v1 / v2 两口径）

| 分类 | 句数 | `adaptive` |
|---|---|---|
| silence | 0 | 0.0% / 0.0% |
| 日常 | 492 | 17.0% / 17.0% |
