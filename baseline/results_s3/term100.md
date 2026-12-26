# Phase 0 评测报告（协议 phase0-v1）

生成时间 2026-12-26 15:03:21 · 引擎 `sensevoice`（SenseVoiceSmall int8, sherpa-onnx） · 策略组合：`adaptive`、`adaptive|lexicon`、`adaptive|lexicon_fuzzy`

## 1. 冻结口径

- 文本归一化：`strip_punct -> lower -> 去空白（metrics.normalize）`（主口径 phase0-v2；本报告同时给 v1/v2 两列）
- ITN：`关`；v2 口径已把中文数字/百分数/摄氏度与阿拉伯写法对齐（三点=3点）
- 静音样本：参考为空的样本剔除出汇总并单列；空识别仍按删除计入 CER；纯噪/数字静音另算「误出字率」
- 评测参考口径：`adaptive`（不做端点裁剪，CER 不受 VAD 干扰）
- 产品默认：VAD `adaptive`、前端降噪 `off`、文本侧同音纠错 `exact`
- VAD 参数：none=不裁；energy=trim(margin=10dB, pad=0.12s, floor=-55dBFS)；adaptive=trim(噪声底+0.5×估计SNR，夹3~10dB，裁剪超40%则保留原段)；silero=Silero VAD(sherpa-onnx, threshold=0.5)
- 前端参数：顺序固定为 VAD 裁剪 -> 降噪干湿混合 y=(1-w)*dry+w*denoised -> 归一化；gtcrn=GTCRN（0.5 MB, Apache-2.0）/ dpdfnet=DPDFNet baseline（8.8 MB, MIT/Apache-2.0），sherpa-onnx 内置、CPU 单线程
- 文本侧修正：off、lexicon、lexicon_fuzzy（词库 100 条）
- SNR 定义：语音活动帧 RMS（20ms 帧、噪声底 +10dB 以上）
- 确定性门限：同一 WAV 重复 1 次，CER 极差 < 0.3 pt

## 2. 环境与模型指纹

- Python 3.11.16 · Linux-6.18.5-x86_64-with-glibc2.41
- 仓库 commit `7c2ea921c7f4`（未提交文件 17 个）
- 依赖：numpy=2.4.6、scipy=1.17.1、sherpa-onnx=2.0.3、faster-whisper=1.2.1、ctranslate2=4.5.0、huggingface_hub=1.33.0
- 模型：`/home/trae/.whispertype/models/sensevoice/model.int8.onnx`
- 模型 sha256：`c71f0ce00bec95b07744e116345e33d8cbbe08cef896382cf907bf4b51a2cd51`（239.2 MB）
- 配置：{"engine": "sensevoice", "model": null, "itn": false, "vad_margin_db": 10.0, "target_dbfs": -20.0, "compute_device": "cpu", "compute_type": "int8", "language": "zh"}
- 峰值 RSS：537.9 MB
- 模型加载耗时：1.07 s（所有策略共用一次加载）

## 3. 策略对照汇总

| 策略 | 句数 | CER(v1) | CER(v2) | SUB | DEL | INS | P50 ms | P95 ms | 文本 ms | 裁剪 | 空识别 | 纯噪误出字 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `adaptive`（参考） | 200 | 7.88% | 7.88% | 7.18% | 0.71% | 0.00% | 149 | 169 | 0.0 | 3% | 0 | 0/0 |
| `adaptive|lexicon` | 200 | 6.02% | 6.02% | 5.31% | 0.71% | 0.00% | 149 | 169 | 0.3 | 3% | 0 | 0/0 |
| `adaptive|lexicon_fuzzy` | 200 | 5.98% | 5.98% | 5.28% | 0.71% | 0.00% | 149 | 169 | 0.9 | 3% | 0 | 0/0 |

T1（正常朗读 clean）不退化检查：

| 策略 | T1 CER | 相对 energy | T1 裁剪 | 空识别 |
|---|---|---|---|---|
| `adaptive` | 0.71% | +0.00 pt | 3% | 0 |
| `adaptive|lexicon` | 0.13% | -0.58 pt | 3% | 0 |
| `adaptive|lexicon_fuzzy` | 0.13% | -0.58 pt | 3% | 0 |

## 4. 分档 A/B（CER）

| 组 | `adaptive` | `adaptive|lexicon` | `adaptive|lexicon_fuzzy` |
|---|---|---|---|
| normal / clean ★ | 0.71% | 0.13% | 0.13% |
| whisper / clean | 15.06% | 11.90% | 11.84% |

## 5. 裁剪与延迟（A/B）

| 组 | `adaptive` 裁剪 | `adaptive|lexicon` 裁剪 | `adaptive|lexicon_fuzzy` 裁剪 | `adaptive` P95 | `adaptive|lexicon` P95 | `adaptive|lexicon_fuzzy` P95 |
|---|---|---|---|---|---|---|
| normal / clean | 3% | 3% | 3% | 170 | 170 | 170 |
| whisper / clean | 4% | 4% | 4% | 169 | 169 | 169 |

## 6. 前端降噪开销（单核 CPU）

RTF=降噪 CPU 秒 / 音频秒（占单核比例）；vs ASR=降噪 CPU / 单次识别耗时；总 P95=识别 P95 + 降噪墙钟 P95。

| 组合 | 降噪 RTF | vs ASR | 降噪 CPU P95 ms | 降噪墙钟 P95 ms | 识别 P95 ms | 总 P95 ms |
|---|---|---|---|---|---|---|
| `adaptive` | — | — | — | — | 169 | 169 |
| `adaptive|lexicon` | — | — | — | — | 169 | 169 |
| `adaptive|lexicon_fuzzy` | — | — | — | — | 169 | 169 |

## 7. 纯噪/静音误出字

| 策略 | 片段 | 裸误出字 | 过产品门控后 | 总字数 | 示例 |
|---|---|---|---|---|---|
| `adaptive` | 0 | 0 (0%) | 0 (0%) | 0 | — |
| `adaptive|lexicon` | 0 | 0 (0%) | 0 (0%) | 0 | — |
| `adaptive|lexicon_fuzzy` | 0 | 0 (0%) | 0 (0%) | 0 | — |

## 8. 确定性复测

- `adaptive`：最大 CER 极差 0.000 pt（门限 0.3 pt）→ 通过，超限 0 条
- `adaptive|lexicon`：最大 CER 极差 0.000 pt（门限 0.3 pt）→ 通过，超限 0 条
- `adaptive|lexicon_fuzzy`：最大 CER 极差 0.000 pt（门限 0.3 pt）→ 通过，超限 0 条

## 9. 静音/空识别单列（参考口径）

（本批次没有静音参考或空识别样本）

## 10. 最差 15 句明细（参考口径 `adaptive`）

| 句子 | 组 | 参考 | 识别 | CER |
|---|---|---|---|---|
| 005 | whisper / clean | 麻烦你转告陈晨，会议改到周五下午。 | 麻烦你转口沉沉为一开头宠无小午 | 66.7% |
| 009 | whisper / clean | 麻烦你转告吴磊，会议改到周五下午。 | 麻烦你穿口五类会一开头宠五小五 | 66.7% |
| 006 | whisper / clean | 麻烦你转告赵敏，会议改到周五下午。 | 麻烦你转口朝面为一开口处无下午 | 60.0% |
| 001 | whisper / clean | 麻烦你转告张伟，会议改到周五下午。 | 麻烦你转头成为会一开头宠五下午 | 46.7% |
| 016 | whisper / clean | 麻烦你转告杨丽华，会议改到周五下午。 | 麻烦你穿到杨梨花会议开到宠物下午 | 43.8% |
| 002 | whisper / clean | 麻烦你转告王芳，会议改到周五下午。 | 麻烦你穿过望风会已开到周五下午 | 40.0% |
| 008 | whisper / clean | 麻烦你转告孙悦，会议改到周五下午。 | 麻烦你传头寺曰会一开到周五下午 | 40.0% |
| 010 | whisper / clean | 麻烦你转告郑爽，会议改到周五下午。 | 麻烦你专考证双会议开考周五下午 | 40.0% |
| 015 | whisper / clean | 麻烦你转告陈志远，会议改到周五下午。 | 麻烦你转考山志愿会议开头处五下午 | 37.5% |
| 025 | whisper / clean | 麻烦你转告高圆圆，会议改到周五下午。 | 麻烦你穿口口圆圆我已开到周五下午 | 37.5% |
| 033 | whisper / clean | 麻烦你转告曾轶可，会议改到周五下午。 | 麻烦你穿高层一课会议开到周五下午 | 37.5% |
| 004 | whisper / clean | 麻烦你转告刘洋，会议改到周五下午。 | 麻烦你转考刘阳我已开到周五下午 | 33.3% |
| 032 | whisper / clean | 麻烦你转告冯小刚，会议改到周五下午。 | 麻烦你转个冯小岗会一开的周五下午 | 31.2% |
| 038 | whisper / clean | 麻烦你转告华罗庚，会议改到周五下午。 | 麻烦你穿到花螺庚会议开到周五下午 | 31.2% |
| 003 | whisper / clean | 麻烦你转告李娜，会议改到周五下午。 | 麻烦你转口里达会议开到周五下午 | 26.7% |

## 11. 分类 CER（S3 术语短板，v1 / v2 两口径）

| 分类 | 句数 | `adaptive` | `adaptive|lexicon` | `adaptive|lexicon_fuzzy` |
|---|---|---|---|---|
| 人名 | 80 | 14.8% / 14.8% | 11.8% / 11.8% | 11.8% / 11.8% |
| 地名 | 60 | 3.1% / 3.1% | 3.0% / 3.0% | 3.0% / 3.0% |
| 术语 | 60 | 3.4% / 3.4% | 1.6% / 1.6% | 1.6% / 1.6% |

## 12. 词表召回（S3，v2 口径；参考里出现过的词，识别是否也出现）

| 策略 | 词表 | 出现次数 | 命中 | 召回 | 未命中词（前 20） |
|---|---|---|---|---|---|
| `adaptive` | 100 | 202 | 144 | 71.3% | 张伟、王芳、李娜、刘洋、陈晨、赵敏、周杰伦、孙悦、吴磊、郑爽、李秀英、陈志远、杨丽华、徐静、朱婷、胡歌、高圆圆、罗志祥、宋丹丹、唐嫣 |
| `adaptive|lexicon` | 100 | 202 | 182 | 90.1% | 张伟、王芳、李娜、赵敏、周杰伦、孙悦、陈志远、朱婷、胡歌、高圆圆、宋丹丹、卷积神经网络、正则化、交叉验证、特征工程、向量数据库、检索增强、热词表、置信度 |
| `adaptive|lexicon_fuzzy` | 100 | 202 | 183 | 90.6% | 张伟、王芳、李娜、赵敏、周杰伦、孙悦、陈志远、朱婷、高圆圆、宋丹丹、卷积神经网络、正则化、交叉验证、特征工程、向量数据库、检索增强、热词表、置信度 |
