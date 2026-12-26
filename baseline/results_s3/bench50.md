# Phase 0 评测报告（协议 phase0-v1）

生成时间 2026-12-26 15:02:17 · 引擎 `sensevoice`（SenseVoiceSmall int8, sherpa-onnx） · 策略组合：`adaptive`、`adaptive|lexicon`、`adaptive|lexicon_fuzzy`

## 1. 冻结口径

- 文本归一化：`strip_punct -> lower -> 去空白（metrics.normalize）`（主口径 phase0-v2；本报告同时给 v1/v2 两列）
- ITN：`关`；v2 口径已把中文数字/百分数/摄氏度与阿拉伯写法对齐（三点=3点）
- 静音样本：参考为空的样本剔除出汇总并单列；空识别仍按删除计入 CER；纯噪/数字静音另算「误出字率」
- 评测参考口径：`adaptive`（不做端点裁剪，CER 不受 VAD 干扰）
- 产品默认：VAD `adaptive`、前端降噪 `off`、文本侧同音纠错 `exact`
- VAD 参数：none=不裁；energy=trim(margin=10dB, pad=0.12s, floor=-55dBFS)；adaptive=trim(噪声底+0.5×估计SNR，夹3~10dB，裁剪超40%则保留原段)；silero=Silero VAD(sherpa-onnx, threshold=0.5)
- 前端参数：顺序固定为 VAD 裁剪 -> 降噪干湿混合 y=(1-w)*dry+w*denoised -> 归一化；gtcrn=GTCRN（0.5 MB, Apache-2.0）/ dpdfnet=DPDFNet baseline（8.8 MB, MIT/Apache-2.0），sherpa-onnx 内置、CPU 单线程
- 文本侧修正：off、lexicon、lexicon_fuzzy（词库 25 条）
- SNR 定义：语音活动帧 RMS（20ms 帧、噪声底 +10dB 以上）
- 确定性门限：同一 WAV 重复 3 次，CER 极差 < 0.3 pt

## 2. 环境与模型指纹

- Python 3.11.16 · Linux-6.18.5-x86_64-with-glibc2.41
- 仓库 commit `7c2ea921c7f4`（未提交文件 17 个）
- 依赖：numpy=2.4.6、scipy=1.17.1、sherpa-onnx=2.0.3、faster-whisper=1.2.1、ctranslate2=4.5.0、huggingface_hub=1.33.0
- 模型：`/home/trae/.whispertype/models/sensevoice/model.int8.onnx`
- 模型 sha256：`c71f0ce00bec95b07744e116345e33d8cbbe08cef896382cf907bf4b51a2cd51`（239.2 MB）
- 配置：{"engine": "sensevoice", "model": null, "itn": false, "vad_margin_db": 10.0, "target_dbfs": -20.0, "compute_device": "cpu", "compute_type": "int8", "language": "zh"}
- 峰值 RSS：539.4 MB
- 模型加载耗时：1.17 s（所有策略共用一次加载）

## 3. 策略对照汇总

| 策略 | 句数 | CER(v1) | CER(v2) | SUB | DEL | INS | P50 ms | P95 ms | 文本 ms | 裁剪 | 空识别 | 纯噪误出字 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `adaptive`（参考） | 200 | 31.71% | 30.35% | 21.68% | 9.72% | 0.31% | 133 | 185 | 0.0 | 5% | 0 | 0/0 |
| `adaptive|lexicon` | 200 | 31.43% | 30.07% | 21.40% | 9.72% | 0.31% | 133 | 185 | 0.2 | 5% | 0 | 0/0 |
| `adaptive|lexicon_fuzzy` | 200 | 31.33% | 29.97% | 21.29% | 9.72% | 0.31% | 133 | 185 | 0.3 | 5% | 0 | 0/0 |

T1（正常朗读 clean）不退化检查：

| 策略 | T1 CER | 相对 energy | T1 裁剪 | 空识别 |
|---|---|---|---|---|
| `adaptive` | 6.15% | +0.00 pt | 4% | 0 |
| `adaptive|lexicon` | 6.15% | +0.00 pt | 4% | 0 |
| `adaptive|lexicon_fuzzy` | 6.15% | +0.00 pt | 4% | 0 |

## 4. 分档 A/B（CER）

| 组 | `adaptive` | `adaptive|lexicon` | `adaptive|lexicon_fuzzy` |
|---|---|---|---|
| normal / clean ★ | 6.15% | 6.15% | 6.15% |
| snr+0 / +0dB | 37.34% | 37.06% | 37.06% |
| snr-5 / -5dB | 70.77% | 70.49% | 70.35% |
| whisper / clean | 12.59% | 12.03% | 11.75% |

## 5. 裁剪与延迟（A/B）

| 组 | `adaptive` 裁剪 | `adaptive|lexicon` 裁剪 | `adaptive|lexicon_fuzzy` 裁剪 | `adaptive` P95 | `adaptive|lexicon` P95 | `adaptive|lexicon_fuzzy` P95 |
|---|---|---|---|---|---|---|
| normal / clean | 4% | 4% | 4% | 187 | 187 | 187 |
| snr+0 / +0dB | 6% | 6% | 6% | 182 | 182 | 182 |
| snr-5 / -5dB | 10% | 10% | 10% | 183 | 183 | 183 |
| whisper / clean | 2% | 2% | 2% | 186 | 186 | 186 |

## 6. 前端降噪开销（单核 CPU）

RTF=降噪 CPU 秒 / 音频秒（占单核比例）；vs ASR=降噪 CPU / 单次识别耗时；总 P95=识别 P95 + 降噪墙钟 P95。

| 组合 | 降噪 RTF | vs ASR | 降噪 CPU P95 ms | 降噪墙钟 P95 ms | 识别 P95 ms | 总 P95 ms |
|---|---|---|---|---|---|---|
| `adaptive` | — | — | — | — | 185 | 185 |
| `adaptive|lexicon` | — | — | — | — | 185 | 185 |
| `adaptive|lexicon_fuzzy` | — | — | — | — | 185 | 185 |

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
| 045 | snr-5 / -5dB | 版本号从 1.2.3 升级到 1.3.0。 | 三班好二点三十几到一点三十 | 100.0% |
| 027 | snr-5 / -5dB | 把日志级别调到 debug，再看看输出。 | 发一信息给的后来看发现 | 94.1% |
| 023 | snr-5 / -5dB | 先跑一遍测试，失败的话把错误贴出来。 | 好变子是时代的娃爸 | 93.8% |
| 028 | snr-5 / -5dB | 这个页面加载太慢了，帮我找找瓶颈。 | 下在了到的小小平静 | 93.3% |
| 008 | snr+0 / +0dB | 我感冒了，头有点疼，想请半天假。 | 不大哭了走入天草相西摆酒下 | 92.3% |
| 005 | snr-5 / -5dB | 这个周末你有空吗，一起吃饭吧。 | 请问够吗信誓大盗 | 92.3% |
| 044 | snr-5 / -5dB | 请把第三段第二行改成“待确认”。 | 八你三三零现开 | 92.3% |
| 014 | snr-5 / -5dB | 这道菜有点咸，下次少放点盐。 | 要在面前下上么 | 91.7% |
| 015 | snr-5 / -5dB | 明天早上八点半集合，别迟到。 | 老上班现在子吃道 | 91.7% |
| 034 | snr-5 / -5dB | 陈晨住在朝阳区望京附近。 | 晨沉挤在抽堂寻房情不间 | 90.9% |
| 040 | snr-5 / -5dB | 郑爽的老家在山东青岛。 | 我站在什边行道 | 90.0% |
| 029 | snr-5 / -5dB | 用 Python 写一个命令行工具，支持批量重命名。 | 有些一个子觉只持品样 | 86.4% |
| 030 | snr-5 / -5dB | 把这次改动整理成一条提交信息。 | 发这时带的成生 | 85.7% |
| 008 | snr-5 / -5dB | 我感冒了，头有点疼，想请半天假。 | 然后了走出天孔向西的天下 | 84.6% |
| 031 | snr-5 / -5dB | 张伟明天下午三点来公司面试。 | 赵为小午点未来东电视 | 84.6% |

## 11. 分类 CER（S3 术语短板，v1 / v2 两口径）

| 分类 | 句数 | `adaptive` | `adaptive|lexicon` | `adaptive|lexicon_fuzzy` |
|---|---|---|---|---|
| DSH | 60 | 36.7% / 36.7% | 36.7% / 36.7% | 36.7% / 36.7% |
| 人名地名 | 40 | 27.3% / 27.3% | 25.6% / 25.6% | 25.0% / 25.0% |
| 数字标点 | 40 | 33.1% / 26.8% | 33.1% / 26.8% | 33.1% / 26.8% |
| 日常 | 60 | 26.7% / 26.7% | 26.7% / 26.7% | 26.7% / 26.7% |

## 12. 词表召回（S3，v2 口径；参考里出现过的词，识别是否也出现）

| 策略 | 词表 | 出现次数 | 命中 | 召回 | 未命中词（前 20） |
|---|---|---|---|---|---|
| `adaptive` | 19 | 76 | 40 | 52.6% | 张伟、李娜、王芳、陈晨、刘洋、赵敏、刘德华、周杰伦、孙悦、吴磊、郑爽、杭州、朝阳区、望京、上海、成都、西安、青岛 |
| `adaptive|lexicon` | 19 | 76 | 46 | 60.5% | 张伟、李娜、王芳、刘洋、赵敏、刘德华、周杰伦、孙悦、吴磊、郑爽、杭州、朝阳区、望京、上海、成都、西安、青岛 |
| `adaptive|lexicon_fuzzy` | 19 | 76 | 48 | 63.2% | 张伟、李娜、王芳、刘洋、赵敏、刘德华、周杰伦、孙悦、吴磊、郑爽、杭州、朝阳区、望京、上海、成都、西安、青岛 |
