# Phase 0 评测报告（协议 phase0-v1）

生成时间 2026-12-26 13:40:42 · 引擎 `sensevoice`（SenseVoiceSmall int8, sherpa-onnx） · VAD 策略：`none`

## 1. 冻结口径

- 文本归一化：`strip_punct -> lower -> 去空白（metrics.normalize）`（phase0-v1）
- ITN：`关`；数字/单位不做中英映射
- 静音样本：参考为空的样本剔除出汇总并单列；空识别仍按删除计入 CER；纯噪/数字静音另算「误出字率」
- 评测参考口径：`none`（不做端点裁剪，CER 不受 VAD 干扰）
- 产品默认：`adaptive`（可切 `none`/`energy`/`silero`），见 §4
- VAD 参数：none=不裁；energy=trim(margin=10dB, pad=0.12s, floor=-55dBFS)；adaptive=trim(噪声底+0.5×估计SNR，夹3~10dB，裁剪超40%则保留原段)；silero=Silero VAD(sherpa-onnx, threshold=0.5)
- SNR 定义：语音活动帧 RMS（20ms 帧、噪声底 +10dB 以上）
- 确定性门限：同一 WAV 重复 3 次，CER 极差 < 0.3 pt

## 2. 环境与模型指纹

- Python 3.11.16 · Linux-6.18.5-x86_64-with-glibc2.41
- 仓库 commit `dac580a0fef9`（未提交文件 8 个）
- 依赖：numpy=2.4.6、scipy=1.17.1、sherpa-onnx=2.0.3、faster-whisper=1.2.1、ctranslate2=4.5.0、huggingface_hub=1.33.0
- 模型：`/home/trae/.whispertype/models/sensevoice/model.int8.onnx`
- 模型 sha256：`c71f0ce00bec95b07744e116345e33d8cbbe08cef896382cf907bf4b51a2cd51`（239.2 MB）
- 配置：{"engine": "sensevoice", "model": null, "itn": false, "vad_margin_db": 10.0, "target_dbfs": -20.0, "compute_device": "cpu", "compute_type": "int8", "language": "zh"}
- 峰值 RSS：435.4 MB
- 模型加载耗时：1.1 s（所有策略共用一次加载）

## 3. 策略对照汇总

| 策略 | 句数 | CER | SUB | DEL | INS | P50 ms | P95 ms | 裁剪 | 空识别 | 纯噪误出字 |
|---|---|---|---|---|---|---|---|---|---|---|
| `none`（参考） | 250 | 26.66% | 20.11% | 6.18% | 0.36% | 140 | 183 | 0% | 0 | 0/0 |

T1（正常朗读 clean）不退化检查：

| 策略 | T1 CER | 相对 energy | T1 裁剪 | 空识别 |
|---|---|---|---|---|
| `none` | 6.29% | - | 0% | 0 |

## 4. 分档 A/B（CER）

| 组 | `none` |
|---|---|
| normal / clean ★ | 6.29% |
| whisper / clean | 11.47% |
| whisper / -5dB | 65.45% |
| whisper / +0dB | 35.10% |
| whisper / +10dB | 14.97% |

## 5. 裁剪与延迟（A/B）

| 组 | `none` 裁剪 | `none` P95 |
|---|---|---|
| normal / clean | 0% | 186 |
| whisper / clean | 0% | 183 |
| whisper / -5dB | 0% | 183 |
| whisper / +0dB | 0% | 182 |
| whisper / +10dB | 0% | 184 |

## 6. 纯噪/静音误出字

| 策略 | 片段 | 裸误出字 | 过产品门控后 | 总字数 | 示例 |
|---|---|---|---|---|---|
| `none` | 0 | 0 (0%) | 0 (0%) | 0 | — |

## 7. 确定性复测

- `none`：最大 CER 极差 0.000 pt（门限 0.3 pt）→ 通过，超限 0 条

## 8. 静音/空识别单列（参考口径）

（本批次没有静音参考或空识别样本）

## 9. 最差 15 句明细（参考口径 `none`）

| 句子 | 组 | 参考 | 识别 | CER |
|---|---|---|---|---|
| 045 | whisper / -5dB | 版本号从 1.2.3 升级到 1.3.0。 | 班好二点三十几到一点三点 | 100.0% |
| 027 | whisper / -5dB | 把日志级别调到 debug，再看看输出。 | 发一信息给了后来看发信息 | 94.1% |
| 028 | whisper / -5dB | 这个页面加载太慢了，帮我找找瓶颈。 | 下在了到的小小平静 | 93.3% |
| 046 | whisper / -5dB | 温度是零下三度，湿度百分之六十五。 | 不是加载识别派的只有时度 | 93.3% |
| 008 | whisper / +0dB | 我感冒了，头有点疼，想请半天假。 | 不大风了我入天草相西摆酒下 | 92.3% |
| 008 | whisper / -5dB | 我感冒了，头有点疼，想请半天假。 | 不要哭了我的天空像信的一样 | 92.3% |
| 014 | whisper / -5dB | 这道菜有点咸，下次少放点盐。 | 只到在一前下心上么边缘 | 91.7% |
| 015 | whisper / -5dB | 明天早上八点半集合，别迟到。 | 到上班夜在子知道 | 91.7% |
| 029 | whisper / -5dB | 用 Python 写一个命令行工具，支持批量重命名。 | 有些一个人心乎只是品标中的 | 90.9% |
| 034 | whisper / -5dB | 陈晨住在朝阳区望京附近。 | 晨沉浸在吵堂寻芳心不见 | 90.9% |
| 032 | whisper / -5dB | 李娜上周去杭州出差了。 | 那时准学好的精山了 | 90.0% |
| 050 | whisper / +0dB | 把文件保存到 D 盘的 work 目录下面。 | 把文鞋包子都男有项天 | 88.2% |
| 029 | whisper / +10dB | 用 Python 写一个命令行工具，支持批量重命名。 | 涌现一个明明新恐局只是批两出明明 | 86.4% |
| 005 | whisper / -5dB | 这个周末你有空吗，一起吃饭吧。 | 这种问都吗信誓大道 | 84.6% |
| 039 | whisper / -5dB | 吴磊刚从西安回来，带了点特产。 | 被狗在西我给买了电瓶车 | 84.6% |
