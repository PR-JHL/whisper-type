# Phase 0 评测报告（协议 phase0-v1）

生成时间 2026-12-26 13:38:14 · 引擎 `sensevoice`（SenseVoiceSmall int8, sherpa-onnx） · VAD 策略：`none`、`energy`、`adaptive`、`silero`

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
- 仓库 commit `dac580a0fef9`（未提交文件 7 个）
- 依赖：numpy=2.4.6、scipy=1.17.1、sherpa-onnx=2.0.3、faster-whisper=1.2.1、ctranslate2=4.5.0、huggingface_hub=1.33.0
- 模型：`/home/trae/.whispertype/models/sensevoice/model.int8.onnx`
- 模型 sha256：`c71f0ce00bec95b07744e116345e33d8cbbe08cef896382cf907bf4b51a2cd51`（239.2 MB）
- 配置：{"engine": "sensevoice", "model": null, "itn": false, "vad_margin_db": 10.0, "target_dbfs": -20.0, "compute_device": "cpu", "compute_type": "int8", "language": "zh"}
- 峰值 RSS：481.5 MB
- 模型加载耗时：1.16 s（所有策略共用一次加载）

## 3. 策略对照汇总

| 策略 | 句数 | CER | SUB | DEL | INS | P50 ms | P95 ms | 裁剪 | 空识别 | 纯噪误出字 |
|---|---|---|---|---|---|---|---|---|---|---|
| `none`（参考） | 492 | 15.16% | 9.05% | 6.05% | 0.06% | 151 | 170 | 0% | 9 | 7/9 |
| `energy` | 492 | 30.22% | 8.11% | 22.08% | 0.03% | 131 | 164 | 18% | 14 | 7/9 |
| `adaptive` | 492 | 17.40% | 8.74% | 8.60% | 0.06% | 139 | 165 | 4% | 11 | 6/9 |
| `silero` | 492 | 16.34% | 9.24% | 7.08% | 0.01% | 147 | 167 | 1% | 9 | 8/9 |

T1（正常朗读 clean）不退化检查：

| 策略 | T1 CER | 相对 energy | T1 裁剪 | 空识别 |
|---|---|---|---|---|
| `none` | 0.00% | +0.00 pt | 0% | 0 |
| `energy` | 0.00% | +0.00 pt | 5% | 0 |
| `adaptive` | 0.00% | +0.00 pt | 3% | 0 |
| `silero` | 0.00% | +0.00 pt | 0% | 0 |

## 4. 分档 A/B（CER）

| 组 | `none` | `energy` | `adaptive` | `silero` |
|---|---|---|---|---|
| normal / pink(tuning) / -5dB | 26.51% | 26.51% | 42.17% | 26.51% |
| normal / pink(tuning) / +0dB | 1.20% | 1.20% | 9.04% | 1.20% |
| normal / pink(tuning) / +5dB | 0.00% | 56.02% | 3.01% | 1.81% |
| normal / pink(tuning) / +10dB | 0.00% | 7.83% | 1.81% | 0.00% |
| normal / pink(tuning) / +20dB | 0.00% | 1.20% | 1.20% | 0.00% |
| normal / white(tuning) / -5dB | 7.23% | 7.23% | 7.23% | 7.23% |
| normal / white(tuning) / +0dB | 0.60% | 0.60% | 9.64% | 0.60% |
| normal / white(tuning) / +5dB | 0.00% | 50.60% | 3.61% | 1.20% |
| normal / white(tuning) / +10dB | 0.00% | 18.07% | 3.01% | 0.00% |
| normal / white(tuning) / +20dB | 0.00% | 2.41% | 0.00% | 0.00% |
| normal / babble(holdout) / -5dB | 2.41% | 22.29% | 2.41% | 1.81% |
| normal / babble(holdout) / +0dB | 1.20% | 46.99% | 1.20% | 1.81% |
| normal / babble(holdout) / +5dB | 0.00% | 52.41% | 0.00% | 0.00% |
| normal / babble(holdout) / +10dB | 0.00% | 21.08% | 0.00% | 0.00% |
| normal / babble(holdout) / +20dB | 0.00% | 0.60% | 0.00% | 0.00% |
| normal / brown(holdout) / -5dB | 0.00% | 0.60% | 0.00% | 0.00% |
| normal / brown(holdout) / +0dB | 0.00% | 0.60% | 0.00% | 0.00% |
| normal / brown(holdout) / +5dB | 0.00% | 0.60% | 0.00% | 0.00% |
| normal / brown(holdout) / +10dB | 0.00% | 0.00% | 0.00% | 0.00% |
| normal / brown(holdout) / +20dB | 0.00% | 0.00% | 0.00% | 0.00% |
| normal / clean ★ | 0.00% | 0.00% | 0.00% | 0.00% |
| whisper / pink(tuning) / -5dB | 93.98% | 93.98% | 94.58% | 93.98% |
| whisper / pink(tuning) / +0dB | 63.25% | 71.69% | 74.10% | 63.25% |
| whisper / pink(tuning) / +5dB | 22.29% | 73.49% | 32.53% | 22.29% |
| whisper / pink(tuning) / +10dB | 6.02% | 36.14% | 12.65% | 7.83% |
| whisper / pink(tuning) / +20dB | 3.61% | 10.84% | 4.82% | 12.05% |
| whisper / white(tuning) / -5dB | 95.78% | 95.78% | 95.78% | 95.78% |
| whisper / white(tuning) / +0dB | 79.52% | 79.52% | 87.95% | 79.52% |
| whisper / white(tuning) / +5dB | 44.58% | 66.87% | 51.20% | 44.58% |
| whisper / white(tuning) / +10dB | 16.87% | 64.46% | 24.70% | 26.51% |
| whisper / white(tuning) / +20dB | 2.41% | 16.87% | 4.22% | 8.43% |
| whisper / babble(holdout) / -5dB | 75.30% | 69.28% | 72.29% | 75.30% |
| whisper / babble(holdout) / +0dB | 42.77% | 69.88% | 36.14% | 50.00% |
| whisper / babble(holdout) / +5dB | 12.05% | 65.06% | 13.86% | 17.47% |
| whisper / babble(holdout) / +10dB | 5.42% | 41.57% | 5.42% | 6.02% |
| whisper / babble(holdout) / +20dB | 3.61% | 10.24% | 3.61% | 3.61% |
| whisper / brown(holdout) / -5dB | 4.22% | 15.06% | 4.22% | 10.24% |
| whisper / brown(holdout) / +0dB | 2.41% | 7.83% | 2.41% | 2.41% |
| whisper / brown(holdout) / +5dB | 2.41% | 9.64% | 2.41% | 2.41% |
| whisper / brown(holdout) / +10dB | 2.41% | 9.64% | 2.41% | 2.41% |
| whisper / brown(holdout) / +20dB | 2.41% | 9.64% | 2.41% | 2.41% |
| whisper / clean | 2.41% | 9.64% | 2.41% | 2.41% |

## 5. 裁剪与延迟（A/B）

| 组 | `none` 裁剪 | `energy` 裁剪 | `adaptive` 裁剪 | `silero` 裁剪 | `none` P95 | `energy` P95 | `adaptive` P95 | `silero` P95 |
|---|---|---|---|---|---|---|---|---|
| normal / pink(tuning) / -5dB | 0% | 0% | 18% | 0% | 171 | 170 | 166 | 161 |
| normal / pink(tuning) / +0dB | 0% | 0% | 10% | 0% | 172 | 167 | 161 | 161 |
| normal / pink(tuning) / +5dB | 0% | 52% | 7% | 4% | 170 | 135 | 178 | 158 |
| normal / pink(tuning) / +10dB | 0% | 13% | 6% | 1% | 169 | 171 | 160 | 165 |
| normal / pink(tuning) / +20dB | 0% | 6% | 4% | 0% | 166 | 166 | 162 | 189 |
| normal / white(tuning) / -5dB | 0% | 0% | 0% | 0% | 182 | 161 | 166 | 161 |
| normal / white(tuning) / +0dB | 0% | 0% | 14% | 0% | 164 | 165 | 160 | 163 |
| normal / white(tuning) / +5dB | 0% | 46% | 8% | 1% | 185 | 159 | 161 | 163 |
| normal / white(tuning) / +10dB | 0% | 19% | 7% | 0% | 165 | 154 | 160 | 190 |
| normal / white(tuning) / +20dB | 0% | 7% | 3% | 0% | 165 | 165 | 162 | 173 |
| normal / babble(holdout) / -5dB | 0% | 22% | 0% | 1% | 172 | 160 | 165 | 158 |
| normal / babble(holdout) / +0dB | 0% | 46% | 1% | 1% | 162 | 152 | 169 | 158 |
| normal / babble(holdout) / +5dB | 0% | 51% | 3% | 0% | 170 | 134 | 167 | 164 |
| normal / babble(holdout) / +10dB | 0% | 24% | 4% | 0% | 170 | 158 | 159 | 177 |
| normal / babble(holdout) / +20dB | 0% | 7% | 4% | 0% | 161 | 156 | 158 | 166 |
| normal / brown(holdout) / -5dB | 0% | 6% | 3% | 0% | 173 | 163 | 163 | 161 |
| normal / brown(holdout) / +0dB | 0% | 5% | 3% | 0% | 166 | 161 | 167 | 167 |
| normal / brown(holdout) / +5dB | 0% | 5% | 3% | 0% | 174 | 169 | 176 | 164 |
| normal / brown(holdout) / +10dB | 0% | 5% | 3% | 0% | 166 | 170 | 161 | 176 |
| normal / brown(holdout) / +20dB | 0% | 5% | 3% | 0% | 165 | 172 | 161 | 164 |
| normal / clean | 0% | 5% | 3% | 0% | 165 | 161 | 159 | 178 |
| whisper / pink(tuning) / -5dB | 0% | 0% | 3% | 0% | 176 | 165 | 163 | 162 |
| whisper / pink(tuning) / +0dB | 0% | 31% | 16% | 0% | 163 | 176 | 147 | 181 |
| whisper / pink(tuning) / +5dB | 0% | 62% | 5% | 0% | 162 | 136 | 152 | 168 |
| whisper / pink(tuning) / +10dB | 0% | 31% | 4% | 1% | 175 | 138 | 157 | 163 |
| whisper / pink(tuning) / +20dB | 0% | 8% | 2% | 9% | 164 | 168 | 169 | 166 |
| whisper / white(tuning) / -5dB | 0% | 0% | 0% | 0% | 173 | 166 | 185 | 171 |
| whisper / white(tuning) / +0dB | 0% | 0% | 15% | 0% | 165 | 164 | 138 | 188 |
| whisper / white(tuning) / +5dB | 0% | 46% | 6% | 0% | 168 | 169 | 155 | 163 |
| whisper / white(tuning) / +10dB | 0% | 51% | 4% | 7% | 170 | 125 | 155 | 160 |
| whisper / white(tuning) / +20dB | 0% | 13% | 2% | 7% | 167 | 151 | 166 | 158 |
| whisper / babble(holdout) / -5dB | 0% | 4% | 0% | 2% | 181 | 164 | 200 | 180 |
| whisper / babble(holdout) / +0dB | 0% | 34% | 1% | 3% | 171 | 164 | 171 | 173 |
| whisper / babble(holdout) / +5dB | 0% | 50% | 1% | 5% | 167 | 137 | 158 | 166 |
| whisper / babble(holdout) / +10dB | 0% | 34% | 1% | 4% | 171 | 144 | 158 | 164 |
| whisper / babble(holdout) / +20dB | 0% | 8% | 1% | 1% | 164 | 150 | 163 | 162 |
| whisper / brown(holdout) / -5dB | 0% | 13% | 1% | 6% | 179 | 156 | 170 | 167 |
| whisper / brown(holdout) / +0dB | 0% | 8% | 1% | 0% | 163 | 163 | 175 | 185 |
| whisper / brown(holdout) / +5dB | 0% | 7% | 1% | 0% | 165 | 158 | 159 | 161 |
| whisper / brown(holdout) / +10dB | 0% | 7% | 1% | 0% | 171 | 165 | 158 | 165 |
| whisper / brown(holdout) / +20dB | 0% | 7% | 1% | 0% | 161 | 157 | 164 | 168 |
| whisper / clean | 0% | 7% | 1% | 0% | 161 | 155 | 191 | 176 |

## 6. 纯噪/静音误出字

| 策略 | 片段 | 裸误出字 | 过产品门控后 | 总字数 | 示例 |
|---|---|---|---|---|---|
| `none` | 9 | 7 (78%) | 2 (22%) | 7 | 我；我；我；我；我 |
| `energy` | 9 | 7 (78%) | 2 (22%) | 7 | 我；我；我；我；我 |
| `adaptive` | 9 | 6 (67%) | 1 (11%) | 6 | 我；我；我；我；我 |
| `silero` | 9 | 8 (89%) | 3 (33%) | 8 | 我；我；我；我；我 |

## 7. 确定性复测

- `none`：最大 CER 极差 0.000 pt（门限 0.3 pt）→ 通过，超限 0 条
- `energy`：最大 CER 极差 0.000 pt（门限 0.3 pt）→ 通过，超限 0 条
- `adaptive`：最大 CER 极差 0.000 pt（门限 0.3 pt）→ 通过，超限 0 条
- `silero`：最大 CER 极差 0.000 pt（门限 0.3 pt）→ 通过，超限 0 条

## 8. 静音/空识别单列（参考口径）

| 句子 | 类型 | 参考 | 识别 |
|---|---|---|---|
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
| silence_brown_s0 | 纯噪/静音 |  | 我 |
| silence_brown_s1 | 纯噪/静音 |  | 我 |

（共 18 条，这里只列前 15 条，全量见 JSON）

## 9. 最差 15 句明细（参考口径 `none`）

| 句子 | 组 | 参考 | 识别 | CER |
|---|---|---|---|---|
| 001 | whisper / babble(holdout) / -5dB | 今天天气不错，我们下午去公园走走吧。 | 谁三三七二三五我二三五十二三你做完了 | 106.2% |
| 001 | whisper / pink(tuning) / -5dB | 今天天气不错，我们下午去公园走走吧。 | 吧杀 | 100.0% |
| 001 | whisper / white(tuning) / -5dB | 今天天气不错，我们下午去公园走走吧。 | （空） | 100.0% |
| 001 | whisper / white(tuning) / -5dB | 今天天气不错，我们下午去公园走走吧。 | （空） | 100.0% |
| 002 | whisper / white(tuning) / -5dB | 我有点累了，想早点回家休息。 | （空） | 100.0% |
| 003 | whisper / pink(tuning) / -5dB | 楼下新开了一家面包店，味道还不错。 | 相信天 | 100.0% |
| 003 | whisper / pink(tuning) / -5dB | 楼下新开了一家面包店，味道还不错。 | 三次同学节有吗 | 100.0% |
| 003 | whisper / white(tuning) / -5dB | 楼下新开了一家面包店，味道还不错。 | （空） | 100.0% |
| 003 | whisper / white(tuning) / -5dB | 楼下新开了一家面包店，味道还不错。 | （空） | 100.0% |
| 004 | whisper / pink(tuning) / -5dB | 冰箱里还有鸡蛋和牛奶，记得买点水果。 | 现不在 | 100.0% |
| 004 | whisper / pink(tuning) / -5dB | 冰箱里还有鸡蛋和牛奶，记得买点水果。 | 想 | 100.0% |
| 004 | whisper / white(tuning) / -5dB | 冰箱里还有鸡蛋和牛奶，记得买点水果。 | （空） | 100.0% |
| 004 | whisper / white(tuning) / -5dB | 冰箱里还有鸡蛋和牛奶，记得买点水果。 | （空） | 100.0% |
| 004 | whisper / babble(holdout) / -5dB | 冰箱里还有鸡蛋和牛奶，记得买点水果。 | 下了又咋了妈了起来了起哪了 | 100.0% |
| 004 | whisper / babble(holdout) / -5dB | 冰箱里还有鸡蛋和牛奶，记得买点水果。 | 小女孩不记得我来一人联系我 | 100.0% |
