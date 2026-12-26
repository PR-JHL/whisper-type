# S2-1 交付报告：低 SNR 端点/VAD 半裁治理（A/B）

日期 2026-12-26 · 协议 `phase0-v1` · 引擎 SenseVoiceSmall int8（sherpa-onnx 2.0.3，CPU）
范围：只改端点/VAD 策略与评测口径；**模型、权重、训练、文本归一化、ITN、注入/热键均未动**。
未手动 commit / push；环境自动快照（本地分支，未推远端）。

## 0. 结论

- **半裁问题坐实**：现状 `energy`（固定 10 dB）在 +5 dB 档裁掉 45–62% 音频，
  正常朗读 CER 从 0% 飙到 53%；A/B 总体 CER **30.22%**，而不裁剪的参考口径只有 **15.16%**。
- **自适应门限 `adaptive` 修掉了大部分损失**：总体 **17.40%**、平均裁剪 **4%**、
  T1（正常朗读 clean）**0.00%** 与现状持平；相对参考口径的差距从 +15.1 pt 压到 **+2.2 pt**。
- **Silero VAD（sherpa-onnx 内置，离线 0.6 MB）可用但不是好默认**：总体 16.34%、裁剪 1%；
  它对气声几乎不判语音（几乎不裁），但在高 SNR 会切掉气声起始段
  （whisper/tuning +20 dB 聚合：10.24% vs 参考口径 3.01%）。留作可选，阈值得在真机上调。
- **评测口径修正**：legacy 5 档用参考口径（不裁剪）重跑，总体 CER **37.40% → 26.66%**，
  0 dB 档 **67.13% → 35.10%**。S0 里「低 SNR 曲线非单调」是 VAD 造成的错觉，
  模型本身随 SNR 单调退化。
- **推荐**：评测固定 `none` 为参考口径；产品默认 `adaptive`（保留端点裁剪、T1 不退化），
  追求极致精度可设 `none`；`energy` 仅作兼容保留。真机数据补齐后需复核。

## 1. 「评测口径修正」与「产品行为改动」

| 层面 | 改动 | 影响识别结果？ |
|---|---|---|
| 评测参考口径 | 新增 `--vad-modes none`，报告并列 none/energy/adaptive/silero；S0 历史数字标注为 energy 产品口径 | 只影响「怎么量」，不改代码路径 |
| 产品默认策略 | `vad_mode` 默认 `energy` → **`adaptive`**（`whispertype/config.py`） | 是（端点裁剪策略变化） |
| 产品开关 | `vad_mode` 配置项 + `--vad-mode`（run/transcribe/mic-check）+ `doctor` 显示 | 可选回退 `energy`/`none` |
| 代码路径 | `audio.prepare(..., vad_mode=...)` 支持 none/energy/adaptive/silero；新增 `vad.trim_adaptive()`、`vad.trim_silero()` | 是 |
| 不变 | 模型/权重、SenseVoice 解码参数、文本归一化、ITN、空语音门控、注入、热键 | 否 |

`none` 只作为评测参考口径与「精度优先」开关：它会把整段（含长静音）送进模型，
长录音/切换模式下依赖已有的 `has_speech` 门控兜底。

## 2. 四种策略

| 策略 | 做法 | 额外依赖 | 产品定位 |
|---|---|---|---|
| `none` | 不裁剪，只做 16k/高通/归一化 | 无 | 评测参考口径；精度优先 |
| `energy` | `trim(margin=10 dB, pad=0.12 s, floor=−55 dBFS)` | 无 | 旧默认，仅兼容 |
| `adaptive` | 门限 = 噪声底 + 0.5×估计SNR，夹在 3–10 dB；裁剪超 40% 就整段保留 | 无 | **新默认** |
| `silero` | Silero VAD（sherpa-onnx，threshold 0.5，min_speech 0.1 s） | 0.6 MB ONNX | 可选，待真机调阈值 |

## 3. A/B 结果

数据：6 句 × 2 源（正常朗读 / 合成气声）× 噪声（pink、white、babble、brown）
× SNR（−5/0/5/10/20 dB）× 种子（0/1）= **480 条** + clean 12 条 + 纯噪/静音 9 条 = **501 条**；
每条重复 3 次（1503 次识别/策略，4 策略共 6012 次）。调参噪声 pink/white，留出噪声 babble/brown。

### 3.1 总体（492 条有效，纯噪单列）

| 策略 | CER | SUB | DEL | INS | P50 ms | P95 ms | 平均裁剪 | 空识别 | 纯噪误出字（过门控） |
|---|---|---|---|---|---|---|---|---|---|
| `none`（参考） | **15.16%** | 9.05% | 6.05% | 0.06% | 151 | 170 | 0% | 9 | 2/9 |
| `energy`（旧默认） | 30.22% | 8.11% | **22.08%** | 0.03% | 131 | 164 | 18% | 14 | 2/9 |
| `adaptive`（新默认） | 17.40% | 8.74% | 8.60% | 0.06% | 139 | 165 | 4% | 11 | 1/9 |
| `silero` | 16.34% | 9.24% | 7.08% | 0.01% | 147 | 167 | 1% | 9 | 3/9 |

### 3.2 分档聚合

| 源 / 噪声 | `none` | `energy` | `adaptive` | `silero` |
|---|---|---|---|---|
| normal / clean | 0.00% | 0.00% | 0.00% | 0.00% |
| normal / tuning | 3.55% | 17.17% | 8.07% | 3.86% |
| normal / babble | 0.72% | 28.67% | 0.72% | 0.72% |
| normal / brown | 0.00% | 0.36% | 0.00% | 0.00% |
| whisper / clean | 2.41% | 9.64% | 2.41% | 2.41% |
| whisper / tuning | 42.83% | 60.96% | 48.25% | 45.42% |
| whisper / babble | 27.83% | 51.20% | 26.27% | 30.48% |
| whisper / brown | 2.77% | 10.36% | 2.77% | 3.98% |

`energy` 的半裁最明显的点：

| 关键档位 | `none` | `energy` | `adaptive` | `silero` |
|---|---|---|---|---|
| normal / tuning / +5 dB | 0.00% | **53.32%** | 3.31% | 1.50% |
| normal / babble / +5 dB | 0.00% | **52.41%** | 0.00% | 0.00% |
| normal / babble / 0 dB | 1.20% | **46.99%** | 1.20% | 1.81% |
| whisper / tuning / +5 dB | 33.42% | **70.21%** | 41.87% | 33.42% |
| whisper / tuning / +20 dB | 3.01% | 13.85% | 4.52% | **10.24%** |
| whisper / babble / −5 dB | 75.30% | 69.28% | 72.29% | 75.30% |

完整 40 档矩阵：[vad_ab.md](results_s2/vad_ab.md) / [json](results_s2/vad_ab.json)。

读数：

1. `energy` 的损失几乎全是**删除**（DEL 22.08% vs none 6.05%），与「半裁把语音切掉」一致；
   `adaptive` 把删除压到 8.60%，与参考口径只差 2.5 pt 删除率。
2. `adaptive` 的残余损失集中在 0 dB：它会裁 10–16%，把气声句首/句尾的低声压段切掉
   （whisper/tuning 0 dB：81.0% vs none 71.4%）。这是阈值/保留比例的调参空间，不是模型问题。
3. `silero` 在气声上几乎不裁（0–9%），低 SNR 表现接近 none；但在 +20 dB 会切掉气声起始段，
   CER 反而升到 10.24%，说明它的 `threshold=0.5` 对气声偏保守，不能直接当默认。
4. `energy` 的 P95 更低（164 ms）只是因为它把音频裁短了，不是更快。

### 3.3 T1（正常朗读 clean）不退化

| 策略 | T1 CER | 相对 energy | T1 裁剪 |
|---|---|---|---|
| `none` | 0.00% | +0.00 pt | 0% |
| `energy` | 0.00% | 0 | 5% |
| `adaptive` | **0.00%** | **+0.00 pt** | 3% |
| `silero` | 0.00% | +0.00 pt | 0% |

T1 在合成 clean 上四种策略都是满分；`adaptive` 只裁掉 3% 首尾静音，不碰语音。

### 3.4 纯噪/静音误出字

9 段（4 噪声 × 2 种子 + 1 段数字静音），裸模型会输出「我」等幻觉：

| 策略 | 裸误出字 | 过产品门控后 |
|---|---|---|
| `none` | 7/9 | 2/9 |
| `energy` | 7/9 | 2/9 |
| `adaptive` | 6/9 | 1/9 |
| `silero` | 8/9 | 3/9 |

结论：误出字主要是 **ASR 在噪声上的幻觉**，与 VAD 策略关系不大；产品侧已有的
「没听到说话」门控（`has_speech` + 最短时长）能挡掉大部分（7→2）。
`none` 不会让误出字变多（门控后 2/9，与 energy 相同）。

### 3.5 评测口径修正对历史数据的影响

legacy 5 档（50 句 × 5 档，同一批 WAV）改用 `none` 重跑：

| 档位 | `energy`（S0 口径） | `none`（参考口径） | 差值 |
|---|---|---|---|
| normal / clean | 7.83% | **6.29%** | −1.54 pt |
| whisper / clean | 16.22% | **11.47%** | −4.75 pt |
| whisper / +10 dB | 28.95% | **14.97%** | −13.98 pt |
| whisper / 0 dB | 67.13% | **35.10%** | −32.03 pt |
| whisper / −5 dB | 66.85% | **65.45%** | −1.40 pt |
| 整体 | 37.40% | **26.66%** | −10.74 pt |

修正后的曲线是单调的（6.29 → 11.47 → 14.97 → 35.10 → 65.45），
S0 里 0 dB 比 +10 dB「只差一点」、+5 dB 附近「异常变差」都是 VAD 半裁的假象。
完整报告：[legacy_ref_none.md](results_s2/legacy_ref_none.md)。

### 3.6 确定性

四种策略、501 条 × 3 次复测，CER 极差全部 **0.000 pt**（门限 0.3 pt）。

## 4. 推荐配置

| 场景 | 推荐 | 命令/配置 |
|---|---|---|
| 默认（产品） | `adaptive` | 已是默认；`--vad-mode adaptive` |
| 精度优先、短句（≤5 s） | `none` | `python -m whispertype run --vad-mode none` |
| 兼容旧行为 | `energy` | `config set vad_mode energy` |
| 实验（真机再调阈值） | `silero` | `--vad-mode silero`（首次下载 0.6 MB） |

理由：
- `adaptive` 把半裁损失从 +15.1 pt 压到 +2.2 pt，T1 完全不变，且保留端点裁剪对长录音的价值；
- `none` CER 最低，但会整段送模型，长静音下更依赖空语音门控；
- `silero` 目前阈值对气声不合适（+20 dB 反而变差），等真机数据再调；
- `energy` 不再适合做默认，但保留开关便于回滚对比。

剩余问题（S2-2 候选）：`adaptive` 在 0 dB 仍裁 10–16%，可尝试
「按估计 SNR 跳过裁剪」或把 `min_keep_ratio` 提到 0.8；以及用真机气声重新校准
`silero threshold` / `min_speech_duration`。这些都需要真机数据，不在本轮范围。

## 5. 待真机验证

| 项 | 状态 | 需要什么 |
|---|---|---|
| 真机气声下 adaptive/silero 的裁剪与 CER | **待真机验证** | 30–50 句真机气声（见 [采集规范](../docs/真机气声采集规范.md)） |
| Silero 阈值对气声的召回 | **待真机验证** | 真机气声 + 网格调 threshold/min_speech |
| 切换模式（toggle）长录音的端点行为 | **待真机验证** | Windows 真机 |
| 空语音门控在真机噪声下的误拒/误出字 | **待真机验证** | 真机空录片段 |
| P95 延迟 / 峰值 RSS | 容器 170 ms / 482 MB | Windows 真机复核（`resource` 不可用） |

## 6. 复现

```bash
# 单测
python -m pytest tests/
# A/B（4 策略，501 条 × 3 次）
python tools/eval_protocol.py --build \
  --dataset-out /home/trae/whisper-phase0/ds_s2 \
  --source normal=/home/trae/whisper-baseline/bench-local-normal \
  --source whisper=/home/trae/whisper-baseline/bench-local-whisper \
  --build-limit 6 --seeds 0,1 --include-clean --include-silence --repeat 3 \
  --json-out baseline/results_s2/vad_ab.json --md-out baseline/results_s2/vad_ab.md
# 历史数据参考口径
python tools/eval_protocol.py --wav-dir normal=.../bench-local-normal \
  --wav-dir whisper=.../bench-local-whisper \
  --wav-dir whisper-snr+10=.../bench-local-whisper-snr+10 \
  --wav-dir whisper-snr+0=.../bench-local-whisper-snr+0 \
  --wav-dir whisper-snr-5=.../bench-local-whisper-snr-5 \
  --vad-modes none --repeat 3 \
  --json-out baseline/results_s2/legacy_ref_none.json \
  --md-out baseline/results_s2/legacy_ref_none.md
# 只重渲染报告
python tools/eval_protocol.py --from-json baseline/results_s2/vad_ab.json
```

## 7. 本版改动

| 文件 | 改动 |
|---|---|
| `whispertype/vad.py` | 新增 `trim_adaptive()`、`trim_silero()`、Silero 模型下载 |
| `whispertype/audio.py` | `prepare(..., vad_mode=)` 支持 4 种策略，未知值报错 |
| `whispertype/config.py` | 新增 `vad_mode`，默认 `adaptive` |
| `whispertype/cli.py` | `--vad-mode`（run/transcribe/mic-check）、doctor 显示当前策略 |
| `tools/eval_protocol.py` | 多策略 A/B、参考口径、T1 检查、纯噪误出字（裸/过门控）、`--include-clean`/`--include-silence` |
| `tools/build_snr_bench.py` | clean 档与纯噪/数字静音片段 |
| `tests/test_vad.py` | 自适应半裁防线、prepare 模式、Silero（无模型自动跳过） |
| `README.md` | `vad_mode` 配置说明 |
| `baseline/results_s2/vad_ab.*` | 4 策略 A/B 报告与明细 |
| `baseline/results_s2/legacy_ref_none.*` | 历史数据参考口径重测 |
