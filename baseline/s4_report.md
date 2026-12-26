# S4 交付报告（第一步）：量化损失对照 + 训练可行性评估

日期 2026-12-26 · 协议 `phase0-v1`（主看 `phase0-v2` 归一化）· 引擎 SenseVoiceSmall（sherpa-onnx 2.0.3，CPU）
范围：**不训练、不改识别逻辑**。只做两件事：①在统一口径下量出 int8 与 fp32 的差；②把「微调 → 导出 → int8 → sherpa 兼容」链路的成本/风险/前置条件摊开。
未手动 commit / push，改动只留工作区。

## 0. 结论

1. **量化没有吃掉气声细节**。汇总层面 int8 与 fp32 的 CER 差在 ±0.4 pt 内，方向还不一致：
   - 50 句 × 5 源（250 条，含 4 档气声）：`28.76% vs 28.78%`（+0.03 pt，2SE 区间 [−0.53, +0.59] → 无差异）；
   - 幻觉级低 SNR 集（501 条，4 噪声 × 5 SNR × 2 种子 + 纯噪）：`17.40% vs 17.01%`（fp32 好 0.38 pt，2SE [−0.70, −0.06]，统计显著但幅度 <0.5 pt）；
   - **只看气声子集**：50 句 clean `12.59% vs 12.45%`（−0.14 pt，2SE [−1.23, +0.95]）；ds_s2 全部噪声档 `30.68% vs 30.21%`（−0.47 pt，2SE [−1.04, +0.10]）→ 都在噪声内。
   - 逐句文本只有 39%（98/250）、21%（103/501）不同，且**双向抵消**（50 句里 fp32 更好 72 句、更差 26 句）。
2. **代价全在内存/体积，不在速度**：int8 239.2 MB / 峰值 RSS 538 MB / 加载 1.08 s；fp32 937.6 MB / 1693 MB / 2.25 s。
   延迟两档持平（P95 190 vs 183 ms；165 vs 169 ms），差异在测量噪声内 → **产品继续用 int8，无理由换 fp32**。
3. **一个值得留意的副作用**：fp32 在纯噪片段上更爱出字（裸 9/9 vs 6/9，过产品门控后 4/9 vs 1/9，都是「我/谢/哎」）。int8 反而更保守，这对「静音误出字 0」的产品验收更友好。
4. **训练可行性**：链路是通的（官方 `finetune.sh` → `export-onnx.py` → `quantize_dynamic(QUInt8, 只量化 MatMul)` → sherpa-onnx），风险集中在 **cmvn/metadata 一致性**与**气声被标成 `<|Breath|>`**；算力上 GPU 单卡 24 GB 大约 **3–10 GPU 小时**，CPU（本机 5 核）**1 epoch 要 10–25 h，不可行**。
5. **第一硬门槛不是算力而是数据**：仓库/容器里**真机气声为 0**（全是 TTS+`whisperize` 合成，CER 11–18% vs 真机 ≈50%），训练前必须先有 3–5 h 真机气声 + ≥500 句未参与调参的 hold-out。
6. 本轮给出最小可行方案（**优先输入侧 Adapter，其次 LoRA**）与验收门槛，**不启动训练**。

---

## 1. int8 vs fp32 对照

### 1.1 口径（两档完全相同，只换权重文件）

| 项 | 取值 |
|---|---|
| 引擎 | SenseVoiceSmall（sherpa-onnx `OfflineRecognizer.from_sense_voice`），CPU，4 线程 |
| 权重 | int8 `model.int8.onnx`（sha256 `c71f0ce0…a2cd51`，239.2 MB）/ fp32 `model.onnx`（sha256 `977016bd…`，937.6 MB，同仓库同一次导出） |
| VAD | `adaptive`（产品默认） |
| 文本侧 | `text_fix=off`、ITN 关、前端降噪关（把变量收敛到「只有权重」） |
| 重复 | 50 句集 repeat=3（确定性 0.000 pt）；ds_s2 repeat=1 |
| 数据 | ①`bench-local-{normal,whisper,snr+10,snr+0,snr-5}` 各 50 句 = 250 条；②`/home/trae/whisper-phase0/ds_s2` 501 条（4 噪声 × 5 SNR × 2 种子 + 9 段纯噪） |
| 统计 | 按句配对（同一 WAV）算 CER 差与 2×SE 区间；CE 逐字汇总 |

两台机器不同进程各跑一遍，RSS/加载耗时是同口径的进程峰值。

### 1.2 汇总

| 集 | 权重 | CER(v1) | CER(v2) | SUB | DEL | INS | P50 ms | P95 ms | 空识别 | 峰值 RSS | 加载 | 模型 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 50 句 ×5 源 | int8 | 28.76% | 27.36% | 19.75% | 8.67% | 0.34% | 140 | 190 | 0 | 537.9 MB | 1.08 s | 239.2 MB |
| 50 句 ×5 源 | fp32 | 28.78% | 27.44% | 19.66% | 8.76% | 0.36% | 140 | 183 | 0 | 1692.5 MB | 2.25 s | 937.6 MB |
| ds_s2（501） | int8 | 17.40% | 17.41% | 8.74% | 8.60% | 0.06% | 137 | 165 | 11 | 526.5 MB | 1.14 s | 239.2 MB |
| ds_s2（501） | fp32 | 17.01% | 17.04% | 8.42% | 8.55% | 0.04% | 141 | 169 | 12 | 1712.3 MB | 2.24 s | 937.6 MB |

### 1.3 分档（CER，int8 / fp32 / 差）

50 句集：

| 组 | int8 | fp32 | 差 |
|---|---|---|---|
| normal / clean（T1，★） | 6.15% | 6.29% | +0.14 pt |
| whisper / clean（干净气声） | 12.59% | 12.45% | −0.14 pt |
| whisper + 10 dB | 16.92% | 16.50% | −0.42 pt |
| whisper + 0 dB | 37.34% | 38.18% | +0.84 pt |
| whisper − 5 dB | 70.77% | 70.49% | −0.28 pt |

分类（v1）：人名地名 `24.24% / 24.41%`（+0.17 pt）、DSH `33.91% / 33.99%`、数字标点 `30.26% / 30.39%`、日常 `23.47% / 23.26%`。

ds_s2 气声源按 SNR 档（4 噪声平均）：

| SNR | int8 | fp32 | 差 |
|---|---|---|---|
| −5 dB | 66.72% | 66.57% | −0.15 pt |
| 0 dB | 50.15% | 50.60% | +0.45 pt |
| +5 dB | 25.00% | 23.49% | −1.51 pt |
| +10 dB | 11.30% | 10.54% | −0.76 pt |
| +20 dB | 3.77% | 3.31% | −0.46 pt |

单个噪声 × SNR 组最大差 3.01 pt（whisper/white +5 dB，n=12 句 ≈ 170 字），属小样本抖动；50 句集最大差 0.84 pt。

### 1.4 读法

- **量化方式决定了损失本来就小**：这份 int8 不是静态 QDQ，而是 `onnxruntime.quantization.quantize_dynamic(op_types_to_quantize=["MatMul"], weight_type=QUInt8)` —— **只量化 MatMul 的权重，激活在运行时动态反量化后仍按 fp32 算**（模型仓库 `export-onnx.py` 里的原话，还特别注明「QInt8 在 C++ onnxruntime 上结果错误，必须 QUInt8」）。气声的关键信息在低频调制与摩擦噪声，量化误差主要作用在权重上、且没有把激活压到 8 bit，所以细节没被抹掉——实测与之吻合。
- **抖动是双向的**：int8 拿下 `望京→王京` 这类专名更差（whisper clean 12.59%），fp32 却在 `这道菜有天嫌…` 上更差。逐句算 edits 变化，196/250、442/501 条完全一致，其余 ±1~3 个字，净差被抵消。
- **速度没变**：int8 的动态量化在 CPU 上主要收益是带宽，而 SenseVoice 短句是 compute-bound（70 层编码器、5 s 音频），所以 P95 两档持平。**换 fp32 的唯一代价是 3.1× 内存 / 3.9× 体积 / 2× 加载**，收益 0.4 pt 以内且只在一个集上显著。
- **对训练的意义**：0.5 pt 就是本仓库该设的「量化回归门槛」——微调后的新模型如果 int8 相对 fp32 掉超过 0.5 pt，说明权重对量化更敏感，要换静态 QDQ 或保留 fp32。

---

## 2. 训练可行性评估（不启动）

### 2.1 链路（每一步都有现成脚本，风险不在「能不能做」而在「对齐」）

| # | 环节 | 现成手段 | 关键风险 |
|---|---|---|---|
| 1 | 数据 → manifest | `sensevoice2jsonl`（`wav.scp / text / text_language / emo / event` 五列表；也可只给前两个，让模型预测 lang/emo/event 再人工复核） | 气声极易被判成 `<|Breath|>`，训练标签若混进 Breath，CTC 会在气声上学成「输出空」——必须固定 `<\|Speech\|>`、`<\|NEUTRAL\|>` |
| 2 | 微调 | 官方 `finetune.sh`：`torchrun` + `funasr-train-ds`，lr=2e-4、max_epoch=50、batch_type=token/batch_size=6000、每 2000 步验证+存盘、avg 最优 10 个、deepspeed 默认关；单卡 `CUDA_VISIBLE_DEVICES=0` | 训练只有 **CTC 一项 loss**（SenseVoiceSmall = SanM 70 层编码器 + CTC，无 AED），所以「LM 融合/标点」不会跟着变 |
| 3 | 导出 ONNX | 模型仓库 `export-onnx.py`：覆盖 `forward` 拼 4 个 query 帧（language/事件/文本规整），`torch.onnx.export` opset13，输入 `x / x_length / language / text_norm`，输出 `logits`；同脚本 `generate_tokens` 重生成 `tokens.txt` | `x` 必须是 **[-32768, 32767] 满量程**（metadata `normalize_samples=0`） |
| 4 | 写 metadata | `lfr_window_size/lfr_window_shift`（frontend_conf lfr_m/n = 7/6）、`neg_mean/inv_stddev`（来自 `am.mvn`）、`model_type=sense_voice_ctc`、`lang_*`、`with_itn/without_itn`、`vocab_size` | **最高危**：这几个 key 缺了模型照样能加载，但输出乱码；lfr 7/6 恰好是 sherpa 默认，会把问题掩盖到 lang id 上 |
| 5 | int8 | `quantize_dynamic(op_types_to_quantize=["MatMul"], weight_type=QUInt8)` | 必须 QUInt8；量化后按 §1 方法回归（本报告给了基线：≤0.5 pt） |
| 6 | sherpa-onnx | 目录内放 `model.int8.onnx` + `tokens.txt`，`from_sense_voice(model=…, tokens=…, use_itn=…, language=…)`；本项目锁 `sherpa-onnx==2.0.3` | 自家导出的模型要用**本项目 `audio.prepare` 的真实输出**做一致性回归，不能只喂干净 wav |

额外的、本仓库特有的风险：

- **增益分布错位**：产品链路把音频归一化到 `target_dbfs=-20`，而训练/导出按满量程假设。若训练数据不做随机增益增广（±10 dB），模型会对「-20 dBFS 的气声」不鲁棒。MVE 必须在训练侧加随机增益，评测侧固定用产品前处理。
- **cmvn 漂移**：若微调流程重算了 `am.mvn`，导出脚本仍读旧 mvn → 特征错位、CER 直接崩。导出前比对 `am.mvn` 的 sha256。
- **tokens 不同步**：只微调不扩词表时 `tokens.txt` 不变；一旦扩词表/重跑 sentencepiece，必须重新生成否则 token id 全错。
- **许可证**：SenseVoiceSmall 权重按 [FunASR Model Open Source License v1.1]，**可商用、可改、微调权重可私有**，但必须署名并保留 SenseVoiceSmall 名称；仓库代码 MIT，导出/量化依赖 onnx/onnxruntime（MIT/Apache-2.0）。第三方语料（如 AISHELL-1，Apache-2.0）**不含气声**，气声必须自采。

### 2.2 数据量估算

目标场景是 3–10 s 短句口述，同一说话人/同一麦。经验分档（真机气声）：

| 真机气声量 | 能做到什么 |
|---|---|
| <1 h | 只够 Adapter/LoRA 轻量适配，收益不稳（±5 pt），容易过拟合到某个房间/麦克风 |
| **3–5 h** | 单域（气声）适配的可行下限，**本仓库的目标区间** |
| 10–20 h | 全量微调比较稳，可跨麦/房间/说话人 |

增强：仓库已有 `tools/synth_whisper.py: whisperize()`（倒谱平滑保留包络、把谐波激励换成噪声），能把**正常朗读**批量转气声，实测 HNR −4~−7 dB、0 有声帧，与真实气声（≈−5 dB、0 有声帧）同一类纹理；但辅音过渡比真人干净（合成气声 CER 11–18%，真机 ≈50%）→ **只能当预训练/正则，不能替代真机**。

建议配比：

- 真机气声 3–5 h（≈2–3 万句）
- 同文本的正常朗读 3–5 h（配对，天然同说话人）
- `whisperize` 扩到 5–10 h（把正常朗读那半边气声化）
- 在线加噪：4 类噪声 × 5 SNR × 2 种子 = 40 组（`tools/build_snr_bench.py` 已有实现）+ babble/RIR 混响（10–20 条小 RIR 集）
- 组合后每 epoch 见 30–80 h 等效数据，主要作用是**防过拟合**，真正提升来自真机小时数
- hold-out：≥500 句（≥1 h）真机气声，**与现有 50 句调参集不重叠**（现有 50 句已被 S0–S3 反复用于选型）

现状缺口：仓库/容器里真机气声 = 0，`docs/真机气声采集规范.md` 的 50 句清单全部未勾选；现有气声音频都是 TTS + `whisperize` 合成（约 17 min）。这是训练的**第一硬门槛**。

### 2.3 算力与时间（量级估算，非实测）

| 资源 | 估算 | 依据 |
|---|---|---|
| 模型规模 | ≈234 M 参数 | fp32 ONNX 937.6 MB ÷ 4 B |
| GPU 显存 | 全量 12–24 GB；LoRA/冻主干 8–12 GB | batch_type=token / batch_size=6000 ≈ 60–80 条 5 s 句 |
| GPU 时间 | **3–10 GPU·h**（5 h 数据、10–20 epoch，单张 24 GB） | 每 epoch ≈ 45 步，每步 ≈ 400 s 音频；未含导出/评测 |
| CPU 训练 | 5 h 数据 1 epoch **10–25 h**，10 epoch 4–10 天 → **不可行** | 本机 5 核 Xeon；实测前向 P95 165–190 ms（≈5 s 音频，RTF≈0.04），反向+优化器按 3× 前向 FLOPs 且 PyTorch CPU 效率远低于 onnxruntime |
| 导出 + 量化 | 15–40 min（单机 CPU） | 938 MB 图导出 + 一遍动态量化 |
| 回归评测 | 两套集（250 + 501 条）各 ≈2–5 min（int8） | 本报告实测跑批时间 |

结论：**CPU 只用来导出/量化和评测，训练必须上 GPU**（单卡 24 GB 足够起步）。

### 2.4 必须先有的输入

1. **真机气声过渡集**：3–5 h 训练 + ≥500 句 hold-out（带文本、麦克风/房间/日期元数据），且 hold-out 与既有调参集不重叠。
2. **GPU**：≥1× 24 GB（LoRA 12–16 GB 可起步），CUDA 12.x + torch 2.x + `funasr` + `modelscope`。
3. **许可证**：已确认可商用（署名 + 保留模型名）；自有/第三方语料单独核对。
4. **冻结口径与门槛**：`phase0-v2` + `adaptive` + int8，量化回归门槛 **0.5 pt**（本报告实测最大 0.47 pt）。
5. **存储/带宽**：权重 0.24/0.94 GB，3–10 h 16 kHz wav ≈0.3–1 GB；HF 镜像单连接仅 ~0.8 MB/s，fp32 938 MB 需 **12 路并发 Range 下载 ≈3 min**（本报告实测，单连接要 1.5–2 h）。

---

## 3. 最小可行实验（MVE，本轮不启动）

按风险从低到高，两步走：

**A. 输入侧 Adapter（先做）**
在 fbank → LFR → CMVN 之后加一层残差式 channel-wise affine + 2 层小 Conv1D（<1 M 参数），冻结 70 层主干与 CTC 头（或只放开 CTC 最后两层的 lr）。导出时把 Adapter 拼在 `modified_forward` 之前，ONNX 图结构不变，metadata 照旧。
理由：显存 <8 GB、1–2 h 数据就能看出方向；风险是容量小，可能只修「频谱倾斜/动态范围压缩」这类系统偏差，对音素级混淆帮助有限。
风险：Adapter 必须训练/导出保持同一位置，否则训练-部署错位。

**B. LoRA（第二步）**
对 SanM 的 q/k/v/o 与 FFN 线性层注入 rank=8–16 的 LoRA，其余冻结，训练完把权重合并回原张量再按原脚本导出。
理由：容量比 Adapter 大，反向只走 LoRA 分支（3–6 GPU·h）。
风险：`train_ds.py` 不支持 peft，需自写训练循环（`torch.nn.CTCLoss` + 模型 logits），并显式对齐 4 个 query 帧、LFR/CMVN，否则导出的图与训练不一致。

**不做**「换更小的模型自训」：要重建 tokens/metadata/int8 整条兼容链路，成本高于收益。

MVE 步骤（1–2 天量级）：采 1–2 h 真机气声 → 一半训练/一半 hold-out → 训练 30–50 epoch → §2.1 导出+int8 → `tools/eval_protocol.py` 在冻结口径跑 hold-out + T1 + 纯噪 + 延迟 → 与本次 int8 基线对照。

### 验收标准

| 项 | 门槛 | 本轮 int8 基线 |
|---|---|---|
| 真机气声 hold-out CER | 相对基线 −15%（历史真机 ≈50% → ≤42.5%） | 容器无真机数据，待采集 |
| 人名地名分类 CER | 相对 −20% | 24.24% |
| T1 正常朗读 | 退化 ≤0.5 pt | 6.15% |
| 0 / −5 dB 档 | 不退化 >2 pt | 37.34% / 70.77%（50 句集） |
| 纯噪误出字 | 不得增加 | 裸 6/9、过产品门控 1/9 |
| 延迟 | int8 P95 ≤ 基线 +10% | 190 ms（50 句集）/ 165 ms（ds_s2） |
| 体积 / 内存 | int8 ≤290 MB、峰值 RSS ≤620 MB | 239.2 MB / 538 MB |
| 量化回归 | 新模型 int8 − fp32 ≤0.5 pt | 本报告方法直接复用 |
| 导出一致性 | sherpa-onnx 与 PyTorch 原生推理同批句 CER 差 ≤0.5 pt | — |
| 失败判据 | 连续 3 组超参在 hold-out 上相对提升 <3% → 停，转「S3 文本侧 + 声学热词偏置」路线 | — |

---

## 4. 真机待验证（容器里做不到的部分）

1. **真实气声的 int8 vs fp32**：容器里的气声是 TTS + `whisperize` 合成，辅音更干净、动态范围更小（合成气声 CER 11–18% vs 真机 ≈50%）。真实气声的量化损失**可能更大**，必须用 `docs/真机气声采集规范.md` 的 50 句真机录音重跑 §1。
2. **Windows + sherpa-onnx 2.0.3 的 fp32 路径**：本报告只在 Linux x86 验证；Windows 的 CPU provider / MLAS int8 内核行为可能不同，需在目标机跑同一命令。
3. **内存口径**：RSS 用的是 Linux `ru_maxrss`；Windows 上该接口不可用（脚本已标注「待真机补」），需用任务管理器或 psutil 复核 1.7 GB 峰值。
4. **训练链路整体未跑**：容器无 CUDA、无 FunASR 训练依赖，`finetune.sh` / `export-onnx.py` / 量化脚本**均未实际执行**；§2.3 的 GPU 小时是量级估算，不是实测。
5. **产品默认路径回归**：`sensevoice.py` 新增按 `compute_type` 选权重（`float32` → `model.onnx`），默认仍是 int8（行为不变）；真机需确认切换后 `doctor`/HUD/服务端一致，以及 Windows 上 fp32 是否也能正常加载。
6. **热键/注入/HUD**：本轮未触及，仍未在真机验证（Linux 容器无 PortAudio/pynput）。

---

## 5. 改动清单（只留工作区）

| 文件 | 改动 | 是否影响识别结果 |
|---|---|---|
| `whispertype/sensevoice.py` | 新增 `MODEL_FILES` / `model_file(cfg)`：按 `compute_type` 选 `model.int8.onnx` 或 `model.onnx`；`ensure_model` 按需下载对应权重（239 MB / 938 MB）；`load()` 走 `model_file`，日志打印实际文件名 | 默认 `int8` 时完全不变 |
| `tools/eval_protocol.py` | `model_fingerprint` 改为按 `compute_type` 取指纹（原来硬编码 int8 路径）；报告标题显示实际 compute_type | 评测侧，不影响识别 |
| `baseline/results_s4/{bench50,ds_s2}_{int8,fp32}.{json,md}` | 四份评测产物（含模型 sha256、RSS、逐句明细） | — |

未改动：`audio.py` / `vad.py` / `textproc.py` / `inject.py` / `hotkey.py` / `app.py` / `server.py`、任何模型权重、任何训练脚本。
单测：`pytest tests/ -q` → **62 passed, 1 skipped**（与 S3 一致）。

---

## 6. 复现

```bash
# 1) fp32 权重（同仓库同一次导出，938 MB；单连接 ~0.8 MB/s，建议并发 Range）
#    下载到 ~/.whispertype/models/sensevoice/model.onnx
curl -sL -r "0-78134764" -o part.0 \
  "https://hf-mirror.com/csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17/resolve/main/model.onnx"

# 2) 50 句 × 5 源（repeat 3）
python tools/eval_protocol.py \
  --wav-dir normal=/home/trae/whisper-baseline/bench-local-normal \
  --wav-dir whisper=/home/trae/whisper-baseline/bench-local-whisper \
  --wav-dir snr+10=/home/trae/whisper-baseline/bench-local-whisper-snr+10 \
  --wav-dir snr+0=/home/trae/whisper-baseline/bench-local-whisper-snr+0 \
  --wav-dir snr-5=/home/trae/whisper-baseline/bench-local-whisper-snr-5 \
  --vad-modes adaptive --compute-type int8 --repeat 3 \
  --json-out baseline/results_s4/bench50_int8.json --md-out baseline/results_s4/bench50_int8.md
# 同一条命令把 --compute-type 换成 float32 即 fp32 侧

# 3) 低 SNR / 纯噪集（501 条，repeat 1）
python tools/eval_protocol.py --manifest /home/trae/whisper-phase0/ds_s2/manifest.jsonl \
  --vad-modes adaptive --compute-type int8 --repeat 1 \
  --json-out baseline/results_s4/ds_s2_int8.json --md-out baseline/results_s4/ds_s2_int8.md
```

口径备忘：`--compute-type` 现在真的会切换权重文件（`model.onnx` / `model.int8.onnx`），指纹里带 sha256，可直接核对两档是不是同一版权重导出的。
