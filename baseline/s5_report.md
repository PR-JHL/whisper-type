# S5 交付报告：拒识、置信度与低置信交互

日期 2026-12-26 · 协议 `phase0-v1`（主看 `phase0-v2` 归一化）· 引擎 SenseVoiceSmall int8（sherpa-onnx 2.0.3，CPU）
范围：**不改模型权重、不做训练**。给 SenseVoice 补一层「可计算的置信度代理」，加低置信交互（候选/一键重说），并在 `eval_protocol` 里补 AUC / 错误上屏率 / 拒识率 / 重说成功率 / 二遍触发率指标。
未手动 commit / push，改动只留工作区。

## 0. 结论

1. **SenseVoice 真的没有后验可用**：`avg_logprob` 恒 0、sherpa-onnx 的 `ys_log_probs` 是空数组（int8/fp32 两档都是），
   所以置信度只能代理。代理用 6 个可计算量 + 1 个一致度校准，**不做拟合**（权重固定，只调一个阈值）。
2. **纯代理（~1 ms）够用但不惊艳**：AUC(不可用句) **0.81–0.84**、AUC(任意错) 0.75–0.79 —— 达到 AUC ≥0.75，
   但在「门控之后仍然残留的流畅错句」上几乎拦不住（错误上屏 −0%）。
3. **加一次自一致解码（同模型加速 1.06× 再解一遍，+136–164 ms）后质变**：
   AUC(不可用句) **0.93–0.97**，错误上屏 **20→5（−75%，ds_s2）**、**29→21（−28%，50 句集）**，
   正确句保留 **100%**，静音/纯噪上屏 **0**。这是本轮推荐默认（`conf_self=True`）。
4. **双引擎（whisper tiny）不如自一致**：AUC 0.85–0.86、P50 346 ms / P95 1525 ms、还要多一个模型 → 只作为可选实验保留。
5. **低置信交互**：不上屏、给 2–3 个候选（原文 / 同音纠错 / 去重），HUD 数字键 1/2/3 上屏、Esc 丢弃重说；
   服务端返回 `rejected` + `candidates`，DSH 侧拿不到脏文本。**纯噪/静音**在 VAD 门控就被拦（上屏 0/9、0/0）。
6. **二遍触发接口**：`confidence.second_pass()`，实测触发率 **4.5%（ds_s2）/ 1.2%（50 句集）**，都在 <5% 预算内。
7. 未达项如实标注：50 句集的「错误上屏 −50%」只做到 **−28%**（残留错句是干净/正常朗读档的流畅错句），
   重说成功率 50 句集 **43%（完全正确）/ 54%（可用，CER ≤10%）** 未达 80%（代理口径偏悲观，见 §4.3）。

## 1. 置信度代理（`whispertype/confidence.py`）

### 1.1 能算的量

| 特征 | 含义 | 为什么有用 |
|---|---|---|
| `speech` | 说话帧占比（能量 > 噪声底 + margin） | 整段没活动帧 → 多半是幻觉 |
| `rep` | 2-gram 重复占比 + 单字最长连续 | 噪声下常出 `谁三三七二三五五的三五` 这种复读 |
| `gap` | 相邻字时间差 P95 / 时长 | 丢句/漏字时中间会出现大空档 |
| `short` | 极短音频（<1 s）却出 1–3 字 | 纯噪「我/谢/哎」的典型形态 |
| `digit` | 数字/中文数字占比 | 胡说时数字堆叠（`二三三五`） |
| `emo` | SenseVoice 的 emotion 标签 | 气声/噪声常被判成 `EMO_UNKNOWN`/`HAPPY` |
| `snr` | `vad.estimate_snr_db`（95–20 分位） | 直接的信噪比线索 |
| `silent_ratio`（诊断项，**不进分**） | 字落在静默帧上的比例 | 跨噪声类型不稳定（babble 会被当成有语音），只记录 |

权重固定、不拟合：`rep 2 / short 2 / speech 1.5 / gap 1.5 / digit 1 / emo 0.5 / snr 0.5`，
加权平均后得到 `confidence ∈ [0,1]`。改成几何均值/调和均值/软最小都试过，AUC 一样，取最简单的均值。
`parts` 里逐项分数会跟着 JSON 一起输出，便于定位「为什么这句被拒」。

### 1.2 自一致校准（推荐档，`conf_self=True`）

`confidence.self_pass(x, speed=1.06)` 把音频整体加速 1.06× 再解一遍，`agree = 1 - CER(两遍文本)`，
`confidence = 0.5*代理 + 0.5*agree`。

为什么有效：错字/整词替换在速度扰动下最先翻车——实测不可用句的第二遍一致度均值只有 0.51–0.66，
正确句能到 0.83–0.93（一致度自身 AUC 0.93–0.96）。代价是**多一次解码**（P50 136–138 ms / P95 164–182 ms）。

### 1.3 信号对比（同一批句、label = CER ≥20%）

| 信号 | ds_s2 tuning | ds_s2 holdout | 50 句集 | 额外开销 |
|---|---|---|---|---|
| 代理（文本+音频特征） | 0.843 | 0.829 | 0.816 | **~1 ms** |
| 代理 + 自一致（1.06×） | **0.936** | **0.963** | **0.930** | +136–164 ms，无新模型 |
| 代理 + 双引擎（whisper tiny） | 0.858 | 0.847 | — | +346/1145 ms（P50/P95）+ 一个模型 |

> 表里是离线探针（同一批 wav、同一识别结果）上的 AUC，用来选信号；§3 是 `eval_protocol` 里
> 走产品路径（VAD 门控 → 置信度）的端到端数字，两者会差几个点（分母里混了被门控拦下的句子）。

## 2. 低置信策略

| 场景 | 行为 |
|---|---|
| 置信度 ≥ 阈值 | 照旧直接注入（`type_text`） |
| 置信度 < 阈值 | **不注入**；HUD 显示候选（1. 原文 / 2. 同音纠错 / 3. 去重版），数字键 1/2/3 选一个上屏，Esc 丢弃重说 |
| 无 HUD（控制台模式） | 打印候选 + 提示「确认后自己复制」，不自动上屏 |
| 服务端 `/transcribe` | `rejected=true`、`text=""`、`candidates=[...]`、`needs_second_pass` |
| 纯噪/静音 | S2 的 VAD 门控先拦（`speech_ratio < 0.06`/无语音 → `reason=no_speech`），实测上屏 **0** |

候选**不猜内容**：S3 已经证明低 SNR 下的整词替换靠文本修不回来，与其把猜的句子写进文档，不如让用户一键重说。

## 3. A/B：`eval_protocol` 端到端（VAD `adaptive` + 产品门控 + 置信度）

两套集都开 `--confidence rule --conf-self`，阈值由 dev 子集自动选（约束：正确保留 ≥90%、T1 保留 ≥98%、纯噪上屏 0）：

| 集 | 阈值 | AUC(全部) | AUC(≥20%) | 错误上屏（无 → 有） | 相对 | 正确保留 | 拒识率 | 静音上屏 | 触发率 | 触发召回 |
|---|---|---|---|---|---|---|---|---|---|---|
| ds_s2（501 条） | 0.89 | 89.26% | **97.06%** | 20 → **5** | **−75%** | 100% | 6.0% | **0/9** | 4.5% | 20% |
| 50 句 ×5 源（250 条） | 0.90 | 87.80% | **92.56%** | 29 → **21** | −28% | 100% | 6.2% | **0/0** | 1.2% | 3% |

分 SNR 档（ds_s2，`adaptive`）：

| SNR 档 | 句数 | 拒识率 | 不可用句上屏率 |
|---|---|---|---|
| −5 dB | 96 | 67% | 4%（2/46） |
| +0 dB | 96 | 77% | 0%（0/31） |
| +5 dB | 96 | 74% | 0%（0/21） |
| +10 dB | 96 | 19% | 27%（3/11） |
| +20 dB | 96 | 0% | 0%（0/0） |
| clean | 12 | 0% | 0%（0/0） |

**读法**：拒识集中在 −5/+0/+5 dB（77%/74%/67%），+10 dB 只剩 19%，+20 dB 与 clean 档完全不动 ——
这正是「T1 不退化」的来源：正常朗读与干净气管都不受影响，CER 也一个数都没变（置信度只决定上不上屏）。

50 句集只有 −28% 的原因：这 250 条里低 SNR 档（+0/−5 dB）**早就被 VAD 门控整段拦掉**了（门控后错误上屏本来就只有 29/113），
残留的 21 句是不可用句里最难的「干净/正常朗读档的流畅错句」（`麻烦你转告张伟 → 麻烦你转头成为会一开头` 这类），
单凭可计算量分不出来。若按「无门控裸模型」口径算，50 句集从 113 降到 21（**−81%**），ds_s2 从 109 降到 5（**−95%**）。

### 3.1 开销

| 项 | 数值 |
|---|---|
| 代理本身 | P95 **1.0–1.1 ms**（含逐帧能量、2-gram、时间戳对齐） |
| 自一致第二遍解码 | P50 136–138 ms / P95 164–182 ms |
| 端到端 P95 | ds_s2 161 → **≈325 ms**；50 句集 182 → **≈364 ms**（首遍 + 自一致） |
| 内存 | 无新增模型（自一致复用同一个 SenseVoice） |

## 4. 验收对照

| 验收项 | 目标 | 实测 | 判定 |
|---|---|---|---|
| AUC（对/错） | ≥0.75 | ds_s2 0.893（≥20% 错句 0.971）/ 50 句集 0.878（0.926） | ✓ |
| 错误上屏率 | −50% | ds_s2 **−75%**；50 句集 **−28%**（无门控口径 −81%） | 部分达成 |
| 重说成功率 | ≥80% | ds_s2 **84%**；50 句集 43%（完全正确）/ **54%（可用，CER ≤10%）** | 部分达成（见 4.3） |
| 静音/纯噪幻觉 | 0 | **0/9、0/0**（门控 + 置信度双重保证） | ✓ |
| T1 不退化 | — | 正确保留 100%，CER 与 S4 完全一致（27.36%／17.41%）；T1 拒识率：ds_s2 clean/+20 dB 0%，50 句集 clean 5%（5 句全是错句） | ✓ |
| 二遍触发率 | <5% | 4.5%（ds_s2）/ 1.2%（50 句集） | ✓（ds_s2 贴线） |

### 4.3 关于重说成功率的口径
容器里没法真的让人重说，代理是「同一句的**干净气声录音**再识别一遍」：

- ds_s2：被拒识 227 句 → 227 句被接受、190 句完全正确（**84%**），重录后 CER 中位 0。
- 50 句集：被拒识 114 句 → 107 接受、49 完全正确（43%）、62 可用（54%）；重录后 CER 中位 5.9%。
  低是因为这批被拒的句子本来是 −5/+0 dB，而「干净气声」录音自身 CER 就有 12.6%，
  再叠上自一致一致度对短句更敏感（错一个字，一致度就掉到 0.9 以下，容易被再拒一次）。
  真机换成真实重录（用户会主动放慢、靠近麦克风）才有意义，这一项必须真机复核。

## 5. 热词二遍触发接口（给 S3 的 Paraformer-zh 方案）

```python
from whispertype import confidence

conf = confidence.analyze(x, sr, text, timestamps=res.timestamps, emotion=res.emotion)
trigger = confidence.second_pass(conf, cfg)      # None 或 {"confidence", "threshold", "reasons"}
```

- 阈值 `cfg.conf_trigger`（默认 0.42）比拒识阈值更低：只有最可疑的一小撮才值得付二遍的解码成本。
- 实测触发率 **4.5%（ds_s2）/ 1.2%（50 句集）**，满足 <5%；同时能覆盖 20%/3% 的不可用句
  （其余不可用句走「拒识 → 候选/重说」，不需要二遍）。
- 产品侧已经把这个信号透出来：`app.State.needs_second_pass`、服务端 `needs_second_pass` 字段，
  接 S3 的 Paraformer 时只需在 `second_pass()` 为真时跑一遍 `hotwords_file` 重打分，再把它当第 2 个候选。
- 成本估算：触发率 4.5% × 二遍 ≈185 ms ≈ 平均 **+8 ms/句**，不影响 P95（P95 由首遍 + 自一致决定）。

## 6. 改动清单（只留工作区）

| 文件 | 改动 | 是否影响识别结果 |
|---|---|---|
| `whispertype/confidence.py` | 新增：8 个可计算特征的代理打分 + `self_pass`/`agreement`/`blend` + `should_reject`/`second_pass`/`candidates` | 不改文本，只决定上不上屏 |
| `whispertype/asr.py` | `ASRResult` 增加 `tokens/timestamps/emotion/event/detected_language` | 否（whisper 路径留空） |
| `whispertype/sensevoice.py` | 把逐字时间戳、emotion、event、lang 透出 | 否 |
| `whispertype/app.py` | 识别后算置信度；低置信不上屏→候选/重说；`choose()`/`respeak()`；`State` 增 `confidence/candidates/needs_second_pass`；HUD 候选区 + 1/2/3/Esc 绑定；控制台打印候选 | 是（低置信时不再自动注入） |
| `whispertype/server.py` | 返回 `confidence/confidence_parts/self_agree/rejected/reason/candidates/needs_second_pass`；低置信时 `text=""`；自一致与 app 同路径 | 是（低置信不再回灌文本） |
| `whispertype/cli.py` | `run --no-conf/--conf-threshold/--no-conf-self/--conf-dual`；`transcribe` 打印分数与二遍触发；`doctor` 打印置信度配置 | 否 |
| `whispertype/config.py` | `conf_enable/conf_threshold=0.80/conf_trigger=0.42/conf_candidates/conf_self=True/conf_self_speed=1.06/conf_dual/conf_dual_band` | 是（默认开启低置信拦阻） |
| `tools/eval_protocol.py` | `--confidence rule|off`、`--conf-threshold`、`--conf-trigger`、`--conf-self`、`--respeak-dir`；§13 置信度/拒识/分 SNR/重说/阈值曲线；`gate_pass` 与产品门控对齐（加 `speech_ratio ≥ 0.06`） | 评测侧 |
| `tests/test_confidence.py` | 11 条：空文本、正常句、纯噪单字、重复/数字、超短音频、无时间戳、关闭开关、阈值单调、候选、blend、耗时预算 | — |

评测产物：`baseline/results_s5/ds_s2_conf.{json,md}`、`baseline/results_s5/bench50_conf.{json,md}`。
单测：`pytest tests/` → **73 passed, 1 skipped**（S3 时 62+1，新增 11 条）。

## 7. 推荐配置与回退

```bash
# 默认（推荐）：低置信不上屏 + 自一致校准
python -m whispertype config set conf_enable true      # 默认
python -m whispertype config set conf_threshold 0.80   # 0~1，越小越宽松
python -m whispertype config set conf_self true        # 默认；关掉就是 -164 ms / 明显变笨
python -m whispertype config set conf_trigger 0.42     # 热词二遍触发

# 嫌慢（CPU 弱/老机器）：关自一致，只留 ~1 ms 的代理
python -m whispertype config set conf_self false

# 完全回退到 S4 行为（低置信也直接上屏）
python -m whispertype config set conf_enable false
```

- 阈值经验值来自本轮 dev 子集（ds_s2 的 pink/white 噪声档）自动搜索：**0.88–0.90**；
  配置默认给 **0.80**（更保守一点，误拒更少），真机重标定后再收紧。
- `conf_dual` 默认关；打开会额外加载 whisper tiny 并每句多 0.3–1.5 s，实测不如自一致，不建议。

## 8. 真机待验证

1. **阈值重标定**：容器里的气声是 TTS + `whisperize` 合成，真实气声的低频更弱、动态更小，
   分数分布会不同；建议按 `docs/真机气声采集规范.md` 采 50–100 句重跑 §3，把 `conf_threshold` 定在真实分布上。
2. **HUD 交互**：数字键 1/2/3、Esc 绑定在 Windows 上需要窗口焦点（tkinter 顶层窗口抢焦点），
   `app.py`/`hotkey.py` 的焦点行为只能在真机验证；控制台模式目前不自动上屏，体验也需真机确认。
3. **注入路径**：`choose()`/`respeak()` 走 `inject.type_text`，仍需真机确认「低置信时不注入、选中后立即注入」。
4. **自一致耗时**：容器 5 核实测 P95 164–182 ms；Windows 目标机 CPU 上会随核数变化，
   低端本可能要 `conf_self=false`。
5. **服务端**：`server.py` 已返回新字段并做了低置信置空，DSH 插件（独立仓库）需要真机对齐字段语义。
6. **重说成功率**：本轮用「同句干净气声」当代理，真机必须换成真实重录再测。

## 9. 复现

```bash
# ds_s2（501 条，含 4 噪声 × 5 SNR × 2 种子 + 纯噪；≈6 min）
python tools/eval_protocol.py --manifest /home/trae/whisper-phase0/ds_s2/manifest.jsonl \
  --vad-modes adaptive --confidence rule --conf-self --repeat 1 \
  --respeak-dir /home/trae/whisper-baseline/bench-local-whisper \
  --json-out baseline/results_s5/ds_s2_conf.json --md-out baseline/results_s5/ds_s2_conf.md

# 50 句 × 5 源（≈4 min）
python tools/eval_protocol.py \
  --wav-dir normal=/home/trae/whisper-baseline/bench-local-normal \
  --wav-dir whisper=/home/trae/whisper-baseline/bench-local-whisper \
  --wav-dir snr+10=/home/trae/whisper-baseline/bench-local-whisper-snr+10 \
  --wav-dir snr+0=/home/trae/whisper-baseline/bench-local-whisper-snr+0 \
  --wav-dir snr-5=/home/trae/whisper-baseline/bench-local-whisper-snr-5 \
  --vad-modes adaptive --confidence rule --conf-self --repeat 1 \
  --respeak-dir /home/trae/whisper-baseline/bench-local-whisper \
  --json-out baseline/results_s5/bench50_conf.json --md-out baseline/results_s5/bench50_conf.md

# 只看代理（不开自一致）
python tools/eval_protocol.py ... --confidence rule        # 去掉 --conf-self

# 单测
pytest tests/ -q   # 73 passed, 1 skipped
```
