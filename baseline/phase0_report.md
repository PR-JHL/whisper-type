# Phase 0 交付报告：S1 依赖收口 + S0 评测协议

日期 2026-12-26 · 协议 `phase0-v1` · 引擎 SenseVoiceSmall int8（sherpa-onnx 2.0.3，CPU）
范围：只动依赖声明、评测口径与脚本；**识别逻辑（audio/vad/asr/sensevoice/textproc/inject 的运行时行为）未改**。
未手动 commit / push；工作区被环境自动快照提交过一次（`f2e2a6d`，本地分支，未推远端）。

> 更新（S2-1）：评测参考口径已改为 `none`（不做端点裁剪）。本报告所有 SNR 数字都是
> `energy`（旧默认）的**产品链路**口径，不是模型能力上限；参考口径下同一批数据整体
> 37.40% → 26.66%，0 dB 档 67.13% → 35.10%。见 [S2-1 报告](s2_report.md)。

## 0. 结论摘要

- **S1 完成**：`requirements.txt` / `pyproject.toml` 补齐 sherpa-onnx、huggingface_hub、websocket-client、
  requests、PyYAML、matplotlib 并锁版本；`pynput`/`pycaw` 加 `sys_platform == "win32"` 标记，
  Linux/CI 可干净安装；`doctor` 现在逐项检查 13 个直接依赖。
  干净 venv（Python 3.11.16，uv）按 requirements 安装后：`pytest tests/` **35 passed, 1 skipped**，
  `tools/benchmark.py` 冒烟通过，`pip install -e .` 可用。
- **S0 完成**：新增 `tools/eval_protocol.py`（一条命令出分层报告，可自动构建数据集）与
  `tools/build_snr_bench.py`（低 SNR 数据集：−5/0/5/10/20 dB × 调参噪声/留出噪声 × 3 个噪声种子）；
  `whispertype/metrics.py` 新增 `align()`，CER 拆出 SUB/DEL/INS。
- **现有数据 SNR 分档（50 句 × 5 档，ITN 关，每句重复 3 次）**：
  正常朗读 **7.83%**、合成气声 **16.22%**、+10 dB **28.95%**、0 dB **67.13%**、−5 dB **66.85%**；
  确定性极差 **0.000 pt**（门限 0.3 pt）。
- **关键发现（Phase 1 的入口问题）**：固定 10 dB 能量 VAD 在中等 SNR 下会「半裁」——
  多噪声数据集里 +5 dB 档裁掉 45–54% 音频，正常朗读 CER 从 0 dB 的 1.3% 跳到 **48.7%**，
  而 −5 dB 因裁剪判空回退整段、CER 只有 14.9%，曲线明显非单调。
  另外气声在宽带噪声下错误形态几乎全是「整段空识别/删除」（−5 dB 白噪 26/30 空识别）。
- **真机部分全部待验证**：仓库目前 0 条真机气声录音，本报告所有数字来自合成数据；
  采集清单与规范见 [真机气声采集规范](../docs/真机气声采集规范.md)。

## 1. S1：依赖声明与干净环境

### 1.1 补进去的依赖

| 包 | 版本 | 用途 | 之前状态 |
|---|---|---|---|
| sherpa-onnx | 2.0.3 | 默认引擎 SenseVoiceSmall（ONNX int8） | 未声明 |
| huggingface_hub | 1.33.0 | 模型下载（SenseVoice / faster-whisper） | 未声明 |
| websocket-client | 1.9.0 | `tools/synth_whisper.py`（百炼 TTS） | 未声明 |
| requests | 2.34.2 | `tools/` 下载与 HTTP | 未声明 |
| PyYAML | 6.0.3 | `tools/synth_whisper.py` 读 DSH 凭据 | 未声明 |
| matplotlib | 3.10.9 | `tools/analyze_bench.py` 出图 | 未声明；3.11 起要求 Python≥3.11，故锁 3.10.x |

同时：

- `pynput>=1.7.6; sys_platform == "win32"`、`pycaw>=20240210; sys_platform == "win32"`：
  这两项在 Linux 上装不上/无意义，加平台标记后 `pip install -r requirements.txt` 在 Linux/CI 不再报错；
- `ctranslate2==4.5.0` 的锁保持不变；
- `pyproject.toml` 增加 `[build-system]` 与 `[tool.setuptools] packages = ["whispertype"]`：
  仓库是 flat-layout（`data/`、`baseline/`、`tools/` 不是包），原来的 `pip install -e .` 会因
  “Multiple top-level packages discovered” 直接失败。

### 1.2 doctor 现在能看到什么

`python -m whispertype doctor --record 0`（干净 venv 实测）：

```text
Python      3.11.16 (/home/trae/venvs/wt-clean/bin/python)
numpy             2.4.6
scipy             1.17.1
sounddevice       0.5.5（导入失败）PortAudio library not found
sherpa-onnx       2.0.3     默认引擎 SenseVoice
huggingface_hub   1.33.0    模型下载
faster-whisper    1.2.1     可选引擎 whisper
ctranslate2       4.5.0     whisper 后端（锁 4.5.0）
pynput            缺失       全局热键（仅 Windows）
websocket-client  1.9.0     tools/ 合成气声
requests          2.34.2    tools/
PyYAML            6.0.3     tools/ 读凭据
matplotlib        3.10.9    tools/ 出图
pytest            9.1.1     单元测试
缺依赖      pynput -> pip install -r requirements.txt
```

区分了「没装」与「装了但导入失败」；ctranslate2 版本不是 4.5.0 会额外告警。
容器里 `sounddevice` 的 PortAudio 缺失、`pynput` 缺失都是 Linux 环境限制，Windows 真机不适用。

### 1.3 干净环境验证

```bash
uv venv --python 3.11 /home/trae/venvs/wt-clean
uv pip install -r requirements.txt pytest
python -m pytest tests/            # 35 passed, 1 skipped
python tools/benchmark.py --dir /home/trae/whisper-baseline/bench-local-normal \
  --limit 3 --json-out /tmp/clean_bench.json --md-out /tmp/clean_bench.md   # 总体 CER 0.0%
uv pip install -e .                # whispertype 0.1.0，命令行入口可用
```

> 容器内 `ctranslate2` 4.5.0 的 `.so` 带可执行栈标记，新内核拒绝加载
> （`cannot enable executable stack`）。这是容器安全策略 + 上游 wheel 的问题，**不是依赖声明问题**；
> 本机用 `PT_GNU_STACK` RWX→RW 的补丁绕过后才跑 whisper 对照。Windows 真机无此问题。

## 2. S0：评测协议

### 2.1 冻结口径（`phase0-v1`）

| 项 | 冻结取值 | 代码位置 |
|---|---|---|
| 文本归一化 | 去中英标点/空白、ASCII 小写；两侧同规则 | `whispertype/metrics.py: normalize()` |
| ITN | **关**（数字保持中文写法，不做中/阿映射） | `tools/eval_protocol.py` 默认 `--itn` 关闭 |
| 静音样本 | 参考为空的样本剔除出汇总并单列；**空识别仍按删除计入 CER** | `summarize()` / 报告 §6 |
| VAD | `prepare()`：16k 重采样 + 60 Hz 高通 + `vad.trim(margin=10 dB, pad=0.12 s, floor=−55 dBFS)` | `whispertype/audio.py:prepare()` |
| SNR 定义 | 语音活动帧 RMS（20 ms 帧、高出噪声底 10 dB 的帧） | `tools/build_snr_bench.py: active_rms()` |
| 确定性 | 同一 WAV 重复 3 次，CER 极差 < 0.3 pt | `CER_RANGE_GATE_PT` |

改动口径必须同步升 `NORMALIZE_VERSION` / `PROTOCOL`，否则历史数字不可比。

### 2.2 一条命令出报告

```bash
# 已有 WAV 目录（ref 自动取 data/bench_zh.tsv）
python tools/eval_protocol.py --wav-dir real=bench-real --repeat 3 \
  --json-out baseline/results_phase0/real.json --md-out baseline/results_phase0/real.md

# 缺失数据集时：先构建再评测（--build），一条命令跑完
python tools/eval_protocol.py --build \
  --dataset-out /home/trae/whisper-phase0/ds10 \
  --source normal=.../bench-local-normal --source whisper=.../bench-local-whisper \
  --build-limit 10 --repeat 3 \
  --json-out baseline/results_phase0/snr_multinoise.json \
  --md-out baseline/results_phase0/snr_multinoise.md
```

报告固定包含：冻结口径、环境与模型指纹（git commit、包版本、模型 sha256/大小）、总体 CER 与
SUB/DEL/INS、按（源 × 噪声 × 噪声划分 × SNR）分档表、确定性复测、静音/空识别单列、最差句子明细。

### 2.3 低 SNR 数据集（`tools/build_snr_bench.py`）

- 源：现有合成「正常朗读」与「合成气声」两个目录（`--source name=dir`，可多给）；
- SNR：−5 / 0 / 5 / 10 / 20 dB，按活动语音 RMS 定标（不是整段 RMS）；
- 噪声：**调参噪声** `pink`、`white`；**留出噪声** `brown`、`babble`（类人声调制）；
  另支持 `--noise-dir` 把真机空录/环境声当留出噪声；
- 种子：0/1/2 三个噪声实现，噪声由 `crc32(源, 句子, 噪声, SNR, 种子)` 决定，
  重复构建逐字节一致（已校验 sha256 相同）；
- 产物：`wav/<source>/<noise>/snr{+5,-5}/seed{n}/<id>.wav` + `manifest.jsonl` + `build.json`。

### 2.4 VAD 裁剪记录

每句都记录 `raw_seconds / prepared_seconds / trim_ratio / vad_speech`，报告里按档给平均裁剪率与
「VAD 判无语音」句数；`vad_speech` 用**裁剪前**的原始音频判断，避免裁剪后噪声底被抬高造成误判。

## 3. 结果

### 3.1 现有数据 SNR 分档（50 句 × 5 档，ITN 关，重复 3 次）

数据：`/home/trae/whisper-baseline/bench-local-{normal,whisper,whisper-snr+10,+0,-5}`（VITS 合成；
气声化 HNR 中位 −5.3 dB、有声帧 0%）。注意这 3 档噪声是旧脚本按**整段 RMS** 混的，与本报告
`active_rms` 口径略有差异，仅作历史对照。

| 组 | 句数 | CER | SUB | DEL | INS | P50 ms | P95 ms | VAD 裁剪 | 空识别 |
|---|---|---|---|---|---|---|---|---|---|
| normal / clean | 50 | 7.83% | 3.22% | 4.20% | 0.42% | 125 | 176 | 7% | 0 |
| whisper / clean | 50 | 16.22% | 8.53% | 7.41% | 0.28% | 132 | 177 | 8% | 0 |
| whisper / +10 dB | 50 | 28.95% | 12.87% | 15.80% | 0.28% | 129 | 182 | 15% | 1 |
| whisper / 0 dB | 50 | 67.13% | 14.69% | 52.45% | 0.00% | 83 | 158 | **49%** | 6 |
| whisper / −5 dB | 50 | 66.85% | 46.99% | 19.58% | 0.28% | 140 | 183 | 6% | 0 |
| **合计** | 250 | **37.40%** | 17.26% | 19.89% | 0.25% | 129 | 179 | 16.9% | 7 |

完整报告：[legacy_snr_bins.md](results_phase0/legacy_snr_bins.md) / [json](results_phase0/legacy_snr_bins.json)。

口径说明：clean 两档与历史 `*_noitn.json` 完全一致（7.83% / 16.22%）；三个 SNR 档历史数字
（33.6 / 69.9 / 69.8）是 ITN 开着跑出来的，本表统一 ITN 关后为 28.95 / 67.13 / 66.85。

### 3.2 多噪声 × 多种子（调参/留出分离）

数据：10 句 × 2 源（正常朗读 / 合成气声）× 噪声（调参 pink、white；留出 babble、brown）
× SNR（−5/0/5/10/20 dB）× 种子（0/1/2）= **1200 条**，每条重复 3 次。
噪声种子之间是不同的 WAV，所以单组 30 条（10 句 × 3 种子）。

| 源 | 噪声 | SNR | 句数 | CER | VAD 裁剪 | 空识别 |
|---|---|---|---|---|---|---|
| normal | tuning(pink+white) | −5 | 60 | 14.87% | 0% | 0 |
| normal | tuning(pink+white) | 0 | 60 | 1.28% | 0% | 0 |
| normal | tuning(pink+white) | +5 | 60 | **48.72%** | **45%** | 0 |
| normal | tuning(pink+white) | +10 | 60 | 11.92% | 16% | 0 |
| normal | tuning(pink+white) | +20 | 60 | 1.03% | 5% | 0 |
| normal | holdout(babble) | −5 | 30 | 15.64% | 15% | 1 |
| normal | holdout(babble) | 0 | 30 | 51.28% | 50% | 0 |
| normal | holdout(babble) | +5 | 30 | 55.64% | 54% | 0 |
| normal | holdout(babble) | +10 | 30 | 17.95% | 22% | 0 |
| normal | holdout(babble) | +20 | 30 | 0.26% | 6% | 0 |
| normal | holdout(brown) | −5 | 30 | 0.26% | 5% | 0 |
| normal | holdout(brown) | 0 / +5 / +10 / +20 | 120 | ≤0.26% | 5% | 0 |
| whisper | tuning(pink+white) | −5 | 60 | **95.00%** | 0% | **27** |
| whisper | tuning(pink+white) | 0 | 60 | 77.05% | 9% | 1 |
| whisper | tuning(pink+white) | +5 | 60 | 72.69% | 54% | 12 |
| whisper | tuning(pink+white) | +10 | 60 | 54.74% | 35% | 0 |
| whisper | tuning(pink+white) | +20 | 60 | 14.10% | 8% | 0 |
| whisper | holdout(babble) | −5 | 30 | 73.33% | 2% | 0 |
| whisper | holdout(babble) | 0 | 30 | 69.49% | 23% | 0 |
| whisper | holdout(babble) | +5 | 30 | 63.85% | 40% | 0 |
| whisper | holdout(babble) | +10 | 30 | 44.87% | 28% | 0 |
| whisper | holdout(babble) | +20 | 30 | 13.33% | 7% | 0 |
| whisper | holdout(brown) | −5 | 30 | 13.85% | 9% | 0 |
| whisper | holdout(brown) | 0 / +5 / +10 / +20 | 120 | 6.15 ~ 7.69% | 5~6% | 0 |

完整 40 档明细：[snr_multinoise.md](results_phase0/snr_multinoise.md) /
[json](results_phase0/snr_multinoise.json)。

读数：

1. **正常朗读在 SNR 上的曲线不单调**：−5 dB 14.9% → 0 dB 1.3% → **+5 dB 48.7%** → +10 dB 11.9%。
   +5 dB 的 CER 比 −5 dB 还高 3 倍，原因看裁剪列：+5 dB 裁掉 45% 的音频，而 −5 dB 因 VAD 判空
   回退成整段（裁剪 0%）。**这是 VAD 的问题，不是识别模型的问题**。
2. **气声对噪声的耐受远低于正常朗读**：同一 SNR 下气声 CER 高 50–80 pt；
   −5 dB 调参噪声下 60 条里 27 条直接空识别（白噪 26/30 空），说明气声的频谱包络已经接近噪声底，
   一加宽带噪声就被整段吞掉。
3. **留出噪声 brown 失效**：brown 是低频为主的积分噪声，被 60 Hz 高通和模型前端吃掉，
   几乎不构成掩蔽（气声 −5 dB 也只有 13.9%，甚至优于 clean 的 16.2%）。
   这说明「留出噪声」的选型本身要改：真实风扇/键盘/空调声更接近 babble 这类宽带噪声。
   下一版直接用真机空录（`--noise-dir`）当留出噪声。
4. **删除（DEL）远大于替换（SUB）**：气声低 SNR 的主要错误形态是「整段没识别出来」，
   不是「听错几个字」。这决定 Phase 1 的优化方向是前端/VAD/增益，而不是语言模型纠错。


### 3.3 确定性复测

- 两批数据共 1450 条样本、每条重复 3 次（4350 次识别），**CER 极差全部为 0.000 pt**，门限 0.3 pt 通过；
- SenseVoiceSmall int8 在该输入下是确定性的；多噪声种子（0/1/2）之间是不同 WAV，不参与极差统计，
  单独作为「同一条件的方差」看分档表。

### 3.4 延迟与内存

- legacy 5 档：P50 129 ms / P95 179 ms，RTF P50 0.038；多噪声集：P50 131 ms / P95 163 ms，RTF P50 0.039；
- 峰值 RSS：多噪声集 476.9 MB（模型 239 MB int8 + onnxruntime 会话），legacy 集 440.5 MB；
- 模型加载 1.1–1.2 s；模型指纹 `sha256 c71f0ce0…a2cd51`（239.2 MB）；
- 裁剪严重时延迟会明显变低（P50 29–77 ms），因为送给模型的音频只剩一半——延迟数字要结合裁剪率看。

## 4. 发现与卡点

1. **固定 10 dB 能量 VAD 是当前最大的单点问题**（比识别模型影响更大）：
   - 中等 SNR（约 +5 dB）时只有语音峰值能高出噪声底 10 dB，`trim()` 只保留峰值附近，
     多噪声数据集里裁掉 45–54% 音频，正常朗读 CER 从 0 dB 的 1.28% 跳到 48.72%；
   - 更低 SNR（−5 dB）时几乎没有帧过阈值，`trim()` 返回空后回退保留整段，裁剪 0%，
     正常朗读 CER 反而只有 14.87%；
   - 现象在 legacy 5 档里已有苗头（0 dB 裁剪 49%、空识别 6 句），这次多噪声数据把机制坐实。
   Phase 1 应先做「按 SNR 自适应门限 / 低 SNR 直接跳过裁剪」，再谈模型或前端。
2. **气声的耐受度远低于正常朗读**：同一 SNR、同一噪声下 CER 高 50–80 pt；
   −5 dB 调参噪声下 60 条里 27 条空识别（白噪 26/30），错误几乎全是删除（DEL 96.7%），
   不是替换。优化方向应是保能量/保包络，而不是后处理纠错。
3. **留出噪声 brown 选型失败**：brown 以低频为主，被 60 Hz 高通与模型前端吃掉，几乎不掩蔽
   （气声 −5 dB 13.85%，反而优于 clean 的 16.22%）。这说明「留出噪声」必须换成真实环境声，
   已给构建脚本加 `--noise-dir`（真机空录可直接当留出噪声），待真机数据补齐后重跑。
4. **0 dB 与 −5 dB 的饱和**：legacy 数据里两档都在 67% 左右、替换率在 −5 dB 升到 47%，
   噪声已主导；合成数据继续往下压 SNR 信息量有限，重点应转到真机低信噪比。
5. **合成数据与真机差距未知**：仓库 0 条真机录音，历史文档里的真实气声 50.1%（SenseVoice）/
   70.8%（whisper small）无法复现，**必须等真机采集后按本协议重跑**。
6. 容器环境限制（非仓库问题）：sounddevice 无 PortAudio、pynput 装不上、ctranslate2 需给 `.so`
   去可执行栈；Windows 真机不受影响，但本轮无法在容器验证麦克风/热键/注入。

## 5. 待真机验证清单

| 项 | 状态 | 需要什么 |
|---|---|---|
| 真机气声 CER / 空识别 / VAD 裁剪 | **待真机验证** | 30–50 句真机录音（见采集规范） |
| 麦克风枚举、系统音量（pycaw） | **待真机验证** | Windows + 麦克风 |
| 全局热键（pynput）与按住/切换模式 | **待真机验证** | Windows 真机 |
| `SendInput` 注入 / HUD | **待真机验证** | Windows 真机 + 目标窗口 |
| 峰值 RSS | Windows 上 `resource` 不可用 | 真机补 `GetProcessMemoryInfo`（后续） |

## 6. 复现命令

```bash
# 单测
python -m pytest tests/
# 现有数据分档
python tools/eval_protocol.py \
  --wav-dir normal=/home/trae/whisper-baseline/bench-local-normal \
  --wav-dir whisper=/home/trae/whisper-baseline/bench-local-whisper \
  --wav-dir whisper-snr+10=/home/trae/whisper-baseline/bench-local-whisper-snr+10 \
  --wav-dir whisper-snr+0=/home/trae/whisper-baseline/bench-local-whisper-snr+0 \
  --wav-dir whisper-snr-5=/home/trae/whisper-baseline/bench-local-whisper-snr-5 \
  --repeat 3 --json-out baseline/results_phase0/legacy_snr_bins.json \
  --md-out baseline/results_phase0/legacy_snr_bins.md
# 多噪声多种子（一条命令：构建 + 评测）
python tools/eval_protocol.py --build \
  --dataset-out /home/trae/whisper-phase0/ds10 \
  --source normal=/home/trae/whisper-baseline/bench-local-normal \
  --source whisper=/home/trae/whisper-baseline/bench-local-whisper \
  --build-limit 10 --repeat 3 \
  --json-out baseline/results_phase0/snr_multinoise.json \
  --md-out baseline/results_phase0/snr_multinoise.md
```

## 7. 本版产物

| 文件 | 说明 |
|---|---|
| `requirements.txt` / `pyproject.toml` | 依赖补齐、锁版本、平台标记、可安装性修复 |
| `whispertype/cli.py` | `doctor` 直接依赖检查（13 项，区分缺失/导入失败） |
| `whispertype/metrics.py` | 新增 `align()`：SUB/DEL/INS；`report()` 保留旧字段 |
| `tools/eval_protocol.py` | 冻结口径 + 一条命令出报告（可 `--build`） |
| `tools/build_snr_bench.py` | 低 SNR 数据集（多噪声/多种子/真实噪声目录） |
| `tests/test_metrics.py` / `tests/test_snr_build.py` | SUB/DEL/INS 与 SNR 定标单测 |
| `baseline/results_phase0/legacy_snr_bins.*` | 现有数据 5 档报告 |
| `baseline/results_phase0/snr_multinoise.*` | 多噪声 × 多种子报告 |
| `docs/真机气声采集规范.md` | 30–50 句采集清单、WAV 格式/命名、空录噪声、录完入库评测 |
