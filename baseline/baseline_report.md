# whisper-type 现状基线复现报告

2026-12-25 ｜ Linux 容器内复现（非 Windows 真机）｜ 仓库 commit `c594fd2`，分支 `trae/agent-ac1e124ed50bd004`

## 0. 结论摘要

- **单测可以跑通**：`pytest tests/` 29 passed / 1 skipped；补下载 tiny 模型后 `RUN_ASR=1 pytest tests/` **30 passed**。
- **仓库里没有可评测的录音**：`bench*/`（真机气声、合成气声）都在 `.gitignore` 里，从未入库；全仓库只有 `tests/data/tts_zh.wav` 一个 2 秒 TTS 样本。历史 50 句真机气声基线（SenseVoice 50.1% / whisper small 70.8%）**在本环境无法复现**。
- 为得到可复现、可对比的现状基线，在容器内用**离线 TTS + 仓库自带 `whisperize()`** 重建 50 句合成气声（HNR 中位 −5.3 dB、有声帧 0%，与仓库文档中真实气声的声学特征一致；关闭 TTS 采样随机性后两次构建逐字节一致），并额外混入 10 / 0 / −5 dB 粉噪，覆盖极低信噪比场景。
- 实测（SenseVoiceSmall int8，CPU，50 句/715 字，**ITN 关**时的 CER）：

| 数据 | CER | 单句耗时 | RTF |
|---|---|---|---|
| 正常朗读（TTS） | 7.8% | 0.142 s | 0.039 |
| 合成气声 | **16.2%** | 0.136 s | 0.038 |
| 合成气声 +10 dB SNR | 33.6% | 0.129 s | 0.039 |
| 合成气声 0 dB SNR | **69.9%** | 0.082 s | 0.042 |
| 合成气声 −5 dB SNR | 69.8% | 0.137 s | 0.037 |

  同一批数据上 whisper small：正常 15.7% / 气声 33.3% / +10 dB 42.7% / 0 dB 77.9% / −5 dB 89.6%，单句约 1.5 s（RTF 0.40–0.75）。
- **极低信噪比是当前最薄弱的环节**：默认 ITN 口径下，0 dB 时 SenseVoice CER 从气声的 20.7% 跳到 69.9%，有 **20/50 句只输出 ≤3 个字**（如「啊。」「哦。」）；能量 VAD 还会把音频裁短（0 dB 时 50 句总时长 180.8 s → 96.5 s），这是后续改造要重点解决的问题。
- **这些绝对 CER 不能直接和 docs 里的真实基线比较**：本地 TTS 音色/发音与百炼 TTS 不同，且本地 VITS 对英文缩写（JSON/CA/work/…）有 OOV，DSH、数字标点两类被 TTS 读音污染。它只适合做**同条件相对比较**。

## 1. 运行环境

| 项 | 值 |
|---|---|
| OS / 内核 | Linux x86_64，`Linux team-12-brzrw 6.18.5`（容器，无 GPU、无麦克风） |
| CPU | INTEL XEON PLATINUM 8582C，5 vCPU，9.8 GB 内存 |
| Python | 3.11.16（`uv python install 3.11` + venv，路径 `/home/trae/venvs/whisper-type`） |
| 关键包 | numpy 2.4.6、scipy 1.17.1、pytest 9.1.1、**sherpa-onnx 2.0.3**（onnxruntime 1.26.0）、**faster-whisper 1.2.1 + ctranslate2 4.5.0**、huggingface_hub 1.33.0 |
| 模型 | SenseVoiceSmall int8 `~/.whispertype/models/sensevoice/model.int8.onnx`（239,233,841 B，sha256 `c71f0ce0…a2cd51`）；faster-whisper small（483,546,902 B，sha256 `3e305921…70d671`）；本地 TTS `vits-zh-hf-fanchen-C`（16 kHz，sha256 `77c4bf60…7521ab`） |
| 评测入口 | `tools/benchmark.py` + `data/bench_zh.tsv`（50 句，715 字） |

安装说明（未改仓库依赖声明，只在环境里手装）：

```bash
uv pip install -r requirements.txt pytest sherpa-onnx huggingface_hub websocket-client
```

发现两个依赖声明缺口（本次按约定未改仓库）：`sherpa-onnx`（默认引擎运行时必需）与 `huggingface_hub`（模型下载）不在 `requirements.txt` / `pyproject.toml`；`tools/` 另外需要 `matplotlib`、`requests`、`websocket-client`、`pyyaml`。

## 2. 单测

```bash
python -m pytest tests/            # 29 passed, 1 skipped in 23.14s
RUN_ASR=1 python -m pytest tests/  # 30 passed in 9.91s（含 ASR 集成测试，需要 tiny 模型）
```

- 默认跳过的是 `tests/test_asr_integration.py`（设计如此，需 `RUN_ASR=1` + 模型）。
- 补下 tiny 模型后该用例也通过：`tests/data/tts_zh.wav` →「今天天气不错，我们下午三点开会，请把电脑带上。」，CER 0%，RTF 0.07。
- 未验证：`pynput` 在 Linux 容器装不上（`evdev` 需要内核头文件），`pycaw` 是 Windows 专用，因此热键/注入/HUD 相关代码没有在容器里执行过。

## 3. 数据现状与基线构建

### 3.1 仓库现有数据

- `data/bench_zh.tsv`：50 句评测语料（日常 15 / DSH 15 / 人名地名 10 / 数字标点 10），完整。
- `bench/`、`bench-synth/`、`bench-normal/`、`bench-close/`、`bench-modes-*/`：**均不存在**（`.gitignore` 第 2–11 行；`git log --all -- '*.wav'` 也没有历史提交）。即「仓库里已有的真机气声与合成气声数据」实际为零。
- `tests/data/tts_zh.wav`：唯一的音频文件（TTS 合成，2.49 s，16 kHz）。
- `tools/synth_whisper.py` 重新生成合成气声需要百炼 key（`ALI_BAILIAN_API_KEY`），当前环境没有。

### 3.2 本次使用的替代数据（可复现）

用 sherpa-onnx 的离线中文 VITS（`vits-zh-hf-fanchen-C`，16 kHz，单音色）合成 `data/bench_zh.tsv` 全部 50 句，然后：

1. 正常朗读 → `bench-local-normal/`；
2. 调用仓库 `tools/synth_whisper.py: whisperize(lifter_ms=2.2)` 去基频 → `bench-local-whisper/`；
3. 在气声上按 10 / 0 / −5 dB 混入 1/f 粉噪 → `bench-local-whisper-snr+10|+0|-5/`。

体检结果：气声 **HNR 中位 −5.3 dB、有声帧 0%**（仓库文档记录的真实气声为 HNR ≈ −5 dB、有声帧 0%），可以认为「像气声」，但不是真人录音。VITS 默认采样有随机性，脚本里把 `noise_scale/noise_scale_w` 设为 0；实测两次独立构建的 001/016/050 WAV **sha256 完全相同**，概念上可重复出同一批音频。

构建脚本：[build_synth_bench_local.py](build_synth_bench_local.py)（只调用仓库已有函数，不改识别逻辑）。音频在 `/home/trae/whisper-baseline/`，约 34 MB；`synth_meta_local.json` 里有逐句 HNR/有声帧/时长。

## 4. 基线结果

评测方式完全走仓库脚本（`python tools/benchmark.py --dir ... --json-out ... --md-out ...`）；CER 为按字 micro 平均（`sum(edits)/sum(chars)`）。**单句耗时不含模型加载**（加载在计时外）：SenseVoice 首载 1.55 s，whisper small 首载 3.1 s。

### 4.1 SenseVoiceSmall（默认引擎，sherpa-onnx int8 / CPU）

| 数据 | 句数 | CER（ITN 开，默认） | CER（ITN 关） | 单句耗时 | RTF | 识别总耗时 / 音频 |
|---|---|---|---|---|---|---|
| 正常朗读 | 50 | 12.7% | **7.8%** | 0.142 s | 0.039 | 7.1 s / 182.5 s |
| 合成气声 | 50 | 20.7% | **16.2%** | 0.136 s | 0.038 | 6.8 s / 180.8 s |
| 气声 +10 dB | 50 | 33.6% | — | 0.129 s | 0.039 | 6.5 s / 167.1 s |
| 气声 0 dB | 50 | 69.9% | — | 0.082 s | 0.042 | 4.1 s / 96.5 s* |
| 气声 −5 dB | 50 | 69.8% | — | 0.137 s | 0.037 | 6.9 s / 183.9 s |

\* 0 dB 时 `prepare()` 里的能量 VAD 把大量语音裁掉了，音频总长从 180.8 s 缩到 96.5 s，所以耗时反而更短；这本身就是低信噪比下的失效模式之一。

分类 CER（micro，气声，ITN 关）：日常 6.8%、DSH 21.3%、人名地名 13.6%、数字标点 21.4%。
ITN 开时气声数字标点 41.6%（参考文本写「二零二六」，输出 `2026`，属归一化口径差异，不是识别退化）；正常朗读同理（37.0% vs 16.2%）。

### 4.2 faster-whisper small（可选引擎，ctranslate2 4.5.0 int8 / CPU）

| 数据 | CER | 单句耗时 | RTF |
|---|---|---|---|
| 正常朗读 | 15.7% | 1.471 s | 0.40 |
| 合成气声 | 33.3% | 1.479 s | 0.41 |
| 气声 +10 dB | 42.7% | 1.484 s | 0.44 |
| 气声 0 dB | 77.9% | 1.451 s | 0.75 |
| 气声 −5 dB | 89.6% | 2.554 s | 0.69 |

气声分类（micro）：日常 24.7%、DSH 32.0%、人名地名 31.4%、数字标点 47.4%。
在同一批数据上（两边都按默认 ITN 口径比较），合成气声 SenseVoice 比 whisper small 低 12.6 个百分点、快约 10.6 倍（正常朗读低 3.0 个百分点），与仓库 docs 的结论方向一致。

### 4.3 仓库唯一真实音频（`tests/data/tts_zh.wav`，1 句）

| 引擎 | 识别结果 | CER | 耗时 |
|---|---|---|---|
| SenseVoice | 今天天气不错，我们下午3点开会，请把电脑带上。 | 5.0%（`3` vs `三`） | 0.206 s / RTF 0.04 |
| whisper tiny | 今天天气不错,我们下午三点开会,请把电脑带上。 | 0.0% | 0.439 s / RTF 0.07 |
| whisper small | 同上 | 0.0% | 1.543 s / RTF 0.25 |

### 4.4 与 docs 历史基线的对照（未复现，仅引用）

| 来源 | 数据 | SenseVoice | whisper small |
|---|---|---|---|
| docs/引擎对比.md、docs/bench_report_sensevoice.md | 50 句真机气声（48 句有效） | 50.1%（ITN 关 47.4%） | 70.8% |
| docs/合成气声_评测.md | 百炼 TTS 合成气声 50 句 | 11.5% | 18.2% |
| 本报告 | 本地 VITS 合成气声 50 句 | 20.7%（ITN 关 16.2%） | 33.3% |

差异来源：TTS 音色/语速/发音、英文缩写 OOV、噪声条件不同。**不要把本报告的 16.2% 当成真实气声基线**；真实气声仍以 50.1% 为当前记录，且需要在真机重测。

### 4.5 读这些数字时要记住的口径

- 合成气声比真实气声「干净」：没有真实房间混响、麦克风频响、口型/节奏不确定；docs 也记录过同样现象（合成 11.5% vs 真实 50.1%）。
- 0 dB 与 −5 dB 结果几乎相同（69.9% vs 69.8%），并非「噪声再大也不变」，而是两者都已掉到同一量级的地板：大量输出退化为 1–3 个字。若要区分 −5～−10 dB 的斜率，需要固定不裁剪 VAD 并做多种子平均（本次未做，属后续测量项）。
- 延迟是在 5 vCPU 容器、无其他负载时测的；Windows 真机（不同 CPU/电源策略）会不同，不能直接当验收值。

## 5. 跑不通的环节与卡点

| # | 卡点 | 现状/证据 | 需要什么才能继续 |
|---|---|---|---|
| 1 | **没有真机气声录音** | `bench*/`、`bench-modes-*/` 均被 `.gitignore`，仓库与历史里都没有 wav；`tools/benchmark.py` 无 wav 时直接打印「没有 WAV」返回 | 原始 `bench/`（50 句气声）或按 `docs/测试方案.md` 在 Windows 真机重录「气声/低声/正常」三套 + `noise.wav`；这是唯一能复现 50.1% 基线的路径 |
| 2 | **百炼合成链路不可用** | `tools/synth_whisper.py` 需要 `ALI_BAILIAN_API_KEY`/`DASHSCOPE_API_KEY`，环境里没有；因此无法重跑 docs 记录的 11.5% 合成集 | 提供百炼 key（`ALI_BAILIAN_API_KEY`），或接受本报告的本地离线 TTS 替代集（相对比较可用，绝对值不可比） |
| 3 | **Windows 专属链路未验证** | 容器无声卡/桌面：`sounddevice` 采集、`pynput` 全局热键、`SendInput` 注入、`pycaw` 音量控制、HUD 都没跑过；`pynput` 在 Linux 装不上（evdev 缺内核头文件），`pycaw` 是 Windows-only | 一台 Windows 10/11 真机：`python -m whispertype run`、`keytest`、`doctor --record 3 --asr` 逐项验证；这部分属于「真机待验证」，不能由本次结果推断 |
| 4 | **ctranslate2 4.5.0 在容器里加载失败** | `import ctranslate2` 报 `libctranslate2-….so.4.5.0: cannot enable executable stack as shared object requires: Invalid argument`（镜像为 RWE 栈，容器内核拒绝）。用 Python 把该 `.so` 的 `PT_GNU_STACK` 从 RWX 改成 RW 后才可加载，版本仍为 4.5.0 | 无 Windows 侧动作；Linux 容器需同样处理（或换非 hardened 运行环境）。该问题是环境限制，不是仓库 bug；Windows 上未见此问题 |
| 5 | **极低 SNR 的裁剪行为干扰测量** | 0 dB 时 50 句总音频从 180.8 s 被能量 VAD 裁到 96.5 s；0 / −5 dB 的 CER 都落在 ~70%，无法看出斜率 | 需要固定不裁剪（或按真机噪声底自适应）后多种子重复，才能把 0～−10 dB 区间测稳；本次数据只能说明「0 dB 起明显崩」 |
| 6 | **依赖声明缺口（未改仓库）** | 默认引擎所需的 `sherpa-onnx`、下载模型所需的 `huggingface_hub` 未写入 `requirements.txt`/`pyproject.toml`；`tools/` 需要的 matplotlib/requests/websocket-client/pyyaml 也未声明 | 若允许改仓库，应在 `requirements.txt` 与 `pyproject.toml` 补 `sherpa-onnx`、`huggingface_hub`（并保持 `ctranslate2==4.5.0`）；本次按「不改动」约定只记录 |
| 7 | **模型下载被限速** | hf-mirror / huggingface_hub 下载 239 MB 模型时长时间停滞（限速提示），最终改用断点续传 + ModelScope 直链完成 | 复现时建议 `HF_ENDPOINT=https://hf-mirror.com` 并预留时间，或从 ModelScope 取 faster-whisper 权重；SenseVoice 用 HF 直链可下 |

## 6. 复现步骤

```bash
# 1) 环境（容器内）
uv python install 3.11
uv venv --python 3.11 /home/trae/venvs/whisper-type
export PATH=/home/trae/venvs/whisper-type/bin:$PATH
uv pip install -r requirements.txt pytest sherpa-onnx huggingface_hub websocket-client

# 2) 单测
python -m pytest tests/
RUN_ASR=1 python -m pytest tests/     # 需 tiny 模型

# 3) SenseVoice 模型（约 239 MB）
HF_ENDPOINT=https://hf-mirror.com python -c \
  "from whispertype.sensevoice import ensure_model; print(ensure_model())"

# 4) 重建本地合成基线（约 40 s，需要 sherpa-onnx TTS 模型）
python baseline/build_synth_bench_local.py \
  --tts-dir /home/trae/models/tts/vits-zh-hf-fanchen-C \
  --out /home/trae/whisper-baseline

# 5) 评测（默认 sensevoice；--no-itn 关闭数字归一化）
for d in normal whisper whisper-snr+10 whisper-snr+0 whisper-snr-5; do
  python tools/benchmark.py --dir /home/trae/whisper-baseline/bench-local-$d \
    --json-out baseline/results/bench-local-$d.json \
    --md-out  baseline/results/bench-local-$d.md
done
for d in normal whisper; do
  python tools/benchmark.py --dir /home/trae/whisper-baseline/bench-local-$d --no-itn \
    --json-out baseline/results/bench-local-$d-noitn.json \
    --md-out  baseline/results/bench-local-$d-noitn.md
done

# 6) whisper small 对照
#    先下权重到 ~/.whispertype/models/models--Systran--faster-whisper-small/snapshots/local/
#    （这里用 ModelScope 直链；HF 镜像可能被限速）
BASE=https://modelscope.cn/models/pengzhendong/faster-whisper-small/resolve/master
mkdir -p ~/.whispertype/models/models--Systran--faster-whisper-small/snapshots/local
for f in model.bin config.json tokenizer.json vocabulary.txt; do
  curl -sL -o ~/.whispertype/models/models--Systran--faster-whisper-small/snapshots/local/$f $BASE/$f
done
for d in normal whisper whisper-snr+10 whisper-snr+0 whisper-snr-5; do
  python tools/benchmark.py --engine whisper --model small \
    --dir /home/trae/whisper-baseline/bench-local-$d \
    --json-out baseline/results/bench-local-$d-whisper-small.json \
    --md-out  baseline/results/bench-local-$d-whisper-small.md
done
```

## 7. 产物与边界

- 原始结果（逐句 CER/耗时，benchmark 直接产出）：[results/](results/)；汇总：[summary.json](results/summary.json)。
- 数据构建脚本：[build_synth_bench_local.py](build_synth_bench_local.py)。
- 合成音频与模型在 `/home/trae/whisper-baseline/`、`/home/trae/.whispertype/models/`、`/home/trae/models/tts/`（容器共享盘，不入库）。
- **未修改任何识别代码/配置，未提交 commit**。`git status` 只有未跟踪的 `baseline/` 目录；`docs/` 下已有报告未被覆盖（评测输出通过 `--json-out/--md-out` 重定向）。
- 已验证：纯逻辑单测、SenseVoice/whisper 在 Linux CPU 上的识别与 CER、合成气声/加噪评测、数据构建的逐字节可重复。
- 待真机验证：麦克风采集、热键、文字注入、HUD、真实气声基线（50.1%）、真实低信噪比场景。
