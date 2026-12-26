# S3 交付报告：热词/术语偏置与文本侧优化

日期 2026-12-26 · 协议 `phase0-v1`（新增 v2 归一化口径）· 引擎 SenseVoiceSmall int8（sherpa-onnx，CPU）
范围：只做**文本侧**（同音纠错 + 个人词库 + 归一化口径 + LLM 护栏）；**模型权重、训练、注入/热键均未动**。
未手动 commit / push；环境自动快照（本地分支，未推远端）。

## 0. 结论

- **同音纠错有效但要分清错误类型**：干净气声下人名地名 `8.5% → 3.4%`（相对 −60%），
  词表召回 `71.3% → 90.6%`；但对 0/−5 dB 的**整词丢失/胡说**（`李娜→大`、`郑爽→双的方向`）
  文本侧无解——这类只有声学侧热词偏置能救（见 §6）。
- **通用集零退化**：DSH 36.7%、日常 26.7%、数字标点 33.1%，三个变体完全一致（0.00 pt）。
- **开销可忽略**：单句纠错 P95 **0.20 ms（exact）/ 0.32 ms（fuzzy）**，端到端 P95 不变（185 ms）。
- **写法差是独立的一笔错**：换成 v2 归一化口径后同一批识别结果 CER 从 **31.71% → 30.35%**，
  即 1.36 pt 是「三点 vs 3点 / 百分之五十 vs 50%」这类写法差，不是模型错。
- **验收**：词表召回 ≥90% ✓（90.1/90.6，压线）、通用退化 ≤1 pt ✓（0.00 pt）、P95 ≤100 ms ✓（+0.3 ms）；
  人名地名「50%→≤25%」**部分达成**：可复现的干净气声档 −60% 达标，含噪汇总 27.3%→25.0%（绝对压线、
  相对 −8.4% 未达），历史 50% 基线来自真机真实气声，容器无法复现 → 待真机验证。
- **推荐默认**：`text_fix="exact"`（只改精确同音，零通用退化）、个人词库放 `~/.whispertype/lexicon.json`、
  评测主口径用 `phase0-v2`；`fuzzy` 默认不开（本次多 0.5 pt 召回、−0.1 pt CER，噪声下会误伤）。
  LLM 后处理维持默认关闭，护栏默认开启。

## 1. 改动清单（只留工作区）

| 文件 | 改动 | 是否影响识别结果 |
|---|---|---|
| `whispertype/lexicon.py` | 新增：个人词表（JSON/TXT）+ 拼音同音/近音纠错 + 别名 + 等长替换，`pypinyin` 离线转写 | 仅开启且词库非空时 |
| `whispertype/textproc.py` | `apply_text_fix(text, cfg)`：`off`/`exact`/`fuzzy` 三档 | 同上 |
| `whispertype/metrics.py` | 新增 `phase0-v2` 归一化：NFKC、中文数字→阿拉伯、`百分之X→X%`、摄氏度、小数点保护；`normalize/cer/align/report` 支持 `version` | 只改评测口径 |
| `whispertype/llm.py` | 新增 `guard()`：只许同音替换、字数变动受限；`strict`（低信噪比）要求拼音完全一致；`correct(..., strict=)` | 仅 LLM 开启时 |
| `whispertype/vad.py` | 新增 `estimate_snr_db()`（95 分位 − 20 分位），给 LLM 护栏判「是否噪声环境」 | 否 |
| `whispertype/config.py` | `text_fix="exact"`、`lexicon_path=""`、`llm_guard=True` | 产品默认开启 exact（词库为空=恒等） |
| `whispertype/app.py` / `server.py` / `cli.py` | 识别后 `apply_text_fix`；LLM 低信噪比走 strict；CLI 加 `--text-fix`/`--lexicon-path`；doctor 显示词库状态 | 是（开启时） |
| `tools/eval_protocol.py` | 新增 `--text-fixes`/`--lexicon`/`--vocab`；分类 CER、词表召回、文本侧耗时；v1/v2 双口径；文本变体复用同一份识别结果 | 评测侧 |
| `tools/build_term_bench.py` | 新增：100 词评测集构建（离线 VITS TTS + 气声化） | 数据侧 |
| `data/term_bench_zh.tsv`、`data/term_bench_vocab.txt` | 100 词（人名 40 / 地名 30 / 术语 30），每句 1 个目标词 | 数据侧 |
| `data/lexicon_bench.json`、`data/lexicon_term_bench.json`、`data/bench_zh_vocab.txt` | 评测用词库与词表 | 数据侧 |
| `tests/test_lexicon.py` | 15 条（同音/近音/别名/误伤/延迟预算/装载/v2 归一化/LLM 护栏） | — |
| `requirements.txt` | 新增 `pypinyin==0.55.0`（纯 Python、离线、MIT） | — |

评测产物：`baseline/results_s3/bench50.{json,md}`（50 句 4 源）、`baseline/results_s3/term100.{json,md}`（100 词）。

## 2. 做法

1. **同音纠错**：识别结果与词表都转「无声调音节序列」（`lazy_pinyin`，逐字对齐），
   在滑动窗口上用音节相似度匹配，命中阈值才**等长替换**（不增删字符）。
   - `exact`（默认）：音节完全一致，如 `王方→王芳`、`王京→望京`、`孙月→孙悦`；
   - `fuzzy`：声母/韵母落在易混集合（n/l、zh/z、c/ch、s/sh、f/h、an/ang、in/ing…）才放宽，
     如 `你那→李娜`、`吴雷→吴磊`；
   - `aliases`：词表里显式写历史错法，命中即换（最精确）。
2. **个人词库**：JSON（`word/weight/aliases`）或 TXT（每行一词）；默认 `~/.whispertype/lexicon.json`；
   词库为空 → 恒等返回，零成本。
3. **归一化 v2**：两侧都做 NFKC + 中文数字→阿拉伯 + `百分之X→X%` + `摄氏度→℃` + 小数点保护，
   解决产品开 ITN（`3点/50%/12.5`）与参考写中文（`三点/百分之五十/十二点五`）的写法差。
4. **LLM 护栏**：`llm.guard()` 拒绝「字数变化超限」「拼音层面改动过多」；`strict=True`（估计 SNR ≤10 dB）
   只接受**同音**替换，杜绝把漏字补成幻觉。LLM 仍默认关闭。

## 3. A/B：50 句通用 + 人名地名（4 源 = 正常朗读 / 气声 / 气声+0 dB / 气声−5 dB）

数据：`data/bench_zh.tsv` 50 句 × 4 源 = 200 条；VAD `adaptive`（产品默认）；每条重复 3 次（确定性 0.00 pt）；
词库 25 条（人名地名 + 相关常用词），词表 19 个专名。

| 变体 | CER(v1) | CER(v2) | 人名地名 | DSH | 日常 | 数字标点 | 词表召回 | P95 | 文本 P95 |
|---|---|---|---|---|---|---|---|---|---|
| `off` | 31.71% | 30.35% | 27.3% | 36.7% | 26.7% | 33.1% | 52.6% | 185 ms | 0 ms |
| `exact` | 31.43% | 30.07% | 25.6% | 36.7% | 26.7% | 33.1% | 60.5% | 185 ms | **0.20 ms** |
| `fuzzy` | **31.33%** | **29.97%** | **25.0%** | 36.7% | 26.7% | 33.1% | **63.2%** | 185 ms | 0.32 ms |

人名地名按源拆开（CER）：

| 源 | off | exact | fuzzy |
|---|---|---|---|
| 正常朗读 | 0.8% | 0.8% | 0.8% |
| 干净气声 | 8.5% | 5.1% | **3.4%** |
| 气声 +0 dB | 28.8% | 27.1% | 27.1% |
| 气声 −5 dB | 71.2% | 69.5% | 68.6% |

**读法**：干净气声里错的是同音字，纠错能修掉 60%；0/−5 dB 里错的是整词替换甚至丢句
（`麻烦你转告张伟 → 麻烦你转头成为会一开头`），文本侧只能是「猜」——所以那两档几乎没有收益，
也不该靠调阈值硬修。

## 4. A/B：100 词表（人名 40 / 地名 30 / 术语 30，离线 TTS 合成 + 气声化）

每条重复 1 次（识别是确定性的，S3 只比文本侧），200 条：

| 变体 | CER | 词表召回 | 人名 | 地名 | 术语 | 干净气声 CER | 文本 P95 |
|---|---|---|---|---|---|---|---|
| `off` | 7.88% | 71.3%（144/202） | 14.8% | 3.1% | 3.4% | 15.06% | 0 ms |
| `exact` | 6.02% | **90.1%**（182/202） | 11.8% | 3.0% | 1.6% | 11.90% | 0.28 ms |
| `fuzzy` | 5.98% | **90.6%**（183/202） | 11.8% | 3.0% | 1.6% | 11.84% | 0.88 ms |

- 词表召回 71.3% → **90.1/90.6%**，达到 ≥90% 的验收线（压线）。
- 未命中的 20 个词基本都是气声被整段听错（`张伟→成为`、`李娜→里达`），不是同音字；
  `fuzzy` 只多救回 1 个，说明**阈值再放宽的边际收益很低、误伤风险上升**。
- 该集是 TTS 合成气声，比真机气声干净（正常朗读档 CER 0.71%），存在**天花板效应**，
  只能证明「同音错字能修」，不能替代真机数据。

## 5. 验收对照

| 验收项 | 目标 | 实测 | 判定 |
|---|---|---|---|
| 人名地名 CER | 50% → ≤25% | 可复现的干净气声：8.5% → **3.4%**（−60%）；含噪汇总：27.3% → **25.0%**（−8.4%，绝对压线）；历史 50% 基线来自真机真实气声，容器无法复现 | 部分达成（待真机） |
| 词表召回 | ≥90% | **90.1%**（exact）/ 90.6%（fuzzy） | ✓（压线） |
| 通用集退化 | ≤1 pt | **0.00 pt**（DSH/日常/数字标点逐项不变） | ✓ |
| P95 增量 | ≤100 ms | **+0.20 ms（exact）/ +0.32 ms（fuzzy）**，端到端 P95 185 ms 不变 | ✓ |

附带结论：`phase0-v2` 归一化让同一批结果 CER 降 1.36 pt（31.71%→30.35%），
说明产品开 ITN 与评测写中文的写法差不该记在模型头上。建议后续报告主口径用 v2，并保留 v1 列对齐历史。

## 6. 未采纳：Paraformer-zh hotwords 二遍重打分（先测成本再决定）

- **需要它的场景确实存在**：0/−5 dB 下 `张伟→成薇`、`孙悦→今天` 属「整词替换/丢失」，
  文本侧同音纠错救不了——这类只有声学侧热词偏置能修。
- **成本**：`sherpa-onnx` 的 SenseVoice 不暴露逐 token 置信度（本项目 wrapper 里 `avg_logprob` 恒 0），
  「仅低置信句触发」需要额外做代理指标；Paraformer-zh 模型另需约 230 MB 下载与单独引擎；
  二遍解码按本机 SenseVoice 单次 ≈185 ms 估，**触发率必须压到 <5%** 才不破 P95 ≤100 ms。
- **结论**：本轮不接入（超出「文本侧优化」范围，且要先解决置信度与触发策略）。
  下一轮建议顺序：①SenseVoice/Silero 之上的置信度代理（字数/秒 + 词库命中率 + 语言模型分数）；
  ②Paraformer-zh + `hotwords_file` 只在触发句上跑；③与文本侧纠错合并做 A/B（注意别重复修同一处）。

## 7. 推荐配置与回退

```bash
# 默认（推荐）：只做精确同音纠错，个人词库放默认位置
python -m whispertype config set text_fix exact
# 词库：~/.whispertype/lexicon.json，例如
# {"terms": [{"word": "王芳"}, {"word": "望京", "aliases": ["王京"]}]}
python -m whispertype config set lexicon_path "C:/Users/你/.whispertype/lexicon.json"

# 更激进（含近音）：噪声环境慎用
python -m whispertype config set text_fix fuzzy

# 回退：一句话关掉，立刻生效
python -m whispertype config set text_fix off
```

- 词库为空时 `exact` 也是恒等（零风险），所以默认开着无害；`doctor` 会打印词库路径与条数。
- LLM 保持 `llm_enabled=false`；若开启，护栏默认生效（`llm_guard=true`），
  低信噪比（估计 SNR ≤10 dB）自动切 strict：只接受同音替换。
- 评测侧：`python tools/eval_protocol.py ... --text-fixes off,lexicon,lexicon_fuzzy --lexicon <库> --vocab <词表>`。

## 8. 真机待验证

1. **真实气声的人名地名基线**（历史 50%）：容器里只有 TTS 合成气声，`50%→≤25%` 的核心验收需真机复核，
   建议直接用 `docs/真机气声采集规范.md` 的 031–040 人名地名句。
2. **个人词库规模**：本次词库 19–100 条；真实用户词库可能上千条，需要复核单句纠错耗时
   （当前 200 条 0.2–0.9 ms，预计 2000 条约 10 ms 量级，仍在预算内，但要真机确认）。
3. **`fuzzy` 的误伤率**：合成气声 + 小词库里 0 退化，真实口音/大词库下需观察
   （建议先只开 `exact`，`fuzzy` 作为可选项）。
4. **ITN 与 v2 口径一致性**：Windows 上 SenseVoice `use_itn=true` 的实际输出（单位、百分号、日期）
   需抽样核对 v2 归一化是否都能对齐。
5. **热键/注入/HUD/服务端**：Linux 容器无 PortAudio/pynput，未验证；`apply_text_fix` 已接入
   `app.py`/`server.py`/`cli.py`，真机需确认注入仍是「改完再输入」。

## 9. 复现

```bash
# 单测（62 passed, 1 skipped）
pytest tests/ -q

# 50 句 × 4 源，文本侧三档 A/B（≈3 min）
python tools/eval_protocol.py \
  --wav-dir normal=/home/trae/whisper-baseline/bench-local-normal \
  --wav-dir whisper=/home/trae/whisper-baseline/bench-local-whisper \
  --wav-dir snr+0=/home/trae/whisper-baseline/bench-local-whisper-snr+0 \
  --wav-dir snr-5=/home/trae/whisper-baseline/bench-local-whisper-snr-5 \
  --vad-modes adaptive --text-fixes off,lexicon,lexicon_fuzzy \
  --lexicon data/lexicon_bench.json --vocab data/bench_zh_vocab.txt --repeat 3 \
  --json-out baseline/results_s3/bench50.json --md-out baseline/results_s3/bench50.md

# 100 词集（先合成音频，再评测；≈2 min）
python tools/build_term_bench.py --out /home/trae/whisper-s3/term-bench
python tools/eval_protocol.py --manifest /home/trae/whisper-s3/term-bench/manifest.jsonl \
  --vad-modes adaptive --text-fixes off,lexicon,lexicon_fuzzy \
  --lexicon data/lexicon_term_bench.json --vocab data/term_bench_vocab.txt --repeat 1 \
  --json-out baseline/results_s3/term100.json --md-out baseline/results_s3/term100.md
```
