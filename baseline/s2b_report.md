# S2-2 交付报告：低 SNR 前端增强（降噪）A/B

日期 2026-12-26 · 协议 `phase0-v1` · 引擎 SenseVoiceSmall int8（sherpa-onnx 2.0.3，CPU 单线程）
范围：只加「前端降噪 + 干湿混合」与评测维度；**模型、权重、训练、文本归一化、ITN、注入/热键均未动**。
未手动 commit / push；环境自动快照（本地分支，未推远端）。

## 0. 结论

- **两个后端都能落地，且 CPU 实时**：GTCRN（0.5 MB，Apache-2.0）单核占用 **4.7%**、
  DPDFNet baseline（8.8 MB，MIT/Apache-2.0）**8.75%**；都走 sherpa-onnx 自带
  `OfflineSpeechDenoiser`，**没有新增依赖**，模型首次启用时自动下载。
- **客观去噪是成立的**：正常朗读在 0 dB 下 SI-SDR 从 −2.2 dB 提到 **+5.9 dB（GTCRN）/
  +9.9 dB（DPDFNet）**。但对**合成气声**，同一对后端反而把气声当噪声压掉：
  SI-SDR 从 −6.2 dB 掉到 **−17.7 dB（GTCRN）/ −23.0 dB（DPDFNet）**。
- **全湿（wet=1.0）会显著伤害识别**：总体 CER 15.16% → **31.97%（GTCRN）/
  49.25%（DPDFNet）**，删除率从 6% 涨到 19%/34%。这正是「把气声摩擦音一起吃掉」。
- **半湿（wet=0.5）接近持平**：总体 **14.84%（GTCRN）/ 14.97%（DPDFNet）**，相对 off
  是 **−2.1% / −1.3%**；0 dB 23.87% → 23.34%/−0.3%，−5 dB 38.18% → 36.60%/−2.6%。
- **唯一有实质收益的是非平稳 babble 噪声**：−5 dB 38.9% → **34.0%（−12.6%）**、
  0 dB 22.0% → **20.2%（−8.2%）**；pink/white/brown 三类平稳噪声全无收益，
  +5/+10 dB 甚至小幅变差（+4%/+8%）。
- **验收 6 项只过 2 项**：T1 不退化（0.00% → 0.00%）、GTCRN 单核 ≤8% 通过；
  0 dB −15%、−5 dB −10%、P95 ≤80 ms、静音/纯噪误出字 0 未达成（详见 §4）。
- **推荐**：**默认关闭**（`denoise="off"`）。确有噪声环境需求时手动开
  `denoise="gtcrn"` + `denoise_wet=0.5`（半湿、最轻量）；回退只需把 `denoise` 设回 `off`。
  不做自动开启、不做按噪声类型的自动切换——证据不支持。

## 1. 改动清单（只留工作区）

| 文件 | 改动 | 是否影响识别结果 |
|---|---|---|
| `whispertype/enhance.py` | 新增：`Denoiser`（gtcrn/dpdfnet）、干湿混合、长度对齐、单核耗时统计、模型下载与失败回退 | 仅在显式开启时 |
| `whispertype/audio.py` | `prepare(..., denoiser=None)`，顺序固定为 **VAD 裁剪 → 降噪干湿混合 → 归一化**；未传时按 `cfg.denoise` 惰性取 | 仅开启时 |
| `whispertype/config.py` | 新增 `denoise="off"`、`denoise_wet=0.5` | 默认关，不变 |
| `whispertype/cli.py` | `mic-check`/`transcribe`/`run` 新增 `--denoise`/`--denoise-wet`；`doctor` 显示两个后端模型状态与许可证 | 仅开启时 |
| `tools/eval_protocol.py` | 新增 `--frontends off,gtcrn:0.5,...`；报告新增 §6「前端降噪开销」；`--frontends` 与 `--vad-modes` 组成组合维度 | 评测侧 |
| `tools/exp_frontend_sisdr.py` | 新增：只看去噪量（SI-SDR）的对照脚本，不跑 ASR | 评测侧 |
| `tests/test_enhance.py` | 新增 8 条纯逻辑单测（wet=0 恒等、混合/补尾、统计、回退、prepare 接线） | — |
| `README.md` | 配置说明补 `denoise` / `denoise_wet` 与回退 | — |
| `requirements.txt` / `pyproject.toml` | **无新增依赖**（复用 sherpa-onnx 2.0.3） | — |

评测产物：`baseline/results_s2b/ds_s2.json`、`baseline/results_s2b/ds_s2.md`。

## 2. 口径（为什么这样量）

- **参考口径**：`--vad-modes none`（S2-1 结论：不裁剪的参考口径 CER 不受端点策略干扰），
  前端接在 `prepare()` 内部同一条路径上，评测与产品**完全一致**，不存在「评测调过的前处理」。
- **数据**：`ds_s2` 共 **501 条** = 6 句 × 2 源（正常朗读 / 合成气声）× 4 噪声
  （pink、white 调参；babble、brown 留出）× SNR（−5/0/+5/+10/+20 dB）× 种子 2 + clean 12 + 纯噪/静音 9；
  **492 条计入 CER**，纯噪/数字静音 9 条单列（只算误出字）。
- **确定性**：每条 WAV 重复 3 次，全组合最大 CER 极差 **0.00 pt**（门限 0.3 pt）→ 通过。
- **单核 CPU**：用 `time.thread_time()` 统计降噪自身 CPU。用 `process_time()` 会被
  onnxruntime 识别会话的线程池自旋污染（同一段 4.5 s 音频从 0.21 s 虚高到 0.83 s），
  口径写在 `enhance.Stats` 注释里。
- **P95 增量** = 识别 P95 + 降噪墙钟 P95（产品链路上两段是串行的）。

## 3. A/B 结果

### 3.1 总体（492 条，纯噪单列）

| 组合 | CER | SUB | DEL | INS | 空识别 | P50 ms | 识别 P95 | 总 P95 | 纯噪误出字（裸/过门控） |
|---|---|---|---|---|---|---|---|---|---|
| `off`（参考） | **15.16%** | 9.05% | 6.05% | 0.06% | 9 | 146 | 166 | 166 | 7/9 · 2/9 |
| `gtcrn@wet0.30` | 15.12% | 8.99% | 6.07% | 0.06% | 10 | 147 | 168 | 394 | 6/9 · 2/9 |
| `gtcrn@wet0.50` | **14.84%** | 8.68% | 6.14% | 0.01% | 10 | 149 | 168 | 384 | 7/9 · 2/9 |
| `gtcrn@wet1.00` | 31.97% | 12.69% | 19.16% | 0.12% | 23 | 151 | 169 | 383 | 2/9 · 1/9 |
| `dpdfnet@wet0.30` | 15.09% | 8.95% | 6.10% | 0.04% | 9 | 148 | 168 | 570 | 7/9 · 2/9 |
| `dpdfnet@wet0.50` | 14.97% | 8.76% | 6.19% | 0.03% | 9 | 152 | 168 | 582 | 7/9 · 2/9 |
| `dpdfnet@wet1.00` | 49.25% | 15.31% | 33.65% | 0.29% | 39 | 150 | 168 | 575 | 3/9 · 1/9 |

### 3.2 分 SNR（两源 × 四噪声按字汇总）

| SNR | off | gtcrn0.3 | gtcrn0.5 | gtcrn1.0 | dpdf0.3 | dpdf0.5 | dpdf1.0 |
|---|---|---|---|---|---|---|---|
| clean | 1.20% | 1.20% | 1.20% | 5.42% | 1.20% | 1.20% | 42.77% |
| −5 dB | 38.18% | 37.35% | **36.60%** | 51.36% | 37.50% | 37.20% | 63.25% |
| 0 dB | 23.87% | 23.87% | **23.34%** | 39.68% | 23.80% | 23.80% | 52.94% |
| +5 dB | 10.17% | 10.69% | 10.62% | 32.45% | 10.47% | 10.47% | 45.93% |
| +10 dB | 3.84% | 3.99% | 4.14% | 25.23% | 3.92% | 3.84% | 43.45% |
| +20 dB | 1.51% | 1.43% | 1.20% | 14.46% | 1.51% | 1.28% | 41.49% |

相对 off：0 dB **−2.2%**、−5 dB **−4.1%**（最好组合 gtcrn@0.5），离 −15%/−10% 的目标差一个量级；
+5/+10 dB 分别为 **+4.4%/+7.8%**（变差）。

### 3.3 分源（0 dB / −5 dB 聚合）

| 源 | off | gtcrn0.5 | dpdf0.5 | gtcrn1.0 |
|---|---|---|---|---|
| 正常朗读 −5 dB | 9.0% | 8.0% | 8.3% | 27.9% |
| 正常朗读 0 dB | 0.8% | 0.8% | 1.1% | 5.7% |
| 合成气声 −5 dB | 67.3% | **65.2%** | 66.1% | 74.8% |
| 合成气声 0 dB | 47.0% | **45.9%** | 46.5% | 73.6% |

### 3.4 分噪声（两源聚合，看收益是否集中在非平稳噪声）

| 噪声 | SNR | off | gtcrn0.5 | dpdf0.5 | 说明 |
|---|---|---|---|---|---|
| babble（留出） | −5 dB | 38.9% | **34.0%** | 37.0% | 唯一实质收益 −12.6% |
| babble（留出） | 0 dB | 22.0% | **20.2%** | 21.4% | −8.2% |
| pink（调参） | 0 dB | 32.2% | 31.6% | 31.9% | 持平 |
| white（调参） | 0 dB | 40.1% | 40.4% | 40.7% | 持平/略差 |
| brown（留出） | −5 dB | 2.1% | 1.8% | 1.5% | 本来就低，无意义 |

调参噪声（pink/white）与留出噪声（babble/brown）分开看：调参口径 28.61% → 28.88%（gtcrn0.5，略差），
留出口径 9.41% → **8.47%**（略好）。**没有出现「调参集变好、留出集变差」的过拟合迹象**，
但也没有可推广的收益。

### 3.5 关键子指标

- **T1（正常朗读 clean）**：所有组合都是 **0.00%**（全湿也是 0.00%）→ 不退化要求满足（≤1 pt）。
- **空识别**：off 9 → gtcrn0.5 10 / dpdfnet0.5 9；全湿 23/39。−5 dB 档 9 → 10/9，**没有转成正确拒识**；
  0 dB 档两边都是 0。
- **纯噪/静音误出字**：产品门控后恒为 **2/9**（与 off 相同，未降到 0）；裸模型 7/9 → 6~7/9。
  全湿看起来「误出字少」，代价是把所有话都识别成空，不能拿来做功劳。
- **确定性**：全组合最大 CER 极差 0.00 pt，通过。

### 3.6 开销

| 组合 | 降噪 RTF（占单核） | 降噪/识别 CPU | 降噪墙钟 P95 | 总 P95 |
|---|---|---|---|---|
| `gtcrn@wet0.50` | **4.70%** | 124% | 216 ms | 384 ms |
| `dpdfnet@wet0.50` | 8.75% | 230% | 414 ms | 582 ms |

降噪耗时与音频长度线性（4.5 s 片段约 210 ms ≈ **46 ms/音频秒**），所以：

- 单核 CPU 增量：GTCRN **4.7% ≤ 8% 通过**；DPDFNet **8.75% 略超**。
- P95 增量：**216 ms（GTCRN）/ 414 ms（DPDFNet），远超 80 ms**。1.7 s 以内的短句才勉强够 80 ms，
  而 `ds_s2` 的片段是 4.5 s（带长首尾噪声）。**离线整段降噪这条路不满足延迟线**。

## 4. 验收对照

| 验收项 | 目标 | 实测（最好组合） | 判定 |
|---|---|---|---|
| 0 dB CER | 相对 −15% | 23.87% → 23.34%（**−2.2%**） | ✗ |
| −5 dB CER | 相对 −10%，或转为正确拒识 | 38.18% → 36.60%（**−4.1%**）；空识别 9 → 10 | ✗（仅 babble 子集 −12.6%） |
| T1 不退化 | ≤ +1 pt | 0.00% → 0.00% | ✓ |
| P95 增量 | ≤ 80 ms | +216 ms（gtcrn）/ +414 ms（dpdfnet） | ✗ |
| 单核 CPU 增量 | ≤ 8% | gtcrn 4.70% ✓ / dpdfnet 8.75% ✗ | ✓（仅 gtcrn） |
| 静音/纯噪误出字 | 0 | 门控后 2/9（与 off 相同） | ✗（未变差也未清零） |

## 5. 客观去噪量（SI-SDR，`tools/exp_frontend_sisdr.py`）

全湿降噪对「clean 参考」的 SI-SDR（dB，越大越好；每条噪声×SNR 取 2 条）：

| 源 | 噪声 | SNR | dry | gtcrn | dpdfnet |
|---|---|---|---|---|---|
| 正常朗读 | pink | 0 dB | −2.2 | +5.9 | +9.9 |
| 正常朗读 | white | 0 dB | −2.2 | +9.5 | +12.1 |
| 正常朗读 | babble | 0 dB | −2.2 | +3.4 | +8.4 |
| 正常朗读 | pink | −5 dB | −7.2 | −0.1 | +3.3 |
| 合成气声 | pink | 0 dB | −6.1 | +0.3 | −3.0 |
| 合成气声 | babble | 0 dB | −6.2 | −17.7 | −23.0 |
| 合成气声 | babble | −5 dB | −11.3 | −19.2 | −29.6 |

结论：**降噪确实在降噪，但对气声是「误伤」**。SenseVoice 本身对平稳噪声已经比较鲁棒
（正常朗读 0 dB 只有 0.8% CER），前端带来的残余失真吃掉的就是气声的高频摩擦信息——
这解释了为什么 CER 不降反升，以及为什么湿比越低越安全。

## 6. 推荐配置与回退

**默认：关。**

```bash
python -m whispertype config set denoise off      # 默认值，等同于不启用
```

**噪声环境手动开（半湿，最轻量）：**

```bash
python -m whispertype config set denoise gtcrn
python -m whispertype config set denoise_wet 0.5
# 或单次：python -m whispertype run --denoise gtcrn --denoise-wet 0.5
```

- **仅建议**在嘈杂、非平稳人声（babble）环境、且 SNR 明显偏低时临时开；安静环境不要开
  （+5/+10 dB 会小幅变差）。
- **湿比 0.3~0.5 之间**：0.3 更保守（几乎所有组与 off 持平），0.5 在 babble 上收益最大。
  **不要用 1.0**（总体 CER 翻倍，气声被吃）。
- **回退**：`config set denoise off`（或 `--denoise off`），下一次识别立即生效，不需要重启之外的操作；
  模型文件不存在 / 离线下载失败 / ONNX 装载失败时，`enhance.get_denoiser()` 会打印一次警告并
  **自动按干声继续识别**，不会阻塞主流程。
- **DPDFNet 不建议**：CPU 8.75% 已超线、延迟翻倍，CER 收益与 GTCRN 相同量级。

## 7. 真机待验证（容器里做不到的部分）

1. **真实气声**：本报告的气声是合成源（`whisper` 目录），真实压低声的摩擦音能量分布不同；
   「全湿吃气声」的结论需要用 `docs/真机气声采集规范.md` 录的 30–50 句复核。
2. **真实噪声**：pink/white/babble/brown 是合成或通用片段；家用空调/风扇/键盘/远处人声的真实 SNR
   分布可能落在「前端口径有效」的区间（babble 类），也可能更接近平稳噪声（无效）。
3. **麦克风链路**：Windows WASAPI 采集、自动增益/降噪（部分耳机麦克风自带）会与前端叠加，
   需要在真机 `python -m whispertype mic-check --denoise gtcrn` 下听感+识别双边确认。
4. **端到端延迟**：本报告是离线整段降噪的 216 ms 增量；若要满足 ≤80 ms，需要改**流式降噪**
   （`sherpa_onnx.OnlineSpeechDenoiser`，帧移 256 样本），在按住说话期间就把降噪摊掉，
   松手后只 flush 尾巴。**本轮未实现**（涉及录音回调改造，必须在 Windows 真机验证）。
5. **热键/注入/HUD 全链路**：Linux 容器无 PortAudio/pynput，未验证。

## 8. 复现

```bash
# 主 A/B：参考口径（不裁）+ 7 种前端组合，每句重复 3 次（约 40 min，CPU 单线程）
python tools/eval_protocol.py \
  --manifest /home/trae/whisper-phase0/ds_s2/manifest.jsonl \
  --vad-modes none \
  --frontends off,gtcrn:0.3,gtcrn:0.5,gtcrn:1.0,dpdfnet:0.3,dpdfnet:0.5,dpdfnet:1.0 \
  --repeat 3 \
  --json-out baseline/results_s2b/ds_s2.json --md-out baseline/results_s2b/ds_s2.md

# 只重渲染报告
python tools/eval_protocol.py --from-json baseline/results_s2b/ds_s2.json \
  --md-out baseline/results_s2b/ds_s2.md

# 客观去噪量（不跑 ASR，约 1 min）
python tools/exp_frontend_sisdr.py --manifest /home/trae/whisper-phase0/ds_s2/manifest.jsonl \
  --frontends gtcrn,dpdfnet --limit 2

# 单测
pytest tests/ -q     # 47 passed, 1 skipped
```
