# 气声采集录音页 · tools/recorder

一个**纯静态**的录音小工具：手机和电脑打开同一个 HTTPS 链接，按句子分别录「气声」和「标准音」两遍，
录完一键导出 ZIP，解压到仓库根就能直接跑 CER 评测。

- 不需要 Python 服务、不需要 `127.0.0.1:17321`，不依赖任何第三方 JS 库（ZIP/重采样/WAV 编码都是本目录的纯 JS 实现）。
- 录音只写浏览器本地（IndexedDB），页面**不发起任何上传请求**。
- 输出 **16 kHz 单声道 PCM16 WAV**，可另存原始采样率的副本。

```
tools/recorder/
├── index.html              页面
├── css/style.css           样式
├── js/app.js               状态机：句子导航 / 录音 / 进度 / 导出
├── js/recorder.js          getUserMedia（关 AGC/降噪/回声消除）→ AudioWorklet 采集
├── js/capture-worklet.js   AudioWorklet 处理器（多声道混成单声道）
├── js/audio.js             窗函数 sinc 重采样 → 16k、WAV 编码、电平/削波判定
├── js/zip.js               CRC32 + deflate-raw 的最小 ZIP 打包、CSV 生成
├── js/store.js             IndexedDB（打不开时退回内存态并提示）
├── js/sentences.js         内置 50 句（由脚本从 data/bench_zh.tsv 生成，勿手改）
├── gen_sentences.py        重新生成 sentences.js
└── README.md               本文件
```

## 0. 本地预览

```bash
python -m http.server 8000 --directory tools/recorder
# 打开 http://localhost:8000/
```

`localhost` 也算安全上下文，麦克风可以直接用。**换手机访问必须走 HTTPS**，见下一节。

## 1. 三种部署方式（任选一种）

### 1.1 GitHub Pages

仓库已经在 GitHub 上，两种做法：

**A. 直接从 main 分支发布（最省事）**

1. 仓库 → Settings → Pages → Build and deployment → Source: **Deploy from a branch**；
2. Branch 选 `main`，目录 `/ (root)`，Save；
3. 等 1 分钟左右，访问
   `https://<你的用户名>.github.io/whisper-type/tools/recorder/`。

整个仓库会一起发布（含 docs/tools），但本仓库没有个人音频与模型权重，可以接受。

**B. 只发布 recorder 目录**（想只暴露这一个页面时）用 Actions：

```yaml
# .github/workflows/recorder-pages.yml
name: recorder-pages
on:
  push:
    branches: [main]
    paths: ['tools/recorder/**']
permissions:
  contents: read
  pages: write
  id-token: write
jobs:
  deploy:
    runs-on: ubuntu-latest
    environment:
      name: github-pages
      url: ${{ steps.deployment.outputs.page_url }}
    steps:
      - uses: actions/checkout@v4
      - uses: actions/configure-pages@v5
      - uses: actions/upload-pages-artifact@v3
        with:
          path: tools/recorder
      - id: deployment
        uses: actions/deploy-pages@v4
```

（Pages 的 Source 要改成 **GitHub Actions**。私有仓库想用 Pages 需要 GitHub Pro。）

### 1.2 Cloudflare Pages

不用装依赖，两分钟出 HTTPS 域名：

**A. 拖拽上传（最快）**

1. 打开 Cloudflare Dashboard → Workers & Pages → Create → Pages → **Upload assets**；
2. 把 **`tools/recorder` 目录里的内容**（不是它的上级目录）整理成一个文件夹拖进去；
3. Deploy 后得到 `https://<项目名>.pages.dev`，手机直接打开这个链接。

**B. 命令行**

```bash
npx wrangler pages deploy tools/recorder --project-name whisper-recorder
```

**C. Git 集成**：Build command 留空，**Build output directory 填 `tools/recorder`**，之后推代码自动发布。

> 国内网络访问 `*.pages.dev` 偶尔不稳，可以绑自己的域名；纯静态页面不需要任何 Workers 配置。

### 1.3 局域网 HTTPS（电脑 + 同一 WiFi 的手机）

手机浏览器只在**安全上下文**（HTTPS / localhost）才给麦克风，所以
`http://192.168.1.20:8000` 这种**局域网 http 会被直接拒绝**。三种做法：

**A. 临时公网隧道（最省事，推荐）**

```bash
python -m http.server 8000 --directory tools/recorder
# 另开一个终端
cloudflared tunnel --url http://localhost:8000
# 或： ngrok http 8000
```

把命令打印出来的 `https://xxxx.trycloudflare.com` 发到手机打开即可。流量走隧道，但页面本身不上传音频。

**B. 自签证书（完全离线，需要在手机上信任一次证书）**

```bash
# 证书里必须包含局域网 IP，手机才不报错
mkcert -cert-file cert.pem -key-file key.pem 192.168.1.20 localhost

python3 - <<'PY'
import functools, http.server, ssl
handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory="tools/recorder")
srv = http.server.ThreadingHTTPServer(("0.0.0.0", 8443), handler)
ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
ctx.load_cert_chain("cert.pem", "key.pem")
srv.socket = ctx.wrap_socket(srv.socket, server_side=True)
print("https://192.168.1.20:8443/")
srv.serve_forever()
PY
```

- iOS：把 `mkcert` 的根证书（`mkcert -CAROOT` 里的 `rootCA.pem`）AirDrop 到手机 → 安装描述文件 →
  **设置 → 通用 → 关于本机 → 证书信任设置** 里打开完全信任；
- Android：设置 → 安全 → 加密与凭据 → 安装证书 → CA 证书。

**C. 桌面 Chrome 临时放行**（只解决电脑，不解决手机）：
`chrome://flags/#unsafely-treat-insecure-origin-as-secure` 填 `http://192.168.1.20:8000`。

## 2. 怎么用

1. 第一次点「开始录音」，浏览器弹权限，选**允许**；
2. 每句先录**气声**（只出气、声带不振动，离嘴 3–5 cm，1–4 秒），再录**标准音**（正常音量同一句）；
3. 录完自动跳到同一句的另一种模式（可在「录完自动跳转」里改成「下一句」或「不跳转」）；
4. 不满意点「重录」，不想录点「跳过」，随时用「上一句 / 下一句」或下面的清单跳转；
5. 进度、当前句、已录内容都在浏览器本地，**刷新/关掉页面再打开会接着上次的位置**；
6. 录完点「导出 ZIP」，把 `bench-real/` 解压到仓库根目录即可评测。

桌面端快捷键：`空格` 开始/停止，`←/→` 上一句/下一句，`1/2` 切换气声/标准音。

页面上的三处提示要当真：

| 提示 | 含义 |
|---|---|
| **削波！离麦远一点** | 峰值顶到 0 dBFS，会削掉气声的高频细节，这句建议重录 |
| **太轻，靠近一点** / 导出后 `quiet` | RMS < −45 dBFS，识别会明显变差 |
| 时长 < 0.8 s 或 > 8 s | 太短/太长，和评测集的其他句子不可比 |

录音约束：`echoCancellation / noiseSuppression / autoGainControl` 全部显式设为 `false`，
录完会把麦克风**实际生效的设置**写在状态栏和 `manifest.csv` 的 `mic` 列里（例如
`MacBook 麦克风 · 48.0 kHz · AGC 关 · 降噪 关 · 回声消除 关`），方便确认没被系统「优化」。

## 3. 导出的东西

ZIP 里是一个目录（默认名 `bench-real`，页面上可改）：

```
bench-real/
├── whisper/001.wav … 050.wav     气声   16 kHz 单声道 PCM16
├── normal/001.wav … 050.wav      标准音 同上
├── raw/whisper/001.wav …         原始采样率副本（勾「保留原始采样率」才有，不参与评测）
├── noise.wav                     环境噪声 5 s（可选，用来估噪声底）
├── manifest.csv                  逐句清单
└── README.txt                    段数/缺失/下一步命令
```

`manifest.csv`（UTF-8 BOM，Excel 直接打开）列：

```
mode,id,category,ref,file,raw_file,duration_s,rms_dbfs,peak_dbfs,active_ratio,flags,native_rate,recorded_at,mic
```

- `mode`：`whisper` = 气声、`normal` = 标准音（沿用 `tools/import_recordings.py` 的别名表）；
- `flags`：`clipped` / `quiet`（< −45 dBFS）/ `silent`（< −70 dBFS）/ `short`（< 0.8 s）/ `long`（> 8 s），多个用 `|` 分隔；
- `ref` 是**录音当时**屏幕上的文本，所以中途改句子清单不会污染已录内容。

### 跑评测

```bash
# 把 ZIP 解压出的 bench-real/ 放到仓库根目录，然后：
python tools/benchmark.py --dir bench-real/whisper --engine sensevoice
python tools/benchmark.py --dir bench-real/normal  --engine sensevoice
python tools/compare_modes.py        # 把两种模式的报告汇总成一张表
```

报告落在 `docs/bench_report_bench-real_whisper.md` / `…_normal.md`（`benchmark.py` 用目录名做 tag）。

> 命名与目录沿用仓库现有约定：`<mode>/<id>.wav`，id 来自 `data/bench_zh.tsv`（001–050），
> 与 `docs/测试方案.md`、`tools/import_recordings.py`、`tools/benchmark.py` 一致。
> 注意仓库里**没有** `docs/真机气声采集规范.md` 和 `tools/eval_protocol.py` 这两个文件，
> 所以这里按上述三个现有实现的约定来做。

## 4. iOS / 安卓的坑

| 现象 | 说明 / 处理 |
|---|---|
| iOS 长期不打开链接后录音没了 | Safari 会清理长期不用站点的本地数据。**录完立刻导出**，页面顶部也有常驻提醒 |
| iOS 点「导出 ZIP」没反应或只打开新标签 | 用旁边的**「保存到「文件」」**（系统分享面板）→ 存到「文件」App |
| 录到一半切后台 / 锁屏 | 音频会被系统挂起，页面检测到会中止并提示重录 |
| 手机省电模式下页面被冻结 | 录音期间保持屏幕常亮、不要切 App |
| 安卓 Chrome 电平很低 | 检查是否用了蓝牙耳机（HFP 模式会强降噪），改成手机自带麦克风 |
| 页头提示「不是安全上下文」 | 你用的是局域网 http，换 HTTPS，见 1.3 |

## 5. 隐私

- 音频只在浏览器内存和 IndexedDB 里，页面**没有任何 fetch/XHR 上传**；
- 导出完全在本地打包（`CompressionStream` 不可用时退回不压缩的 ZIP）；
- 导出的录音不要提交到仓库（`.gitignore` 里 `bench*` 已覆盖 `bench-real/`）。

## 6. 验证情况

容器（Linux + 无真实麦克风）里做到：

- 纯逻辑单测：WAV 头/字节、48k→16k 与 44.1k→16k 重采样（频率、幅度、抗混叠 >30 dB）、
  电平阈值判定、CRC32、CSV 转义、ZIP 结构与 CRC（用 Python `wave` / `zipfile` 独立校验）；
- 无头 Chrome + 假麦克风（`--use-fake-device-for-media-stream`）端到端：录音 → 停止 → 16k WAV →
  写入 IndexedDB → 刷新续录 → 导出 ZIP → 解压校验（16000 Hz / 1 ch / 16 bit）；
- 页面无 JS 异常，360 px 与 1280 px 宽度无横向溢出，列表 50 行、进度、跳过、自定义文本、环境噪声均可用。

**只能真机验证**（容器里没有真实声学环境）：

1. 真实气声在 iOS Safari / Android Chrome 上是否被系统二次处理（看状态栏的 `AGC/降噪/回声消除` 是否仍为「关」）；
2. iPhone 6s 之类老设备的录制延迟与 AudioWorklet 是否稳定（不支持时自动退回 ScriptProcessor）；
3. 真实电量/省电模式、锁屏、来电打断时的行为；
4. iOS「保存到文件」、安卓下载目录的实际落盘位置；
5. 真实录音的 CER（这需要 Windows 侧模型，属于 `tools/benchmark.py` 的验证范围）。
