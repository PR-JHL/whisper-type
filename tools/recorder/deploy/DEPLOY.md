# 部署说明：气声采集页 + 上传接口（阿里云 Ubuntu）

目标：把一个 HTTPS 网址发给手机和电脑，打开就能录；录完的 WAV 直接进服务器的
`bench-real/{whisper,normal}/<id>.wav`，并追加 `manifest.csv`。页面本身仍是纯静态。

包内结构：

```
whisper-recorder-deploy/
├── site/                       静态页面（index.html / css / js）
├── server/upload_server.py     上传服务（只用 Python 标准库）
├── deploy/deploy.sh            一键部署（Ubuntu 22.04 / 24.04）
├── deploy/nginx-recorder.conf  Nginx 模板（同源托管 + 反代 /api/）
├── deploy/whisper-recorder.service  systemd 单元
├── deploy/whisper-recorder.env.example
└── DEPLOY.md                   本文件
```

---

## 0. 前置条件

| 项 | 说明 |
|---|---|
| 服务器 | 阿里云 ECS，**Ubuntu 22.04 或 24.04**，1 核 1G 足够（只存文件，不做推理） |
| 安全组 | 入方向放行 **22**（登录）、**80**、**443**。阿里云默认只开 22，80/443 要手动加 |
| 域名 | 强烈建议有。没有域名的三种替代方案见第 5 节，**限制很硬** |
| 备案 | 大陆地域的 ECS，域名解析过来走 80/443 需要**已备案**，否则被拦截；香港/新加坡等地域不需要 |
| 磁盘 | 50 句 × 2 模式 × 16k 单声道 ≈ 每批 30–40 MB，1 GB 足够跑很多批 |

> 为什么一定要 HTTPS：手机浏览器只在**安全上下文**（HTTPS 或 localhost）才允许 `getUserMedia`。
> `http://1.2.3.4/` 打开页面能看见，但点录音会直接被拒。

---

## 1. 上传部署包

```bash
# 本机
scp whisper-recorder-deploy.tar.gz root@<服务器IP>:/root/
ssh root@<服务器IP>
tar xzf /root/whisper-recorder-deploy.tar.gz -C /root/
cd /root/whisper-recorder-deploy
```

---

## 2. 一键部署

```bash
sudo bash deploy/deploy.sh --domain rec.example.com --email me@example.com
```

脚本做的事（可重复执行，幂等）：

1. `apt-get install nginx python3 certbot python3-certbot-nginx`；
2. 建系统用户 `recorder`、目录 `/opt/whisper-recorder`、`/var/www/whisper-recorder`、`/var/lib/whisper-recorder`；
3. 页面拷到 `/var/www/whisper-recorder`，服务拷到 `/opt/whisper-recorder/server`；
4. 生成口令 → `/etc/whisper-recorder.token`（`0640 root:recorder`，重跑会沿用，除非传 `--token`）；
5. 安装并启动 `whisper-recorder.service`（只监听 `127.0.0.1:8787`），自检 `/api/health` 和口令；
6. 渲染 Nginx 配置、`nginx -t`、reload，删掉默认站点；
7. `certbot --nginx -d <域名> --redirect` 申请证书并强制 443；
8. 打印口令、数据目录、访问地址。

脚本参数：

```bash
--domain <域名>     # 不填则只监听 80（页面能开，但手机不给麦克风）
--email <邮箱>      # 不给则用 admin@<域名>
--token <口令>      # 手动指定口令（≥12 位）
--port <端口>       # 上传服务端口，默认 8787，只绑 127.0.0.1
--src <目录>        # 部署源目录，默认脚本上一级
--no-certbot        # 先不开证书（80 端口先跑通）
--no-nginx          # 只装服务与页面
```

部署完的输出里会给出**口令**，把它连同网址填进页面「上传（可选）」里。

> 注意：`deploy.sh` 会把 `--domain` 之外的旧口令沿用，换口令用 `--token`，或者直接
> `echo 新口令 > /etc/whisper-recorder.token && systemctl restart whisper-recorder`。

---

## 3. 手动逐条命令（不想用脚本时）

```bash
# 1) 依赖
sudo apt-get update
sudo apt-get install -y nginx python3 certbot python3-certbot-nginx

# 2) 用户与目录
sudo useradd --system --home /var/lib/whisper-recorder --shell /usr/sbin/nologin recorder || true
sudo mkdir -p /opt/whisper-recorder/server /var/www/whisper-recorder /var/lib/whisper-recorder
sudo chown -R recorder:recorder /var/lib/whisper-recorder

# 3) 程序与页面
sudo cp server/upload_server.py /opt/whisper-recorder/server/
sudo cp -a site/. /var/www/whisper-recorder/
sudo chown -R root:root /var/www/whisper-recorder

# 4) 口令（换成自己的，≥12 位）
openssl rand -hex 24 | sudo tee /etc/whisper-recorder.token
sudo chown root:recorder /etc/whisper-recorder.token
sudo chmod 0640 /etc/whisper-recorder.token

# 5) systemd
sudo cp deploy/whisper-recorder.service /etc/systemd/system/
sudo cp deploy/whisper-recorder.env.example /etc/whisper-recorder.env
sudo systemctl daemon-reload
sudo systemctl enable --now whisper-recorder
systemctl status whisper-recorder --no-pager
curl -s http://127.0.0.1:8787/api/health          # {"ok": true, ...}
curl -s -X POST -H "Authorization: Bearer $(sudo cat /etc/whisper-recorder.token)" \
     http://127.0.0.1:8787/api/ping                # {"ok": true, ...}

# 6) Nginx
sudo sed -e "s|@@SERVER_NAME@@|rec.example.com|g" \
         -e "s|@@WWW_DIR@@|/var/www/whisper-recorder|g" \
         -e "s|@@UPSTREAM_PORT@@|8787|g" \
         deploy/nginx-recorder.conf | sudo tee /etc/nginx/sites-available/whisper-recorder.conf
sudo ln -sf /etc/nginx/sites-available/whisper-recorder.conf /etc/nginx/sites-enabled/
sudo rm -f /etc/nginx/sites-enabled/default
sudo nginx -t && sudo systemctl reload nginx

# 7) 证书（DNS 已指向本机、安全组放行 80 之后）
sudo certbot --nginx -d rec.example.com --non-interactive --agree-tos -m me@example.com --redirect
systemctl list-timers | grep certbot           # 续期由 certbot.timer 自动跑
```

安全组：阿里云控制台 → 实例 → 安全组 → 配置规则 → 入方向，添加
`TCP:80 0.0.0.0/0`、`TCP:443 0.0.0.0/0`（不想全开可以只放行自己常用出口 IP）。

---

## 4. 验证与日常运维

```bash
# 页面
curl -I https://rec.example.com/                     # 200 + text/html
# 接口自检
curl -s https://rec.example.com/api/health
# 带口令
TOKEN=$(sudo cat /etc/whisper-recorder.token)
curl -s -o /dev/null -w '%{http_code}\n' -X POST -H "Authorization: Bearer bad" \
     https://rec.example.com/api/ping                # 401
curl -s -X POST -H "Authorization: Bearer $TOKEN" \
     https://rec.example.com/api/ping                # 200
# 手工传一段（需要本地已有 16 kHz 单声道 WAV）
curl -s -X POST "https://rec.example.com/api/upload?mode=whisper&id=999&ref=%E6%B5%8B%E8%AF%95" \
     -H "Authorization: Bearer $TOKEN" -H "Content-Type: audio/wav" \
     --data-binary @001.wav
# → {"ok":true,"status":"stored","file":"whisper/999.wav",...}
# 再传一次同一个 id → 409 duplicate（不会覆盖）
```

运维命令：

```bash
systemctl status whisper-recorder
journalctl -u whisper-recorder -f
sudo tail -f /var/log/whisper-recorder/upload.log
sudo ls -R /var/lib/whisper-recorder/bench-real | head
sudo cat /var/lib/whisper-recorder/bench-real/manifest.csv | tail -5

# 改上限（默认 8 MiB / 60 s）：改单元里的 --max-bytes/--max-duration，
# 同时把 Nginx 的 client_max_body_size 调大
sudo systemctl edit whisper-recorder
sudo nginx -t && sudo systemctl reload nginx
```

取回数据评测：

```bash
# 服务器上打包
sudo tar czf /root/bench-real-$(date +%m%d).tgz -C /var/lib/whisper-recorder bench-real
# 本机
scp root@<IP>:/root/bench-real-*.tgz .
tar xzf bench-real-*.tgz          # 解出 bench-real/ 放到仓库根
python tools/benchmark.py --dir bench-real/whisper --engine sensevoice
python tools/benchmark.py --dir bench-real/normal  --engine sensevoice
```

---

## 5. 没有域名怎么办（含限制）

**结论：没有域名时，手机上基本没法录音。** 安全上下文只认 HTTPS，而 HTTPS 又要浏览器信任证书。

| 方案 | 可行度 | 说明与限制 |
|---|---|---|
| **A. `sslip.io` / `nip.io` 免费子域** | 推荐 | `1.2.3.4.sslip.io`、`1-2-3-4.nip.io` 会解析到 `1.2.3.4`。把它当作正常域名给 certbot 签发证书即可（`--domain 1-2-3-4.sslip.io`）。限制：依赖第三方 DNS；**大陆地域 ECS 上这类域名无法备案，80/443 可能被阿里云拦截**，所以只适合香港/海外地域；证书仍是 90 天，certbot 自动续期照常 |
| **B. 隧道（cloudflared / ngrok）** | 推荐（无域名最快） | 服务器上跑 `cloudflared tunnel --url http://127.0.0.1:8787` 直接拿到 `https://xxx.trycloudflare.com`，不用开 80/443、不用备案。限制：流量经过第三方；免费隧道带宽/稳定性有限，域名每次重启会变（固定域名要 Cloudflare 账号 + 自己的域） |
| **C. 纯 IP + 自签证书** | 仅调试 | `openssl req -x509 -newkey rsa:2048 -nodes -days 365 -subj "/CN=1.2.3.4" -addext "subjectAltName=IP:1.2.3.4" ...` 后 Nginx 配 443。**浏览器不认这份证书 → 页面不被视为安全，麦克风拿不到**（Safari 最严格；Android Chrome 也不认自签 CA）。只能配合桌面 Chrome 的 `chrome://flags/#unsafely-treat-insecure-origin-as-secure` 临时用 |
| **D. 纯 IP + HTTP** | 不行 | 页面能打开、能看句子，但点录音直接报「不是安全上下文」 |
| **E. 阿里云免费 SSL 证书** | 需域名 | 数字证书管理服务可申请免费 DV 证书，但只能签给域名，不能签给 IP |

另外两个注意点：

- **大陆地域备案**：域名指向大陆 ECS 的 80/443，阿里云会校验 ICP 备案，未备案会返回拦截页。
  不想备案就用香港/新加坡地域，或用方案 B 的隧道。
- **端口**：只要协议是 HTTPS，非 443 端口（如 8443）也算安全上下文，但要在安全组放行对应端口，
  手机输入网址也要带端口，体验较差。

---

## 6. 上传接口协议（排查时用）

```
POST /api/upload?mode=whisper&id=001&ref=<urlencode>&category=<urlencode>&meta=<urlencode json>[&overwrite=1]
Authorization: Bearer <口令>
Content-Type: audio/wav
Body: WAV 字节（16 kHz / 单声道 / 16 bit / ≤8 MiB / ≤60 s）

POST /api/ping            Authorization: Bearer <口令>     → 200 {"ok":true}
GET  /api/health                                          → 200 {"ok":true}（仅存活探测，不涉数据）
```

| 状态 | error | 含义 | 页面上的表现 |
|---|---|---|---|
| 200 | — | 已落盘（`stored` / `replaced`） | 已上传 |
| 400 | `bad_mode` / `bad_id` / `bad_length` / `empty_body` | 参数不合法 | 失败（不重试） |
| 401 | `unauthorized` | 口令错或没带 | 失败，提示「口令不对」，停止自动重试 |
| 404 | `not_found` | 地址不对 | 失败，提示检查服务器地址 |
| 409 | `duplicate` | 同 `mode+id` 已存在 | 「服务器已有」，给出「覆盖」按钮 |
| 413 | `too_large` | 超过大小上限 | 失败（不重试） |
| 415 | `bad_type` | 不是 `audio/wav` | 失败 |
| 422 | `bad_wav` / `too_long` | WAV 参数不对或太长 | 失败 |

重复 id 的处理：**默认拒收（409），不覆盖**；只有显式 `overwrite=1`（页面上的「覆盖」按钮）
才会替换，并且旧文件会挪到 `bench-real/_superseded/<mode>/<id>-<时间戳>.wav`，manifest 里留
`status=replaced` 的记录。这样不会悄悄丢数据。

`manifest.csv` 列：

```
received_at,mode,id,category,ref,file,bytes,sha256,duration_s,rms_dbfs,status,remote
```

`status` ∈ `stored` / `replaced` / `duplicate`（被拒的也记一行，方便回溯）。

---

## 7. 页面侧怎么配

1. 打开 `https://<域名>/`；
2. 「上传（可选）」→ 服务器填 `https://<域名>`（也可以填完整的 `https://<域名>/api/upload`）；
3. 口令填部署输出的那串；
4. 点「保存并测试」→ 显示「连接正常，口令校验通过」即通；
5. 之后每录完一句自动上传，卡片底部与队列里逐条显示状态；失败的会留在本机队列，
   点「重试」或「重试队列」重发；录之前已存在的录音用「补传已有」一次性推进去；
6. 想回到纯本地：把服务器地址清空再「保存并测试」。

口令存在浏览器的 IndexedDB 里（只在该站点下），换手机要重新填一次。

> **页面和接口不同源时**（比如页面放 Cloudflare Pages、接口放这台 ECS）：浏览器会先发 CORS 预检，
> 需要在 systemd 单元里给服务加 `--allow-origin https://你的页面域名`（可重复多次），
> 否则页面只会显示「连不上服务器」。同源部署（本文件的方案）不需要这个参数。

---

## 8. 排错

| 现象 | 处理 |
|---|---|
| `502 Bad Gateway` | `systemctl status whisper-recorder`；多半是服务没起来或端口被改 |
| 页面 404 | 页面没拷到 `WWW_DIR`，或 Nginx root 不对：`ls /var/www/whisper-recorder/index.html` |
| 上传 401 | 页面口令与 `/etc/whisper-recorder.token` 不一致（改了口令要 restart 服务） |
| 上传 413 | Nginx `client_max_body_size` 或服务 `--max-bytes` 太小 |
| 上传 404 | 页面里填的地址带了多余路径；只填 `https://域名` 即可 |
| `certbot` 失败 | DNS 未生效、80 没放行、Nginx 没起来、域名被 CDN 代理。`dig +short 域名` 必须等于本机公网 IP |
| 手机点录音报「不是安全上下文」 | 证书没生效 / 用 IP 访问 / 用了 `--no-certbot` |
| 服务日志权限 | 服务以 `recorder` 运行；`/var/lib/whisper-recorder` 属主必须是它，`systemctl status` 里会写 |
| 加固后 `/tmp` 异常 | 单元里 `PrivateTmp=true` 是故意的，不影响上传 |

---

## 9. 安全建议

- 口令 ≥ 12 位（脚本默认 32 位 hex），别用可猜的词；泄露了就换掉并 restart；
- 服务只绑 `127.0.0.1`，外部只能经 Nginx 进来；Nginx 可再加一层
  `allow <你的IP>; deny all;` 或 `auth_basic`（页面还得填口令，双保险）；
- 这台机器只放录音，不放模型和别的服务；定期 `apt-get upgrade`；
- 需要对外分享时，收完就 `systemctl stop whisper-recorder`，别长期开着一个收文件的接口。
