#!/usr/bin/env bash
# whisper-type 气声采集：Ubuntu 22.04 / 24.04 一键部署
#   Nginx 同源托管页面 + 反代 /api/ → systemd 里的上传服务 + certbot 证书
#
# 用法（在解压出来的 whisper-recorder-deploy 目录里）：
#   sudo bash deploy/deploy.sh --domain rec.example.com --email me@example.com
#   sudo bash deploy/deploy.sh --domain rec.example.com            # 证书邮箱用 admin@域名
#   sudo bash deploy/deploy.sh                                     # 没有域名（页面能开，但手机不给麦克风）
#
# 详见 DEPLOY.md。
set -euo pipefail

SERVICE_NAME="whisper-recorder"
SVC_USER="recorder"
APP_DIR="/opt/whisper-recorder"
WWW_DIR="/var/www/whisper-recorder"
DATA_DIR="/var/lib/whisper-recorder"
PORT=8787
DOMAIN=""
EMAIL=""
TOKEN=""
WITH_CERTBOT=1
SKIP_NGINX=0
SRC_DIR=""

log()  { printf '\033[1;32m==>\033[0m %s\n' "$*"; }
warn() { printf '\033[1;33m[警告]\033[0m %s\n' "$*"; }
die()  { printf '\033[1;31m[错误]\033[0m %s\n' "$*" >&2; exit 1; }

usage() {
  cat <<'EOF'
用法: sudo bash deploy/deploy.sh [选项]

  --domain <域名>    绑定域名并用 certbot 申请 Let's Encrypt 证书（推荐）
                     不填则只监听 80，页面能用但手机浏览器不会给麦克风
  --email <邮箱>     证书通知邮箱；不填用 admin@<域名>
  --token <口令>     指定上传口令（至少 12 位）；不填则自动生成或沿用已有的
  --port <端口>      上传服务监听端口，默认 8787（只监听 127.0.0.1）
  --src <目录>       部署源目录（含 site/ 与 server/），默认为脚本的上一级
  --no-certbot       不申请证书（先跑通 80，证书以后手动加）
  --no-nginx         只装服务与页面，不动 Nginx 配置
  -h, --help         看这个帮助

可选环境变量：MAX_BYTES（默认 8388608）、MAX_DURATION（默认 60）
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --domain) DOMAIN="${2:-}"; shift 2 ;;
    --email) EMAIL="${2:-}"; shift 2 ;;
    --token) TOKEN="${2:-}"; shift 2 ;;
    --port) PORT="${2:-}"; shift 2 ;;
    --src) SRC_DIR="${2:-}"; shift 2 ;;
    --no-certbot) WITH_CERTBOT=0; shift ;;
    --no-nginx) SKIP_NGINX=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) die "未知参数：$1（-h 看用法）" ;;
  esac
done

[[ $EUID -eq 0 ]] || die "请用 root 或 sudo 运行"
command -v apt-get >/dev/null || die "这个脚本只支持 Debian/Ubuntu"

if [[ -z "$SRC_DIR" ]]; then
  SRC_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
fi
[[ -f "$SRC_DIR/server/upload_server.py" ]] || die "在 $SRC_DIR 里找不到 server/upload_server.py（用 --src 指定解压目录）"
[[ -d "$SRC_DIR/site" ]] || die "在 $SRC_DIR 里找不到 site/（页面文件）"

# shellcheck disable=SC1091
. /etc/os-release
VERSION_MAJOR="${VERSION_ID%%.*}"
if [[ "$VERSION_MAJOR" != "22" && "$VERSION_MAJOR" != "24" ]]; then
  warn "当前系统是 ${PRETTY_NAME:-unknown}，脚本按 Ubuntu 22.04/24.04 写，继续但可能需要微调"
fi

log "安装 Nginx / Python / 基础工具"
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq nginx python3 ca-certificates curl

log "创建用户与目录"
if ! id -u "$SVC_USER" >/dev/null 2>&1; then
  useradd --system --home "$DATA_DIR" --shell /usr/sbin/nologin "$SVC_USER"
fi
install -d -m 0755 -o root -g root "$APP_DIR" "$APP_DIR/server"
install -d -m 0755 -o root -g root "$WWW_DIR"
install -d -m 0750 -o "$SVC_USER" -g "$SVC_USER" "$DATA_DIR"

log "安装程序与页面"
install -m 0644 "$SRC_DIR/server/upload_server.py" "$APP_DIR/server/upload_server.py"
install -m 0644 "$SRC_DIR/DEPLOY.md" "$APP_DIR/DEPLOY.md" 2>/dev/null || true
find "$WWW_DIR" -mindepth 1 -delete
cp -a "$SRC_DIR/site/." "$WWW_DIR/"
chown -R root:root "$WWW_DIR"
find "$WWW_DIR" -type d -exec chmod 0755 {} +
find "$WWW_DIR" -type f -exec chmod 0644 {} +

log "配置口令"
if [[ -z "$TOKEN" && -f /etc/whisper-recorder.token ]]; then
  TOKEN="$(cat /etc/whisper-recorder.token)"
  log "沿用已有口令（想换就加 --token <新口令>）"
fi
if [[ -z "$TOKEN" ]]; then
  if command -v openssl >/dev/null; then
    TOKEN="$(openssl rand -hex 24)"
  else
    TOKEN="$(head -c 32 /dev/urandom | od -An -tx1 | tr -d ' \n')"
  fi
fi
[[ ${#TOKEN} -ge 12 ]] || die "口令至少 12 位"
printf '%s\n' "$TOKEN" > /etc/whisper-recorder.token
chown root:"$SVC_USER" /etc/whisper-recorder.token
chmod 0640 /etc/whisper-recorder.token
install -m 0644 "$SRC_DIR/deploy/whisper-recorder.env.example" /etc/whisper-recorder.env

log "安装 systemd 单元并启动"
install -m 0644 "$SRC_DIR/deploy/whisper-recorder.service" "/etc/systemd/system/${SERVICE_NAME}.service"
systemctl daemon-reload
systemctl enable "$SERVICE_NAME" >/dev/null
systemctl restart "$SERVICE_NAME"
sleep 1
if ! systemctl is-active --quiet "$SERVICE_NAME"; then
  journalctl -u "$SERVICE_NAME" -n 30 --no-pager || true
  die "服务没起来，看上面的日志"
fi

log "服务自检"
curl -fsS "http://127.0.0.1:${PORT}/api/health" || die "健康检查失败"
curl -fsS -X POST -H "Authorization: Bearer $(cat /etc/whisper-recorder.token)" \
  "http://127.0.0.1:${PORT}/api/ping" >/dev/null || die "口令校验失败"
echo

if [[ "$SKIP_NGINX" -eq 0 ]]; then
  log "配置 Nginx 站点"
  SERVER_NAME="${DOMAIN:-_}"
  sed -e "s|@@SERVER_NAME@@|${SERVER_NAME}|g" \
      -e "s|@@WWW_DIR@@|${WWW_DIR}|g" \
      -e "s|@@UPSTREAM_PORT@@|${PORT}|g" \
      "$SRC_DIR/deploy/nginx-recorder.conf" > /etc/nginx/sites-available/whisper-recorder.conf
  ln -sf /etc/nginx/sites-available/whisper-recorder.conf /etc/nginx/sites-enabled/whisper-recorder.conf
  rm -f /etc/nginx/sites-enabled/default
  nginx -t
  systemctl reload nginx

  if command -v ufw >/dev/null && ufw status 2>/dev/null | grep -q "Status: active"; then
    ufw allow 80/tcp  >/dev/null || true
    ufw allow 443/tcp >/dev/null || true
    log "已放行 ufw 80/443（阿里云还要在安全组里放行）"
  fi

  if [[ "$WITH_CERTBOT" -eq 1 && -n "$DOMAIN" ]]; then
    log "申请 Let's Encrypt 证书：$DOMAIN"
    [[ -n "$EMAIL" ]] || EMAIL="admin@$DOMAIN"
    apt-get install -y -qq certbot python3-certbot-nginx
    if certbot --nginx -d "$DOMAIN" --non-interactive --agree-tos -m "$EMAIL" --redirect; then
      log "证书已拿到，自动续期由 certbot.timer 负责"
    else
      warn "certbot 失败。先确认：DNS 已解析到本机公网 IP、安全组放行 80、Nginx 正常；"
      warn "修好后重跑：sudo certbot --nginx -d $DOMAIN --redirect"
    fi
  fi
fi

PUBLIC_IP="$(curl -fsS --max-time 5 https://api.ipify.org 2>/dev/null || true)"
echo
log "部署完成"
printf '  服务       systemctl status %s（日志：journalctl -u %s -f）\n' "$SERVICE_NAME" "$SERVICE_NAME"
printf '  口令       %s\n' "$TOKEN"
printf '            （页面「上传」里填，或 cat /etc/whisper-recorder.token）\n'
printf '  数据目录   %s/bench-real（whisper/ normal/ manifest.csv）\n' "$DATA_DIR"
printf '  页面目录   %s\n' "$WWW_DIR"
if [[ -n "$DOMAIN" ]]; then
  printf '  访问       https://%s/\n' "$DOMAIN"
else
  printf '  访问       http://%s/ 或 http://<公网IP>/\n' "${PUBLIC_IP:-<公网IP>}"
  warn "没有域名 = 浏览器不把页面当安全上下文，手机上不会给麦克风。"
  warn "换域名 / sslip.io / 隧道 的做法见 DEPLOY.md「没有域名怎么办」。"
fi
printf '\n  安全组记得放行 80/443（阿里云控制台 → 安全组 → 入方向）。\n'
