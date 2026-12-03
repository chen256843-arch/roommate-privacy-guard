#!/bin/zsh
# 只需运行一次：在 signing/ 里建一个本机专用的固定签名（自签名证书）。
# 以后 ./build_mac.sh 都用它签名，签名不变，摄像头/录屏权限就不会因为重新打包而失效。
#
# - 证书和私钥放在单独的钥匙串文件 signing/privacyguard.keychain-db 里，
#   不加入、也不修改你的「登录」钥匙串和钥匙串搜索列表。
# - 只用于本机签名，不是 Apple 开发者证书，不能用来发布给别人。
# - 想撤掉：删除 signing/ 文件夹即可（build_mac.sh 会自动退回临时签名）。
set -euo pipefail
cd "${0:A:h}"
DIR="$PWD/signing"
KC="$DIR/privacyguard.keychain-db"
NAME="PrivacyGuard Local Signing"
if [[ -f "$KC" ]]; then
  echo "已经有固定签名：$KC"; exit 0
fi
mkdir -p "$DIR"; chmod 700 "$DIR"
PW=$(openssl rand -hex 24)
print -r -- "$PW" > "$DIR/keychain-password"; chmod 600 "$DIR/keychain-password"
TMP=$(mktemp -d); trap 'rm -rf "$TMP"' EXIT
cat > "$TMP/cert.cnf" <<EOF
[req]
distinguished_name = dn
x509_extensions = ext
prompt = no
[dn]
CN = $NAME
[ext]
basicConstraints = critical, CA:false
keyUsage = critical, digitalSignature
extendedKeyUsage = critical, codeSigning
EOF
openssl req -x509 -newkey rsa:2048 -nodes -days 3650 -config "$TMP/cert.cnf" \
  -keyout "$TMP/key.pem" -out "$TMP/cert.pem" 2>/dev/null
openssl pkcs12 -export -inkey "$TMP/key.pem" -in "$TMP/cert.pem" \
  -out "$TMP/id.p12" -passout "pass:$PW"

BEFORE=$(security list-keychains -d user)
security create-keychain -p "$PW" "$KC"
security set-keychain-settings "$KC"            # 不自动上锁
security unlock-keychain -p "$PW" "$KC"
security import "$TMP/id.p12" -k "$KC" -P "$PW" -T /usr/bin/codesign >/dev/null
security set-key-partition-list -S apple-tool:,apple:,codesign: -s -k "$PW" "$KC" >/dev/null
# create-keychain 可能把新钥匙串加进搜索列表，这里恢复原样。
AFTER=$(security list-keychains -d user)
if [[ "$AFTER" != "$BEFORE" ]]; then
  eval "security list-keychains -d user -s $BEFORE"
fi
echo "完成：$NAME（$KC）"
