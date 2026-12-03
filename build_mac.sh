#!/bin/zsh
# 打包成 macOS 应用：dist/隐私卫士.app（Apple 芯片）。
# 用法：./build_mac.sh [python路径]   默认用 .venv/bin/python
set -euo pipefail
cd "${0:A:h}"
PY="${1:-.venv/bin/python}"
APP="dist/隐私卫士.app"

# 图标：assets/app.ico -> app.icns
ICONSET="build/app.iconset"
rm -rf "$ICONSET"; mkdir -p "$ICONSET"
sips -s format png assets/app.ico --out build/app_src.png >/dev/null
for size in 16 32 128 256 512; do
  sips -z $size $size build/app_src.png --out "$ICONSET/icon_${size}x${size}.png" >/dev/null
  sips -z $((size*2)) $((size*2)) build/app_src.png --out "$ICONSET/icon_${size}x${size}@2x.png" >/dev/null
done
iconutil -c icns "$ICONSET" -o build/app.icns

"$PY" -m PyInstaller --noconfirm --windowed --onedir --name 隐私卫士 \
  --icon build/app.icns \
  --osx-bundle-identifier com.roommate.privacyguard \
  --add-data 'assets:assets' \
  --hidden-import AppKit --hidden-import Quartz --hidden-import AVFoundation \
  --hidden-import CoreMedia --hidden-import ScreenCaptureKit --hidden-import sounddevice \
  --exclude-module PySide6.QtQml --exclude-module PySide6.QtQuick \
  --exclude-module PySide6.QtWebEngineCore --exclude-module PySide6.QtNetwork \
  main.py

PLIST="$APP/Contents/Info.plist"
set_key() { plutil -replace "$1" -string "$2" "$PLIST"; }
set_key CFBundleDisplayName "隐私卫士"
set_key CFBundleName "隐私卫士"
set_key CFBundleShortVersionString "2.14.0"
set_key CFBundleVersion "2.14.0"
set_key LSMinimumSystemVersion "14.0"
set_key NSCameraUsageDescription "隐私卫士用摄像头在本机检测屏幕前有几个人，画面不会上传。"
set_key NSMicrophoneUsageDescription "开启「录像时同时录音」时录制麦克风，只保存在本机。"
plutil -replace NSHighResolutionCapable -bool YES "$PLIST"

# 改了 Info.plist 后重新签名。有 signing/（./make_signing_identity.sh 建的本机固定签名）
# 就用它：签名每次都一样，macOS 给的摄像头/录屏权限重新打包后还在。
# 没有就退回临时签名（每次打包签名都会变，权限可能要重新给）。
KC="$PWD/signing/privacyguard.keychain-db"
if [[ -f "$KC" && -f signing/keychain-password ]]; then
  security unlock-keychain -p "$(cat signing/keychain-password)" "$KC"
  IDENTITY=$(security find-identity -p codesigning "$KC" | awk '/PrivacyGuard Local Signing/ {print $2; exit}')
  codesign --force --deep --keychain "$KC" --sign "$IDENTITY" "$APP"
  echo "签名：本机固定签名 $IDENTITY"
else
  codesign --force --deep --sign - "$APP"
  echo "签名：临时签名（运行 ./make_signing_identity.sh 可改成固定签名）"
fi
cp README-mac.md "dist/使用说明.md" 2>/dev/null || true
echo "完成：$APP"
