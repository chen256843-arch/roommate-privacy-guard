# 隐私卫士 / Privacy Guard 2.7

[English](README.md) | 简体中文

**下载安装包**：[Releases](https://github.com/chen256843-arch/roommate-privacy-guard/releases/latest)（Windows 10/11 x64、Apple 芯片 Mac）

<p><picture><source media="(prefers-color-scheme: dark)" srcset="docs/hero-zh-dark.svg"><img src="docs/hero-zh-light.svg" width="100%" alt="一镜到底：点开始监测，画面里出现你；室友凑过来，屏幕变黑；换成伪装画面后，出现一页讲义；最后改成看屏幕才遮挡，室友眼睛转过来才变黑。"></picture></p>

Windows 和 Mac 都能用的摄像头防窥工具。全部在本机离线运行，不上传任何画面。

> **Mac 版**在 [`mac` 分支](https://github.com/chen256843-arch/roommate-privacy-guard/tree/mac)，使用和打包说明见 [README-mac.md](https://github.com/chen256843-arch/roommate-privacy-guard/blob/mac/README-mac.md)。Mac 版另有：遮挡时收起 iPhone 镜像、伪装画面、一键遮挡快捷键 ⌃⌘B、小窗模式、侧脸不误判为陌生人等。

## 看图认功能

<p><picture><source media="(prefers-color-scheme: dark)" srcset="docs/cover-zh-dark.svg"><img src="docs/cover-zh-light.svg" width="100%" alt="第二个人凑过来看聊天，一秒后两块屏幕都变黑；人走了，画面恢复。"></picture></p>

按任意键先让开 60 秒；按 `Esc` 就一直关着，直到你重新布防。

<p><picture><source media="(prefers-color-scheme: dark)" srcset="docs/knows-zh-dark.svg"><img src="docs/knows-zh-light.svg" width="100%" alt="转转头，软件记住你的脸。陌生人出现，屏幕变黑；只剩你一个人时自动恢复。"></picture></p>

慢慢转几秒头，它就记住你的脸。

<p><picture><source media="(prefers-color-scheme: dark)" srcset="docs/disguise-zh-dark.svg"><img src="docs/disguise-zh-light.svg" width="100%" alt="把遮挡方式从黑屏换成伪装画面。有人凑过来时，聊天变成一页高数讲义。"></picture></p>

**Mac 版。** 旁边的人看到的是一页高数，不是一块可疑的黑屏。

<p><picture><source media="(prefers-color-scheme: dark)" srcset="docs/eyes-zh-dark.svg"><img src="docs/eyes-zh-light.svg" width="100%" alt="室友看着别处，什么都不会发生；眼睛一转向屏幕就变黑，移开后恢复。"></picture></p>

**Mac 版。** 适合宿舍、图书馆：旁边坐着人，但人家没看你。

<p><picture><source media="(prefers-color-scheme: dark)" srcset="docs/shortcut-zh-dark.svg"><img src="docs/shortcut-zh-light.svg" width="100%" alt="按下 Control、Command 和 B，屏幕变黑；再按一次恢复。"></picture></p>

**Mac 版。** 不想等摄像头反应，就自己按。

<p><picture><source media="(prefers-color-scheme: dark)" srcset="docs/silent-zh-dark.svg"><img src="docs/silent-zh-light.svg" width="100%" alt="iPhone 镜像里放着音乐。遮挡时静音并收起镜像窗口，之后都恢复。"></picture></p>

**Mac 版。** 适合用 iPhone 镜像在电脑上看剧的时候。

<p><picture><source media="(prefers-color-scheme: dark)" srcset="docs/stranger-zh-dark.svg"><img src="docs/stranger-zh-light.svg" width="100%" alt="陌生人在用电脑，软件拍下照片，电脑休眠，手机收到带照片的邮件。"></picture></p>

**Mac 版。** 默认关着，设好邮箱才会用；照片和截图从你自己的邮箱发给你填的地址。

<p><picture><source media="(prefers-color-scheme: dark)" srcset="docs/record-zh-dark.svg"><img src="docs/record-zh-light.svg" width="100%" alt="第二个人出现时，照片和录像存进电脑里的文件夹。"></picture></p>

拍照、录像都能单独关掉。

*这些动画是画出来的，界面做了简化。*

## Windows 版的详细功能

- **全屏黑屏提示**：检测到**两张或更多可见人脸**并持续设定时长后，所有屏幕立即变为纯黑，只显示四个大字「注意隐私」，不显示人数或任何画面内容。
- **布防 / 撤防**：黑屏时按 `Esc` 为**撤防**，之后需手动「重新布防」才会再次生效；按**其他任意键**为**暂离**，经设定时间（默认 60 秒，可在界面调节 5–1800 秒）后自动重新布防。
- **无感录像（两人）**：检测到两人时自动录制摄像头，可选同时录屏。录像不在桌面显示任何提示，文件带时间戳，仅保存在本机。
- **卫兵模式（本人识别）**：先在主界面「卫兵模式」旁点「录入面孔」建立本地模板，开启后，当画面中只有**一个非本人**独自在屏幕前时，自动录制**摄像头与屏幕**，用于离开电脑时取证。
- **录音**：可选择录像时同时录制麦克风（`audio.wav`，与视频放在同一会话文件夹）。
- **合成一个视频**：每段录像结束后，在后台把摄像头、屏幕、录音合成同一文件夹内的 `合成.mp4`（屏幕铺满，摄像头画中画在右下角，按录制时间对齐录音；H.264 + AAC，任何播放器都能放）。合成后检查无误才把原来的 `camera.mp4` / `screen.mp4` / `audio.wav` 移入回收站。也可在「录像与设置」点「合成已有录像…」补合成旧录像。
- **两人抓拍**：检测到两人时自动抓拍摄像头照片（不带检测框），可选同时截屏；截屏在黑屏出现之前完成。每次两人事件抓拍一次，撤防或暂离时照常抓拍。
- **人走后本人在场自动关黑屏**：已录入本人面孔时，其他人离开、画面中只剩被识别为本人的一人并持续约 1.5 秒，黑屏自动关闭并保持布防；只剩陌生人或无人时黑屏不关。可在「录像与设置」关闭，关闭后仍用按键退出。
- **无人值守先抓拍再录像**：卫兵模式触发（只有一个非本人独自在前）时，先拍摄像头照片并截屏，再开始录像；每次触发只拍一次。可在「录像与设置」关闭。
- **二级密码保护**：可设置二级密码。设置后，更改/查看保存路径、打开文件夹、重新录入本人、关闭卫兵模式都需要密码；保存路径**正常状态下隐藏**，点「显示路径」并通过密码验证后才显示。
- **一键清理（密码＋人脸）**：一键永久删除全部录像与截图，需要二级密码**并**通过本人人脸验证（须先开始监测、已录入本人）。用于确认本人在场时快速清场。注意：这是应用内保护，不能阻止直接访问磁盘文件的人；清理不可恢复。
- **可调的录像停止**：两人录像的停止延迟、卫兵录像的停止延迟、单段最长录像（超时自动分段，0 为不限）、手动录像自动停止时间，均可在「录像与设置」页调节。检测置信度、提示时长、自动布防时间等可调参数也集中在该页。
- **分开存放、可选路径**：录像（摄像头 / 屏幕 / 录音）与抓拍（照片 / 截图）存放在两个不同的文件夹，均可在「录像与设置」页更改；两者不能选同一个文件夹。
- **三套配色**：浅色·清爽蓝（默认）、深色·石墨、深色·Windows，在「录像与设置」→「外观」即时切换；黑屏提示始终为纯黑。
- **全部可手动启动**：黑屏提示、摄像头＋屏幕录像、抓拍、重新布防均可手动触发。

检测使用 OpenCV Zoo 的 **YuNet**（人脸检测）与 **SFace**（人脸识别），模型随包提供，可离线使用。

## 直接使用

[Releases](https://github.com/chen256843-arch/roommate-privacy-guard/releases/latest) 里提供的是**文件夹版**：下载 `PrivacyGuard-Windows-x64.zip`，全部解压后运行 `PrivacyGuard.exe`。第一次打开时 Windows 会提示，点「更多信息 → 仍要运行」。单文件版可以按下面的「重新打包」自己生成，旁边放一个空的 `portable.ini` 就是便携版。

三种形式功能完全相同，均无需安装 Python、VC++ 运行库或其他环境（已全部打包），也不需要管理员权限：

- **便携版 `PrivacyGuard-Portable.zip`**：解压后得到 `PrivacyGuard.exe`、`portable.ini`、`data` 文件夹和说明文件。因为有 `portable.ini`，设置、本人特征、录像（`data\recordings`）与抓拍（`data\snapshots`）都保存在程序旁的 `data` 中，整个文件夹可移动或放在 U 盘使用；删除 `portable.ini` 则改存用户目录。文件夹不可写时自动改存用户目录。
- **单文件版 `PrivacyGuard.exe`**：只有一个文件，可直接复制到任何位置双击运行。每次启动会先解压到临时文件夹，因此启动比文件夹版慢几秒；个别杀毒软件对单文件程序更敏感，如被拦截可改用文件夹版。
- **文件夹版 `PrivacyGuard-Windows-x64.zip`**：解压全部内容后运行其中的 `PrivacyGuard.exe`（需与 `_internal` 一起保留），启动更快。

1. 选择以上任一形式，双击 `PrivacyGuard.exe`。
2. 单文件版与文件夹版的录像、抓拍和设置保存在用户目录 `PrivacyGuard` 下；便携版保存在程序旁的 `data` 文件夹。
3. 选择摄像头并点击「开始监测」。首次使用时，在 Windows 设置 → 隐私和安全性 → 摄像头中，允许桌面应用访问摄像头。
4. 点击「预览黑屏效果」可先查看黑屏效果（不打开摄像头，也不计入提醒次数）。
5. 需要卫兵模式时：开始监测后点击「卫兵模式」旁的「录入面孔」，正对摄像头缓慢转动头部完成采集，再打开卫兵模式开关。

点击「收起到托盘」可继续后台运行；右键托盘图标可恢复窗口、停止或退出。切换摄像头、置信度或持续时间前，请先停止监测。

支持 Windows 10/11 x64。该版本在当前 Windows 环境完成打包与无摄像头运行验证，尚未做真实摄像头现场验证或其他 Windows 设备兼容性测试。

## 录像与隐私

- 录像、录音、抓拍均为**无感模式**：期间不在桌面显示任何窗口、图标或提示。
- 默认保存位置：录像 `C:\Users\<你的用户名>\PrivacyGuard\recordings`，抓拍 `C:\Users\<你的用户名>\PrivacyGuard\snapshots`。可在「录像与设置」页每个位置右侧的「管理…」菜单里「更改位置…」为任意可写文件夹（支持中文路径），或「打开文件夹」。更改后新的录像与抓拍写入新位置。
- 每次录像单独一个带时间戳的文件夹，内含 `camera.mp4`（摄像头）、`screen.mp4`（屏幕，按需）、`audio.wav`（录音，按需）。视频每一帧都烧录了 `YYYY-MM-DD HH:MM:SS` 时间戳；录音无法烧录时间戳，以所在文件夹的时间戳为准，约在录像开始 0.5 秒后接入（Windows 打开麦克风所需时间）。
- 录像按真实时间写入：摄像头 10 帧/秒、屏幕 8 帧/秒；电脑忙、实际取帧变慢时用上一帧补齐，回放速度与现实一致、不会快进（摄像头卡住时单次最多补 5 秒）。
- 屏幕录像缩到最宽 1920 像素（保持比例），双屏/4K 也不会生成超大文件；截屏抓拍保留原分辨率，便于看清内容。
- 合成（默认开启，可在「录像与设置」关闭）：录像时每个文件夹会多一个 `timeline.json`，记下摄像头、屏幕、录音各自开始的时刻，合成时据此对齐（没有该文件的旧录像按结束时间对齐）。编码使用 Windows 自带的 Media Foundation（H.264 视频 + AAC 音频），不附带 ffmpeg 等第三方编码器。合成文件会先校验（能解码、帧数正确、含音轨）才移走原文件；原文件只移入**回收站**（可还原），若在 U 盘或网络位置等没有回收站的地方则原样保留。合成失败时原文件不动。退出程序时尚未完成的合成会放弃，原文件保留，之后可用「合成已有录像…」补做。
- 抓拍文件名形如 `2026-10-24_15-30-00_多人_camera.jpg` / `..._screen.jpg`，图片上同样带时间戳。
- 录音使用 Windows 默认麦克风（winmm，经 `ctypes` 调用）。麦克风不可用时状态栏显示「录音不可用」，视频录制不受影响。录音会录下他人声音，请遵守当地关于录音的法律规定。
- 录像、识别、设置**全部只保存在本机，不上传**。本人面孔只保存为本地特征向量（`PrivacyGuard\owner.npy`），不保存原始图像。
- 正常监测（未触发录像）时不写入任何画面；预览窗口本身不保存。
- 屏幕录制与截屏使用 Windows 系统接口（GDI，经 `ctypes` 调用），不依赖额外的第三方库。

## 检测与边界

- 模型在本机 CPU 上离线运行。两人提示依据可见人脸数量，不判断谁在注视屏幕。
- 卫兵模式依据本人特征匹配（余弦相似度阈值 0.363）。侧脸、口罩、遮挡、暗光、妆容或光线变化可能导致漏检或误判（把本人当陌生人或相反）。
- 照片、屏幕中的人脸可能被计入或被识别。
- 默认置信度 0.80，检测上限约 10 帧/秒；本人识别（SFace）每秒约 3 次，其间沿用上次结果，人数变化时立即重新识别。
- 摄像头打不开、被占用或持续读取失败时，软件会停止监测并显示原因。
- 黑屏提示不会锁定电脑，也不会覆盖系统锁屏或 Windows 安全桌面。它属于隐私辅助，不能保证阻止窥视或替代系统级安全措施。

## GitHub 识别项目

使用 OpenCV 官方 [opencv/opencv_zoo](https://github.com/opencv/opencv_zoo)，通过 `cv2.FaceDetectorYN` 与 `cv2.FaceRecognizerSF` 调用模型，没有复制整个仓库。

| 模型 | 文件 | 字节 | SHA-256 | 许可证 |
| --- | --- | --- | --- | --- |
| YuNet 人脸检测 | `face_detection_yunet_2023mar.onnx` | 232589 | `8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4` | MIT（`assets/YuNet-LICENSE.txt`） |
| SFace 人脸识别 | `face_recognition_sface_2021dec.onnx` | 38696353 | `0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79` | Apache-2.0（`assets/SFace-LICENSE.txt`） |

软件启动监测前会核对 YuNet 模型 SHA-256，缺失或损坏时提示重新解压。固定 OpenCV 4.11 与上述模型版本以保持兼容。

## 从源码运行

使用 Python 3.12 x64。在本目录执行：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe main.py
```

模型已包含在 `assets` 内，无需额外下载。未新增运行依赖（屏幕录制使用系统 GDI，录音使用系统 winmm）。

## 验证

```powershell
$env:QT_QPA_PLATFORM = 'offscreen'
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe main.py --smoke-test
```

测试涵盖：两人持续确认与全屏黑屏、`Esc` 撤防与其他键暂离/自动重新布防、无感录像的开始与停止（摄像头/屏幕）、可调停止延迟、单段最长录像自动分段、手动录像自动停止、录音在同一会话内开关与麦克风故障提示、两人抓拍（每事件一次、截屏先于黑屏、撤防时照常、开关、手动抓拍）、录像与抓拍分开存放与同目录拒绝、中文路径写入、二级密码设置/校验、一键清理（密码＋人脸双重门禁、仅删两个媒体文件夹内容）、路径默认隐藏与验证后显示、关闭卫兵模式需密码、卫兵模式对独自陌生人的触发、本人录入、人脸识别相似度与降频（每帧仍有结果）、录像按真实时间补帧、录屏缩放到 1920 宽、三路合成一个视频（画中画、按时间对齐录音、H.264/AAC 编码与颜色、校验失败或无回收站时保留原文件、旧录像按结束对齐）、设置持久化，以及原有的摄像头失败/停止生命周期、跨屏、旧帧丢弃、模型与预览处理。自动测试不会打开真实摄像头、麦克风或真实屏幕。

可使用 `--screenshot C:\path\main.png [--page 1]` 或 `--alert-screenshot C:\path\alert.png` 渲染演示界面并退出（`--page`：0 实时监测，1 录像与设置，2 使用说明）。

## 重新打包

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-build.txt
.\build.ps1 -Python .\.venv\Scripts\python.exe
```

输出位于本目录 `dist/PrivacyGuard`。生成单文件版时加 `-OneFile`（`.\build.ps1 -Python .\.venv\Scripts\python.exe -OneFile`），输出为 `dist/PrivacyGuard.exe`。文件夹版需分发整个目录，不能只复制 EXE；`_internal` 内包含动态链接的 Qt 库和模型。许可证及依赖来源见 `THIRD_PARTY_NOTICES.md` 与 `assets/licenses`。
