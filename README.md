# Privacy Guard

English | [简体中文](README.zh-CN.md)

**Someone leans in to read your screen. Your screen goes black.**

![A second person leans in and the screen switches to a black cover, then to a page of lecture notes](docs/demo.gif)

Privacy Guard watches your webcam for a second face. When one stays in view for about a second, it covers every display. It works on Windows and on Macs with Apple silicon, and face detection runs on your own computer.

*The people in the animation are drawn. The two covers are what the app really shows.*

## Download

Get the latest build from [Releases](https://github.com/chen256843-arch/roommate-privacy-guard/releases/latest). The interface is in Chinese; the steps below give the English for each button you need.

| | File | Needs |
|---|---|---|
| Windows | `PrivacyGuard-Windows-x64.zip` | Windows 10 or 11, x64 |
| Mac | `PrivacyGuard-macOS-arm64.zip` | Apple silicon, macOS 14 or later |

The apps are not code-signed with a paid certificate, so the system will warn you the first time:

- **Windows**: unzip everything, open `PrivacyGuard.exe`, then choose **More info → Run anyway**.
- **Mac**: unzip, move the app to Applications and open it once. Then go to **System Settings → Privacy & Security** and choose **Open Anyway**.

Every release is built by [this workflow](.github/workflows/release.yml) from the code in this repository, after the tests pass.

## Quick start

1. Choose your camera and press **开始监测** (Start). Allow camera access when asked.
2. Press **预览遮挡** on Mac, or **预览黑屏效果** on Windows, to see the cover without a second person.
3. When the cover is up, press **Esc** to dismiss it and stay off until you turn it back on. Press any other key to dismiss it for 60 seconds.

## What it does

| | Windows 2.7 | Mac 2.14 |
|---|:---:|:---:|
| Black cover on every display when a second face appears | ✓ | ✓ |
| Learns your face, and lifts the cover when only you are left | ✓ | ✓ |
| Record or take a photo when someone else is at your computer | ✓ | ✓ |
| Disguise: show lecture notes, or your own picture, instead of black | | ✓ |
| Cover only when the other person is looking at the screen | | ✓ |
| Ignore people who are far away | | ✓ |
| Cover from any app with <kbd>⌃⌘B</kbd> | | ✓ |
| Mute the sound and hide iPhone Mirroring while covered | | ✓ |
| Email you a photo and sleep the Mac when a stranger uses it | | ✓ |

![Main window: camera preview with the controls below it](docs/main-window.png)

## Privacy

- Detection and recognition run on your computer. There is no account and no server.
- Your face is stored as a list of numbers in a local file, not as a picture.
- Recordings and photos stay in a folder on your computer.
- The one exception is the Mac email alert. It is off until you set it up, and it sends the photo and screenshot from your own mailbox to the address you enter.

Recording other people, and recording sound in particular, is restricted in many places. Check the rules where you live before you turn it on, and use the app only on your own computer.

## Limits

- It is a privacy aid, not a lock. It does not replace your lock screen.
- Side views, masks and dim light can cause missed or wrong detections. A face in a photo can count as a person.
- The Windows build has passed automated tests but has not been tried with a real webcam yet. On the Mac, camera access, learning a face and the cover have been checked on a real machine; eye direction, distance and email alerts have only been tested with simulated input.

If something goes wrong on your computer, please [open an issue](https://github.com/chen256843-arch/roommate-privacy-guard/issues).

## Run from source

You need Python 3.12.

```powershell
# Windows, main branch
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe main.py
```

```bash
# Mac, mac branch
git clone -b mac https://github.com/chen256843-arch/roommate-privacy-guard.git
cd roommate-privacy-guard
python3.12 -m venv .venv
.venv/bin/pip install -r requirements-mac.txt
.venv/bin/python main.py
```

## Built with

[YuNet](https://github.com/opencv/opencv_zoo) for face detection, SFace for face recognition, OpenCV and PySide6. The code is [MIT licensed](LICENSE); the models and libraries keep [their own licenses](THIRD_PARTY_NOTICES.md).
