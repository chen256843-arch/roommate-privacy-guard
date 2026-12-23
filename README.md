# Privacy Guard

English | [简体中文](README.zh-CN.md)

**Someone leans in to read your screen. Your screen goes black.**

<p><picture><source media="(prefers-color-scheme: dark)" srcset="docs/hero-dark.svg"><img src="docs/hero-light.svg" width="100%" alt="One take across a Mac screen. The mouse presses Start and the camera preview shows you. A roommate leans in and the screen goes black. The mouse picks Disguise and the next time a page of lecture notes appears. With the last setting the screen is covered only when the roommate looks at it."></picture></p>

Privacy Guard watches your webcam for a second face. When one stays in view for about a second, it covers every display. It works on Windows and on Macs with Apple silicon, and face detection runs on your own computer.

*The animations on this page are drawn, with the buttons in English. The app itself is in Chinese.*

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

<p><picture><source media="(prefers-color-scheme: dark)" srcset="docs/cover-dark.svg"><img src="docs/cover-light.svg" width="100%" alt="A second person leans in to read a chat. A second later both displays are black. They leave and the chat is back."></picture></p>

Press any key to lift the cover for 60 seconds, or **Esc** to switch it off until you turn it back on.

<p><picture><source media="(prefers-color-scheme: dark)" srcset="docs/knows-dark.svg"><img src="docs/knows-light.svg" width="100%" alt="The app learns your face as you turn your head. A stranger appears next to you and the screen goes black. When only you are left it clears."></picture></p>

Turn your head slowly for a few seconds and it learns your face.

<p><picture><source media="(prefers-color-scheme: dark)" srcset="docs/disguise-dark.svg"><img src="docs/disguise-light.svg" width="100%" alt="The cover is switched from black to disguise. When someone leans in, the chat turns into a page of calculus notes."></picture></p>

**Mac.** The person next to you sees a page of maths, not a black screen that says you are hiding something.

<p><picture><source media="(prefers-color-scheme: dark)" srcset="docs/eyes-dark.svg"><img src="docs/eyes-light.svg" width="100%" alt="A roommate looks the other way and nothing happens. Their eyes turn to the screen and it goes black until they look away."></picture></p>

**Mac.** For a shared room or a library, where people sit close but mind their own business.

<p><picture><source media="(prefers-color-scheme: dark)" srcset="docs/shortcut-dark.svg"><img src="docs/shortcut-light.svg" width="100%" alt="Control, Command and B are pressed and the screen goes black. Pressed again, the chat is back."></picture></p>

**Mac.** For when you would rather not wait for the camera.

<p><picture><source media="(prefers-color-scheme: dark)" srcset="docs/silent-dark.svg"><img src="docs/silent-light.svg" width="100%" alt="Music plays in an iPhone Mirroring window. When the cover comes up the sound is muted and the window is hidden. Afterwards both return."></picture></p>

**Mac.** For when your phone is playing a video on the Mac screen.

<p><picture><source media="(prefers-color-scheme: dark)" srcset="docs/stranger-dark.svg"><img src="docs/stranger-light.svg" width="100%" alt="A stranger types on the Mac. The app takes a photo, the Mac goes to sleep, and an email with the photo arrives on a phone."></picture></p>

**Mac.** Off until you set it up. The photo and a screenshot go from your own mailbox to the address you enter.

<p><picture><source media="(prefers-color-scheme: dark)" srcset="docs/record-dark.svg"><img src="docs/record-light.svg" width="100%" alt="When a second person appears, a photo and a video are saved to a folder on the computer."></picture></p>

Choose what is kept: photos, video, or neither.

### On Windows and on Mac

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
