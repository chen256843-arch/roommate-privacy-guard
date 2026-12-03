"""Silent e-mail alerts: SMTP with the password kept in the macOS Keychain.

Nothing here shows a window, a notification or a sound. A message that cannot
be sent (no network, the Mac about to sleep) is kept in an outbox folder and
sent the next time :func:`flush_outbox` runs.

The password is the mail provider's "authorization code" / app password (QQ,
163, Gmail all require one for SMTP), stored with ``/usr/bin/security`` in
the login keychain. It is written through ``security -i`` on stdin, so it
never appears in a process list, and read back by the same tool, so macOS
does not ask for permission.
"""

from __future__ import annotations

import smtplib
import ssl
import subprocess
import time
from email.message import EmailMessage
from email.utils import formatdate, make_msgid
from pathlib import Path

KEYCHAIN_SERVICE = "隐私卫士邮件"
SEND_TIMEOUT = 20.0

# Common providers: (host, port, implicit SSL). Port 465 = SSL, 587 = STARTTLS.
SMTP_PRESETS = {
    "qq.com": ("smtp.qq.com", 465, True),
    "foxmail.com": ("smtp.qq.com", 465, True),
    "163.com": ("smtp.163.com", 465, True),
    "126.com": ("smtp.126.com", 465, True),
    "yeah.net": ("smtp.yeah.net", 465, True),
    "sina.com": ("smtp.sina.com", 465, True),
    "aliyun.com": ("smtp.aliyun.com", 465, True),
    "gmail.com": ("smtp.gmail.com", 465, True),
    "googlemail.com": ("smtp.gmail.com", 465, True),
    "outlook.com": ("smtp-mail.outlook.com", 587, False),
    "hotmail.com": ("smtp-mail.outlook.com", 587, False),
    "live.com": ("smtp-mail.outlook.com", 587, False),
    "icloud.com": ("smtp.mail.me.com", 587, False),
    "me.com": ("smtp.mail.me.com", 587, False),
}


class MailError(RuntimeError):
    """Sending failed; the message says why in plain words."""


def valid_address(address: str) -> bool:
    address = (address or "").strip()
    if address.count("@") != 1 or any(ch.isspace() for ch in address):
        return False
    user, domain = address.split("@")
    return bool(user) and "." in domain and not domain.startswith(".") and not domain.endswith(".")


def smtp_server(sender: str, host: str = "", port: int = 0):
    """(host, port, ssl) for a sender address; ``host`` overrides the preset."""
    if host:
        port = int(port or 465)
        return host.strip(), port, port == 465
    domain = sender.rsplit("@", 1)[-1].lower().strip()
    if domain in SMTP_PRESETS:
        return SMTP_PRESETS[domain]
    if not domain:
        return None
    return f"smtp.{domain}", 465, True


# ---- keychain ---------------------------------------------------------------

def _security(args, stdin=None, runner=None):
    run = runner or (lambda a, i: subprocess.run(
        a, input=i, capture_output=True, text=True, timeout=10, check=False))
    return run(["/usr/bin/security", *args], stdin)


def _quote(text: str) -> str:
    return '"' + text.replace("\\", "\\\\").replace('"', '\\"') + '"'


def save_password(account: str, password: str, runner=None) -> bool:
    """Store the authorization code (ASCII only: ``security -w`` prints anything
    else as hex, and providers' codes are plain letters and digits)."""
    if not password or not password.isascii() or "\n" in password:
        return False
    command = (f"add-generic-password -U -s {_quote(KEYCHAIN_SERVICE)} "
               f"-a {_quote(account)} -w {_quote(password)}\n")
    result = _security(["-i"], command, runner)
    return getattr(result, "returncode", 1) == 0 and not (getattr(result, "stderr", "") or "").strip()


def load_password(account: str, runner=None) -> str:
    result = _security(["find-generic-password", "-s", KEYCHAIN_SERVICE, "-a", account, "-w"],
                       None, runner)
    if getattr(result, "returncode", 1) != 0:
        return ""
    return (getattr(result, "stdout", "") or "").rstrip("\n")


def delete_password(account: str, runner=None) -> None:
    _security(["delete-generic-password", "-s", KEYCHAIN_SERVICE, "-a", account], None, runner)


# ---- messages -----------------------------------------------------------------

def build_message(sender: str, recipient: str, subject: str, body: str,
                  attachments=()) -> EmailMessage:
    message = EmailMessage()
    message["From"] = sender
    message["To"] = recipient
    message["Subject"] = subject
    message["Date"] = formatdate(localtime=True)
    message["Message-ID"] = make_msgid(domain=sender.rsplit("@", 1)[-1] or "localhost")
    message.set_content(body)
    for path in attachments:
        path = Path(path)
        try:
            data = path.read_bytes()
        except OSError:
            continue
        subtype = "png" if path.suffix.lower() == ".png" else "jpeg"
        message.add_attachment(data, maintype="image", subtype=subtype, filename=path.name)
    return message


def send(message: EmailMessage, sender: str, password: str, host: str = "", port: int = 0,
         timeout: float = SEND_TIMEOUT, smtp_factory=None) -> None:
    """Send one message; raises :class:`MailError` with a readable reason."""
    server = smtp_server(sender, host, port)
    if server is None:
        raise MailError("发件邮箱地址不对")
    if not password:
        raise MailError("还没设置授权码")
    host, port, use_ssl = server
    try:
        if smtp_factory is not None:
            client = smtp_factory(host, port, use_ssl, timeout)
        elif use_ssl:
            client = smtplib.SMTP_SSL(host, port, timeout=timeout,
                                      context=ssl.create_default_context())
        else:
            client = smtplib.SMTP(host, port, timeout=timeout)
        with client:
            if not use_ssl:
                client.starttls(context=ssl.create_default_context())
            client.login(sender, password)
            client.send_message(message)
    except smtplib.SMTPAuthenticationError as exc:
        raise MailError("邮箱拒绝登录：请检查发件邮箱和授权码（不是登录密码）") from exc
    except (OSError, smtplib.SMTPException) as exc:
        raise MailError(f"发送失败（{type(exc).__name__}：{str(exc)[:80]}）") from exc


# ---- outbox -------------------------------------------------------------------

def queue_message(message: EmailMessage, outbox: Path) -> Path:
    outbox = Path(outbox)
    outbox.mkdir(parents=True, exist_ok=True)
    path = outbox / f"{time.strftime('%Y%m%d-%H%M%S')}-{time.monotonic_ns() % 1000000}.eml"
    path.write_bytes(bytes(message))
    return path


def outbox_count(outbox: Path) -> int:
    outbox = Path(outbox)
    return len(list(outbox.glob("*.eml"))) if outbox.is_dir() else 0


def flush_outbox(outbox: Path, sender: str, password: str, host: str = "", port: int = 0,
                 smtp_factory=None) -> int:
    """Send what is waiting; returns how many went out. Stops at the first failure."""
    from email import policy
    from email.parser import BytesParser

    outbox = Path(outbox)
    if not outbox.is_dir():
        return 0
    sent = 0
    for path in sorted(outbox.glob("*.eml")):
        message = BytesParser(policy=policy.default).parsebytes(path.read_bytes())
        try:
            send(message, sender, password, host, port, smtp_factory=smtp_factory)
        except MailError:
            break
        path.unlink(missing_ok=True)
        sent += 1
    return sent
