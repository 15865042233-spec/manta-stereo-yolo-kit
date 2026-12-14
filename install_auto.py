"""为当前 Jetson 用户安装并启动开机监听服务。"""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from watch import DEFAULT_RECORDINGS, HERE


SERVICE = "manta-stereo-yolo.service"


def unit_text(python, root, recordings, user, epochs, rotate):
    args = [python, "-uB", str(root / "watch.py"), "--recordings", str(recordings),
            "--epochs", str(epochs), "--rotate", str(rotate)]
    command = " ".join(json.dumps(arg.replace("%", "%%").replace("$", "$$"), ensure_ascii=False) for arg in args)
    return f"""[Unit]
Description=Manta stereo YOLO automatic learning

[Service]
Type=simple
User={user}
ExecStart={command}
Restart=on-failure
RestartSec=20
Nice=10

[Install]
WantedBy=multi-user.target
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recordings", type=Path, default=DEFAULT_RECORDINGS)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--rotate", type=int, choices=(0, 180), default=180)
    args = parser.parse_args()
    if not sys.platform.startswith("linux"):
        parser.error("请在目标 Jetson 上安装 systemd 服务")
    if args.epochs < 1:
        parser.error("训练轮数必须大于零")
    import pwd

    user = pwd.getpwuid(os.getuid()).pw_name
    recordings = args.recordings.expanduser().resolve()
    config = unit_text(str(Path(sys.executable).absolute()), HERE, recordings, user, args.epochs, args.rotate)
    privilege = ["sudo"] if os.geteuid() else []
    with TemporaryDirectory() as scratch:
        unit = Path(scratch) / SERVICE
        unit.write_text(config, encoding="utf-8")
        subprocess.run([*privilege, "install", "-m", "0644", str(unit), f"/etc/systemd/system/{SERVICE}"], check=True)
    for operation in (("daemon-reload",), ("enable", SERVICE), ("restart", SERVICE)):
        subprocess.run([*privilege, "systemctl", *operation], check=True)
    print(f"自动训练已启动。查看日志：journalctl -u {SERVICE} -f")


if __name__ == "__main__":
    main()
