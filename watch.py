"""自动接收 Manta 已完成的双目录像，串行训练并验收。"""

import argparse
import hashlib
import json
import math
import os
import struct
import subprocess
import sys
import time
from pathlib import Path


HERE = Path(__file__).resolve().parent
DEFAULT_RECORDINGS = Path.home() / "Pixhawk_RK3588/rk3588_control_system/recordings/stereo"


def complete_mp4(path):
    """Manta 的分片 MP4 在正常关闭时由 FFmpeg 写入 mfra 尾部。"""
    tags = set()
    with path.open("rb") as stream:
        end = os.fstat(stream.fileno()).st_size
        offset = 0
        while offset < end:
            stream.seek(offset)
            header = stream.read(8)
            if len(header) != 8:
                return False
            length, kind = struct.unpack(">I4s", header)
            minimum = 8
            if length == 1:
                extended = stream.read(8)
                if len(extended) != 8:
                    return False
                length = struct.unpack(">Q", extended)[0]
                minimum = 16
            elif length == 0:
                length = end - offset
            if length < minimum or offset + length > end:
                return False
            tags.add(kind)
            offset += length
    return {b"moov", b"mdat"} <= tags and (b"moof" not in tags or b"mfra" in tags)


def signature(path):
    stat = path.stat()
    return f"{stat.st_dev}:{stat.st_ino}:{stat.st_size}:{stat.st_mtime_ns}"


def content_id(path):
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()


class AutoWatch:
    def __init__(self, root, recordings, settle, run):
        self.root = root
        self.recordings = recordings
        self.settle = settle
        self.run = run
        self.state_path = root / "watch-state.json"
        self.observed = {}
        self.ids = {}
        self.notice = None
        if self.state_path.is_file():
            self.state = json.loads(self.state_path.read_text(encoding="utf-8"))
        else:
            self.state = {"ignored": list(self.recording_signatures().values()), "jobs": {}}
            self.save()

    def save(self):
        pending = self.root / ".watch-state.tmp"
        pending.write_text(json.dumps(self.state, ensure_ascii=False) + "\n", encoding="utf-8")
        os.replace(pending, self.state_path)

    def recording_signatures(self):
        found = {}
        for clip in self.recordings.iterdir() if self.recordings.is_dir() else ():
            if clip.suffix.lower() != ".mp4":
                continue
            try:
                if clip.is_file() and not clip.is_symlink():
                    found[clip] = signature(clip)
            except FileNotFoundError:
                continue
        return found

    def stable(self, path, stamp, now):
        previous, since = self.observed.get(path, (None, now))
        if previous != stamp:
            since = now
            self.observed[path] = (stamp, since)
        return now - since >= self.settle

    def message(self, value):
        if self.notice != value:
            print(value, flush=True)
            self.notice = value

    def submit(self, key, now, *args):
        job = self.state["jobs"].get(key, {})
        if job.get("done") or job.get("retry_at", 0) > now:
            return False
        started = time.monotonic()
        print("自动执行 " + " ".join(args), flush=True)
        status = self.run(*args)
        if status == 0:
            self.state["jobs"][key] = {"done": True}
        else:
            attempts = job.get("attempts", 0) + 1
            delay = min(600, 60 * 2 ** min(attempts - 1, 4))
            retry_at = now + (time.monotonic() - started) + delay
            self.state["jobs"][key] = {"attempts": attempts, "retry_at": retry_at}
            print(f"自动任务退出码 {status}，{delay} 秒后重试", flush=True)
        self.save()
        return True

    def tick(self, now):
        clips = self.recording_signatures()
        weights = self.root / "inbox/best.pt"
        active = (self.root / "active.json").is_file()
        ignored = set(self.state["ignored"])
        candidates = [(path, stamp) for path, stamp in sorted(clips.items()) if stamp not in ignored]
        observations = [(path, stamp, self.stable(path, stamp, now)) for path, stamp in candidates]
        self.observed = {path: value for path, value in self.observed.items() if path == weights or path in clips}
        present = set(clips.values())
        self.ids = {stamp: value for stamp, value in self.ids.items() if stamp in present}
        if not active:
            self.message("等待初始权重 inbox/best.pt")
            try:
                if weights.is_file() and weights.stat().st_size > 0 and self.stable(weights, signature(weights), now):
                    self.submit(f"weights:{signature(weights)}", now, "install")
            except FileNotFoundError:
                pass
            return
        if not self.recordings.is_dir():
            self.message(f"等待双目录像目录 {self.recordings}")
            return
        acceptance = self.root / "data/acceptance"
        if not all(any(p.is_file() for p in (acceptance / name).rglob("*")) for name in ("images", "labels")):
            self.message(f"等待验收图片和标注 {acceptance}")
            return
        if any(not quiet for _, _, quiet in observations):
            self.message("等待双目录像停止写入")
            return
        for clip, stamp, _ in observations:
            try:
                if stamp not in self.ids:
                    if not complete_mp4(clip):
                        continue
                    self.ids[stamp] = content_id(clip)
                if signature(clip) != stamp:
                    continue
            except FileNotFoundError:
                continue
            if self.submit(f"clip:{self.ids[stamp]}", now, "learn", "--video", str(clip)):
                return
        self.message("监听新的双目录像")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=HERE)
    parser.add_argument("--recordings", type=Path, default=DEFAULT_RECORDINGS)
    parser.add_argument("--poll", type=float, default=5)
    parser.add_argument("--settle", type=float, default=30)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--rotate", type=int, choices=(0, 180), default=180)
    args = parser.parse_args()
    if not all(math.isfinite(n) and n > 0 for n in (args.poll, args.settle)) or args.epochs < 1:
        parser.error("轮数和等待时间必须大于零")
    root = args.root.resolve()
    # flock 在训练子进程退出前保持由监听进程持有。
    import fcntl

    with (root / ".watch.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("已有自动训练监听进程")

        def run(*command):
            options = ["--epochs", str(args.epochs), "--rotate", str(args.rotate)] if command[0] == "learn" else []
            return subprocess.run([
                sys.executable, "-uB", str(HERE / "pipeline.py"), "--root", str(root), *command, *options,
            ], cwd=root, check=False).returncode

        queue = AutoWatch(root, args.recordings.resolve(), args.settle, run)
        print(f"监听目录：{queue.recordings}", flush=True)
        while True:
            queue.tick(time.time())
            time.sleep(args.poll)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
