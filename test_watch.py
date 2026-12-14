import struct
import tempfile
import unittest
from pathlib import Path

import watch


def box(kind, payload=b""):
    return struct.pack(">I4s", 8 + len(payload), kind) + payload


def video_bytes(finalized=True):
    stream = box(b"ftyp", b"isom") + box(b"moov") + box(b"moof") + box(b"mdat", b"frame")
    return stream + box(b"mfra") if finalized else stream


class WatchTests(unittest.TestCase):
    def test_fragmented_recording_waits_for_ffmpeg_trailer(self):
        with tempfile.TemporaryDirectory() as tmp:
            clip = Path(tmp) / "stereo.mp4"
            clip.write_bytes(video_bytes(False))
            self.assertFalse(watch.complete_mp4(clip))
            clip.write_bytes(video_bytes())
            self.assertTrue(watch.complete_mp4(clip))
            clip.write_bytes(video_bytes()[:-1])
            self.assertFalse(watch.complete_mp4(clip))

    def test_preexisting_recording_is_skipped_and_new_clip_runs_once_after_restart(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            recordings = root / "recordings"
            recordings.mkdir()
            (recordings / "old.mp4").write_bytes(video_bytes())
            (root / "active.json").touch()
            (root / "data/acceptance/images").mkdir(parents=True)
            (root / "data/acceptance/labels").mkdir(parents=True)
            (root / "data/acceptance/images/reference.jpg").touch()
            (root / "data/acceptance/labels/reference.txt").touch()
            calls = []
            queue = watch.AutoWatch(root, recordings, 30, lambda *args: calls.append(args) or 0)
            queue.tick(100)
            new = recordings / "new.mp4"
            new.write_bytes(video_bytes(False))
            queue.tick(102)
            queue.tick(140)
            self.assertEqual(calls, [])
            new.write_bytes(video_bytes() + box(b"free"))
            queue.tick(141)
            queue.tick(170)
            self.assertEqual(calls, [])
            queue.tick(172)
            self.assertEqual(calls, [("learn", "--video", str(new))])
            restarted = watch.AutoWatch(root, recordings, 30, lambda *args: calls.append(args) or 0)
            restarted.tick(200)
            restarted.tick(240)
            self.assertEqual(len(calls), 1)

    def test_waits_for_stable_weights_and_retries_temporarily_failed_job(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            recordings = root / "recordings"
            recordings.mkdir()
            (root / "inbox").mkdir()
            events = []

            def run(*args):
                events.append(args[0])
                if events == ["install"]:
                    return 1
                (root / "active.json").touch()
                return 0

            queue = watch.AutoWatch(root, recordings, 30, run)
            queue.tick(100)
            (root / "inbox/best.pt").write_bytes(b"checkpoint")
            queue.tick(110)
            queue.tick(130)
            self.assertEqual(events, [])
            queue.tick(141)
            queue.tick(200)
            self.assertEqual(events, ["install"])
            queue.tick(202)
            self.assertEqual(events, ["install", "install"])
            queue.tick(240)
            self.assertEqual(events, ["install", "install"])


if __name__ == "__main__":
    unittest.main()
