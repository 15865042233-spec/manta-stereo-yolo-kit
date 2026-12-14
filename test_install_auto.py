import unittest
from pathlib import PurePosixPath

import install_auto


class InstallAutoTests(unittest.TestCase):
    def test_unit_points_to_requested_video_directory_and_interpreter(self):
        unit = install_auto.unit_text(
            "/home/manta/.venv/bin/python3", PurePosixPath("/home/manta/Manta Kit"),
            PurePosixPath("/home/manta/recordings/stereo"), "manta", 1, 0,
        )
        self.assertIn("User=manta\n", unit)
        self.assertIn(
            'ExecStart="/home/manta/.venv/bin/python3" "-uB" "/home/manta/Manta Kit/watch.py" '
            '"--recordings" "/home/manta/recordings/stereo" "--epochs" "1" "--rotate" "0"',
            unit,
        )
        self.assertIn("Restart=on-failure", unit)
        self.assertIn("WantedBy=multi-user.target", unit)


if __name__ == "__main__":
    unittest.main()
