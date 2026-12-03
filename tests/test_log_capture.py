import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class LogCaptureTest(unittest.TestCase):
    def test_python_entry_captures_stdout_stderr_children_and_exit_status_once(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "capture_fixture.py").write_text(
                "from revoke_delivery.log_capture import logged_main\n"
                "import subprocess,sys\n"
                "def main():\n"
                " print('stdout-evidence', flush=True)\n"
                " print('stderr-evidence', file=sys.stderr, flush=True)\n"
                " subprocess.run([sys.executable, '-c', \"print('child-evidence')\"])\n"
                " return 7\n"
                "raise SystemExit(logged_main('capture_fixture', main))\n")
            environment = dict(os.environ)
            environment.pop("REVOKE_LOG_CAPTURED", None)
            environment["PYTHONPATH"] = os.pathsep.join((str(ROOT / "src"), str(root)))
            output = root / "nested/result"
            result = subprocess.run([sys.executable, "-m", "capture_fixture", "--output", str(output)],
                                    env=environment, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            self.assertEqual(result.returncode, 7)
            log = Path(str(output) + ".log").read_bytes()
            self.assertEqual(log, result.stdout)
            for text in (b"stdout-evidence", b"stderr-evidence", b"child-evidence", b"exit_code=7"):
                self.assertEqual(log.count(text), 1)


if __name__ == "__main__":
    unittest.main()
