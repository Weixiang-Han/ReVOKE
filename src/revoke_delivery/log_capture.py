"""Capture Python-module invocations just like the shell launchers."""
from __future__ import annotations

import argparse
from datetime import datetime
import os
from pathlib import Path
import shlex
import subprocess
import sys


def logged_main(module: str, main) -> int:
    if os.environ.get("REVOKE_LOG_CAPTURED") == "1":
        return main()
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--output")
    args, _ = parser.parse_known_args()
    if not args.output or "--help" in sys.argv or "-h" in sys.argv:
        return main()
    output = Path(args.output).expanduser().resolve()
    log_path = Path(str(output) + ".log")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, "-u", "-m", module, *sys.argv[1:]]
    environment = dict(os.environ, REVOKE_LOG_CAPTURED="1")
    with log_path.open("ab", buffering=0) as log:
        def forward(data):
            log.write(data)
            sys.stdout.buffer.write(data)
            sys.stdout.buffer.flush()
        forward(f"[launch] start={datetime.now().astimezone().isoformat()} command={shlex.join(command)}\n".encode())
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                   env=environment)
        try:
            while data := process.stdout.read1(65536):
                forward(data)
            status = process.wait()
        except BaseException:
            process.terminate()
            process.wait()
            raise
        forward(f"[launch] end={datetime.now().astimezone().isoformat()} exit_code={status}\n".encode())
    return status
