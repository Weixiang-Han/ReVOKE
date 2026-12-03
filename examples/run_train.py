import json
from pathlib import Path

from revoke_delivery.train import main


if __name__ == "__main__":
    output = Path("runs/protected")
    status = main(["--output", str(output)])
    if status != 0:
        raise SystemExit(status)
    report = json.loads((output / "training_report.json").read_text(encoding="utf-8"))
    print(json.dumps(report, ensure_ascii=False, indent=2))
