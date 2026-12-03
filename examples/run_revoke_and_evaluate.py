import json
from pathlib import Path

from revoke_delivery.revoke_and_evaluate import main


if __name__ == "__main__":
    protected_model = Path("examples/protected_model")
    output = Path("runs/revoked")
    status = main([
        "--input", str(protected_model),
        "--output", str(output),
    ])
    if status != 0:
        raise SystemExit(status)
    report = json.loads((output / "revoke_evaluation_report.json").read_text(encoding="utf-8"))
    print(json.dumps(report, ensure_ascii=False, indent=2))
