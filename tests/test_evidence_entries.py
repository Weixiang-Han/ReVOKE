"""Exercise actual entry-point report/footer hooks without GPU inference."""
from contextlib import ExitStack, contextmanager, redirect_stdout
import copy
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from revoke_delivery import train, revoke_and_evaluate as evaluate
from revoke_delivery.evidence import PRE_MARKER, POST_MARKER, emit_footer, training_footer, read_footer, evaluation_footer


class EntryEvidenceTest(unittest.TestCase):
    def test_new_outputs_use_same_footer_and_report_format_for_both_models(self):
        for model in ("qwen", "intern"):
            folder = ROOT / "validation" / model
            pre = json.loads((folder / "training_details.json").read_text())
            post = json.loads((folder / "evaluation_details.json").read_text())
            verification = post["model_verification"]
            manifest = {"fixed_scope": post["scope"], "identifiers": post["identifiers"]}
            with tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)

                @contextmanager
                def work(*args):
                    yield root

                @contextmanager
                def stage(path):
                    path.mkdir()
                    yield path

                for module, mode, source in ((train, "protected", pre), (evaluate, "revoked", post)):
                    output = root / mode
                    log = root / (mode + ".log")
                    with ExitStack() as stack:
                        stack.enter_context(patch.object(module, "require_runtime_assets"))
                        stack.enter_context(patch.object(module, "execution_record", return_value={}))
                        stack.enter_context(patch.object(module, "verify_model", return_value=verification))
                        stack.enter_context(patch.object(module, "resolve_new_output", return_value=(output, False)))
                        stack.enter_context(patch.object(module, "temporary_work", side_effect=work))
                        stack.enter_context(patch.object(module, "staged_output", side_effect=stage))
                        stack.enter_context(patch.object(module, "run_core"))
                        stack.enter_context(patch.object(module, "find_exactly_one", return_value=root / "unused.json"))
                        if module is train:
                            stack.enter_context(patch.object(module, "build_protected_package_from_work"))
                            stack.enter_context(patch.object(module, "build_training_report", side_effect=lambda *a, **k: copy.deepcopy(source)))
                            stack.enter_context(patch.object(module, "load_json", return_value={}))
                            arguments = ["--model", model, "--seed", "42", "--output", str(output)]
                        else:
                            stack.enter_context(patch.object(module, "validate_package", return_value=manifest))
                            stack.enter_context(patch.object(module, "materialize_protected_package"))
                            stack.enter_context(patch.object(module, "build_revoked_package", return_value=manifest))
                            stack.enter_context(patch.object(module, "build_revoke_evaluation_report", side_effect=lambda *a, **k: copy.deepcopy(source)))
                            arguments = ["--input", str(root / "protected/protected_model"), "--seed", "42", "--output", str(output)]
                        with log.open("w") as handle, redirect_stdout(handle):
                            self.assertEqual(module.main(arguments), 0)
                    expected = training_footer(source) if module is train else evaluation_footer(source)
                    self.assertEqual(read_footer(log, PRE_MARKER if module is train else POST_MARKER), expected)
                summary = json.loads((root / "revoked/revoke_evaluation_report.json").read_text())
                for key, metric in summary["metrics"].items():
                    self.assertAlmostEqual(metric["value"], summary["calculation_evidence"][key]["value"])
                self.assertEqual(summary["calculation_evidence"]["forgetting_completion_percent"]["tasks"]["classification"]["trained"]["file"], "../protected.log")


if __name__ == "__main__":
    unittest.main()
