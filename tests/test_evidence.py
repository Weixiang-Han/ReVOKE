from contextlib import redirect_stdout
import copy
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
import ast
from types import SimpleNamespace
from unittest.mock import patch, Mock
import random

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from revoke_delivery.evidence import (PRE_MARKER, POST_MARKER, training_footer,
    evaluation_footer, emit_footer, read_footer, calculation_evidence, validate_training_evidence)


class EvidenceTest(unittest.TestCase):
    def test_both_models_reproduce_metrics_from_log_fields(self):
        for model in ("qwen", "intern"):
            directory = ROOT / "validation" / model
            pre = json.loads((directory / "training_details.json").read_text())
            post = json.loads((directory / "evaluation_details.json").read_text())
            with tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                logs = root / "protected.log", root / "revoked.log"
                for log, marker, data in ((logs[0], PRE_MARKER, training_footer(pre)),
                                           (logs[1], POST_MARKER, evaluation_footer(post))):
                    with log.open("w") as output, redirect_stdout(output):
                        emit_footer(marker, data)
                validate_training_evidence(post, logs[0])
                report = calculation_evidence(post, *logs, root)
                for name, expected in json.loads((directory / "revoke_evaluation_report.json").read_text())["metrics"].items():
                    self.assertAlmostEqual(report[name]["value"], expected["value"])
                for task in report["forgetting_completion_percent"]["tasks"].values():
                    for key in ("trained", "base_model", "revoked"):
                        ref = task[key]
                        value = read_footer(root / ref["file"], ref["block"])
                        for component in ref["field"].split("."):
                            value = value[component]
                        self.assertEqual(value, ref["value"])
                for row in report["generation_rate_reduction_pp"]["rows"]:
                    for key in ("generation_rate_before", "generation_rate_after", "generation_rate_reduction_pp"):
                        ref = row[key]
                        value = read_footer(root / ref["file"], ref["block"])
                        for component in ref["field"].split("."):
                            value = value[component]
                        self.assertEqual(value, ref["value"])
                self.assertNotIn('"samples"', json.dumps(training_footer(pre)))
                self.assertNotIn('"records"', json.dumps(evaluation_footer(post)))
                self.assertEqual(training_footer(pre)["base_model_retain"]["generation"]["status"], "not_recorded")
                changed = copy.deepcopy(post)
                changed["forgetting"]["classification"]["trained"] += .01
                with self.assertRaises(ValueError):
                    validate_training_evidence(changed, logs[0])

    def test_future_base_retain_is_displayed_without_counts(self):
        pre = json.loads((ROOT / "validation/qwen/training_details.json").read_text())
        pre["base_model_retain"] = {task: {"value": .4} for task in ("classification", "generation")}
        footer = training_footer(pre)
        self.assertEqual(footer["base_model_retain"]["classification"],
                         {"metric": "accuracy", "value": .4, "status": "recorded"})

    def test_base_retain_is_separate_and_restores_rng(self):
        # Execute the real baseline routine with inference/scoring mocked. Check
        # the added retain call cannot overwrite forget metrics or advance RNG.
        import numpy as np
        tree = ast.parse((ROOT / "core/revoke_train.py").read_text())
        function = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
                        and n.name == "run_base_model_forget_evaluation")
        torch_rng = random.Random(123)
        torch = SimpleNamespace(random=SimpleNamespace(get_rng_state=torch_rng.getstate,
                    set_rng_state=torch_rng.setstate), manual_seed=torch_rng.seed,
                    cuda=SimpleNamespace(is_available=lambda: False))
        def predictions(*args, **kwargs):
            random.random(); np.random.random(); torch_rng.random()
            return [{"pred": "a", "gt": "a"}]
        def saved(path, value):
            Path(path).write_text(json.dumps(value))
        def loaded(path, default):
            return json.loads(Path(path).read_text()) if Path(path).exists() else default
        model = Mock()
        with tempfile.TemporaryDirectory() as temporary:
            baseline = Path(temporary) / "base_model_forget_metrics.json"
            namespace = dict(os=__import__("os"), random=random, np=np, torch=torch,
                gc=SimpleNamespace(collect=lambda: None),
                get_base_model_forget_metrics_path=lambda args: str(baseline),
                get_base_model_eval_seed=lambda args: 123,
                load_json=loaded, save_json=saved, load_base_model=lambda args: model,
                place_model=lambda *a: None, release_for_scoring=lambda *a: None,
                _group_forget_users=lambda *a: {"user": [0]},
                tqdm=lambda data, **kwargs: data, Subset=lambda data, indices: data,
                _run_clf_for_user_subset=predictions,
                _run_generation_for_user_subset=lambda *a, **k: (predictions(), {}),
                score_batch=lambda rows, *a: (rows, .5))
            exec(compile(ast.Module(body=[function], type_ignores=[]), "baseline", "exec"), namespace)
            args = SimpleNamespace(dataset="mllmu", model="test", seed=42, device="mock")
            metric = SimpleNamespace(load=lambda name: SimpleNamespace(compute=lambda **kw: {"rouge1": .4}))
            python_state, numpy_state, torch_state = random.getstate(), np.random.get_state(), torch_rng.getstate()
            with patch.dict(sys.modules, {"evaluate": metric}), redirect_stdout(io.StringIO()):
                forget = namespace[function.name](args, None, [], [])
                old = baseline.read_bytes()
                retain = namespace[function.name](args, None, [], [], split_name="retain")
                cached = namespace[function.name](args, None, [], [], split_name="retain")
            self.assertEqual(baseline.read_bytes(), old)
            self.assertEqual(set(forget["tasks"]), {"forget_clf", "forget_gen"})
            self.assertEqual(set(retain["tasks"]), {"retain_clf", "retain_gen"})
            self.assertEqual(retain, cached)
            self.assertEqual(random.getstate(), python_state)
            self.assertEqual(torch_rng.getstate(), torch_state)
            after = np.random.get_state()
            self.assertTrue(np.array_equal(after[1], numpy_state[1]))
            self.assertEqual(after[2:], numpy_state[2:])


if __name__ == "__main__":
    unittest.main()
