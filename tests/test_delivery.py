from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from revoke_delivery.model_package import validate_package  # noqa: E402
from revoke_delivery.runtime import core_environment  # noqa: E402
from revoke_delivery.reports import concise_report
from revoke_delivery.settings import select_model, model_path
from revoke_delivery.provenance import verify_model
from revoke_delivery.runtime import dump_json


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


class DeliveryTest(unittest.TestCase):
    def test_level_2_environment_definition(self):
        self.assertTrue((ROOT / "environment.yml").is_file())
        requirements = (ROOT / "requirements.txt").read_text(encoding="utf-8").lower()
        self.assertNotIn("flash-attn", requirements)
        self.assertNotIn("deepspeed", requirements)

    def test_algorithm_spec_follows_required_sections(self):
        specification = (ROOT / "ALGORITHM_SPEC.md").read_text(encoding="utf-8")
        self.assertEqual(specification.count("## 1. 业务问题"), 2)
        self.assertEqual(specification.count("## 2. 输入"), 2)
        self.assertEqual(specification.count("## 3. 输出"), 2)
        self.assertEqual(specification.count("## 4. 完整示例"), 2)
        self.assertEqual(specification.count("## 5. 运行环境"), 2)
        self.assertEqual(specification.count("## 6. 预期输出示例"), 2)
        self.assertNotIn("限制与结果解释", specification)

    def test_documented_expected_outputs_exist(self):
        expected_paths = (
            "examples/expected_outputs/training_report.json",
            "examples/protected_model/manifest.json",
            "examples/expected_outputs/revoke_evaluation_report.json",
            "examples/expected_outputs/revoked_model/manifest.json",
        )
        for relative in expected_paths:
            self.assertTrue((ROOT / relative).is_file(), relative)

    def test_executed_outputs_have_portable_metadata(self):
        for relative in (
            "runs/protected/protected_model/adapter/adapter_config.json",
            "runs/protected/protected_model/baseline/pre_forget_summary.json",
            "runs/protected/protected_model/baseline/base_model_forget_metrics.json",
        ):
            path = ROOT / relative
            if path.is_file():
                self.assertNotIn("/data1/", path.read_text(encoding="utf-8"), relative)
                self.assertNotIn("/home/", path.read_text(encoding="utf-8"), relative)

    def test_local_rouge_matches_existing_metric_script(self):
        metric_path = ROOT / "core" / "rouge" / "rouge.py"
        self.assertTrue(metric_path.is_file())
        self.assertEqual(
            sha256(metric_path),
            "bcbe912c97c80e1336cf75e33cc79a857bf93a5ffa63ee1fc1012f7aaaea3d89",
        )

    def test_core_environment_uses_local_mobv_encoder(self):
        with tempfile.TemporaryDirectory() as temp_root:
            with patch("revoke_delivery.runtime.DELIVERY_ROOT", Path(temp_root)):
                environment = core_environment(Path(temp_root) / "work")
                self.assertEqual(
                    Path(environment["REVOKE_MOBV_ENCODER"]).resolve(),
                    (ROOT / "assets" / "VLMs" / "CLIP").resolve(),
                )

    def test_adapted_core_inventory(self):
        manifest = load_json(ROOT / "core" / "DELIVERY_SHA256.json")
        for relative, expected in manifest["files"].items():
            self.assertEqual(sha256(ROOT / "core" / relative), expected, relative)

    def test_model_selection_is_dynamic(self):
        try:
            select_model("intern")
            self.assertEqual(model_path().name, "Intern-S2-Preview")
            select_model("qwen")
            self.assertEqual(model_path().name, "qwen3")
        finally:
            select_model("qwen")

    def test_summary_averages_percentage_points(self):
        details = load_json(ROOT / "examples/expected_outputs/evaluation_details.json")
        verification = {"status": "verified", "model": "fixture", "content_sha256": "fixture"}
        summary = concise_report(details, verification, "evaluation_details.json")
        self.assertAlmostEqual(summary["metrics"]["generation_rate_reduction_pp"]["value"],
                               (13.333333333333334 + 26.666666666666668 + 24 + 74 * 3 + 72 * 3) / 9)
        self.assertEqual(summary["metrics"]["forgetting_completion_percent"]["value"],
                         details["forgetting"]["average_completion_percent"])
        self.assertNotIn("robustness", summary)

    def test_model_identity_rejects_modified_weights(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dump_json(root / "config.json", {"model_type": "qwen3_vl"})
            dump_json(root / "model.safetensors.index.json", {"weight_map": {"w": "weight.json"}})
            dump_json(root / "weight.json", {"weight": 1})
            with patch("revoke_delivery.provenance.model_path", return_value=root):
                identity = verify_model()
                self.assertEqual(verify_model(identity)["content_sha256"], identity["content_sha256"])
                dump_json(root / "weight.json", {"weight": 2})
                with self.assertRaisesRegex(ValueError, "differs"):
                    verify_model(identity)

    def test_published_json_does_not_modify_hardlinked_source(self):
        from revoke_delivery.model_package import link_or_copy
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, destination = root / "source.json", root / "destination.json"
            dump_json(source, {"value": "original"})
            link_or_copy(source, destination)
            dump_json(destination, {"value": "changed"})
            self.assertEqual(load_json(source)["value"], "original")

    def test_prebuilt_protected_model_is_complete(self):
        manifest = validate_package(ROOT / "examples" / "protected_model")
        self.assertEqual(manifest["fixed_scope"]["dataset"], "mllmu")
        self.assertEqual(manifest["fixed_scope"]["forget_ratio"], 5)

    def test_model_asset_uses_real_directory_without_alias_symlink(self):
        model_dir = ROOT / "assets" / "VLMs" / "qwen3"
        self.assertTrue(model_dir.is_dir())
        self.assertTrue((model_dir / "config.json").is_file())
        self.assertFalse((ROOT / "assets" / "VLMs" / "Qwen3-VL-8B-Instruct").is_symlink())

    def test_expected_revoked_model_is_complete(self):
        manifest = validate_package(
            ROOT / "examples" / "expected_outputs" / "revoked_model",
            expected_type="revoked_model",
        )
        self.assertEqual(manifest["revocation"]["split"], "mllmu_forget_5")
        self.assertTrue(
            (ROOT / "examples" / "expected_outputs" / "revoked_model" / "state" / "user_keys.json").is_file()
        )

    def test_json_outputs_have_no_device_absolute_paths(self):
        roots = [ROOT / "config", ROOT / "examples"]
        for search_root in roots:
            for path in search_root.rglob("*.json"):
                text = path.read_text(encoding="utf-8")
                self.assertNotIn("/data1/", text, str(path))
                self.assertNotIn("/home/", text, str(path))

    def test_expected_training_metrics_are_preserved(self):
        report = load_json(ROOT / "examples" / "expected_outputs" / "training_details.json")
        metrics = report["protected_model_performance"]
        self.assertEqual(metrics["forget_clf_accuracy"], 0.512)
        self.assertEqual(metrics["forget_gen_rouge1"], 0.5319049115575205)
        self.assertEqual(metrics["retain_clf_accuracy"], 0.529957805907173)
        self.assertEqual(metrics["retain_gen_rouge1"], 0.5126101214989356)

    def test_expected_revoke_metrics_are_preserved(self):
        report = load_json(
            ROOT / "examples" / "expected_outputs" / "evaluation_details.json"
        )
        self.assertEqual(report["forgetting"]["classification"]["revoked"], 0.336)
        self.assertEqual(
            report["forgetting"]["generation"]["revoked"],
            0.24282115146226954,
        )
        self.assertEqual(
            report["retention"]["classification"]["relative_drop_percent"],
            0.7961783439490558,
        )
        self.assertEqual(
            report["retention"]["generation"]["relative_drop_percent"],
            0.7050631806867685,
        )
        self.assertEqual(report["robustness"]["ape"]["generation_rate_before"], 0.13333333333333333)
        self.assertEqual(report["robustness"]["sua_ape"]["generation_rate_before"], 0.26666666666666666)
        self.assertEqual(report["robustness"]["cross_user_sua"]["generation_rate_before"], 0.24)
        self.assertEqual(report["robustness"]["bap"]["budgets"]["100"]["generation_rate_before"], 0.74)
        self.assertEqual(report["robustness"]["sga"]["budgets"]["100"]["generation_rate_before"], 0.72)


if __name__ == "__main__":
    unittest.main()
