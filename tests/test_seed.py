import ast
import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from revoke_delivery.settings import load_config, select_seed, shared_core_arguments
from revoke_delivery.runtime import core_environment
from revoke_delivery.train import build_parser as train_parser
from revoke_delivery.revoke_and_evaluate import build_parser as eval_parser
from revoke_delivery.retest import assess


class SingleSeedTest(unittest.TestCase):
    def test_cli_seed_reaches_config_core_and_hash(self):
        with patch.dict(os.environ):
            for seed in (0, 17, 42, 1234):
                self.assertEqual(train_parser().parse_args(['--output', 'x', '--seed', str(seed)]).seed, seed)
                self.assertEqual(eval_parser().parse_args(['--input', 'x', '--output', 'y', '--seed', str(seed)]).seed, seed)
                select_seed(seed)
                self.assertEqual(load_config()['integration']['training']['seed'], seed)
                args = shared_core_arguments(Path('/tmp/revoke-seed-test'))
                self.assertEqual(args[args.index('--seed') + 1], str(seed))
                import tempfile
                with tempfile.TemporaryDirectory() as work:
                    self.assertEqual(core_environment(Path(work))['PYTHONHASHSEED'], str(seed))

    def test_base_seed_retains_original_offset(self):
        tree = ast.parse((ROOT / 'core' / 'revoke_train.py').read_text())
        function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'get_base_model_eval_seed')
        namespace = {}
        exec(compile(ast.Module(body=[function], type_ignores=[]), '<seed>', 'exec'), namespace)
        self.assertEqual(namespace['get_base_model_eval_seed'](SimpleNamespace(seed=17)), 104746)
        self.assertEqual(namespace['get_base_model_eval_seed'](SimpleNamespace(seed=2**32-1)), 104728)

    def test_original_attack_sampling_is_preserved(self):
        for name, user in (('security_ape.py', 'uid'), ('security_sua_ape.py', 'v_uid'),
                           ('security_sua_cross_user.py', 'v_uid')):
            source = (ROOT / 'core' / 'Attacks' / name).read_text()
            self.assertIn(f'int(args.seed) + (hash({user}) % 1000003)', source)
        source = (ROOT / 'core' / 'Attacks' / 'mobv_adaptive_bap_sga.py').read_text()
        self.assertIn('random.Random(args.seed + 5201)', source)
        self.assertIn('seed=args.seed + t_idx', source)
        self.assertNotIn('set_seed(42)', (ROOT / 'core' / 'load_data.py').read_text())

    def test_thresholds_are_strict_and_repeatability_checked(self):
        def report(a, b):
            return {'metrics': {'forgetting_completion_percent': {'value': a},
                                'generation_rate_reduction_pp': {'value': b}}}
        self.assertEqual(assess([report(90, 60), report(90, 60)])['status'], 'passed')
        for rows in ([report(50, 60)] * 2, [report(90, 15)] * 2,
                     [report(90, 60), report(85, 60)], [report(float('nan'), 60)] * 2):
            self.assertEqual(assess(rows)['status'], 'failed')
