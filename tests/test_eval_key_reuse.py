"""Exercise saved-key loading without importing or allocating a VLM."""
import ast
import os
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import Mock, patch


SOURCE = Path(__file__).resolve().parents[1] / 'core' / 'revoke_train.py'


class EvalKeyReuseTest(unittest.TestCase):
    def test_saved_keys_load_without_model(self):
        tree = ast.parse(SOURCE.read_text())
        helper = next(node for node in tree.body if isinstance(node, ast.FunctionDef)
                      and node.name == 'load_eval_key_store')
        constructor = Mock()
        namespace = {'os': os, 'model_artifact_path': Mock(return_value='/saved/adapter.pth')}
        exec(compile(ast.Module(body=[helper], type_ignores=[]), str(SOURCE), 'exec'), namespace)
        args = types.SimpleNamespace(key_dim=64, device='cuda:0')
        with patch.dict(sys.modules, {'keyed_lora': types.SimpleNamespace(UserKeyStore=constructor)}):
            with patch.object(os.path, 'exists', return_value=True):
                result = namespace['load_eval_key_store'](args, 'selected')
        self.assertIs(result, constructor.return_value)
        constructor.assert_called_once_with(key_dim=64, device='cuda:0')
        result.load_keys.assert_called_once_with('/saved/adapter_keys.json')
        namespace['model_artifact_path'].assert_called_once_with(args, 'selected')

    def test_existing_model_branches_only_load_keys(self):
        tree = ast.parse(SOURCE.read_text())
        for name in ('evaluate_clf_with_mobv_keyed', 'evaluate_gen_with_mobv_keyed'):
            function = next(node for node in tree.body if isinstance(node, ast.FunctionDef)
                            and node.name == name)
            branch = next(node for node in function.body if isinstance(node, ast.If)
                          and ast.unparse(node.test) == 'model is None')
            calls = [node.func.id for statement in branch.orelse for node in ast.walk(statement)
                     if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)]
            self.assertEqual(calls, ['load_eval_key_store'], name)


if __name__ == '__main__':
    unittest.main()
