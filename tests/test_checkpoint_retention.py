"""Regression for an interval save and final save at the same optimizer step."""

import ast
from types import SimpleNamespace

from rbi.common import ROOT


def test_final_repeated_save_cannot_delete_newest_adapter(tmp_path):
    path = ROOT / "vendor/ltx/ltx-trainer/src/ltx_trainer/trainer.py"
    tree = ast.parse(path.read_text())
    method = next(
        n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "_cleanup_checkpoints"
    )
    namespace = {"logger": SimpleNamespace(info=lambda *args: None)}
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(path), "exec"), namespace)
    old, new = tmp_path / "step2.safetensors", tmp_path / "step3.safetensors"
    old.write_bytes(b"old")
    new.write_bytes(b"new")
    trainer = SimpleNamespace(
        _checkpoint_paths=[old, new, new], _config=SimpleNamespace(checkpoints=SimpleNamespace(keep_last_n=1))
    )
    namespace["_cleanup_checkpoints"](trainer)
    assert new.read_bytes() == b"new"
    assert not old.exists()
    assert trainer._checkpoint_paths == [new]
