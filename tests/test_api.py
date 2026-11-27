"""Check the public API's validation and that CLI flags reach the same implementation."""

from pathlib import Path

import pytest

from rbi import generate, infer


@pytest.mark.parametrize("kwargs", [{"width": 31}, {"height": 0}, {"max_frames": 0}, {"offload": "invalid"}])
def test_api_rejects_invalid_settings_before_loading_models(tmp_path, kwargs):
    with pytest.raises(ValueError):
        generate("missing.mp4", output=tmp_path / "output.mp4", **kwargs)


def test_api_preserves_existing_output(tmp_path):
    output = tmp_path / "existing.mp4"
    output.write_bytes(b"existing result")
    with pytest.raises(FileExistsError):
        generate("missing.mp4", output=output)
    assert output.read_bytes() == b"existing result"


def test_cli_forwards_generation_options(monkeypatch, capsys):
    captured = {}

    def fake_generate(input_video, **kwargs):
        captured.update(input=input_video, **kwargs)
        return kwargs["output"]

    monkeypatch.setattr(infer, "generate", fake_generate)
    monkeypatch.setattr(
        "sys.argv",
        [
            "rbi.infer",
            "input.mp4",
            "--output",
            "out.mp4",
            "--width",
            "416",
            "--height",
            "256",
            "--max-frames",
            "81",
            "--seed",
            "7",
            "--offload",
            "cpu",
            "--no-vae-tiling",
            "--models",
            "custom.json",
        ],
    )
    infer.main()
    assert captured == dict(
        input=Path("input.mp4"),
        output=Path("out.mp4"),
        width=416,
        height=256,
        max_frames=81,
        seed=7,
        offload="cpu",
        vae_tiling=False,
        models=Path("custom.json"),
    )
    assert capsys.readouterr().out.strip() == "out.mp4"
