"""Mode-aware run limits. The web parser and this validator must accept and reject the same
configs, so both read byte-identical copies of limits.json; these tests pin that and the
mode-specific rules (no parameter cap, pipeline boundary size, data-mode microbatch caps)."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from app.config import RunCfg

ROOT = Path(__file__).resolve().parents[2]
CORPUS = "".join(chr(0x41 + i) for i in range(40)) * 5


def cfg(**over: object) -> dict:
    model = {
        "vocab": 40,
        "dModel": 16,
        "seqLen": 8,
        "initStd": 0.02,
        "layers": [{"type": "mlp", "hidden": 32}],
    }
    base = {
        "model": model,
        "microbatchSize": 1,
        "microbatches": 4,
        "steps": 2,
        "seed": 1,
        "lr": 0.01,
        "adamEps": 1e-3,
        "corpus": CORPUS,
    }
    model_over = over.pop("model", {})
    return {**base, **over, "model": {**model, **model_over}}


def test_limits_files_identical() -> None:
    web = ROOT / "web/src/lib/train/limits.json"
    server = ROOT / "server/app/limits.json"
    assert web.read_bytes() == server.read_bytes()


def test_parallelism_defaults_to_pipeline() -> None:
    assert RunCfg.model_validate(cfg()).parallelism == "pipeline"


def test_unknown_parallelism_rejected() -> None:
    with pytest.raises(ValidationError):
        RunCfg.model_validate(cfg(parallelism="both"))


@pytest.mark.parametrize("mode", ["data", "pipeline"])
def test_long_runs_accepted(mode: str) -> None:
    assert RunCfg.model_validate(cfg(parallelism=mode, steps=100_000)).steps == 100_000


def test_data_mode_large_model_accepted() -> None:
    big = {"dModel": 1024, "layers": [{"type": "mlp", "hidden": 4096}] * 8}
    run = RunCfg.model_validate(cfg(parallelism="data", model=big))
    assert run.model.param_count > 60_000_000


def test_wide_attention_heads_accepted() -> None:
    wide = {"dModel": 512, "layers": [{"type": "attention", "heads": 1}]}
    RunCfg.model_validate(cfg(model=wide))


def test_data_mode_microbatch_caps() -> None:
    RunCfg.model_validate(cfg(parallelism="data", microbatches=256, microbatchSize=64))
    with pytest.raises(ValidationError, match="between 1 and 32"):
        RunCfg.model_validate(cfg(parallelism="pipeline", microbatches=256))


def test_pipeline_boundary_limit() -> None:
    wide = {"dModel": 2048, "seqLen": 256, "layers": [{"type": "mlp", "hidden": 64}]}
    with pytest.raises(ValidationError, match="microbatchSize or seqLen"):
        RunCfg.model_validate(
            cfg(parallelism="pipeline", microbatchSize=8, model=wide, corpus=CORPUS * 2)
        )
    # The same shape is fine in data mode: activations never cross the network there.
    RunCfg.model_validate(
        cfg(parallelism="data", microbatchSize=8, model=wide, corpus=CORPUS * 2)
    )


def test_too_many_layers_rejected() -> None:
    many = {"layers": [{"type": "mlp", "hidden": 16}] * 257}
    with pytest.raises(ValidationError, match="limit is 256"):
        RunCfg.model_validate(cfg(model=many))


def test_exchange_options_default_to_bf16_every_step() -> None:
    run = RunCfg.model_validate(cfg(parallelism="data"))
    assert (run.gradientPrecision, run.syncEvery) == ("bf16", 1)


def test_exchange_options_accepted_in_data_mode() -> None:
    run = RunCfg.model_validate(
        cfg(parallelism="data", gradientPrecision="f32", syncEvery=16)
    )
    assert (run.gradientPrecision, run.syncEvery) == ("f32", 16)


@pytest.mark.parametrize(
    ("over", "message"),
    [
        ({"parallelism": "data", "gradientPrecision": "f16"}, "gradientPrecision"),
        ({"parallelism": "data", "syncEvery": 17}, "between 1 and 16"),
        ({"parallelism": "pipeline", "syncEvery": 2}, "only applies to data"),
    ],
)
def test_exchange_options_rejected(over: dict, message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        RunCfg.model_validate(cfg(**over))
