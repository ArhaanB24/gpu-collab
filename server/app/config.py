"""Run and model configuration: the authoritative validator for what the host uploads.

Separate from room.py because it is a pure data contract shared with the web parser
(web/src/lib/train/runFile.ts): both read byte-identical copies of limits.json.
"""

import json
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, Field, field_validator, model_validator

# Byte-identical to web/src/lib/train/limits.json (pinned by tests/test_limits.py) so the
# browser parser and this authoritative validator accept and reject the same configs.
LIMITS = json.loads((Path(__file__).parent / "limits.json").read_text())


def _within(value: int, bounds: list[int], name: str) -> int:
    low, high = bounds
    if not low <= value <= high:
        raise ValueError(f"{name} must be between {low} and {high}")
    return value


class AttentionLayer(BaseModel, extra="forbid"):
    type: Literal["attention"]
    heads: int

    @field_validator("heads")
    @classmethod
    def heads_in_range(cls, v: int) -> int:
        return _within(v, LIMITS["layers"]["attention"]["heads"], "heads")


class MlpLayer(BaseModel, extra="forbid"):
    type: Literal["mlp"]
    hidden: int

    @field_validator("hidden")
    @classmethod
    def hidden_in_range(cls, v: int) -> int:
        return _within(v, LIMITS["layers"]["mlp"]["hidden"], "hidden")


class ConvLayer(BaseModel, extra="forbid"):
    type: Literal["conv"]
    kernel: int

    @field_validator("kernel")
    @classmethod
    def kernel_in_range(cls, v: int) -> int:
        return _within(v, LIMITS["layers"]["conv"]["kernel"], "kernel")


Layer = Annotated[AttentionLayer | MlpLayer | ConvLayer, Field(discriminator="type")]


def layer_param_count(d: int, layer: Layer) -> int:
    norm = 2 * d
    if isinstance(layer, AttentionLayer):
        return norm + d * 3 * d + 3 * d + d * d + d
    if isinstance(layer, MlpLayer):
        return norm + d * layer.hidden + layer.hidden + layer.hidden * d + d
    return norm + d * layer.kernel + d


class ModelCfg(BaseModel):
    vocab: int
    dModel: int
    seqLen: int
    initStd: float = Field(gt=0, le=1)
    layers: list[Layer] = Field(min_length=1)

    @model_validator(mode="after")
    def check_shape(self) -> "ModelCfg":
        _within(self.vocab, LIMITS["vocab"], "vocab")
        _within(self.dModel, LIMITS["dModel"], "dModel")
        _within(self.seqLen, LIMITS["seqLen"], "seqLen")
        if len(self.layers) > LIMITS["maxLayers"]:
            raise ValueError(
                f"model has {len(self.layers)} layers; the limit is {LIMITS['maxLayers']}"
            )
        for layer in self.layers:
            if isinstance(layer, AttentionLayer) and self.dModel % layer.heads:
                raise ValueError("attention heads must divide dModel")
        return self

    @property
    def param_count(self) -> int:
        d = self.dModel
        fixed = (self.vocab + self.seqLen) * d + 2 * d + d * self.vocab
        return fixed + sum(layer_param_count(d, layer) for layer in self.layers)

    @property
    def tensor_count(self) -> int:
        """Parameter tensors, i.e. entries in a data-mode weight checksum."""
        per_layer = {AttentionLayer: 6, MlpLayer: 6, ConvLayer: 4}
        return 5 + sum(per_layer[type(layer)] for layer in self.layers)


MAX_CORPUS_CHARS = LIMITS["maxCorpusChars"]


class RunCfg(BaseModel):
    parallelism: Literal["pipeline", "data"] = "pipeline"
    model: ModelCfg
    microbatchSize: int
    microbatches: int
    steps: int
    seed: int = Field(ge=0, le=2**31)
    lr: float = Field(gt=0, le=1)
    adamEps: float = Field(gt=0, le=1)
    # Data mode only. bf16 halves gradient traffic; syncEvery > 1 averages weights every N steps.
    gradientPrecision: Literal["bf16", "f32"] = "bf16"
    syncEvery: int = 1
    corpus: str = Field(max_length=MAX_CORPUS_CHARS)

    @model_validator(mode="after")
    def check_training(self) -> "RunCfg":
        caps = LIMITS["training"][self.parallelism]
        _within(self.microbatchSize, caps["microbatchSize"], "microbatchSize")
        _within(self.microbatches, caps["microbatches"], "microbatches")
        _within(self.steps, LIMITS["training"]["steps"], "steps")
        if self.parallelism == "pipeline" and self.syncEvery != 1:
            raise ValueError("syncEvery only applies to data parallelism")
        _within(self.syncEvery, LIMITS["training"]["data"]["syncEvery"], "syncEvery")
        if self.parallelism == "pipeline":
            boundary = self.microbatchSize * self.model.seqLen * self.model.dModel * 4
            if boundary > LIMITS["maxBoundaryBytes"]:
                raise ValueError(
                    "one pipeline stage boundary exceeds the 8 MB frame limit; "
                    "lower microbatchSize or seqLen, or use data parallelism"
                )
        return self

    @model_validator(mode="after")
    def corpus_matches_model(self) -> "RunCfg":
        # vocab is derived from the text on every device; a mismatch would train on wrong shapes.
        if len(set(self.corpus)) != self.model.vocab:
            raise ValueError(
                "model.vocab must equal the number of distinct characters in the corpus"
            )
        if len(self.corpus) < self.model.seqLen + 2:
            raise ValueError("corpus is shorter than one training sequence")
        return self

    @property
    def gradient_dtype(self) -> str:
        """dtype of param_grad frames; weight averaging (syncEvery > 1) stays f32."""
        return (
            "bf16"
            if self.gradientPrecision == "bf16" and self.syncEvery == 1
            else "f32"
        )

    @property
    def exchange_label(self) -> str:
        """Benchmark label: runs with different exchange settings are not comparable rows."""
        if self.parallelism == "pipeline":
            return ""
        if self.syncEvery > 1:
            return f"f32 weights every {self.syncEvery} steps"
        return f"{self.gradientPrecision} gradients every step"

    @property
    def tokens_per_step(self) -> int:
        return self.microbatches * self.microbatchSize * self.model.seqLen

    @property
    def tensor_shape(self) -> tuple[int, int]:
        return (self.microbatchSize * self.model.seqLen, self.model.dModel)
