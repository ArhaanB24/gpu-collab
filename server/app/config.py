"""Run and model configuration: the authoritative validator for what the host uploads.

Separate from room.py because it is a pure data contract shared with the web parser
(web/src/lib/train/runFile.ts): both read byte-identical copies of limits.json.
"""

import math
import hashlib
import json
from functools import cached_property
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


class DenseLayer(BaseModel, extra="forbid"):
    type: Literal["dense"]


class LinearLayer(BaseModel, extra="forbid"):
    type: Literal["nn.Linear"]
    bias: bool = True


class GeluLayer(BaseModel, extra="forbid"):
    type: Literal["gelu"]


Layer = Annotated[
    AttentionLayer | MlpLayer | ConvLayer | DenseLayer | GeluLayer | LinearLayer,
    Field(discriminator="type"),
]


def layer_param_count(d: int, layer: Layer) -> int:
    norm = 2 * d
    if isinstance(layer, AttentionLayer):
        return norm + d * 3 * d + 3 * d + d * d + d
    if isinstance(layer, MlpLayer):
        return norm + d * layer.hidden + layer.hidden + layer.hidden * d + d
    if isinstance(layer, LinearLayer):
        return d * d + (d if layer.bias else 0)
    if isinstance(layer, DenseLayer):
        return norm + d * d + d
    if isinstance(layer, GeluLayer):
        return norm
    return norm + d * layer.kernel + d


class ModelCfg(BaseModel):
    vocab: int
    dModel: int
    seqLen: int
    initStd: float = Field(gt=0, le=1)
    layers: list[Layer]
    hiddenWidths: list[int] | None = None
    activations: (
        list[
            Literal[
                "relu",
                "sigmoid",
                "tanh",
                "leaky_relu",
                "elu",
                "gelu",
                "silu",
                "softplus",
                "linear",
                "softmax",
            ]
        ]
        | None
    ) = None
    outputActivation: Literal["sigmoid", "softmax"] | None = None

    @model_validator(mode="after")
    def check_shape(self) -> "ModelCfg":
        _within(self.vocab, LIMITS["vocab"], "vocab")
        if self.hiddenWidths is not None:
            if self.activations is not None and len(self.activations) != len(
                self.hiddenWidths
            ):
                raise ValueError("one activation is required per hidden layer")
            if self.outputActivation == "sigmoid" and self.vocab != 2:
                raise ValueError("sigmoid output requires two classes")
            _within(self.dModel, [1, 8192], "inputs")
            if (
                self.seqLen != 1
                or self.layers
                or len(self.hiddenWidths) >= LIMITS["maxLayers"]
            ):
                raise ValueError("invalid classifier architecture")
            for width in self.hiddenWidths:
                _within(width, [1, 32768], "hidden width")
            return self
        if self.activations is not None or self.outputActivation is not None:
            raise ValueError("classifier activations require a classification model")
        if not self.layers:
            raise ValueError("model needs at least 1 layer")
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
        if self.hiddenWidths is not None:
            widths = [
                d,
                *self.hiddenWidths,
                1 if self.outputActivation == "sigmoid" else self.vocab,
            ]
            return sum((a + 1) * b for a, b in zip(widths, widths[1:]))
        fixed = (self.vocab + self.seqLen) * d + 2 * d + d * self.vocab
        return fixed + sum(layer_param_count(d, layer) for layer in self.layers)

    @property
    def tensor_count(self) -> int:
        """Parameter tensors, i.e. entries in a data-mode weight checksum."""
        if self.hiddenWidths is not None:
            return 2 * (len(self.hiddenWidths) + 1)
        per_layer = {
            AttentionLayer: 6,
            MlpLayer: 6,
            ConvLayer: 4,
            DenseLayer: 4,
            LinearLayer: 2,
            GeluLayer: 2,
        }
        return 5 + sum(
            1
            if isinstance(layer, LinearLayer) and not layer.bias
            else per_layer[type(layer)]
            for layer in self.layers
        )


class ByteBpe(BaseModel, extra="forbid"):
    type: Literal["bpe"]
    merges: list[tuple[int, int]] = Field(max_length=256)

    @model_validator(mode="after")
    def check_merges(self) -> "ByteBpe":
        if len(set(self.merges)) != len(self.merges):
            raise ValueError("duplicate BPE merge")
        for i, pair in enumerate(self.merges):
            if any(token < 0 or token >= 256 + i for token in pair):
                raise ValueError("invalid BPE merge reference")
        return self


class RunCfg(BaseModel):
    tokenizer: ByteBpe | None = None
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
    corpus: str

    @cached_property
    def corpus_digest(self) -> str:
        return hashlib.sha256(self.corpus.encode()).hexdigest()[:12]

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
        if self.model.hiddenWidths is not None:
            if self.parallelism != "data" or self.tokenizer or not self.corpus.strip():
                raise ValueError(
                    "classification requires numeric CSV and data parallelism"
                )
            for i, row in enumerate(self.corpus.strip().splitlines(), 1):
                values = row.split(",")
                if len(values) != self.model.dModel + 1:
                    raise ValueError(f"wrong column count on CSV row {i}")
                numbers = [float(v) for v in values]
                if not all(
                    math.isfinite(v) and abs(v) <= 3.4028235e38 for v in numbers
                ):
                    raise ValueError(f"invalid numeric value on CSV row {i}")
                if (
                    not numbers[-1].is_integer()
                    or not 0 <= numbers[-1] < self.model.vocab
                ):
                    raise ValueError(f"invalid class ID on CSV row {i}")
            return self
        if self.tokenizer:
            if self.model.vocab != 256 + len(self.tokenizer.merges) or any(
                ord(token) >= self.model.vocab for token in self.corpus
            ):
                raise ValueError("invalid encoded BPE corpus or vocabulary size")
        elif len(set(self.corpus)) != self.model.vocab:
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
