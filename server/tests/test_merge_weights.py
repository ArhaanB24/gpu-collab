import json
import struct

import pytest

from scripts.merge_weights import FORMAT, merge, read_safetensors


def stage_file(
    stage: int, stages: int, tensors: dict[str, list[float]], run_id: str = "r1"
) -> bytes:
    header: dict = {
        "__metadata__": {
            "format": FORMAT,
            "run_id": run_id,
            "stage": str(stage),
            "stages": str(stages),
            "steps": "2",
            "model": "{}",
            "vocab_chars": "[]",
        }
    }
    body = b""
    for name, values in tensors.items():
        raw = struct.pack(f"<{len(values)}f", *values)
        header[name] = {
            "dtype": "F32",
            "shape": [len(values)],
            "data_offsets": [len(body), len(body) + len(raw)],
        }
        body += raw
    encoded = json.dumps(header).encode()
    encoded += b" " * (-len(encoded) % 8)
    return struct.pack("<Q", len(encoded)) + encoded + body


def test_merge_combines_stages_in_one_file() -> None:
    merged = merge(
        [stage_file(0, 2, {"tok_emb": [1.0, 2.0]}), stage_file(1, 2, {"head.w": [3.0]})]
    )
    meta, tensors, _ = read_safetensors(merged)
    assert set(tensors) == {"tok_emb", "head.w"}
    assert struct.unpack("<f", tensors["head.w"]) == (3.0,)
    assert meta["run_id"] == "r1"


@pytest.mark.parametrize(
    "files,message",
    [
        ([stage_file(0, 2, {"a": [1.0]})], "missing stage"),
        (
            [stage_file(0, 2, {"a": [1.0]}), stage_file(0, 2, {"b": [1.0]})],
            "given twice",
        ),
        (
            [
                stage_file(0, 2, {"a": [1.0]}),
                stage_file(1, 2, {"b": [1.0]}, run_id="r2"),
            ],
            "different runs",
        ),
        ([stage_file(0, 2, {"a": [1.0]}), stage_file(1, 2, {"a": [1.0]})], "two files"),
    ],
)
def test_merge_rejects_bad_sets(files: list[bytes], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        merge(files)
