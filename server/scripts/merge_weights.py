"""Merges the per-stage weight files downloaded after a run into one safetensors file.

Separate from the server because it runs on a user's laptop after training, not in the
coordinator, which never sees weights. Standard library only so it needs no environment setup.

Usage: python merge_weights.py OUT.safetensors STAGE1.safetensors STAGE2.safetensors ...
"""

import json
import struct
import sys
from pathlib import Path

FORMAT = "gpu-collab/weights@1"
KEPT_METADATA = ("format", "run_id", "steps", "model", "vocab_chars")


def read_safetensors(data: bytes) -> tuple[dict, dict[str, bytes], dict]:
    (header_len,) = struct.unpack_from("<Q", data, 0)
    header = json.loads(data[8 : 8 + header_len])
    body = data[8 + header_len :]
    metadata = header.pop("__metadata__", {})
    tensors = {
        name: body[e["data_offsets"][0] : e["data_offsets"][1]]
        for name, e in header.items()
    }
    return metadata, tensors, header


def merge(files: list[bytes]) -> bytes:
    stages_seen: set[int] = set()
    header: dict = {}
    body = bytearray()
    first_meta: dict = {}
    for data in files:
        metadata, tensors, entries = read_safetensors(data)
        if metadata.get("format") != FORMAT:
            raise ValueError(
                f"not a gpu-collab weights file (format={metadata.get('format')!r})"
            )
        if not first_meta:
            first_meta = metadata
        elif metadata["run_id"] != first_meta["run_id"]:
            raise ValueError("files come from different runs")
        stage = int(metadata["stage"])
        if stage in stages_seen:
            raise ValueError(f"stage {stage + 1} was given twice")
        stages_seen.add(stage)
        for name, raw in tensors.items():
            if name in header:
                raise ValueError(f"tensor {name} appears in two files")
            header[name] = {
                "dtype": entries[name]["dtype"],
                "shape": entries[name]["shape"],
                "data_offsets": [len(body), len(body) + len(raw)],
            }
            body += raw
    expected = int(first_meta["stages"])
    missing = sorted(set(range(expected)) - stages_seen)
    if missing:
        raise ValueError(f"missing stage(s) {[m + 1 for m in missing]} of {expected}")
    header["__metadata__"] = {
        k: first_meta[k] for k in (*KEPT_METADATA, "tokenizer") if k in first_meta
    }
    encoded = json.dumps(header).encode()
    encoded += b" " * (-len(encoded) % 8)
    return struct.pack("<Q", len(encoded)) + encoded + bytes(body)


def main(argv: list[str]) -> int:
    if len(argv) < 3:
        print(__doc__)
        return 2
    out, inputs = Path(argv[1]), [Path(p) for p in argv[2:]]
    try:
        merged = merge([p.read_bytes() for p in inputs])
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    out.write_bytes(merged)
    print(f"wrote {out} ({len(merged)} bytes) from {len(inputs)} stage file(s)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
