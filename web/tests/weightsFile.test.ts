import { describe, expect, it } from "vitest";
import { encodeSafetensors, encodeSafetensorsParts } from "@/lib/train/weightsFile";

function parse(bytes: Uint8Array) {
  const headerLen = Number(new DataView(bytes.buffer, bytes.byteOffset).getBigUint64(0, true));
  const header = JSON.parse(new TextDecoder().decode(bytes.subarray(8, 8 + headerLen)));
  return { header, body: bytes.subarray(8 + headerLen) };
}

describe("encodeSafetensors", () => {
  it("round-trips tensors, offsets, padding and metadata", () => {
    const a = new Float32Array([1, 2, 3, 4, 5, 6]);
    const b = new Float32Array([-0.5, 0.25]);
    const bytes = encodeSafetensors(
      [{ name: "l0.qkv.w", shape: [2, 3], data: a }, { name: "lnf.b", shape: [2], data: b }],
      { format: "x", vocab_chars: JSON.stringify(["é", "a"]) },
    );
    const { header, body } = parse(bytes);
    expect((bytes.length - body.length) % 8).toBe(0);
    expect(header.__metadata__.format).toBe("x");
    expect(JSON.parse(header.__metadata__.vocab_chars)).toEqual(["é", "a"]);
    expect(header["l0.qkv.w"]).toEqual({ dtype: "F32", shape: [2, 3], data_offsets: [0, 24] });
    expect(header["lnf.b"].data_offsets).toEqual([24, 32]);
    const floats = new Float32Array(body.slice().buffer);
    expect([...floats]).toEqual([1, 2, 3, 4, 5, 6, -0.5, 0.25]);
  });

  it("as parts (header, then one per tensor) concatenates to the single-buffer encoding", () => {
    const tensors = [{ name: "a", shape: [3], data: new Float32Array([1, 2, 3]) }, { name: "b", shape: [1], data: new Float32Array([4]) }];
    const parts = encodeSafetensorsParts(tensors, { format: "x" });
    expect(parts.length).toBe(3);
    const joined = new Uint8Array(parts.reduce((n, p) => n + p.byteLength, 0));
    let at = 0;
    for (const p of parts) {
      joined.set(new Uint8Array(p), at);
      at += p.byteLength;
    }
    expect([...joined]).toEqual([...encodeSafetensors(tensors, { format: "x" })]);
  });
});
