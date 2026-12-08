import { describe, expect, it } from "vitest";
import { Corpus } from "@/lib/train/dataset";
import { EXAMPLE_MODEL_JSON, parseRunFile, withTrainingOptions } from "@/lib/train/runFile";
import { TEST_CORPUS } from "./helpers/pipeline";

const withEdit = (edit: (doc: Record<string, Record<string, unknown>>) => void) => {
  const doc = JSON.parse(EXAMPLE_MODEL_JSON);
  edit(doc);
  return JSON.stringify(doc);
};

const withLayers = (layers: unknown[], model: Record<string, unknown> = {}) => withEdit((d) => { Object.assign(d.model, model, { layers }); });

describe("parseRunFile", () => {
  it("expands repeated groups into the execution-order layer list", () => {
    const r = parseRunFile(EXAMPLE_MODEL_JSON, TEST_CORPUS);
    expect(r.ok && r.config.model.layers.map((l) => l.type)).toEqual(["attention", "mlp", "attention", "mlp", "attention", "mlp", "attention", "mlp", "attention", "mlp", "attention", "mlp"]);
  });

  it("accepts a model that is not a transformer", () => {
    const r = parseRunFile(withLayers([{ repeat: 4, layers: [{ type: "conv", kernel: 4 }, { type: "mlp", hidden: 256 }] }]), TEST_CORPUS);
    expect(r.ok).toBe(true);
  });

  it("accepts the documented example and derives vocab from the text", () => {
    const r = parseRunFile(EXAMPLE_MODEL_JSON, TEST_CORPUS);
    expect(r.ok && r.config.model.vocab).toBe(new Corpus(TEST_CORPUS).vocab);
    expect(r.ok && r.config.corpus).toBe(TEST_CORPUS);
  });

  it("defaults parallelism to pipeline when the file does not say", () => {
    const r = parseRunFile(withEdit((d) => { delete d.training.parallelism; }), TEST_CORPUS);
    expect(r.ok && r.config.parallelism).toBe("pipeline");
  });

  it.each(["data", "pipeline"])("accepts long %s runs", (mode) => {
    const r = parseRunFile(withEdit(d => { d.training.parallelism = mode; d.training.steps = 100_000; }), TEST_CORPUS);
    expect(r.ok && r.config.steps).toBe(100_000);
  });

  it("reads training.parallelism", () => {
    const r = parseRunFile(withEdit((d) => { d.training.parallelism = "data"; }), TEST_CORPUS);
    expect(r.ok && r.config.parallelism).toBe("data");
  });

  it("allows data-mode microbatch caps that pipeline mode rejects", () => {
    const r = parseRunFile(withEdit((d) => { d.training.parallelism = "data"; d.training.microbatches = 256; d.training.microbatchSize = 64; }), TEST_CORPUS);
    expect(r.ok).toBe(true);
  });

  it("has no parameter cap (a ~67M-parameter data-mode model parses)", () => {
    const r = parseRunFile(withEdit((d) => { d.training.parallelism = "data"; Object.assign(d.model, { dModel: 1024, layers: [{ repeat: 8, layers: [{ type: "mlp", hidden: 4096 }] }] }); }), TEST_CORPUS);
    expect(r.ok).toBe(true);
  });

  it("accepts attention heads wider than 64 (no WGSL head-dim limit)", () => {
    const r = parseRunFile(withLayers([{ type: "attention", heads: 1 }], { dModel: 512 }), TEST_CORPUS);
    expect(r.ok).toBe(true);
  });

  it.each([
    { name: "invalid JSON", json: "{nope", text: TEST_CORPUS, error: "not valid JSON" },
    { name: "wrong format", json: withEdit((d) => { d.format = "x" as never; }), text: TEST_CORPUS, error: "format" },
    { name: "missing key", json: withEdit((d) => { delete d.model.dModel; }), text: TEST_CORPUS, error: "model.dModel is required" },
    { name: "unknown key", json: withEdit((d) => { d.model.nBlocks = 3; }), text: TEST_CORPUS, error: "model.nBlocks is not a known" },
    { name: "empty layers", json: withEdit((d) => { d.model.layers = []; }), text: TEST_CORPUS, error: "non-empty list" },
    { name: "unknown layer type", json: withLayers([{ type: "lstm" }]), text: TEST_CORPUS, error: "must be one of: attention, mlp, dense, gelu, nn.Linear, conv" },
    { name: "layer typo", json: withLayers([{ type: "mlp", hidden: 64, hiden: 1 }]), text: TEST_CORPUS, error: "hiden is not a known" },
    { name: "heads not dividing width", json: withLayers([{ type: "attention", heads: 3 }]), text: TEST_CORPUS, error: "must divide model.dModel" },
    { name: "conv kernel too large", json: withLayers([{ type: "conv", kernel: 99 }]), text: TEST_CORPUS, error: "kernel must be between 2" },
    { name: "too many layers", json: withLayers([{ repeat: 130, layers: [{ type: "mlp", hidden: 16 }, { type: "conv", kernel: 2 }] }]), text: TEST_CORPUS, error: "limit is 256" },
    { name: "unknown parallelism", json: withEdit((d) => { d.training.parallelism = "both"; }), text: TEST_CORPUS, error: "training.parallelism must be" },
    { name: "pipeline microbatches above the pipeline cap", json: withEdit((d) => { d.training.parallelism = "pipeline"; d.training.microbatches = 256; }), text: TEST_CORPUS, error: "training.microbatches must be between 1 and 32" },
    { name: "pipeline boundary tensor over 8 MB", json: withEdit((d) => { d.training.parallelism = "pipeline"; d.training.microbatchSize = 8; Object.assign(d.model, { dModel: 2048, seqLen: 256, layers: [{ type: "mlp", hidden: 64 }] }); }), text: TEST_CORPUS.repeat(2), error: "microbatchSize or seqLen" },
    { name: "non-integer", json: withEdit((d) => { d.training.steps = 2.5; }), text: TEST_CORPUS, error: "whole number" },
    { name: "corpus too short", json: EXAMPLE_MODEL_JSON, text: "abc", error: "at least seqLen + 2" },
  ])("rejects $name", ({ json, text, error }) => {
    const r = parseRunFile(json, text);
    expect(!r.ok && r.errors.join("\n")).toContain(error);
  });
});

describe("withTrainingOptions", () => {
  it("overrides the file's mode, and the parser then applies that mode's limits", () => {
    const dataOnly = withEdit((d) => { d.training.parallelism = "data"; d.training.microbatches = 256; });
    const r = parseRunFile(withTrainingOptions(dataOnly, { parallelism: "pipeline" }), TEST_CORPUS);
    expect(!r.ok && r.errors.join()).toContain("between 1 and 32");
    const ok = parseRunFile(withTrainingOptions(EXAMPLE_MODEL_JSON, { parallelism: "pipeline" }), TEST_CORPUS);
    expect(ok.ok && ok.config.parallelism).toBe("pipeline");
  });

  it("leaves text it cannot edit unchanged, so the parser reports the real problem", () => {
    expect(withTrainingOptions("{nope", { parallelism: "data" })).toBe("{nope");
    expect(withTrainingOptions('{"training": 3}', { parallelism: "data" })).toBe('{"training": 3}');
  });
});

describe("exchange options (data mode)", () => {
  it("default to bf16 gradients swapped every step when the file omits them", () => {
    const r = parseRunFile(EXAMPLE_MODEL_JSON, TEST_CORPUS);
    expect(r.ok && [r.config.gradientPrecision, r.config.syncEvery]).toEqual(["bf16", 1]);
  });

  it("read explicit values, also through the lobby override", () => {
    const r = parseRunFile(withTrainingOptions(EXAMPLE_MODEL_JSON, { gradientPrecision: "f32", syncEvery: 4 }), TEST_CORPUS);
    expect(r.ok && [r.config.gradientPrecision, r.config.syncEvery]).toEqual(["f32", 4]);
  });

  it.each([
    { name: "unknown precision", edit: { gradientPrecision: "f16" }, error: "gradientPrecision must be one of" },
    { name: "syncEvery above 16", edit: { syncEvery: 17 }, error: "syncEvery must be between 1 and 16" },
    { name: "syncEvery not whole", edit: { syncEvery: 1.5 }, error: "syncEvery must be between 1 and 16" },
    { name: "syncEvery in pipeline mode", edit: { parallelism: "pipeline", syncEvery: 2 }, error: "syncEvery only applies to data parallelism" },
  ])("reject $name", ({ edit, error }) => {
    const r = parseRunFile(withTrainingOptions(EXAMPLE_MODEL_JSON, edit as never), TEST_CORPUS);
    expect(!r.ok && r.errors.join("\n")).toContain(error);
  });
});


it("accepts a corpus larger than the old control frame", () => {
  expect(parseRunFile(EXAMPLE_MODEL_JSON, "ab".repeat(600000)).ok).toBe(true);
});

it("round-trips Unicode text with the learned BPE merges and accepts standalone linear layers", () => {
  const text = "hello 🌎 café\n".repeat(300);
  const doc = JSON.parse(EXAMPLE_MODEL_JSON);
  doc.tokenizer = { type: "bpe", vocabSize: 265 };
  doc.model.layers = [{ type: "nn.Linear", bias: false }];
  const result = parseRunFile(JSON.stringify(doc), text);
  expect(result.ok).toBe(true);
  if (!result.ok) return;
  const { tokenizer, corpus, model } = result.config;
  const words = Array.from({ length: 256 }, (_, i) => [i]);
  for (const [a, b] of tokenizer!.merges) words.push([...words[a], ...words[b]]);
  expect(words.length).toBe(model.vocab);
  expect(corpus.length).toBeLessThan(text.length);
  const bytes = Array.from(corpus).flatMap(token => words[token.charCodeAt(0)]);
  expect(new TextDecoder().decode(Uint8Array.from(bytes))).toBe(text);
});

it("validates classifier activation choices against hidden depth and class count", () => {
  const doc = {
    ...JSON.parse(EXAMPLE_MODEL_JSON),
    format: "gpu-collab/classifier@1",
    model: { inputs: 1, classes: 2, initStd: 0.1, hidden: [8, 4] },
  };
  const parse = (overrides: object) => parseRunFile(JSON.stringify({ ...doc, model: { ...doc.model, ...overrides } }), "-1,0\n1,1");
  const shared = parse({ activations: "sigmoid" });
  expect(shared.ok && shared.config.model.activations).toEqual(["sigmoid", "sigmoid"]);
  expect(parse({ activations: ["tanh"] }).ok).toBe(false);
  expect(parse({ activations: "unknown" }).ok).toBe(false);
  expect(parse({ outputActivation: "sigmoid", classes: 3 }).ok).toBe(false);
  expect(parse({ activations: ["tanh", "elu"], outputActivation: "sigmoid" }).ok).toBe(true);
});
