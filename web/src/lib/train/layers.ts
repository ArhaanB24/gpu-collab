/**
 * The layer kinds a model can be built from, each with its parameters, forward pass and
 * hand-written backward pass. Separate from StageModel so adding a kind touches only this file,
 * the runFile parser and the coordinator's validation; scheduling and routing never change.
 *
 * Every layer is a pre-norm residual: out = x + f(LayerNorm(x)). Backward therefore always ends
 * with `LayerNormBackward(...) + dOut`, and the stashed cache is whatever backward needs.
 */
import { Backend, Tensor } from "./backend";
import { LayerSpec } from "./config";

export interface ParamDef {
  shape: number[];
  /** gamma / beta / weight / residual-output weight (init scaled down by depth). */
  kind: "g" | "b" | "w" | "proj";
}

export type LayerCache = Record<string, Tensor>;

export interface LayerContext {
  be: Backend;
  param(name: string): Tensor;
  grad(name: string): Tensor;
  B: number;
  T: number;
}

const norm = (d: number): Record<string, ParamDef> => ({
  "ln.g": { shape: [d], kind: "g" },
  "ln.b": { shape: [d], kind: "b" },
});

function assertNever(x: never): never {
  throw new Error(`unknown layer type: ${JSON.stringify(x)}`);
}

/** Parameter names are relative to the layer; the model prefixes them with `l<index>.`. */
export function layerParams(d: number, spec: LayerSpec): Record<string, ParamDef> {
  switch (spec.type) {
    case "attention":
      return {
        ...norm(d),
        "qkv.w": { shape: [d, 3 * d], kind: "w" },
        "qkv.b": { shape: [3 * d], kind: "b" },
        "proj.w": { shape: [d, d], kind: "proj" },
        "proj.b": { shape: [d], kind: "b" },
      };
    case "mlp":
      return {
        ...norm(d),
        "fc1.w": { shape: [d, spec.hidden], kind: "w" },
        "fc1.b": { shape: [spec.hidden], kind: "b" },
        "fc2.w": { shape: [spec.hidden, d], kind: "proj" },
        "fc2.b": { shape: [d], kind: "b" },
      };
    case "nn.Linear": return { "linear.w": { shape: [d, d], kind: "w" }, ...(spec.bias === false ? {} : { "linear.b": { shape: [d], kind: "b" as const } }) };
    case "gelu": return norm(d);
    case "dense": return { ...norm(d), "dense.w": { shape: [d, d], kind: "proj" }, "dense.b": { shape: [d], kind: "b" } };
    case "conv":
      return {
        ...norm(d),
        "conv.w": { shape: [d, spec.kernel], kind: "w" },
        "conv.b": { shape: [d], kind: "b" },
      };
    default:
      return assertNever(spec);
  }
}

export function layerParamCount(d: number, spec: LayerSpec): number {
  return Object.values(layerParams(d, spec)).reduce((n, p) => n + p.shape.reduce((a, b) => a * b, 1), 0);
}

function layerNormForward(c: LayerContext, p: string, x: Tensor): { y: Tensor; cache: LayerCache } {
  const [y, mean, rstd] = c.be.layerNorm(x, c.param(p + "ln.g"), c.param(p + "ln.b"));
  return { y, cache: { xIn: x, lnY: y, lnMean: mean, lnRstd: rstd } };
}

function layerNormBackward(c: LayerContext, p: string, cache: LayerCache, dBranch: Tensor, dOut: Tensor): Tensor {
  const dx = c.be.layerNormBackward(dBranch, cache.xIn, c.param(p + "ln.g"), cache.lnMean, cache.lnRstd, c.grad(p + "ln.g"), c.grad(p + "ln.b"));
  return c.be.addInPlace(dx, dOut);
}

export function layerForward(c: LayerContext, p: string, spec: LayerSpec, x: Tensor): LayerCache {
  const { be, B, T } = c;
  if (spec.type === "nn.Linear") {
    const output = be.matmul(x, c.param(p + "linear.w"));
    return { xIn: x, out: spec.bias === false ? output : be.addBiasInPlace(output, c.param(p + "linear.b")) };
  }
  const { y, cache } = layerNormForward(c, p, x);
  switch (spec.type) {
    case "attention": {
      const qkv = be.addBiasInPlace(be.matmul(y, c.param(p + "qkv.w")), c.param(p + "qkv.b"));
      const [att, lse] = be.attention(qkv, B, T, spec.heads);
      const proj = be.addBiasInPlace(be.matmul(att, c.param(p + "proj.w")), c.param(p + "proj.b"));
      return { ...cache, qkv, att, lse, out: be.addInPlace(proj, x) };
    }
    case "mlp": {
      const h = be.addBiasInPlace(be.matmul(y, c.param(p + "fc1.w")), c.param(p + "fc1.b"));
      const gelu = be.gelu(h);
      const f = be.addBiasInPlace(be.matmul(gelu, c.param(p + "fc2.w")), c.param(p + "fc2.b"));
      return { ...cache, h, gelu, out: be.addInPlace(f, x) };
    }
    case "dense": {
      const out = be.addBiasInPlace(be.matmul(y, c.param(p + "dense.w")), c.param(p + "dense.b"));
      return { ...cache, out: be.addInPlace(out, x) };
    }
    case "gelu": return { ...cache, out: be.addInPlace(be.gelu(y), x) };
    case "conv": {
      const conv = be.addBiasInPlace(be.causalConv(y, c.param(p + "conv.w"), B, T), c.param(p + "conv.b"));
      return { ...cache, out: be.addInPlace(conv, x) };
    }
    default:
      return assertNever(spec);
  }
}

export function layerBackward(c: LayerContext, p: string, spec: LayerSpec, cache: LayerCache, dOut: Tensor): Tensor {
  const { be, B, T } = c;
  switch (spec.type) {
    case "attention": {
      be.matmul(cache.att, dOut, { transA: true, accumulateInto: c.grad(p + "proj.w") });
      be.colSumAccumulate(dOut, c.grad(p + "proj.b"));
      const dAtt = be.matmul(dOut, c.param(p + "proj.w"), { transB: true });
      const dQkv = be.attentionBackward(dAtt, cache.qkv, cache.att, cache.lse, B, T, spec.heads);
      be.matmul(cache.lnY, dQkv, { transA: true, accumulateInto: c.grad(p + "qkv.w") });
      be.colSumAccumulate(dQkv, c.grad(p + "qkv.b"));
      return layerNormBackward(c, p, cache, be.matmul(dQkv, c.param(p + "qkv.w"), { transB: true }), dOut);
    }
    case "mlp": {
      be.matmul(cache.gelu, dOut, { transA: true, accumulateInto: c.grad(p + "fc2.w") });
      be.colSumAccumulate(dOut, c.grad(p + "fc2.b"));
      const dGelu = be.matmul(dOut, c.param(p + "fc2.w"), { transB: true });
      const dH = be.geluBackward(dGelu, cache.h);
      be.matmul(cache.lnY, dH, { transA: true, accumulateInto: c.grad(p + "fc1.w") });
      be.colSumAccumulate(dH, c.grad(p + "fc1.b"));
      return layerNormBackward(c, p, cache, be.matmul(dH, c.param(p + "fc1.w"), { transB: true }), dOut);
    }
    case "nn.Linear": {
      be.matmul(cache.xIn, dOut, { transA: true, accumulateInto: c.grad(p + "linear.w") });
      if (spec.bias !== false) be.colSumAccumulate(dOut, c.grad(p + "linear.b"));
      return be.matmul(dOut, c.param(p + "linear.w"), { transB: true });
    }
    case "dense": {
      be.matmul(cache.lnY, dOut, { transA: true, accumulateInto: c.grad(p + "dense.w") });
      be.colSumAccumulate(dOut, c.grad(p + "dense.b"));
      return layerNormBackward(c, p, cache, be.matmul(dOut, c.param(p + "dense.w"), { transB: true }), dOut);
    }
    case "gelu": return layerNormBackward(c, p, cache, be.geluBackward(dOut, cache.lnY), dOut);
    case "conv": {
      be.colSumAccumulate(dOut, c.grad(p + "conv.b"));
      const dY = be.causalConvBackward(dOut, cache.lnY, c.param(p + "conv.w"), c.grad(p + "conv.w"), B, T);
      return layerNormBackward(c, p, cache, dY, dOut);
    }
    default:
      return assertNever(spec);
  }
}
