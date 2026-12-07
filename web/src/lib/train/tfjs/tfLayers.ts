/**
 * The model@1 network written as TF.js ops: the same maths, parameter names and shapes as the
 * reference layers.ts, but with gradients from TF.js autodiff instead of hand-written backward
 * passes. Separate from the engine so the network definition is readable on its own and the
 * engine only deals with variables, gradients and the optimizer.
 */
import * as tf from "@tensorflow/tfjs";
import { Activation, LayerSpec, ModelConfig } from "../config";
import { StageSpec, isFirst, isLast, layerPrefix } from "../model";

const LN_EPS = 1e-5;
const GELU_C = Math.sqrt(2 / Math.PI);
/** Added to scores above the diagonal; exp() of it is exactly 0 in f32, i.e. a hard causal mask. */
const MASKED = -1e9;

export type ParamLookup = (name: string) => tf.Tensor;

export interface NetContext {
  cfg: ModelConfig;
  spec: StageSpec;
  B: number;
  T: number;
  param: ParamLookup;
  /** [T, T]: 0 on and below the diagonal, MASKED above. */
  causalMask: tf.Tensor2D;
  /** [B*T]: position index of every row. */
  posIds: tf.Tensor1D;
}

export function makeConstants(B: number, T: number): { causalMask: tf.Tensor2D; posIds: tf.Tensor1D } {
  return tf.tidy(() => {
    const lower = tf.linalg.bandPart(tf.ones([T, T]), -1, 0);
    const causalMask = tf.mul(tf.sub(1, lower), MASKED) as tf.Tensor2D;
    const posIds = tf.tensor1d(Array.from({ length: B * T }, (_, i) => i % T), "int32");
    return { causalMask, posIds };
  });
}

function layerNorm(x: tf.Tensor2D, g: tf.Tensor, b: tf.Tensor): tf.Tensor2D {
  const mean = tf.mean(x, 1, true);
  const centred = tf.sub(x, mean);
  const variance = tf.mean(tf.square(centred), 1, true);
  return tf.add(tf.mul(tf.mul(centred, tf.rsqrt(tf.add(variance, LN_EPS))), g), b) as tf.Tensor2D;
}

function gelu(h: tf.Tensor): tf.Tensor {
  const inner = tf.mul(GELU_C, tf.add(h, tf.mul(0.044715, tf.pow(h, 3))));
  return tf.mul(tf.mul(0.5, h), tf.add(1, tf.tanh(inner)));
}

const dense = (x: tf.Tensor2D, w: tf.Tensor, b: tf.Tensor) => tf.add(tf.matMul(x, w as tf.Tensor2D), b) as tf.Tensor2D;

/** qkv rows are [q(D) | k(D) | v(D)], each head a contiguous hd-wide slice, as in the WGSL kernels. */
function attention(y: tf.Tensor2D, p: string, heads: number, c: NetContext): tf.Tensor2D {
  const { B, T } = c, D = c.cfg.dModel, hd = D / heads;
  const qkv = dense(y, c.param(p + "qkv.w"), c.param(p + "qkv.b"));
  const [q, k, v] = tf.unstack(tf.transpose(tf.reshape(qkv, [B, T, 3, heads, hd]), [2, 0, 3, 1, 4]));
  const scores = tf.add(tf.mul(tf.matMul(q, k, false, true), 1 / Math.sqrt(hd)), c.causalMask);
  const out = tf.matMul(tf.softmax(scores), v);
  const merged = tf.reshape(tf.transpose(out, [0, 2, 1, 3]), [B * T, D]) as tf.Tensor2D;
  return dense(merged, c.param(p + "proj.w"), c.param(p + "proj.b"));
}

/** Causal depthwise conv: y[t] = sum_j w[:, j] * x[t - j], never crossing sequence boundaries. */
function causalConv(y: tf.Tensor2D, p: string, kernel: number, c: NetContext): tf.Tensor2D {
  const { B, T } = c, D = c.cfg.dModel;
  const seq = tf.reshape(y, [B, T, D]);
  const w = c.param(p + "conv.w");
  let acc: tf.Tensor = tf.zeros([B, T, D]);
  for (let j = 0; j < kernel; j++) {
    const shifted = j === 0 ? seq : tf.slice(tf.pad(seq, [[0, 0], [j, 0], [0, 0]]), [0, 0, 0], [B, T, D]);
    acc = tf.add(acc, tf.mul(shifted, tf.reshape(tf.slice(w, [0, j], [D, 1]), [D])));
  }
  return tf.add(tf.reshape(acc, [B * T, D]), c.param(p + "conv.b")) as tf.Tensor2D;
}

export function activate(x: tf.Tensor2D, activation: Activation): tf.Tensor2D {
  switch (activation) {
    case "relu": return tf.relu(x);
    case "sigmoid": return tf.sigmoid(x);
    case "tanh": return tf.tanh(x);
    case "leaky_relu": return tf.leakyRelu(x, 0.01);
    case "elu": return tf.elu(x);
    case "gelu": return gelu(x) as tf.Tensor2D;
    case "silu": return tf.mul(x, tf.sigmoid(x));
    case "softplus": return tf.softplus(x);
    case "linear": return x;
    case "softmax": return tf.softmax(x);
  }
}

function branch(y: tf.Tensor2D, p: string, layer: Exclude<LayerSpec, { type: "nn.Linear" }>, c: NetContext): tf.Tensor2D {
  switch (layer.type) {
    case "attention": return attention(y, p, layer.heads, c);
    case "mlp": return dense(gelu(dense(y, c.param(p + "fc1.w"), c.param(p + "fc1.b"))) as tf.Tensor2D, c.param(p + "fc2.w"), c.param(p + "fc2.b"));
    case "dense": return dense(y, c.param(p + "dense.w"), c.param(p + "dense.b"));
    case "gelu": return gelu(y) as tf.Tensor2D;
    case "conv": return causalConv(y, p, layer.kernel, c);
  }
}

/** Embedding (first stage) plus this stage's residual layers; returns the [B*T, D] activation. */
export function stageHidden(input: tf.Tensor, c: NetContext): tf.Tensor2D {
  if (c.cfg.hiddenWidths) {
    let x = input as tf.Tensor2D;
    for (let i = 0; i <= c.cfg.hiddenWidths.length; i++) {
      x = dense(x, c.param(`l${i}.linear.w`), c.param(`l${i}.linear.b`));
      if (i < c.cfg.hiddenWidths.length) x = activate(x, c.cfg.activations?.[i] ?? "relu");
    }
    return x;
  }
  let x = isFirst(c.spec)
    ? (tf.add(tf.gather(c.param("tok_emb"), input), tf.gather(c.param("pos_emb"), c.posIds)) as tf.Tensor2D)
    : (input as tf.Tensor2D);
  for (let i = c.spec.blockStart; i < c.spec.blockEnd; i++) {
    const p = layerPrefix(i);
    const layer = c.cfg.layers[i];
    if (layer.type === "nn.Linear") {
      x = tf.matMul(x, c.param(p + "linear.w") as tf.Tensor2D);
      if (layer.bias !== false) x = tf.add(x, c.param(p + "linear.b")) as tf.Tensor2D;
      continue;
    }
    const y = layerNorm(x, c.param(p + "ln.g"), c.param(p + "ln.b"));
    x = tf.add(x, branch(y, p, layer, c)) as tf.Tensor2D;
  }
  return x;
}

/** Last stage: final LayerNorm, head and the summed (unscaled) softmax cross-entropy. */
export function lossSum(x: tf.Tensor2D, targets: tf.Tensor1D, c: NetContext): tf.Scalar {
  if (!isLast(c.spec)) throw new Error("lossSum called on a stage without the head");
  const logits = c.cfg.hiddenWidths ? x : tf.matMul(layerNorm(x, c.param("lnf.g"), c.param("lnf.b")), c.param("head.w") as tf.Tensor2D);
  if (c.cfg.outputActivation === "sigmoid") {
    const sign = tf.sub(1, tf.mul(2, targets.toFloat()));
    return tf.sum(tf.softplus(tf.mul(logits.reshape([-1]), sign)));
  }
  const picked = tf.sum(tf.mul(logits, tf.oneHot(targets, c.cfg.vocab)), 1);
  return tf.sum(tf.sub(tf.logSumExp(logits, 1), picked));
}
