/**
 * WGSL kernels for the WebGPU backend. Separate from webgpuBackend.ts so shader text can be
 * read and reviewed without the buffer-management code around it.
 *
 * Conventions: all tensors are row-major f32 storage buffers; every kernel writes each output
 * element exactly once (or accumulates with +=), so recycled buffers never need clearing.
 * Small shapes (T <= MAX_T, head dim <= MAX_HD) let attention keep scores in registers.
 */
export const MAX_T = 128;
export const MAX_HD = 64;

const STORAGE = (i: number, name: string, rw = false) =>
  `@group(0) @binding(${i}) var<storage, ${rw ? "read_write" : "read"}> ${name}: array<f32>;`;
const STORAGE_U = (i: number, name: string) => `@group(0) @binding(${i}) var<storage, read> ${name}: array<u32>;`;
const UNIFORM = (i: number) => `@group(0) @binding(${i}) var<uniform> p: P;`;

// C[m,n] (+)= sum_k A[m*sa0+k*sa1] * B[k*sb0+n*sb1]. Strides cover every transpose variant.
export const MATMUL = `
struct P { m:u32, n:u32, k:u32, sa0:u32, sa1:u32, sb0:u32, sb1:u32, accumulate:u32 }
${STORAGE(0, "A")}
${STORAGE(1, "B")}
${STORAGE(2, "C", true)}
${UNIFORM(3)}
var<workgroup> ta: array<f32, 256>;
var<workgroup> tb: array<f32, 256>;
@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let row = gid.y; let col = gid.x;
  var acc = 0.0;
  let tiles = (p.k + 15u) / 16u;
  for (var t = 0u; t < tiles; t++) {
    let ak = t * 16u + lid.x;
    let bk = t * 16u + lid.y;
    var av = 0.0; var bv = 0.0;
    if (row < p.m && ak < p.k) { av = A[row * p.sa0 + ak * p.sa1]; }
    if (bk < p.k && col < p.n) { bv = B[bk * p.sb0 + col * p.sb1]; }
    ta[lid.y * 16u + lid.x] = av;
    tb[lid.y * 16u + lid.x] = bv;
    workgroupBarrier();
    for (var i = 0u; i < 16u; i++) { acc += ta[lid.y * 16u + i] * tb[i * 16u + lid.x]; }
    workgroupBarrier();
  }
  if (row < p.m && col < p.n) {
    let idx = row * p.n + col;
    if (p.accumulate == 1u) { C[idx] = C[idx] + acc; } else { C[idx] = acc; }
  }
}`;

export const ADD_BIAS = `
struct P { total:u32, n:u32 }
${STORAGE(0, "X", true)}
${STORAGE(1, "bias")}
${UNIFORM(2)}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= p.total) { return; }
  X[gid.x] = X[gid.x] + bias[gid.x % p.n];
}`;

export const ADD_IN_PLACE = `
struct P { total:u32 }
${STORAGE(0, "Acc", true)}
${STORAGE(1, "X")}
${UNIFORM(2)}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= p.total) { return; }
  Acc[gid.x] = Acc[gid.x] + X[gid.x];
}`;

export const ADD = `
struct P { total:u32 }
${STORAGE(0, "A")}
${STORAGE(1, "B")}
${STORAGE(2, "O", true)}
${UNIFORM(3)}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= p.total) { return; }
  O[gid.x] = A[gid.x] + B[gid.x];
}`;

export const COL_SUM_ACC = `
struct P { rows:u32, n:u32 }
${STORAGE(0, "DY")}
${STORAGE(1, "Out", true)}
${UNIFORM(2)}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let c = gid.x;
  if (c >= p.n) { return; }
  var s = 0.0;
  for (var r = 0u; r < p.rows; r++) { s += DY[r * p.n + c]; }
  Out[c] = Out[c] + s;
}`;

export const LAYERNORM = `
struct P { rows:u32, d:u32 }
${STORAGE(0, "X")}
${STORAGE(1, "G")}
${STORAGE(2, "Bt")}
${STORAGE(3, "Y", true)}
${STORAGE(4, "Mean", true)}
${STORAGE(5, "Rstd", true)}
${UNIFORM(6)}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let r = gid.x;
  if (r >= p.rows) { return; }
  let d = p.d;
  var mu = 0.0;
  for (var c = 0u; c < d; c++) { mu += X[r * d + c]; }
  mu = mu / f32(d);
  var v = 0.0;
  for (var c = 0u; c < d; c++) { let t = X[r * d + c] - mu; v += t * t; }
  let rs = 1.0 / sqrt(v / f32(d) + 1e-5);
  Mean[r] = mu; Rstd[r] = rs;
  for (var c = 0u; c < d; c++) { Y[r * d + c] = (X[r * d + c] - mu) * rs * G[c] + Bt[c]; }
}`;

export const LAYERNORM_BWD_DX = `
struct P { rows:u32, d:u32 }
${STORAGE(0, "DY")}
${STORAGE(1, "X")}
${STORAGE(2, "G")}
${STORAGE(3, "Mean")}
${STORAGE(4, "Rstd")}
${STORAGE(5, "DX", true)}
${UNIFORM(6)}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let r = gid.x;
  if (r >= p.rows) { return; }
  let d = p.d;
  var s1 = 0.0; var s2 = 0.0;
  for (var c = 0u; c < d; c++) {
    let xh = (X[r * d + c] - Mean[r]) * Rstd[r];
    let dxh = DY[r * d + c] * G[c];
    s1 += dxh; s2 += dxh * xh;
  }
  for (var c = 0u; c < d; c++) {
    let xh = (X[r * d + c] - Mean[r]) * Rstd[r];
    DX[r * d + c] = Rstd[r] * (DY[r * d + c] * G[c] - s1 / f32(d) - xh * s2 / f32(d));
  }
}`;

export const LAYERNORM_BWD_PARAMS = `
struct P { rows:u32, d:u32 }
${STORAGE(0, "DY")}
${STORAGE(1, "X")}
${STORAGE(2, "Mean")}
${STORAGE(3, "Rstd")}
${STORAGE(4, "DG", true)}
${STORAGE(5, "DB", true)}
${UNIFORM(6)}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let c = gid.x;
  if (c >= p.d) { return; }
  var sg = 0.0; var sb = 0.0;
  for (var r = 0u; r < p.rows; r++) {
    let dy = DY[r * p.d + c];
    sg += dy * (X[r * p.d + c] - Mean[r]) * Rstd[r];
    sb += dy;
  }
  DG[c] = DG[c] + sg; DB[c] = DB[c] + sb;
}`;

const GELU_FN = `
const GC: f32 = 0.7978845608028654;
fn gelu_inner(v: f32) -> f32 { return clamp(GC * (v + 0.044715 * v * v * v), -15.0, 15.0); }`;

export const GELU = `
struct P { total:u32 }
${GELU_FN}
${STORAGE(0, "X")}
${STORAGE(1, "O", true)}
${UNIFORM(2)}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= p.total) { return; }
  let v = X[gid.x];
  O[gid.x] = 0.5 * v * (1.0 + tanh(gelu_inner(v)));
}`;

export const GELU_BWD = `
struct P { total:u32 }
${GELU_FN}
${STORAGE(0, "DY")}
${STORAGE(1, "X")}
${STORAGE(2, "O", true)}
${UNIFORM(3)}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= p.total) { return; }
  let v = X[gid.x];
  let th = tanh(gelu_inner(v));
  let dth = (1.0 - th * th) * GC * (1.0 + 3.0 * 0.044715 * v * v);
  O[gid.x] = DY[gid.x] * (0.5 * (1.0 + th) + 0.5 * v * dth);
}`;

// qkv layout per row: [q(D) | k(D) | v(D)], heads are contiguous slices of hd.
const ATT_HEADER = `
struct P { B:u32, T:u32, H:u32, hd:u32, D:u32, scale:f32 }
const MAX_T: u32 = ${MAX_T}u;
const MAX_HD: u32 = ${MAX_HD}u;`;

export const ATTENTION = `
${ATT_HEADER}
${STORAGE(0, "QKV")}
${STORAGE(1, "Out", true)}
${STORAGE(2, "Lse", true)}
${UNIFORM(3)}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  if (idx >= p.B * p.H * p.T) { return; }
  let t = idx % p.T; let h = (idx / p.T) % p.H; let b = idx / (p.T * p.H);
  let hd = p.hd; let D = p.D;
  let qo = (b * p.T + t) * 3u * D + h * hd;
  var sc: array<f32, MAX_T>;
  var mx = -3.0e38;
  for (var j = 0u; j <= t; j++) {
    let ko = (b * p.T + j) * 3u * D + D + h * hd;
    var s = 0.0;
    for (var c = 0u; c < hd; c++) { s += QKV[qo + c] * QKV[ko + c]; }
    sc[j] = s * p.scale;
    mx = max(mx, sc[j]);
  }
  var sum = 0.0;
  for (var j = 0u; j <= t; j++) { sum += exp(sc[j] - mx); }
  let l = mx + log(sum);
  Lse[idx] = l;
  var acc: array<f32, MAX_HD>;
  for (var c = 0u; c < hd; c++) { acc[c] = 0.0; }
  for (var j = 0u; j <= t; j++) {
    let pr = exp(sc[j] - l);
    let vo = (b * p.T + j) * 3u * D + 2u * D + h * hd;
    for (var c = 0u; c < hd; c++) { acc[c] += pr * QKV[vo + c]; }
  }
  let oo = (b * p.T + t) * D + h * hd;
  for (var c = 0u; c < hd; c++) { Out[oo + c] = acc[c]; }
}`;

// dq: one thread per query position.
export const ATTENTION_BWD_Q = `
${ATT_HEADER}
${STORAGE(0, "QKV")}
${STORAGE(1, "DO")}
${STORAGE(2, "Out")}
${STORAGE(3, "Lse")}
${STORAGE(4, "DQKV", true)}
${UNIFORM(5)}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  if (idx >= p.B * p.H * p.T) { return; }
  let t = idx % p.T; let h = (idx / p.T) % p.H; let b = idx / (p.T * p.H);
  let hd = p.hd; let D = p.D;
  let qo = (b * p.T + t) * 3u * D + h * hd;
  let oo = (b * p.T + t) * D + h * hd;
  var dd = 0.0;
  for (var c = 0u; c < hd; c++) { dd += DO[oo + c] * Out[oo + c]; }
  let l = Lse[idx];
  var dq: array<f32, MAX_HD>;
  for (var c = 0u; c < hd; c++) { dq[c] = 0.0; }
  for (var j = 0u; j <= t; j++) {
    let ko = (b * p.T + j) * 3u * D + D + h * hd;
    let vo = ko + D;
    var s = 0.0; var dp = 0.0;
    for (var c = 0u; c < hd; c++) { s += QKV[qo + c] * QKV[ko + c]; dp += DO[oo + c] * QKV[vo + c]; }
    let pr = exp(s * p.scale - l);
    let ds = pr * (dp - dd) * p.scale;
    for (var c = 0u; c < hd; c++) { dq[c] += ds * QKV[ko + c]; }
  }
  for (var c = 0u; c < hd; c++) { DQKV[qo + c] = dq[c]; }
}`;

// dk, dv: one thread per key position, summing over the queries that attend to it.
export const ATTENTION_BWD_KV = `
${ATT_HEADER}
${STORAGE(0, "QKV")}
${STORAGE(1, "DO")}
${STORAGE(2, "Out")}
${STORAGE(3, "Lse")}
${STORAGE(4, "DQKV", true)}
${UNIFORM(5)}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  if (idx >= p.B * p.H * p.T) { return; }
  let j = idx % p.T; let h = (idx / p.T) % p.H; let b = idx / (p.T * p.H);
  let hd = p.hd; let D = p.D;
  let ko = (b * p.T + j) * 3u * D + D + h * hd;
  let vo = ko + D;
  var dk: array<f32, MAX_HD>;
  var dv: array<f32, MAX_HD>;
  for (var c = 0u; c < hd; c++) { dk[c] = 0.0; dv[c] = 0.0; }
  for (var t = j; t < p.T; t++) {
    let qo = (b * p.T + t) * 3u * D + h * hd;
    let oo = (b * p.T + t) * D + h * hd;
    var s = 0.0; var dp = 0.0; var dd = 0.0;
    for (var c = 0u; c < hd; c++) {
      s += QKV[qo + c] * QKV[ko + c];
      dp += DO[oo + c] * QKV[vo + c];
      dd += DO[oo + c] * Out[oo + c];
    }
    let pr = exp(s * p.scale - Lse[(b * p.H + h) * p.T + t]);
    let ds = pr * (dp - dd) * p.scale;
    for (var c = 0u; c < hd; c++) { dk[c] += ds * QKV[qo + c]; dv[c] += pr * DO[oo + c]; }
  }
  for (var c = 0u; c < hd; c++) { DQKV[ko + c] = dk[c]; DQKV[vo + c] = dv[c]; }
}`;

// Causal depthwise conv: each channel c has its own K taps over the previous K time steps.
export const CONV = `
struct P { total:u32, d:u32, T:u32, K:u32 }
${STORAGE(0, "X")}
${STORAGE(1, "W")}
${STORAGE(2, "Out", true)}
${UNIFORM(3)}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= p.total) { return; }
  let r = gid.x / p.d; let c = gid.x % p.d; let t = r % p.T;
  var s = 0.0;
  for (var j = 0u; j < p.K && j <= t; j++) { s += W[c * p.K + j] * X[(r - j) * p.d + c]; }
  Out[gid.x] = s;
}`;

export const CONV_BWD_DX = `
struct P { total:u32, d:u32, T:u32, K:u32 }
${STORAGE(0, "DY")}
${STORAGE(1, "W")}
${STORAGE(2, "DX", true)}
${UNIFORM(3)}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= p.total) { return; }
  let r = gid.x / p.d; let c = gid.x % p.d; let t = r % p.T;
  var s = 0.0;
  for (var j = 0u; j < p.K && t + j < p.T; j++) { s += W[c * p.K + j] * DY[(r + j) * p.d + c]; }
  DX[gid.x] = s;
}`;

// One thread per tap (c, j) sums over every row; B*T is small enough that no tree reduction is needed.
export const CONV_BWD_DW = `
struct P { rows:u32, d:u32, T:u32, K:u32 }
${STORAGE(0, "DY")}
${STORAGE(1, "X")}
${STORAGE(2, "DW", true)}
${UNIFORM(3)}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= p.d * p.K) { return; }
  let c = gid.x / p.K; let j = gid.x % p.K;
  var s = 0.0;
  for (var r = 0u; r < p.rows; r++) { if (r % p.T >= j) { s += DY[r * p.d + c] * X[(r - j) * p.d + c]; } }
  DW[gid.x] = DW[gid.x] + s;
}`;

export const EMBED = `
struct P { total:u32, d:u32, T:u32 }
${STORAGE_U(0, "Ids")}
${STORAGE(1, "Tok")}
${STORAGE(2, "Pos")}
${STORAGE(3, "Out", true)}
${UNIFORM(4)}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= p.total) { return; }
  let r = gid.x / p.d; let c = gid.x % p.d;
  Out[gid.x] = Tok[Ids[r] * p.d + c] + Pos[(r % p.T) * p.d + c];
}`;

// First V*D threads own token-table cells; the remaining T*D own position-table cells.
export const EMBED_BWD = `
struct P { rows:u32, d:u32, T:u32, V:u32 }
${STORAGE_U(0, "Ids")}
${STORAGE(1, "DX")}
${STORAGE(2, "DTok", true)}
${STORAGE(3, "DPos", true)}
${UNIFORM(4)}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= (p.V + p.T) * p.d) { return; }
  let c = i % p.d; let row = i / p.d;
  var s = 0.0;
  if (row < p.V) {
    for (var r = 0u; r < p.rows; r++) { if (Ids[r] == row) { s += DX[r * p.d + c]; } }
    DTok[row * p.d + c] = DTok[row * p.d + c] + s;
  } else {
    let t = row - p.V;
    for (var r = t; r < p.rows; r += p.T) { s += DX[r * p.d + c]; }
    DPos[t * p.d + c] = DPos[t * p.d + c] + s;
  }
}`;

export const CROSS_ENTROPY = `
struct P { rows:u32, v:u32, scale:f32 }
${STORAGE(0, "Logits")}
${STORAGE_U(1, "Targets")}
${STORAGE(2, "DL", true)}
${STORAGE(3, "RowLoss", true)}
${UNIFORM(4)}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let r = gid.x;
  if (r >= p.rows) { return; }
  let v = p.v;
  var mx = -3.0e38;
  for (var c = 0u; c < v; c++) { mx = max(mx, Logits[r * v + c]); }
  var sum = 0.0;
  for (var c = 0u; c < v; c++) { sum += exp(Logits[r * v + c] - mx); }
  let lse = mx + log(sum);
  let tg = Targets[r];
  RowLoss[r] = lse - Logits[r * v + tg];
  for (var c = 0u; c < v; c++) {
    var oh = 0.0;
    if (c == tg) { oh = 1.0; }
    DL[r * v + c] = (exp(Logits[r * v + c] - lse) - oh) * p.scale;
  }
}`;

export const ADAM = `
struct P { total:u32, lr:f32, b1:f32, b2:f32, eps:f32, bc1:f32, bc2:f32 }
${STORAGE(0, "Param", true)}
${STORAGE(1, "Grad")}
${STORAGE(2, "M", true)}
${STORAGE(3, "V", true)}
${UNIFORM(4)}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= p.total) { return; }
  let g = Grad[i];
  let m = p.b1 * M[i] + (1.0 - p.b1) * g;
  let v = p.b2 * V[i] + (1.0 - p.b2) * g * g;
  M[i] = m; V[i] = v;
  Param[i] = Param[i] - p.lr * (m / p.bc1) / (sqrt(v / p.bc2) + p.eps);
}`;
