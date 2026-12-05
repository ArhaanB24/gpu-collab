/**
 * CPU reference backend. Plain Float32Array loops with the same math as the WGSL kernels;
 * it is the ground truth for gradient checks, pipeline-equivalence tests and GPU parity.
 */
import { AdamHyper, Backend, MatmulOpts, ScopedBackend, Tensor, numel } from "./backend";

class CpuTensor implements Tensor {
  constructor(
    readonly shape: readonly number[],
    readonly data: Float32Array,
    readonly ids?: Uint32Array,
  ) {}
  get size() {
    return this.data.length || this.ids?.length || 0;
  }
}

const f = (t: Tensor) => (t as CpuTensor).data;
const LN_EPS = 1e-5;
const GELU_C = Math.sqrt(2 / Math.PI);

export class CpuBackend extends ScopedBackend implements Backend {
  readonly name = "cpu";

  private make(shape: number[], data = new Float32Array(numel(shape))): CpuTensor {
    const t = new CpuTensor(shape, data);
    this.track(t);
    return t;
  }
  protected release(): void {}
  dispose(): void {}
  async sync(): Promise<void> {}

  zeros(shape: number[]) {
    return this.make(shape);
  }
  upload(data: Float32Array, shape: number[]) {
    return this.make(shape, Float32Array.from(data));
  }
  uploadIds(ids: Uint32Array): Tensor {
    const t = new CpuTensor([ids.length], new Float32Array(0), Uint32Array.from(ids));
    this.track(t);
    return t;
  }
  async download(t: Tensor) {
    return Float32Array.from(f(t));
  }

  matmul(a: Tensor, b: Tensor, o: MatmulOpts = {}): Tensor {
    const [ar, ac] = a.shape;
    const [br, bc] = b.shape;
    const m = o.transA ? ac : ar;
    const k = o.transA ? ar : ac;
    const kb = o.transB ? bc : br;
    const n = o.transB ? br : bc;
    if (k !== kb) throw new Error(`matmul shape mismatch ${a.shape} x ${b.shape}`);
    const [sa0, sa1] = o.transA ? [1, ac] : [ac, 1];
    const [sb0, sb1] = o.transB ? [1, bc] : [bc, 1];
    const out = (o.accumulateInto as CpuTensor) ?? this.make([m, n]);
    const A = f(a), B = f(b), C = out.data;
    for (let i = 0; i < m; i++) {
      for (let kk = 0; kk < k; kk++) {
        const av = A[i * sa0 + kk * sa1];
        const rowB = kk * sb0;
        for (let j = 0; j < n; j++) C[i * n + j] += av * B[rowB + j * sb1];
      }
    }
    return out;
  }

  addBiasInPlace(x: Tensor, bias: Tensor) {
    const n = bias.shape[0], X = f(x), b = f(bias);
    for (let i = 0; i < X.length; i++) X[i] += b[i % n];
    return x;
  }

  colSumAccumulate(dy: Tensor, into: Tensor) {
    const n = into.shape[0], D = f(dy), o = f(into);
    for (let i = 0; i < D.length; i++) o[i % n] += D[i];
  }

  add(a: Tensor, b: Tensor) {
    const out = this.make([...a.shape]);
    const A = f(a), B = f(b);
    for (let i = 0; i < A.length; i++) out.data[i] = A[i] + B[i];
    return out;
  }

  addInPlace(acc: Tensor, x: Tensor) {
    const A = f(acc), X = f(x);
    for (let i = 0; i < A.length; i++) A[i] += X[i];
    return acc;
  }

  layerNorm(x: Tensor, gamma: Tensor, beta: Tensor): [Tensor, Tensor, Tensor] {
    const [rows, d] = x.shape;
    const y = this.make([rows, d]), mean = this.make([rows]), rstd = this.make([rows]);
    const X = f(x), G = f(gamma), Bt = f(beta);
    for (let r = 0; r < rows; r++) {
      let mu = 0;
      for (let c = 0; c < d; c++) mu += X[r * d + c];
      mu /= d;
      let v = 0;
      for (let c = 0; c < d; c++) v += (X[r * d + c] - mu) ** 2;
      const rs = 1 / Math.sqrt(v / d + LN_EPS);
      mean.data[r] = mu;
      rstd.data[r] = rs;
      for (let c = 0; c < d; c++) y.data[r * d + c] = (X[r * d + c] - mu) * rs * G[c] + Bt[c];
    }
    return [y, mean, rstd];
  }

  layerNormBackward(dy: Tensor, x: Tensor, gamma: Tensor, mean: Tensor, rstd: Tensor, dGamma: Tensor, dBeta: Tensor) {
    const [rows, d] = x.shape;
    const dx = this.make([rows, d]);
    const DY = f(dy), X = f(x), G = f(gamma), MU = f(mean), RS = f(rstd), dG = f(dGamma), dB = f(dBeta);
    for (let r = 0; r < rows; r++) {
      let s1 = 0, s2 = 0;
      for (let c = 0; c < d; c++) {
        const xh = (X[r * d + c] - MU[r]) * RS[r];
        const dxh = DY[r * d + c] * G[c];
        s1 += dxh;
        s2 += dxh * xh;
        dG[c] += DY[r * d + c] * xh;
        dB[c] += DY[r * d + c];
      }
      for (let c = 0; c < d; c++) {
        const xh = (X[r * d + c] - MU[r]) * RS[r];
        dx.data[r * d + c] = RS[r] * (DY[r * d + c] * G[c] - s1 / d - (xh * s2) / d);
      }
    }
    return dx;
  }

  gelu(x: Tensor) {
    const out = this.make([...x.shape]), X = f(x);
    for (let i = 0; i < X.length; i++) {
      const v = X[i];
      out.data[i] = 0.5 * v * (1 + Math.tanh(GELU_C * (v + 0.044715 * v * v * v)));
    }
    return out;
  }

  geluBackward(dy: Tensor, x: Tensor) {
    const out = this.make([...x.shape]), X = f(x), DY = f(dy);
    for (let i = 0; i < X.length; i++) {
      const v = X[i];
      const th = Math.tanh(GELU_C * (v + 0.044715 * v * v * v));
      const dth = (1 - th * th) * GELU_C * (1 + 3 * 0.044715 * v * v);
      out.data[i] = DY[i] * (0.5 * (1 + th) + 0.5 * v * dth);
    }
    return out;
  }

  attention(qkv: Tensor, B: number, T: number, H: number): [Tensor, Tensor] {
    const D = qkv.shape[1] / 3, hd = D / H, scale = 1 / Math.sqrt(hd);
    const out = this.make([B * T, D]), lse = this.make([B * H * T]);
    const Q = f(qkv);
    const sc = new Float32Array(T);
    for (let b = 0; b < B; b++)
      for (let h = 0; h < H; h++)
        for (let t = 0; t < T; t++) {
          const qo = (b * T + t) * 3 * D + h * hd;
          let mx = -Infinity;
          for (let j = 0; j <= t; j++) {
            const ko = (b * T + j) * 3 * D + D + h * hd;
            let s = 0;
            for (let c = 0; c < hd; c++) s += Q[qo + c] * Q[ko + c];
            sc[j] = s * scale;
            mx = Math.max(mx, sc[j]);
          }
          let sum = 0;
          for (let j = 0; j <= t; j++) sum += Math.exp(sc[j] - mx);
          const l = mx + Math.log(sum);
          lse.data[(b * H + h) * T + t] = l;
          for (let j = 0; j <= t; j++) {
            const p = Math.exp(sc[j] - l);
            const vo = (b * T + j) * 3 * D + 2 * D + h * hd;
            for (let c = 0; c < hd; c++) out.data[(b * T + t) * D + h * hd + c] += p * Q[vo + c];
          }
        }
    return [out, lse];
  }

  attentionBackward(dout: Tensor, qkv: Tensor, out: Tensor, lse: Tensor, B: number, T: number, H: number) {
    const D = qkv.shape[1] / 3, hd = D / H, scale = 1 / Math.sqrt(hd);
    const dqkv = this.make([B * T, 3 * D]);
    const Q = f(qkv), dO = f(dout), O = f(out), L = f(lse), dq = dqkv.data;
    for (let b = 0; b < B; b++)
      for (let h = 0; h < H; h++)
        for (let t = 0; t < T; t++) {
          const qo = (b * T + t) * 3 * D + h * hd;
          const oo = (b * T + t) * D + h * hd;
          let dd = 0;
          for (let c = 0; c < hd; c++) dd += dO[oo + c] * O[oo + c];
          const l = L[(b * H + h) * T + t];
          for (let j = 0; j <= t; j++) {
            const ko = (b * T + j) * 3 * D + D + h * hd;
            const vo = ko + D;
            let s = 0, dp = 0;
            for (let c = 0; c < hd; c++) {
              s += Q[qo + c] * Q[ko + c];
              dp += dO[oo + c] * Q[vo + c];
            }
            const p = Math.exp(s * scale - l);
            const ds = p * (dp - dd) * scale;
            for (let c = 0; c < hd; c++) {
              dq[qo + c] += ds * Q[ko + c];
              dq[ko + c] += ds * Q[qo + c];
              dq[vo + c] += p * dO[oo + c];
            }
          }
        }
    return dqkv;
  }

  causalConv(x: Tensor, w: Tensor, B: number, T: number) {
    const [rows, d] = x.shape, k = w.shape[1];
    const out = this.make([rows, d]);
    const X = f(x), W = f(w);
    for (let r = 0; r < rows; r++)
      for (let c = 0; c < d; c++) {
        let s = 0;
        for (let j = 0; j < k && j <= r % T; j++) s += W[c * k + j] * X[(r - j) * d + c];
        out.data[r * d + c] = s;
      }
    return out;
  }

  causalConvBackward(dy: Tensor, x: Tensor, w: Tensor, dW: Tensor, B: number, T: number) {
    const [rows, d] = x.shape, k = w.shape[1];
    const dx = this.make([rows, d]);
    const DY = f(dy), X = f(x), W = f(w), dw = f(dW);
    for (let r = 0; r < rows; r++)
      for (let c = 0; c < d; c++) {
        let s = 0;
        for (let j = 0; j < k && (r % T) + j < T; j++) s += W[c * k + j] * DY[(r + j) * d + c];
        dx.data[r * d + c] = s;
      }
    for (let c = 0; c < d; c++)
      for (let j = 0; j < k; j++) {
        let s = 0;
        for (let r = 0; r < rows; r++) if (r % T >= j) s += DY[r * d + c] * X[(r - j) * d + c];
        dw[c * k + j] += s;
      }
    return dx;
  }

  embed(ids: Tensor, tok: Tensor, pos: Tensor, B: number, T: number) {
    const d = tok.shape[1];
    const out = this.make([B * T, d]);
    const I = (ids as CpuTensor).ids!, TK = f(tok), P = f(pos);
    for (let r = 0; r < B * T; r++)
      for (let c = 0; c < d; c++) out.data[r * d + c] = TK[I[r] * d + c] + P[(r % T) * d + c];
    return out;
  }

  embedBackward(dx: Tensor, ids: Tensor, dTok: Tensor, dPos: Tensor, B: number, T: number) {
    const d = dTok.shape[1];
    const I = (ids as CpuTensor).ids!, DX = f(dx), dt = f(dTok), dp = f(dPos);
    for (let r = 0; r < B * T; r++)
      for (let c = 0; c < d; c++) {
        dt[I[r] * d + c] += DX[r * d + c];
        dp[(r % T) * d + c] += DX[r * d + c];
      }
  }

  crossEntropy(logits: Tensor, targets: Tensor, scale: number): [Tensor, Tensor] {
    const [rows, v] = logits.shape;
    const dl = this.make([rows, v]), rowLoss = this.make([rows]);
    const L = f(logits), tg = (targets as CpuTensor).ids!;
    for (let r = 0; r < rows; r++) {
      let mx = -Infinity;
      for (let c = 0; c < v; c++) mx = Math.max(mx, L[r * v + c]);
      let sum = 0;
      for (let c = 0; c < v; c++) sum += Math.exp(L[r * v + c] - mx);
      const lse = mx + Math.log(sum);
      rowLoss.data[r] = lse - L[r * v + tg[r]];
      for (let c = 0; c < v; c++) dl.data[r * v + c] = (Math.exp(L[r * v + c] - lse) - (c === tg[r] ? 1 : 0)) * scale;
    }
    return [dl, rowLoss];
  }

  adam(p: Tensor, g: Tensor, m: Tensor, v: Tensor, h: AdamHyper) {
    const P = f(p), G = f(g), M = f(m), V = f(v);
    const bc1 = 1 - h.beta1 ** h.step, bc2 = 1 - h.beta2 ** h.step;
    for (let i = 0; i < P.length; i++) {
      M[i] = h.beta1 * M[i] + (1 - h.beta1) * G[i];
      V[i] = h.beta2 * V[i] + (1 - h.beta2) * G[i] * G[i];
      P[i] -= (h.lr * (M[i] / bc1)) / (Math.sqrt(V[i] / bc2) + h.eps);
    }
  }

  fillZero(t: Tensor) {
    f(t).fill(0);
  }
}
