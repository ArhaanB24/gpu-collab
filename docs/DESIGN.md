# Design, ADRs and technical spec

Lifecycle classification: **full-lifecycle** (new system, new protocol, new deployment surface).
This file combines the design doc, the ADRs and the spec; split it if the project grows.

## Scope
Up to five browsers train one user-defined char-level model (`model@1`: attention / mlp / conv
residual layers) together. Two modes, chosen per run by the host: **pipeline** (layers split
across devices, for models too big for one device) and **data** (every device holds the whole
model and trains part of each step, for speed). One device = solo reference in either mode. GPU
maths runs only in browsers (TF.js on WebGPU, dedicated worker). FastAPI is a coordinator and relay
and never computes. Full design of the data mode: `docs/superpowers/specs/2026-12-03-data-parallel-design.md`.

## ADRs
1. **Backend interface with CPU reference + WGSL implementation.** One model/backward implementation
   runs on both. The CPU backend is the ground truth for gradient checks and pipeline equivalence;
   GPU parity then only tests kernels. Cost: ops are coarse (layernorm, attention) rather than a
   generic autograd. Chosen because hand-written backward is small and verifiable.
2. **Manual backward with activation recompute.** A stage stashes only its input per in-flight
   microbatch and recomputes forward during backward. Bounds memory; costs ~1 extra forward.
3. **Schedule: bounded 1F1B.** Stage s holds at most S-s un-backpropagated microbatches; backward has
   priority; the last stage fuses fwd+loss+bwd. Deadlock-free for every S (the last stage always
   progresses; gradients are never blocked). Coordinator enforces the same bound per edge.
4. **Weights fixed within a step by construction.** A stage updates after its own M-th backward;
   messages for step k+1 queue until the stage reaches k+1 (tested with a jittery network).
5. **Loss normalisation.** dlogits is scaled by 1/(tokens per step) on every microbatch, identical to
   solo, so accumulated gradients equal the solo gradient up to float summation order.
6. **Binary tensor frames, JSON control.** `[magic][hdrLen][JSON header][pad][f32]`. Header carries run,
   step, microbatch, msgId, type, src/dst stage, shape, dtype. Validated in the stage runtime *and*
   the coordinator (source stage must match the sender's assignment, direction, shape, size).
7. **Secrets in URL fragment + first WS message.** Never in query strings or headers that proxies log.
8. **Clock model.** Durations use each device's monotonic clock. Placement on the shared timeline uses
   wall clock + NTP-style offset (min-RTT of 8 pings) applied by the coordinator (`tShared`).
9. **Logging off the hot path.** Worker buffers events and flushes every 250 ms; main thread writes
   IndexedDB in batches and uploads telemetry every second (only if the user opted in).
10. **In-memory rooms, single instance.** Simplest correct option for <=5 users; documented limit.
11. **User-defined models via a declarative file.** The host uploads `model.json` (`gpu-collab/model@1`) and
   a text corpus; nothing is built in. `model.layers` is an ordered list of residual layers
   (`out = x + f(LayerNorm(x))`) of kind `attention`, `mlp` or `conv` (causal depthwise convolution), with
   `{repeat, layers}` groups expanded client-side. Embeddings, a final LayerNorm and the head are always
   added. Files are parsed as data, never executed. Why JSON, not Python: the coordinator and every
   browser must agree on one validated structure; Python users can generate the JSON.
   - Every layer maps `[B*T, dModel]` to the same shape, so a stage boundary is one fixed-shape tensor and the
     wire protocol is unchanged. Stages split the expanded layer list contiguously (wire names still say
     blockStart/blockEnd); at least one layer per device.
   - Each kind owns its params, forward and hand-written backward in `layers.ts` (WGSL kernels for conv), and
     is covered by a finite-difference gradcheck and CPU-vs-GPU parity inside a mixed model.
   - The coordinator (`ModelCfg`) re-validates everything: kinds and ranges, <= 32 layers, <= 4M parameters,
     heads dividing width. The parameter count is pinned by tests in both languages.
   - `set_config` lets the host's choice drive the lobby preview; participants see layers, parameter count and
     the corpus size and hash, never the text.
   Out of scope: arbitrary code, recurrent layers, changing width between layers, pretrained weights.

12. **Data-parallel mode (2026-12-03).** Each replica trains a contiguous range of each step's
   microbatches on the whole model; microbatches keep global indices and the loss scale stays
   1/tokensPerStep, so the *sum* of replica gradients is the solo gradient. Faster replicas get
   more microbatches, from measured ms/microbatch, by one pure function every replica evaluates
   identically. Alternatives: coordinator-side summing (two averaging paths once WebRTC exists);
   layer split only (slower than one device for models that fit). Consequence: the coordinator
   relays gradients and can reconstruct weights in this mode; the host accepted that.
13. **TensorFlow.js as the engine for both modes.** A test on an Apple M-series GPU trained
   identical models in both engines: TF.js was ~2× faster at 17M-66M parameters (61 vs 77 ms at
   2.1M, 347 vs 186 ms at 17M, 1214 vs 620 ms at 66M), matched losses to ~1e-6, and has no
   per-tensor dispatch ceiling (the WGSL engine failed at a 1024x4096 weight). Autodiff means new
   layer kinds need no hand-written backward. Risk: TF.js is effectively unmaintained (last release
   4.22.0, January 2025); pinned exactly. We own the GPUDevice and register it as the `webgpu`
   backend (kernels are registered under that name). The hand-written CPU engine stays as ground
   truth for equivalence tests; the WGSL engine is no longer used at runtime.
14. **No parameter cap; a fit probe instead.** WebGPU cannot report total GPU memory, so each device
   allocates its share and trains one microbatch before `stage_ready`; out-of-memory becomes
   `does_not_fit` naming the device, and devices stay ready. Structural sanity bounds remain
   (`limits.json`, byte-identical copies in web and server, pinned by a test). Pipeline keeps an
   8 MB per-boundary-tensor limit because activations are not chunked.
15. **Streamed exchange, GPU Adam, drift checks.** Gradients travel in fixed 16,000-value chunks
   (one size for every route so chunk boundaries match everywhere); chunk i is summed in replica
   order once all copies arrive, so every replica gets bit-identical sums and host RAM stays ~1x
   model size. Adam runs on the GPU for speed; because WGSL does not pin `sqrt`/division bits
   across vendors, replicas compare per-tensor weight sums every 20 steps and after the last step,
   and replica 0 streams its weights + Adam state to everyone on a mismatch. A mismatch that
   survives one final resync fails the run (`divergence`). Alternative: CPU Adam (bit-exact, but
   2x model-size GPU<->CPU traffic per step).
16. **WebRTC direct links with per-pair relay fallback.** Pairs that open a data channel within 5 s
   (and whose `maxMessageSize` fits a chunk) go direct; the coordinator settles the table (direct
   only if both ends agree) and sends it in `go`, so ends never disagree. Signalling rides the
   room WebSocket and is never logged (SDP/ICE contain IP addresses). No TURN: the relay is the
   fallback. A direct channel closing mid-run is reported as `peer_lost` and fails the run naming
   the peer. Replicas send `progress` each step because the coordinator cannot see direct traffic.
17. **Relay backpressure in data mode.** The coordinator forwards each chunk as it arrives and never
   assembles a gradient; while a target's outbox is over `DATA_OUTBOX_BYTES` (32 MB) it stops reading
   the sender's socket, so TCP slows the sender instead of coordinator memory growing. Waiters are
   released when the run ends or the target leaves. Data-mode stall timeout = 60 s + gradient
   bytes at 0.5 MB/s.
18. **bfloat16 gradients by default in data mode** (`training.gradientPrecision`). Each replica rounds
   its own gradient chunk to bf16 (round to nearest even) before sending it and before adding it to
   its own sum, so every replica sums identical values and stays bit-identical; the wire carries 2
   bytes per value. bf16 rather than float16 because gradients scaled by 1/tokens are often ~1e-8,
   which float16 flushes to zero. Nothing is rounded with one device, so solo runs stay exact.
   Measured: the 67M-parameter exchange went from 26.4 s to 14.0 s per step. Alternative: larger
   WebRTC messages, rejected after measuring that Chromium data channels cap at ~20-24 MB/s whatever
   the message size or number of channels (`docs/superpowers/specs/2026-12-05-faster-exchange-design.md`).
19. **Swap every K steps** (`training.syncEvery`, default 1). With K > 1 each replica applies Adam to
   its own share's gradient, and every K-th step (and the last) replicas average their float32
   weights through the same ordered chunked sum, divided by the replica count; Adam moments stay per
   replica. This trades training behaviour for K times less traffic, so it is opt-in. Periodic drift
   checks run only with K = 1; the final checksum round always runs.

## Verification contract
Solo vs 2/3/4/5 stages: loss and every updated weight within 1e-4 (CPU, deterministic, jittered
transport) and ~5e-7 on a real GPU. TF.js engine vs the hand-written CPU reference: loss and every
gradient within 1e-5, weights after 3 Adam steps within 1e-4; TF.js WebGPU vs reference ~1.2e-7.
Data mode: R = 2..5 replicas vs R = 1 within 1e-4, all replicas bit-identical after every step,
including uneven allocation and mixed direct/relay routes. Adam epsilon is raised to 1e-3 in verification only, because the
analytically-zero K-bias gradient is pure float noise that Adam would otherwise amplify to +-lr.
