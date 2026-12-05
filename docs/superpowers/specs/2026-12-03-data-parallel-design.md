# Data-parallel training mode on TensorFlow.js — design

Status: approved for build · 2026-12-03 (rev 3: both modes on TensorFlow.js, no fixed size cap)

## Intent

Today GPU Collab splits a model's layers across 2-5 devices (pipeline mode). For a model that fits
on one device, that is slower than one device. Every microbatch's activations and gradients cross
the network, and devices wait on each other.

The host wants two or more laptops to train **faster than one**, and wants to train **much bigger
models** than the current 4M-parameter cap allows. The standard answer is data parallelism. Every
device holds the whole model and trains on its share of each step's microbatches. The devices then
average gradients once per step. The network cost per step is the model size, whatever the batch
size, so bigger steps spread it over more training.

The host picks the mode per run: **layer-wise (pipeline, existing)** or **data-wise (new)**.

## Why TensorFlow.js for data mode

A throwaway test (2026-12-03, Apple M-series GPU, Node + Dawn WebGPU) trained identical MLP-stack
models in our WGSL engine and in TensorFlow.js 4.22.0's WebGPU backend, with the same initial
weights, batches and hand-written Adam:

| Params | Ours | TF.js | Loss match |
|---|---|---|---|
| 2.1M | 61 ms/step | 77 ms/step | ~1e-6 |
| 17M | 347 ms/step | 186 ms/step | ~1e-6 |
| 66M | 1214 ms/step | 620 ms/step | ~1e-6 |
| 67M (hidden 4096) | crashes (dispatch > 65,535 workgroups) | 638 ms/step | n/a |

TF.js is ~2× faster on large models (better matmul kernels). It has automatic differentiation, so
new layer kinds need no hand-written backward pass. It has no hidden per-tensor size ceiling. Both
engines keep tensors on the GPU between ops.

**Known risk:** TF.js is effectively unmaintained. The last release is 4.22.0, from January 2025.
We pin it exactly. If a browser change breaks it, we patch or vendor it ourselves. In Node, its ESM
build fails (directory imports) and `tfjs-core` alone lacks gradients. Use the full
`@tensorflow/tfjs` package (the CJS build in Node tests). The Next.js worker bundle must be verified
in the first implementation task.

**Verified in Chromium (2026-12-03):** TF.js WebGPU trains inside a dedicated worker, on a
`GPUDevice` we create ourselves with the adapter's maximum limits (4 GB binding size on the test Mac).
The backend's kernels are registered under the name `webgpu`, so we `tf.removeBackend("webgpu")` and
`tf.registerBackend("webgpu", () => new WebGPUBackend(ourDevice))`. A custom backend name finds no
kernels. Owning the device keeps today's `device.lost` and `uncapturederror` handling intact.

## Goals

- A data-parallel mode, selectable by the host, for 1-5 devices, running on TensorFlow.js
  (WebGPU backend in browsers).
- **Pipeline mode moves to TensorFlow.js too** (§2b). One engine for both modes. Pipeline's
  schedule, protocol and coordinator logic are unchanged.
- **No fixed parameter cap in either mode.** Whether a model (or a stage) fits is decided by each
  device actually allocating it and running one training microbatch before the run starts.
- Exact equivalence: a data-parallel run over R devices matches a 1-device data-mode run with the
  same config, and matches our engine's solo run within tolerance.
- Replicas never silently diverge: drift is detected, and replicas are resynchronised from replica 0.
- Gradients travel **directly between browsers (WebRTC)** when possible, and through the coordinator
  otherwise, chosen per pair of devices.
- Faster devices get more microbatches.
- Same observability as pipeline mode: per-device logs, step stats, benchmark sweep, failure attribution.

## Non-goals (this change)

- **General models** (Keras-style layer graphs, image/tabular datasets, other losses). That is the
  next project, with its own design: model format, dataset format, and how a large dataset reaches
  every device. This change keeps the existing model format (`gpu-collab/model@1`: char-level text,
  `attention` / `mlp` / `conv` layers) and the existing text corpus upload.
- Changing pipeline mode's schedule (1F1B), wire protocol or coordinator relay logic.
- Deleting the hand-written WGSL engine. After this change the worker no longer uses it. The CPU
  backend + `model.ts`/`layers.ts` stay as the ground-truth reference for equivalence tests.
  Deleting `webgpuBackend.ts`/`wgsl.ts` is a follow-up.
- Mixing modes in one run.
- f16 gradients, syncing every K steps instead of every step, and overlapping the exchange with
  backward compute. These are follow-ups (see the end), chosen after measuring real exchange times.
- A TURN server. When a direct connection fails, the coordinator relay is the fallback.
- Raising the 100k-character corpus limit.

## Anti-goals

- Replicas drifting apart unnoticed.
- A data-parallel result that differs from 1-device data mode beyond tolerance.
- A run that hangs instead of failing when a peer drops or a device runs out of memory.
- The coordinator's memory growing with model size.
- Leaking room secrets, training text, SDP or IP addresses into logs.

## Constraints and honest limits

- The coordinator may see gradients (host confirmed). DESIGN.md's "the coordinator never sees
  weights" no longer holds for relayed data-mode traffic. Document it.
- The coordinator is deployed remotely. Laptops may be on one LAN or in different places.
- **Gradient size = 4 bytes × parameters per replica per step:** 16 MB at 4M, 400 MB at 100M. Over
  home upload (often 1-6 MB/s) that is seconds to minutes per step. With exact per-step sync,
  **models above roughly 10-20M parameters will be network-bound over the internet**, and LAN direct
  connections help a lot. The UI and README must say so. Step stats expose `syncMs` so the host can see it.
- WebGPU does not expose total GPU memory, so a size limit cannot be computed up front. Hence the
  warm-up allocation probe (§3).
- Rooms stay single-instance and in-memory.

## Approaches considered (gradient averaging)

**B. Every device adds the gradients itself; the transport is swappable. Chosen.** Each replica sends
its gradient once and receives every other replica's. All replicas sum in the same fixed order. The
same code works over WebRTC and the relay. Over the relay, extra copies (3-5 devices) arrive on the
download side, which is usually faster on home internet. The coordinator stays a forwarder.

**A. The coordinator sums and broadcasts.** Least per-device traffic with 3-5 relayed devices.
Rejected: direct connections still need laptop-side summing, so we would have two averaging paths.

**C-only. WebRTC with no relay.** Rejected: direct connections fail on some networks, and laptops may
be in different places.

The host chose **B, relay and WebRTC both built in this change**, then chose **TensorFlow.js** as the
data-mode engine after the test above.

## Design

### 1. Run configuration

- `RunCfg` (server `room.py`, web `config.ts`) gains `parallelism: "pipeline" | "data"`, default
  `"pipeline"`, so existing uploads and tests are unchanged.
- **No parameter cap in either mode.** Structural ranges widen to sanity bounds: dModel ≤ 8192,
  hidden ≤ 32768, seqLen ≤ 2048, layers ≤ 256, heads ≤ 64 and dividing dModel, conv kernel ≤ 64.
  These stop typos and absurd inputs. Whether the model fits is decided by the probe (§3).
  The bounds live in one shared JSON file (`shared/limits.json`) read by both the TS parser and the
  Python validator, replacing today's duplicated constants.
- Pipeline mode only: one boundary tensor (`microbatchSize × seqLen × dModel × 4` bytes) must be
  ≤ `MAX_TENSOR_BYTES` (8 MB), because activations are not chunked. Otherwise the config is
  rejected with a message to lower microbatchSize or seqLen.
- Data mode requires `microbatches ≥ devices` (else `cannot_plan`).
- `microbatches` and `microbatchSize` keep their current caps in pipeline mode. In data mode they rise
  to 256 and 64, so the host can make steps large enough to spread the exchange cost over more training.
- The host chooses the mode in the lobby with a two-option control beside **Start training** /
  **Benchmark sweep**. The lobby shows parameter count, gradient MB per step, and a rough exchange
  time at 5 MB/s, so the network cost is visible before starting.

### 2. Data-mode engine (TensorFlow.js)

- New module `web/src/lib/train/tfjs/` with:
  - `tfModel.ts`: builds the `model@1` network from TF.js ops (embedding + positional embedding,
    pre-norm residual `attention` / `mlp` / `conv` layers, final LayerNorm, head, softmax
    cross-entropy). Same math, parameter names, shapes and init as `model.ts`/`layers.ts`
    (init reuses `paramShapes` + `gaussianArray`), so a data-mode model's weights file is
    interchangeable with a solo pipeline-mode file. Causal attention uses a masked softmax.
    Causal depthwise conv is built from shifted slices.
  - `tfTrainer.ts`: one microbatch = `tf.variableGrads` of `lossSum × 1/tokensPerStep`, accumulating
    into gradient tensors. Exposes "flatten gradients to one Float32Array", "load summed gradients",
    "Adam step" and "weights".
- Adam is written out with TF.js ops using exactly our formula (`m/bc1 / (sqrt(v/bc2) + eps)`), not
  `tf.train.adam`. TF.js applies bias correction and epsilon differently, and equivalence with our
  engine requires the same formula.
- Backend: `webgpu` in browsers. Tests use TF.js's `cpu` backend (deterministic, runs in vitest).
- Dependencies (exact pins): `@tensorflow/tfjs@4.22.0`, `@tensorflow/tfjs-backend-webgpu@4.22.0`.
  The bundle size increase must be measured and noted in the PR. The engine loads only in the
  worker, only for data-mode runs.

### 2b. Pipeline mode on TensorFlow.js

- `StageRuntime` keeps its schedule, routing, validation and accounting. Only the maths moves.
  It calls a stage-model interface (`forward`, `backward`, `forwardLossBackward`,
  `optimizerUpdate`, `weights`) that today's `StageModel` already has. A new `TfStageModel` implements
  it over a slice of layers (`StageSpec`), using the same `tfModel.ts` layer code as data mode.
- **Backward from a received gradient:** wrap the stashed stage input `x` in a temporary trainable
  `tf.variable`, then `tf.variableGrads(() => sum(stageForward(x) · dOut), [...params, x])`. That
  returns the parameter gradients and `dInput` in one pass. `dOut` is a constant. The forward is
  recomputed inside (same activation-checkpointing behaviour as today).
- Last stage: `forwardLossBackward` = `variableGrads` of `lossSum × scale`, plus `x` when it is not also
  the first stage.
- Adam: the same hand-written TF.js Adam as data mode. Pipeline mode has no replicas, so no checksum.
- The 4M cap is removed (§1). Each stage runs the fit probe on its own slice.
- Verification: the existing solo-vs-2/3/4/5-stage equivalence suite runs against `TfStageModel`
  (TF.js CPU backend), and the GPU parity script runs pipeline on TF.js WebGPU.

### 3. Fit probe (replaces the fixed cap)

After receiving the `plan` and before `stage_ready`, each replica allocates parameters, gradients
and Adam state, then runs **one forward+backward on one microbatch** and discards the result. Out of
memory (a TF.js allocation error, a WebGPU validation or out-of-memory error, or `device.lost`)
becomes a `gpu_error` with code `does_not_fit`:
"model (N params, ~X GB needed) does not fit on <device>". The run fails before training starts. The
estimate in the message is `16 × params + activation estimate` bytes, for the human only; the probe
is the real test. The probe's time also gives a first ms-per-microbatch for load balancing (§5).

### 4. Planning (who trains what)

- Each device is a **replica** `r` of `R`. The coordinator reuses `Participant.stage` as the replica
  index, so failure attribution, stall detection and logs keep working.
- Microbatches keep **global** indices. Replica `r` trains a contiguous range of the step's `M`
  microbatches, sampled with `(seed, step, globalMb)` exactly as today, so the union equals the solo batch.
- Loss scale stays `1 / tokensPerStep` (global), so the **sum** of replica gradients is the solo gradient.

### 5. Load balancing

- Step 0: shares from the probe timings, which every replica reports in `stage_ready`. The coordinator
  forwards all timings in `go`. Each replica computes allocations with one pure function: shares
  proportional to `1 / msPerMicrobatch`, each ≥ 1, rounded by largest remainder, ties to the lower index.
- Step k+1: the same function over the step-k timings carried in every gradient message (`msPerMb`).
  Every replica has the same inputs, so all agree with no extra round trip.

### 6. One step on one replica

1. Train its microbatches (gradients accumulate on the GPU).
2. **Stream its gradient out:** download one parameter tensor at a time, cut it into chunks in the
   global flat order (`paramShapes` order), and send each chunk to every other replica (§8).
   Never build a whole flat copy. The first chunk carries `msPerMb`, `lossSum`, and on checksum
   steps the weight checksum.
3. **Stream the sum in:** keep one full-size `Float32Array` for the summed gradient. Chunk `i` is
   summed **in replica order 0..R-1** as soon as all R replicas' chunk `i` (including its own) are
   present, then the peers' copies of chunk `i` are dropped. The result is bit-identical everywhere.
   Host RAM per tab is up to about R × model size in practice: a peer that finishes its compute first lands its whole gradient before this replica's own copy exists, and sends are not paced within a step (review finding I-7, accepted for the 2-laptop case; pacing sends on `bufferedAmount` is the follow-up).
4. Upload the sum into the gradient tensors, run Adam **on the GPU (TF.js)**, zero gradients.
5. Global loss = Σ `lossSum` (replica order) / `tokensPerStep`. Replica 0 reports it in step stats.

A faster peer's step k+1 gradients may arrive early. They queue, bounded to one step ahead per peer.
Anything further ahead is a protocol violation.

### 7. Drift detection and resync

Every replica applies the identical summed gradient. Adam on GPUs from different vendors can still
differ in the last bit (WGSL does not pin `sqrt`/division exactly), so replicas may drift by float
noise. A CPU Adam would avoid that, but it costs 2 × model-size GPU↔CPU transfers per step, which
is too slow for heavy models.

- Every `CHECKSUM_INTERVAL` steps (default 20), each replica computes a **checksum on the GPU**:
  one `tf.sum` per parameter tensor, a vector of a few hundred floats. It travels in the next
  gradient message.
- If any replica's vector differs from replica 0's by more than `rel 1e-4` on any tensor, then before
  the next step **replica 0 streams its full weights and Adam state** as a chunked `weights_sync`
  exchange over the same routes, and all others adopt them. It is logged as `warn` with the size of
  the drift. Every replica sees every checksum, so all reach the same decision without a coordinator round.
- **Final round:** after the last step's Adam update, the replicas exchange one more small
  `checksum` frame (the vector as the payload) over the same routes. On a mismatch, replica 0 runs one
  `weights_sync`, and then the checksum round repeats once. A second mismatch fails the run with
  `code: "divergence"`. Then every replica sends `finished` carrying its final checksum. The
  coordinator marks the run complete only if all match replica 0's within the same tolerance.

### 8. Wire messages

New binary frame types in the existing envelope `[magic][hdrLen][JSON header][pad][f32]`:
`param_grad`, `weights_sync` and `checksum` (final round, one chunk).

**`plan` message in data mode:** `{t: "plan", runId, config, mode: "data", replica, replicas,
devices: [deviceId by replica index]}`. The coordinator keeps a `ReplicaAssignment(replica,
device_id)` list in `ActiveRun.plan`, for failure attribution and benchmark records
(`record.devices` keeps the same meaning). Replica order = participant join order, as stages are today.

| Header field | Meaning |
|---|---|
| `runId`, `step`, `dtype: "f32"` | as today |
| `type` | `"param_grad"` or `"weights_sync"` |
| `srcStage` | sender's replica index |
| `dstStage` | `-1` = relay fan-out to `relayTo`, or a replica index (direct) |
| `relayTo` | relay only: replica indices to forward to |
| `chunk`, `chunks`, `offset`, `totalValues` | position in the flattened array |
| `msPerMb`, `lossSum` | `param_grad`, first chunk only |
| `checksum` | `param_grad`, first chunk, checksum steps only (float array in JSON) |

- Chunks ≤ 4 MB on the relay and ≤ the data channel's `maxMessageSize` on WebRTC.
- `totalValues`: the host computes the parameter count when uploading the model and includes it in
  the config. The coordinator stores it and checks every chunk against it (for `weights_sync`:
  3 × params, i.e. weights + Adam m + v).
- Both validators (TS, Python) learn the new types. Data mode rejects `activation`/`gradient`;
  pipeline mode rejects the new types. `msgId` includes the chunk index.

### 9. Relay with bounded memory (no growth with model size)

- The coordinator forwards each chunk as it arrives. It never assembles a whole gradient.
- Per-participant outbox bound in data mode: `DATA_OUTBOX_BYTES` (default 32 MB, env-configurable).
  **Backpressure instead of failure:** while any target of a sender's frame is over the bound, the
  coordinator stops reading that sender's socket (awaits the target draining). A slow receiver then
  slows the sender, and TCP pushes back to the sender's browser. The existing stall watchdog
  (§10, `progress`) still fails a run that makes no progress at all.
- This needs `handle_binary` to become async with an awaitable drain signal per participant. The
  pipeline-mode path keeps its current fail-fast bound.
- Worst-case coordinator memory per room ≈ participants × 32 MB, independent of model size.

### 10. Transport: direct first, relay fallback

- **Signalling** uses the existing WebSocket: JSON `rtc_signal {to, kind: offer|answer|candidate,
  payload}`. It is forwarded only between members of the current run and never logged.
- **ICE servers** come from `NEXT_PUBLIC_STUN_URLS` (comma separated). `.env.example` sets a public
  STUN server; empty means host candidates only. No TURN.
- **Connection phase** runs after `plan`, alongside the fit probe. The lower replica index of each pair
  offers, with one ordered, reliable data channel per pair. A pair not open within
  `RTC_CONNECT_TIMEOUT_MS` (5000) reports relay.
- Each replica reports per-peer `direct | relay` in `stage_ready`. **The coordinator decides**: a pair
  is direct only if both ends said direct. The final route table goes out in `go`, and replicas use
  only that table (closing channels the table does not use). The two ends of a pair cannot disagree.
- WebRTC runs on the main thread (`RTCPeerConnection` is not available in dedicated workers). Frames
  cross to the worker as transferred `ArrayBuffer`s. Direct frames are validated by the receiver with
  the TS validator, plus "sender = this channel's peer". Large sends wait on the channel's
  `bufferedAmountLowThreshold` event (the same backpressure idea as the relay).
- A direct channel closing mid-run fails the run, attributed to that peer.
- **Stall detection:** direct traffic is invisible to the coordinator, so replicas send JSON
  `progress {step}` after each step, and `_watch_stall` uses it. The stall timeout in data mode scales
  with the model's gradient size (a minimum plus gradient MB ÷ 0.5 MB/s), so a slow but working
  network is not killed as a stall.

### 11. Worker and runtime

- New `DataParallelRuntime` (`web/src/lib/train/dataParallelRuntime.ts`). It owns scheduling, the
  exchange, summing, load balancing, checksums and resync, and calls the TF.js trainer for maths.
  It takes a transport interface (`send(frame)`, `onFrame`) so tests drive it with an in-memory
  network, like `StageRuntime`.
- The worker picks the runtime from `config.parallelism` and loads TF.js lazily for data mode only.
- Step stats gain `syncMs`, `route` summary and `resyncs`.

### 12. Weights, completion, benchmark

- Every replica holds the full, verified-identical model, so **every replica offers Download**. That
  includes the host whatever its replica index, and the weights survive any one device leaving. The
  file is a solo-style `.safetensors` (`stages = 1`), interchangeable with a pipeline-mode solo file.
  It is built lazily on click, as a `Blob` assembled from per-tensor parts, so no single huge
  `ArrayBuffer` is needed.
- A run is complete when every replica has sent `finished` with matching final checksums (§7).
- Benchmark sweep runs 1..N devices in the selected mode. Step time = replica 0's `wallMs`. Tokens/s
  is global. "Limiting device" = largest `computeMs`. Extra columns: Mode, Route, Sync ms, Resyncs.

### 13. Failure handling

As pipeline mode: a disconnect, GPU loss, `does_not_fit`, protocol violation, divergence after
resync, or stall fails the run on every device, naming the replica. The host restarts with the rest.

## Verification contract

- **Engine equivalence (TF.js CPU backend vs our CPU backend):** `model@1` with mixed attention/mlp/conv
  layers: forward loss and every gradient within 1e-5, and loss and weights after 3 Adam steps within
  1e-4. This proves `tfModel.ts` matches `layers.ts`.
- **Data-parallel equivalence (TF.js CPU, in-memory jittered transport):** R = 2..5 vs R = 1: loss
  and weights within 1e-4. Includes uneven allocation, mixed direct/relay routes, an early-arriving
  next-step gradient, and a forced drift that triggers a resync and recovers.
- **GPU parity (tsx script, Dawn):** TF.js WebGPU data-mode R = 2 vs TF.js CPU R = 1, within ~1e-3
  loss / 2e-3 weights (the same thresholds as `gpu-script.ts`). Plus a > 4.19M-element weight
  (e.g. 1024×4096) to prove no dispatch ceiling.
- **Unit tests:** allocation function; chunking/reassembly; checksum comparison; fit-probe error
  mapping; mode-dependent config validation in TS and Python against the shared bounds file.
- **Coordinator tests:** mode validation, `microbatches < devices`, frame-type/mode mismatch, relay
  fan-out only to `relayTo` and only to relay-routed pairs, `totalValues` check, backpressure (a slow
  reader pauses the sender rather than failing or growing memory), `rtc_signal` restricted to run
  members, route reconciliation, stall from `progress`, final-checksum completion.
- **Browser smoke:** data mode with 2 devices direct (loopback host candidates), 2 devices forced
  relay, a 3-device disconnect drill, and one run with a model over 4M parameters.
- **Not verifiable locally:** real multi-laptop speed-up, NAT traversal across networks, GPUs other
  than Apple's. TESTING.md records them as not tested.

## Docs (same change)

- `docs/DESIGN.md` ADRs: data-parallel mode; TF.js as the data-mode engine (with the test numbers and
  the maintenance risk); GPU Adam with drift detection and resync; WebRTC with relay fallback; the
  coordinator relays gradients and applies backpressure in data mode; mode-dependent limits and the fit probe.
- `README.md`: mode selector, what "faster" depends on (LAN vs internet, model size, step size),
  `NEXT_PUBLIC_STUN_URLS`, `DATA_OUTBOX_BYTES`.
- `docs/TESTING.md`: new rows for data mode.

## Decisions made by the designer (check these)

1. General models (Keras-style + datasets) split out as the next project. This change keeps `model@1` and text.
2. Fit probe instead of any parameter cap, in both modes. Sanity bounds stay on individual dimensions.
   Pipeline keeps an 8 MB per-boundary-tensor limit.
3. GPU Adam plus checksum every 20 steps plus resync from replica 0, instead of CPU Adam (too slow for
   heavy models). A final checksum round between replicas, then a coordinator check in `finished`.
3b. Pipeline mode moves to TF.js in this change (host request). The old WGSL engine stays only as a test reference.
3c. Gradient exchange and resync are streamed per chunk; host RAM can still reach ~R × model size per tab (see §4, finding I-7).
3d. Every replica can download the final weights.
4. Relay forwards chunks with backpressure (bounded memory) instead of queueing whole gradients.
5. Larger microbatch caps in data mode (256 × 64), so big steps can spread the exchange cost.
6. Stall timeout in data mode scales with gradient size.
7. Load balancing seeded from the fit probe, then from per-step timings.
8. The coordinator settles each pair's route; the route is fixed for the run; 5 s connect timeout; no TURN.
9. Replica 0 reports the loss. Replica order = join order.
10. Exact pins `@tensorflow/tfjs@4.22.0` and `@tensorflow/tfjs-backend-webgpu@4.22.0`, loaded only for data-mode runs.

## Left to the builder

- UI layout of the mode control, route display and network-cost estimate.
- Chunk sizes within the caps.
- Internal structure of the WebRTC module and the TF.js modules.
- Naming of new log event kinds (must pass the existing sanitiser allow-list).

## Follow-ups (not in this change)

- **General models:** Keras-style layer graphs, tensor datasets, more losses, and distributing large
  datasets. Its own design next.
- f16 gradients (halves bytes; needs scaling against underflow).
- Sync every K steps (local SGD). Much less network traffic, at the cost of exact equivalence.
- Overlap the exchange with backward (send each layer's gradient as soon as it is computed).
- Delete the WGSL engine (`webgpuBackend.ts`, `wgsl.ts`) once TF.js has run in real multi-device use.
- Chunked activations in pipeline mode (lifts the 8 MB boundary limit).
- Hybrid: data parallel across several pipelines.
