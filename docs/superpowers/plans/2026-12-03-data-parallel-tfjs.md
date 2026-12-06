# Data-Parallel Mode on TensorFlow.js — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Both training modes run on TensorFlow.js. A new data-parallel mode streams gradients between replicas over WebRTC or the coordinator relay. Neither mode has a fixed parameter cap.

**Architecture:** A `StageEngine` interface separates scheduling from maths. `TfStageEngine` (TF.js) runs any slice of `model@1` layers. The existing `StageRuntime` (pipeline) and a new `DataParallelRuntime` both drive it. The coordinator gains a data mode: replica planning, route reconciliation, a chunk relay with backpressure, and checksum-verified completion. The browser gains a main-thread WebRTC transport with relay fallback.

**Tech Stack:** TypeScript, Next.js 16, TF.js 4.22.0 (`@tensorflow/tfjs`, `@tensorflow/tfjs-backend-webgpu`), WebGPU, WebRTC, Python 3.12 FastAPI, pytest, vitest, Playwright.

**Spec:** `docs/superpowers/specs/2026-12-03-data-parallel-design.md` (rev 3). Read it with this plan.

**No git repository:** the project is not under version control. Wherever a task ends with "Checkpoint", run the listed commands and record the result. Do not commit or `git init` unless the user asks.

## Global Constraints

- Exact pins: `@tensorflow/tfjs@4.22.0`, `@tensorflow/tfjs-backend-webgpu@4.22.0` (web `dependencies`, `--save-exact`; `package-lock.json` updated).
- In Node and vitest, load TF.js through `createRequire(import.meta.url)("@tensorflow/tfjs")`. Its ESM build fails on directory imports, and `tfjs-core` alone lacks gradients.
- Our `GPUDevice`: request the adapter with `powerPreference: "high-performance"`, then `requestDevice` with `maxStorageBufferBindingSize` and `maxBufferSize` set to the adapter's maxima. Install it with `tf.removeBackend("webgpu"); tf.registerBackend("webgpu", () => new WebGPUBackend(device))`. A custom backend name finds no kernels.
- Adam formula (both engines): `m = β1·m + (1-β1)·g; v = β2·v + (1-β2)·g²; p -= lr·(m/bc1) / (sqrt(v/bc2) + eps)`, with β1 = 0.9, β2 = 0.999, bc = 1 - β^t. Do not use `tf.train.adam`.
- LayerNorm eps 1e-5. GELU is the tanh approximation (`0.5x(1+tanh(√(2/π)(x+0.044715x³)))`). Init comes from `paramShapes` + `gaussianArray(n, std, fnv1a(name) ^ seed)`, with `proj` std = initStd/√layers.
- Loss scale `1/tokensPerStep` (global) in both modes. Microbatches are sampled with `(seed, step, globalMb)`.
- Pipeline boundary tensor ≤ `MAX_TENSOR_BYTES` = 8 388 608 bytes. Exchange chunks ≤ 4 MB on the relay, and ≤ `RTCSctpTransport.maxMessageSize` (fallback 256 KiB) on WebRTC.
- `CHECKSUM_INTERVAL` = 20; checksum tolerance rel 1e-4 per tensor sum; `RTC_CONNECT_TIMEOUT_MS` = 5000; `DATA_OUTBOX_BYTES` default 33 554 432 (env).
- Data-mode stall timeout = 60 s + gradientMB / 0.5 s.
- Logs never contain SDP, ICE candidates, IP addresses, weights or tensors. New event kinds go through the existing sanitiser.
- Every file starts with a WHY comment (house rule). Keep functions ≤ 50 lines where practical; files ≤ 300 lines (split by concern).

## Review Focus

1. **A replica leaves halfway through a gradient exchange.** Everyone else must fail with "replica r disconnected" within the stall window, not hang waiting for chunks. Owner: Task 7 (`test_disconnect_mid_exchange_fails_run`) and Task 6 (`peer channel close rejects pending step`).
2. **A model that doesn't fit on one participant's GPU.** The run must fail before step 0, naming that device and `does_not_fit`, while other devices stay usable for the next run. Owner: Task 8.
3. **A slow receiver on the relay.** The sender must slow down, not crash, and coordinator memory must stay bounded. Owner: Task 7b (`test_slow_reader_pauses_sender`).
4. **`microbatches < devices` in data mode, or a pipeline boundary over 8 MB.** These must be rejected at upload with a readable reason, in both TS and Python. Owner: Task 1.
5. **Gradients of the same step arriving out of chunk order from different peers.** The sum must still be bit-identical across replicas. Owner: Task 4 (`ChunkedSum` out-of-order test) and Task 6.

---

### Task 1: Mode-aware limits and run config

**Files:**
- Create: `web/src/lib/train/limits.json`, `server/app/limits.json` (identical bytes)
- Modify: `web/src/lib/train/config.ts`, `web/src/lib/train/runFile.ts`, `server/app/room.py:33-123`
- Test: `web/tests/runFile.test.ts`, `server/tests/test_limits.py` (new)

**Interfaces:**
- Produces:
  - `type Parallelism = "pipeline" | "data"` in `config.ts`.
  - `RunConfig.parallelism: Parallelism`.
  - `limits.json` shape:
    ```json
    { "vocab": [2, 512], "dModel": [16, 8192], "seqLen": [8, 2048], "maxLayers": 256,
      "layers": { "attention": { "heads": [1, 64] }, "mlp": { "hidden": [16, 32768] }, "conv": { "kernel": [2, 64] } },
      "training": { "pipeline": { "microbatchSize": [1, 8], "microbatches": [1, 32] },
                    "data": { "microbatchSize": [1, 64], "microbatches": [1, 256] },
                    "steps": [1, 500] },
      "maxBoundaryBytes": 8388608, "maxCorpusChars": 100000 }
    ```
  - Python: `RunCfg.parallelism: Literal["pipeline", "data"] = "pipeline"`. `ModelCfg` keeps `param_count`.
- Plan decision: two byte-identical copies plus a test, instead of one shared file. Reason: the server's Docker build context is `server/` and cannot reach a repo-root file. The coordinator computes the parameter count itself (`ModelCfg.param_count`), so the host does not send it.

- [ ] **Step 1: Write failing tests**
  - TS (`runFile.test.ts`):
    - `parses training.parallelism and defaults to pipeline`.
    - `data mode accepts microbatches 256 and microbatchSize 64; pipeline rejects them`.
    - `accepts a 50M-parameter model (no cap)`: dModel 1024, 8 × mlp hidden 4096.
    - `rejects pipeline when microbatchSize*seqLen*dModel*4 > 8388608`, with an error mentioning `microbatchSize or seqLen`.
    - `rejects data mode when microbatches < 1` is already covered by the bounds. The `microbatches ≥ devices` check is the coordinator's (Task 7).
    - `dModel/heads > 64 is accepted`: the head-dim limit is gone with the WGSL engine.
  - Python (`test_limits.py`):
    - `test_limits_files_identical`: the two JSON files are byte-equal.
    - `test_data_mode_large_model_accepted`.
    - `test_pipeline_boundary_limit`.
    - `test_parallelism_defaults_to_pipeline`.
- [ ] **Step 2: Run them and see them fail.** `cd web && npx vitest run tests/runFile.test.ts`; `cd server && uv run pytest tests/test_limits.py -q`.
- [ ] **Step 3: Implement.**
  - `runFile.ts` reads bounds from `limits.json` (`import limits from "./limits.json"`, with `resolveJsonModule`). It accepts `training.parallelism`. Remove `MAX_PARAMS`, `MAX_HEAD_DIM` and the parameter-count check.
  - `room.py` loads `app/limits.json` with `pathlib` at import. It replaces the `Field(le=...)` constants with validators that read it, removes `MAX_PARAMS` / `MAX_HEAD_DIM`, and adds the boundary check for pipeline.
  - Update `EXAMPLE_MODEL_JSON` with `"parallelism": "data"`.
  - Fix the existing test that pinned the old caps (`test_bad_config_is_rejected_with_reason` cases about parameter count).
- [ ] **Step 4: Run all tests.** `make test && make lint`. Expected: all pass.
- [ ] **Checkpoint.**

### Task 2: TF.js stage engine (maths for both modes)

**Files:**
- Create: `web/src/lib/train/engine.ts` (interface), `web/src/lib/train/tfjs/tf.ts` (loader), `web/src/lib/train/tfjs/tfLayers.ts`, `web/src/lib/train/tfjs/tfStageEngine.ts`, `web/src/lib/train/legacyEngine.ts` (adapter over `StageModel` + `Backend`)
- Modify: `web/package.json`, `web/package-lock.json`
- Test: `web/tests/tfEngine.test.ts`

**Interfaces:**
- Produces (`engine.ts`):
  ```ts
  export type EngineTensor = { readonly __engineTensor: true };
  export interface StageEngine {
    readonly name: string;
    inputIds(ids: Uint32Array): EngineTensor;
    inputActivation(data: Float32Array): EngineTensor;          // shape [B*T, dModel]
    forward(input: EngineTensor): EngineTensor;                 // non-last stage
    backward(input: EngineTensor, dOut: Float32Array): EngineTensor | null; // accumulates grads; null on first stage
    forwardLossBackward(input: EngineTensor, targets: Uint32Array, scale: number): { dInput: EngineTensor | null; lossSum: Promise<number> };
    download(t: EngineTensor): Promise<Float32Array>;
    free(t: EngineTensor): void;
    sync(): Promise<void>;
    optimizerUpdate(): void;                                    // Adam + zero grads
    weights(): Promise<Map<string, Float32Array>>;              // paramShapes order
    paramCount(): number;
    // data mode (TfStageEngine only; LegacyEngine throws "not supported")
    readGradients(): AsyncGenerator<Float32Array>;              // one tensor at a time, paramShapes order
    writeGradientSlice(offset: number, data: Float32Array): void; // global flat offset
    readState(): AsyncGenerator<Float32Array>;                  // weights, then Adam m, then v
    writeStateSlice(offset: number, data: Float32Array): void;
    checksum(): Promise<Float32Array>;                          // tf.sum per param tensor, paramShapes order
    dispose(): void;
  }
  export interface EngineSpec { config: RunConfig; spec: StageSpec; B: number; T: number }
  ```
  - `createTfEngine(s: EngineSpec, backend: "cpu" | "webgpu"): Promise<StageEngine>` in `tfStageEngine.ts`.
  - `createLegacyCpuEngine(s: EngineSpec): StageEngine` in `legacyEngine.ts`.
  - `loadTf(): typeof import("@tensorflow/tfjs")` in `tfjs/tf.ts`. It uses the CJS require in Node and a plain import in the browser bundle.

- [ ] **Step 1: Install pinned deps.** `cd web && npm install --save-exact @tensorflow/tfjs@4.22.0 @tensorflow/tfjs-backend-webgpu@4.22.0`.
- [ ] **Step 2: Write failing tests** (`tfEngine.test.ts`, TF.js `cpu` backend vs `createLegacyCpuEngine`). Use `MIXED_LAYERS` from `tests/helpers/pipeline.ts` (attention, mlp, conv ×2):
  - `solo: forward loss sum matches legacy within 1e-5` (relative).
  - `solo: every gradient matches legacy within 1e-5` (`readGradients` vs legacy `StageModel.gradients()`).
  - `solo: loss and weights after 3 Adam steps match legacy within 1e-4`.
  - `middle stage: backward(input, dOut) returns dInput and param grads matching legacy within 1e-5` (stage 1 of 3).
  - `writeGradientSlice across a tensor boundary lands in both tensors`.
  - `readState → writeStateSlice round-trips weights and Adam state exactly`.
  - `checksum has one entry per parameter tensor`.
- [ ] **Step 3: Run them and see them fail.** `npx vitest run tests/tfEngine.test.ts`.
- [ ] **Step 4: Implement.**
  - `tfLayers.ts` mirrors `layers.ts` in TF.js ops: pre-norm residual; attention with a causal mask (`-1e9` above the diagonal) and softmax over keys, scale `1/√hd`; conv = causal depthwise built from `kernel` shifted, zero-padded slices per sequence; mlp. Same parameter names (`l{i}.ln.g`, `l{i}.qkv.w`, …).
  - `tfStageEngine.ts`:
    - Backward from a received gradient: wrap `input` in a temporary trainable `tf.variable` and call `tf.variableGrads(() => tf.sum(tf.mul(stageForward(x), dOutConst)), [...params, x])`.
    - The last stage uses `lossSum × scale`.
    - Accumulate into persistent gradient variables. Adam per the Global Constraints formula.
    - The legacy adapter wraps today's `StageModel` + `CpuBackend` unchanged.
- [ ] **Step 5: Run tests.** `npx vitest run tests/tfEngine.test.ts`, then `make test && make lint`.
- [ ] **Checkpoint.**

### Task 3: Pipeline mode on the engine interface, and the worker on TF.js WebGPU

**Files:**
- Modify: `web/src/lib/train/stageRuntime.ts` (use `StageEngine`), `web/tests/helpers/pipeline.ts` (engine factory parameter), `web/tests/pipeline.test.ts`, `web/src/workers/train.worker.ts`, `web/src/lib/train/webgpuBackend.ts` (`requestGpu` raises limits), `web/tests/gpu-script.ts`
- Create: `web/src/lib/train/tfjs/tfWebgpu.ts`

**Interfaces:**
- Consumes: `StageEngine`, `createTfEngine`, `createLegacyCpuEngine` (Task 2).
- Produces:
  - `StageRuntime` constructor `RuntimeDeps.engine: StageEngine`, replacing `backend`.
  - `installTfWebgpu(device: GPUDevice): Promise<void>` in `tfWebgpu.ts`.
  - `requestGpu` returns a device with raised limits (Global Constraints).
  - `runPipeline(stages, cfg, makeEngine: (s: EngineSpec) => Promise<StageEngine> | StageEngine, opts)`.

- [ ] **Step 1: Write failing tests.**
  - Parametrise `pipeline.test.ts` over engines `["legacy-cpu", "tfjs-cpu"]`. Existing cases: solo trains; 2/3/4/5 stages match solo; intermediate routing; overlap and queue bound; wrong shape rejected.
  - New: `tfjs-cpu pipeline matches legacy-cpu solo within 1e-4`.
- [ ] **Step 2: Run and see them fail** (no `engine` dep yet).
- [ ] **Step 3: Implement.**
  - `StageRuntime` swaps every `backend`/`model` call for the engine equivalents. Scheduling, validation and accounting are unchanged. `runFused` reads `lossSum`.
  - The worker: after `requestGpu`, call `installTfWebgpu(device)`. `prepare` builds `createTfEngine(..., "webgpu")`. Weights use `weights()`.
  - `gpu-script.ts`: TF.js WebGPU solo and 2/3/5-stage pipelines vs legacy CPU solo (same thresholds: loss 1e-3, weight 2e-3), plus `tfjs webgpu trains a 1024x4096 mlp weight (no dispatch ceiling)`, which checks one step's loss is finite.
- [ ] **Step 4: Run.** `make test && make lint`. Then `make smoke N=2` with the web and server running (README local setup): the pipeline browser run still passes.
- [ ] **Checkpoint.**

### Task 4: Data-parallel pure parts: allocation, chunking, streamed sum, checksum compare

**Files:**
- Create: `web/src/lib/train/data/allocation.ts`, `web/src/lib/train/data/chunkedSum.ts`, `web/src/lib/train/data/checksum.ts`
- Test: `web/tests/dataParts.test.ts`

**Interfaces:**
- Produces:
  ```ts
  // allocation.ts
  export function allocateMicrobatches(M: number, msPerMb: number[]): Array<[start: number, end: number]>;
  // chunkedSum.ts
  export function chunkBounds(totalValues: number, maxChunkValues: number): Array<{ chunk: number; offset: number; length: number }>;
  export class ChunkedSum {
    constructor(totalValues: number, replicas: number, maxChunkValues: number);
    add(replica: number, chunk: number, data: Float32Array): Array<{ offset: number; sum: Float32Array }>; // returns chunks completed by this add
    get done(): boolean;
  }
  // checksum.ts
  export function checksumsAgree(a: Float32Array, b: Float32Array, rel = 1e-4): boolean;
  export function firstDisagreeing(all: Float32Array[]): number | null; // replica index vs replica 0
  ```
- Allocation algorithm (spec §5): weights `w_r = 1/ms_r` (`ms_r ≤ 0` or not finite → treat as the mean of the valid values, or 1 if none are valid). Ideal `M·w_r/Σw`. Each replica gets ≥ 1. Distribute the remainder by largest fractional part, ties to the lower index. Ranges are contiguous in replica order.
- `ChunkedSum.add` sums chunk i **in replica order 0..R-1** only once all R are present (buffer the earlier arrivals). This is what makes the result order-independent.

- [ ] **Step 1: Write failing tests.**
  - `allocate even when timings equal` (M = 7, R = 3 → `[[0,3],[3,5],[5,7]]`).
  - `faster replica gets more` (ms `[10, 30]`, M = 8 → `[[0,6],[6,8]]`).
  - `every replica gets at least one` (ms `[1, 1000]`, M = 2).
  - `deterministic for identical inputs`.
  - `non-finite timing falls back to mean`.
  - `chunkBounds covers total exactly`.
  - `ChunkedSum: out-of-order arrival gives the bit-identical sum` (fuzz 50 random arrival orders; compare `Float32Array` bytes to a reference summed in replica order).
  - `ChunkedSum releases peer buffers after a chunk completes` (internal buffer count back to 0).
  - `checksumsAgree tolerance edge`.
- [ ] **Step 2: Run and see them fail.**
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run.** `npx vitest run tests/dataParts.test.ts`.
- [ ] **Checkpoint.**

### Task 5: Exchange frames (TS and Python)

**Files:**
- Modify: `web/src/lib/protocol/frames.ts`, `server/app/protocol.py`
- Test: `web/tests/frames.test.ts` (new), `server/tests/test_protocol.py` (new)

**Interfaces:**
- Produces (TS):
  ```ts
  export type ExchangeType = "param_grad" | "weights_sync" | "checksum";
  export interface ExchangeHeader {
    runId: string; step: number; type: ExchangeType; msgId: string; dtype: "f32";
    srcStage: number; dstStage: number;            // -1 = relay fan-out
    relayTo?: number[];
    chunk: number; chunks: number; offset: number; totalValues: number;
    msPerMb?: number; lossSum?: number; checksum?: number[];
  }
  export function makeExchangeMsgId(runId: string, step: number, type: ExchangeType, src: number, chunk: number): string; // `${runId}:${step}:${p|w|c}:${src}:${chunk}`
  export function encodeExchange(h: ExchangeHeader, payload: Float32Array): ArrayBuffer;   // same envelope as encodeFrame
  export function isExchangeHeader(h: { type: string }): h is ExchangeHeader;
  export function validateExchangeHeader(h: ExchangeHeader, payloadLen: number, ctx: { runId: string; replicas: number; paramCount: number; maxChunkValues: number }): string | null;
  ```
  `totalValues` must equal `paramCount` (param_grad), `3 × paramCount` (weights_sync), or the number of parameter tensors (checksum). `offset + payloadLen ≤ totalValues`; `chunk < chunks`; replica indices are in range; `relayTo` contains neither the sender nor duplicates.
- Produces (Python): `validate_exchange_frame(data, *, run_id, replicas, steps, param_count, tensor_count, sender_replica) -> ExchangeHeader` (a frozen dataclass mirroring the TS fields) and `MSG_ID_EXCHANGE` regex. `validate_tensor_frame` is unchanged.

- [ ] **Step 1: Write failing tests.** For each language:
  - accepts a valid `param_grad` relay frame;
  - rejects `totalValues` ≠ paramCount;
  - rejects overflowing `offset`;
  - rejects a spoofed `srcStage`;
  - rejects `relayTo` containing the sender;
  - rejects an unknown type;
  - rejects `msgId` mismatch;
  - checksum frame size = tensor count.
- [ ] **Step 2: Run and see them fail.**
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run.** `make test && make lint`.
- [ ] **Checkpoint.**

### Task 6: DataParallelRuntime

**Files:**
- Create: `web/src/lib/train/data/dataParallelRuntime.ts` (schedule + step loop), `web/src/lib/train/data/exchange.ts` (send/receive streaming, resync, final round)
- Create: `web/tests/helpers/dataParallel.ts` (in-memory harness with jitter, route table, and forced drift)
- Test: `web/tests/dataParallel.test.ts`

**Interfaces:**
- Consumes: `StageEngine` (Task 2); allocation, `ChunkedSum`, checksum (Task 4); `ExchangeHeader`, `encodeExchange`, `validateExchangeHeader` (Task 5).
- Produces:
  ```ts
  export interface DataRunInfo { runId: string; config: RunConfig; replica: number; replicas: number }
  export interface DataDeps {
    engine: StageEngine;
    send(h: ExchangeHeader, payload: Float32Array): void;  // transport adds routing from the route table
    route(peer: number): "direct" | "relay";
    maxChunkValues(route: "direct" | "relay"): number;
    emit: EmitFn; now(): number;
    onStep(stats: StepStats & { syncMs: number; resyncs: number }): void;
    onFinished(finalChecksum: Float32Array): void;
    onError(err: Error): void;
  }
  export class DataParallelRuntime {
    constructor(deps: DataDeps, info: DataRunInfo);
    probe(): Promise<number>;                        // fit probe: one fwd+bwd microbatch, returns ms/microbatch; grads zeroed
    start(initialMsPerMb: number[]): void;           // from `go`
    receive(h: ExchangeHeader, payload: Float32Array): void;
    stop(reason: string): void;
  }
  ```
- Behaviour, all per spec §4-§7:
  - Step loop.
  - Streamed send: `readGradients` → `chunkBounds`. Relay-routed peers get one frame with `dstStage: -1` and `relayTo`; each direct peer gets its own frame. The first chunk carries `msPerMb`, `lossSum`, and `checksum` on steps where `step % 20 === 19`.
  - Streamed `ChunkedSum` → `writeGradientSlice` → `optimizerUpdate`.
  - Global loss on replica 0.
  - One-step-ahead queue bound (frames for `step > current + 1` → `onError`).
  - Resync when `firstDisagreeing` ≠ null: replica 0 streams `readState`; the others `writeStateSlice`.
  - Final checksum round with one resync retry, then `divergence`.

- [ ] **Step 1: Write failing tests** (TF.js `cpu` engine, `MIXED_LAYERS` config, `microbatches: 6`, `steps: 3`):
  - `R = 2,3,4,5: loss and every weight match R = 1 within 1e-4`.
  - `all replicas hold bit-identical weights after every step`.
  - `uneven timings change allocation but not the result` (inject `now()` so replica 1 is 3× slower).
  - `mixed routes (0↔1 direct, others relay) match R = 1`.
  - `early next-step gradient from a fast peer is queued, not rejected`.
  - `frame two steps ahead fails the run`.
  - `forced drift on replica 2 triggers one resync and the run completes with matching final checksums` (harness perturbs one weight after step 1 and sets `CHECKSUM_INTERVAL` to 2 through an exported test hook).
  - `drift that survives resync fails with divergence` (harness re-perturbs after resync).
  - `peer channel close rejects pending step` (harness calls `stop("peer 1 disconnected")` on the others; no pending promise is left).
  - `probe returns a positive ms and leaves gradients zero`.
- [ ] **Step 2: Run and see them fail.**
- [ ] **Step 3: Implement.** Keep `dataParallelRuntime.ts` ≤ 300 lines by putting streaming, resync and the final round in `exchange.ts`.
- [ ] **Step 4: Run.** `npx vitest run tests/dataParallel.test.ts`, then `make test && make lint`.
- [ ] **Checkpoint.**

### Task 7: Coordinator data mode: planning, routes, completion, benchmark

**Files:**
- Modify: `server/app/room.py` (split it: move run lifecycle into `server/app/runs.py` if `room.py` passes 500 lines), `server/app/planner.py`, `server/app/benchmark.py`
- Test: `server/tests/test_data_mode.py` (new; reuse `Client`/`frame` helpers by moving them to `server/tests/conftest.py`)

**Interfaces:**
- Produces:
  - `planner.py`: `ReplicaAssignment(replica: int, device_id: str)` with `to_wire() -> {"replica", "deviceId"}`, and `plan_replicas(device_ids, microbatches) -> list[ReplicaAssignment]`. It raises `ValueError("data mode needs at least one microbatch per device")`.
  - `plan` message (data mode): `{t: "plan", runId, config, mode: "data", replica, replicas, devices: [deviceId…]}`.
  - `stage_ready` (data mode, from the client): `{t: "stage_ready", runId, msPerMb: float, routes: {"<peer>": "direct" | "relay"}}`.
  - `go` (data mode): `{t: "go", runId, msPerMb: [float by replica], routes: [[a, b, "direct" | "relay"], …]}`. A pair is direct only if both ends said direct.
  - `progress` (client): `{t: "progress", runId, step}` → updates `last_progress`.
  - `finished` (data mode): `{t: "finished", runId, checksum: [float…]}`. Complete only if all agree with replica 0 within rel 1e-4; otherwise `fail_run(r, "divergence", …)`.
  - `summarize_run` for `record["mode"] == "data"`:
    - step time and throughput from replica 0;
    - `limitingStage` = the replica with max `computeMs`;
    - `totalBytesPerStep` = Σ `bytesSent`;
    - extra keys `mode`, `meanSyncMs`, `resyncs`, `routes`.
  - `ActiveRun.mode`, `routes: dict[tuple[int, int], str]`, `param_count`, `tensor_count`.
  - Stall timeout per spec in data mode.

- [ ] **Step 1: Write failing tests:**
  - `test_data_plan_message_and_replica_order`;
  - `test_data_mode_rejects_fewer_microbatches_than_devices`;
  - `test_route_reconciliation_direct_only_if_both_agree`;
  - `test_go_carries_probe_timings`;
  - `test_progress_prevents_stall_and_silence_fails_with_scaled_timeout` (monkeypatch the timeout constant);
  - `test_finished_checksums_match_completes_run`;
  - `test_finished_checksum_mismatch_fails_divergence`;
  - `test_data_mode_benchmark_summary`;
  - `test_pipeline_frames_rejected_in_data_mode_and_vice_versa`;
  - `test_disconnect_mid_exchange_fails_run` (Review Focus 1: a replica closes after sending half its chunks → `run_failed` names it).
- [ ] **Step 2: Run and see them fail.**
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run.** `make test && make lint`.
- [ ] **Checkpoint.**

### Task 7b: Coordinator relay with backpressure, and WebRTC signalling

**Files:**
- Modify: `server/app/main.py:129-184` (receive loop awaits `room.handle_binary`), `server/app/room.py` (`handle_binary` → `async`; per-participant `drained: asyncio.Event`), `server/.env.example` (`DATA_OUTBOX_BYTES`)
- Test: `server/tests/test_relay.py` (new)

**Interfaces:**
- Produces:
  - `async def handle_binary(self, p: Participant, data: bytes) -> None`.
    - Data-mode exchange frames are validated (Task 5). Each target in `relayTo` must be relay-routed to the sender in `run.routes`; otherwise `protocol_violation`.
    - Before enqueueing to a target over `DATA_OUTBOX_BYTES`, the coordinator `await`s that target's `drained` event (set in `Participant.sent` when `queued_bytes` ≤ bound). The pipeline path keeps fail-fast.
  - `_on_rtc_signal(p, msg)`: forwards `{t: "rtc_signal", from: senderReplica, kind, payload}` to the run member with `replica == msg["to"]`. `kind` must be one of `offer|answer|candidate`, and `payload` a string ≤ 65 536 chars. Otherwise an `error` goes to the sender. Never logged.

- [ ] **Step 1: Write failing tests:**
  - `test_relay_fans_out_only_to_relay_to`;
  - `test_relay_to_direct_routed_peer_is_violation`;
  - `test_slow_reader_pauses_sender` (Review Focus 3): fill a participant's outbox past the bound without draining, send another frame, assert the `handle_binary` task is pending (not failed) and that `queued_bytes` never exceeds bound + one chunk; then drain and assert it completes;
  - `test_rtc_signal_forwarded_only_within_run`;
  - `test_rtc_signal_rejects_oversized_payload`;
  - `test_rtc_signal_never_logged` (export the combined log and grep for the payload).
- [ ] **Step 2: Run and see them fail.**
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run.** `make test && make lint`.
- [ ] **Checkpoint.**

### Task 8: Fit probe in the worker, and the does_not_fit path

**Files:**
- Modify: `web/src/workers/train.worker.ts`, `web/src/lib/train/workerProtocol.ts`, `web/src/lib/room/roomClient.ts` (`runError` with `code`), `server/app/room.py` (`_on_gpu_error` uses `code`)
- Create: `web/src/lib/train/fitProbe.ts`
- Test: `web/tests/fitProbe.test.ts`, `server/tests/test_data_mode.py::test_does_not_fit_fails_before_start`

**Interfaces:**
- Produces:
  - `estimateBytes(config: RunConfig, spec: StageSpec): number`: `16 × params + activation estimate` (activation estimate = `microbatchSize × seqLen × (dModel × 6 + maxHidden) × 4 × layersInStage`; for display only).
  - `classifyProbeError(err: unknown, sawGpuOom: boolean): "does_not_fit" | "gpu_error"`: an OOM-like message (`/out of memory|OOM|allocation|exceeds/i`), a GPU device lost during the probe, or an uncaptured `GPUOutOfMemoryError` → `does_not_fit`.
  - `ToWorker.prepare` gains `mode: Parallelism`, `replica?`, `replicas?`. `FromWorker.stageReady` gains `msPerMb`. `FromWorker.runError` gains `code?: "does_not_fit" | "gpu_error"`.
  - Pipeline stages probe with a zero input of the right shape and a zero `dOut`, then zero the gradients.
  - Message text: `model (N params, ~X GB needed on this device) does not fit on <device description>`.

- [ ] **Step 1: Write failing tests:**
  - `estimateBytes grows linearly with params`;
  - `classifyProbeError maps OOM and device-lost to does_not_fit`;
  - server: `gpu_error` with `code: "does_not_fit"` during `starting` → `run_failed` with that code naming the device, and the other participants stay `ready` (Review Focus 2).
- [ ] **Step 2: Run and see them fail.**
- [ ] **Step 3: Implement.** The worker runs the probe inside `prepare`, before posting `stageReady`. During the probe it watches `uncapturederror` for `GPUOutOfMemoryError` and `device.lost`.
- [ ] **Step 4: Run.** `make test && make lint`.
- [ ] **Checkpoint.**

### Task 9: Browser data-mode transport: WebRTC with relay fallback

**Files:**
- Create: `web/src/lib/room/peerLinks.ts` (RTCPeerConnection per peer, signalling, timeouts, data channels), `web/src/lib/room/frameRouter.ts` (pure: decides ws vs channel per outgoing frame; validates incoming direct frames)
- Modify: `web/src/lib/room/roomClient.ts` (wire up the data mode; stays thin, delegating to the two new files), `web/src/lib/room/types.ts` (data `PlanMessage`, `GoMessage`), `web/src/workers/train.worker.ts` (create `DataParallelRuntime` for data mode; `FromWorker.frame` gains `to: number | "relay"`), `web/.env.example` (`NEXT_PUBLIC_STUN_URLS=stun:stun.l.google.com:19302`)
- Test: `web/tests/frameRouter.test.ts`

**Interfaces:**
- Produces:
  ```ts
  // peerLinks.ts
  export class PeerLinks {
    constructor(opts: { me: number; peers: number[]; iceServers: RTCIceServer[]; sendSignal(to: number, kind: "offer" | "answer" | "candidate", payload: string): void; onFrame(from: number, buf: ArrayBuffer): void; onClose(peer: number): void; timeoutMs: number; disabled: boolean });
    connect(): Promise<Record<number, "direct" | "relay">>;   // resolves by timeoutMs
    handleSignal(from: number, kind: string, payload: string): Promise<void>;
    applyRoutes(routes: Record<number, "direct" | "relay">): void; // closes unused channels
    send(peer: number, buf: ArrayBuffer): Promise<void>;          // waits on bufferedAmountLowThreshold
    maxMessageSize(peer: number): number;
    close(): void;
  }
  // frameRouter.ts
  export function iceServersFromEnv(raw: string | undefined): RTCIceServer[];
  export function routeTable(pairs: Array<[number, number, "direct" | "relay"]>, me: number): Record<number, "direct" | "relay">;
  export function acceptDirectFrame(buf: ArrayBuffer, from: number, ctx: { runId: string; replicas: number; paramCount: number; maxChunkValues: number }): { ok: true; header: ExchangeHeader; payload: Float32Array } | { ok: false; error: string };
  ```
  - `disabled` is true when the page URL has `?rtc=off` (test hook for forced relay, documented in README) or `NEXT_PUBLIC_STUN_URLS` is unset and the page is not on localhost.
  - The lower replica index offers. One ordered, reliable channel per pair.
  - `roomClient` flow (data mode):
    1. `plan` → start the worker probe and `PeerLinks.connect()` in parallel.
    2. Send `stage_ready` with `msPerMb` + routes.
    3. `go` → `applyRoutes` + forward the timings to the worker.
    4. Worker frames route to `ws.send` (relay) or `PeerLinks.send` (direct).
    5. `onFrame` → `acceptDirectFrame` → worker.
    6. `onClose(peer)` during a run → `gpu_error` with `"replica <peer> connection closed"`.
    7. After each step, send `progress`.

- [ ] **Step 1: Write failing tests:**
  - `routeTable picks my pairs`;
  - `acceptDirectFrame rejects sender mismatch`;
  - `iceServersFromEnv parses a comma list and the empty string`.
- [ ] **Step 2: Run and see them fail.**
- [ ] **Step 3: Implement.** `roomClient.ts` must stay ≤ 400 lines. Move the existing worker message handling into `web/src/lib/room/workerBridge.ts` if it grows past that.
- [ ] **Step 4: Run.** `make test && make lint`.
- [ ] **Checkpoint.**

### Task 10: UI: mode, network cost, routes, downloads for every replica

**Files:**
- Modify: `web/src/components/RoomView.tsx`, `web/src/components/Benchmark.tsx`, `web/src/components/ModelHelpDialog.tsx`, `web/src/components/download.ts`, `web/src/lib/train/weightsFile.ts`, `web/tests/weightsFile.test.ts`
- Create: `web/src/components/ModePicker.tsx`

**Interfaces:**
- Produces:
  - `buildWeightsParts(runId, config, spec, weights) -> { fileName: string; parts: ArrayBuffer[] }`, replacing `buildWeightsFile`. The header is the first part, then one part per tensor. `encodeSafetensors` stays for tests.
  - `downloadParts(fileName, parts)` uses `new Blob(parts)`.
  - `ModePicker({ value, onChange, paramCount, devices })` shows the two options, "Split by layers (pipeline)" and "Split by data (data parallel)", plus the line `Gradient exchange: <MB> MB per step ≈ <s> s at 5 MB/s upload` in data mode.
  - The data-mode stage panel shows each device as `replica r: whole model, microbatches a–b (last step)` and each pair's route.
  - The Benchmark table adds the columns Mode, Route, Sync ms and Resyncs.
- Tests:
  - `weightsFile.test.ts`: `parts concatenated equal encodeSafetensors bytes`.
  - Existing smoke assertions on downloads keep passing for pipeline.

- [ ] **Step 1: Write the failing weightsFile test.**
- [ ] **Step 2: Implement** the parts builder, then the UI. In data mode the mode picker writes `parallelism` into the config before `setConfig`. Every replica shows Download, labelled `Download full model (same on every device)`.
- [ ] **Step 3: Run.** `make test && make lint`, then `make build`.
- [ ] **Checkpoint.**

### Task 11: Browser smoke for data mode, docs, final verification

**Files:**
- Modify: `web/e2e/smoke.ts` (scenarios `data`, `data-relay`, `data-disconnect`, `big`), `docs/DESIGN.md`, `README.md`, `docs/TESTING.md`, `Makefile` (`smoke` passes `SCENARIO`)

- [ ] **Step 1: Add the smoke scenarios.**
  - `data`: 2 devices on loopback, so direct routes are expected. Assert:
    - the route shown is `direct`;
    - state Complete;
    - the loss falls;
    - both devices offer Download, and the two files are byte-identical.
  - `data-relay`: same, with `?rtc=off` on every page; assert the route is `relay`.
  - `data-disconnect`: 3 devices, close one mid-run; every page says `failing replica`.
  - `big`: data mode, 2 devices, dModel 1024, 8 × mlp hidden 4096 (≈ 67M params), 2 steps. It completes, proving there is no cap and no dispatch ceiling.
- [ ] **Step 2: Run each.** `make smoke N=2 SCENARIO=data` (and the others), with server and web running. Record PASS/FAIL.
- [ ] **Step 3: Docs.**
  - `DESIGN.md`: ADRs 12-17 per spec "Docs (same change)", each with Context / Decision / Alternatives / Consequences, plus the spike numbers.
  - `README.md`: the mode selector, when each mode is faster, the network-bound warning, `NEXT_PUBLIC_STUN_URLS`, `DATA_OUTBOX_BYTES` and `?rtc=off`.
  - `TESTING.md`: new rows with the exact results from Step 2 and this task's test counts. "Separate physical devices" stays **not tested**.
- [ ] **Step 4: Final verification.** `make test && make lint && make build` all pass, plus `tsx tests/gpu-script.ts` PASS lines. Report the counts.
- [ ] **Checkpoint.**

## Spec coverage

| Spec section | Task |
|---|---|
| §1 config, limits, mode, microbatch caps, boundary limit | 1 |
| §2 TF.js engine, Adam, pins, worker device ownership | 2, 3 |
| §2b pipeline on TF.js | 3 |
| §3 fit probe | 8 (data-mode probe API in 6) |
| §4 planning / replica order | 7 |
| §5 load balancing | 4, 6, 7 (`go` timings) |
| §6 streamed step | 4, 6 |
| §7 drift, resync, final round | 4, 6, 7 (`finished`) |
| §8 frames, `plan` shape | 5, 7 |
| §9 relay backpressure | 7b |
| §10 WebRTC, signalling, route reconciliation, progress | 7, 7b, 9 |
| §11 worker/runtime, step stats | 6, 9 |
| §12 weights, completion, benchmark | 7, 10 |
| §13 failures | 6, 7, 8, 9 |
| Verification contract | 2, 3, 4, 5, 6, 7, 7b, 11 |
| Docs | 11 |
