# What was tested, and where

## Automated (all pass at time of writing)
| Suite | Command | Covers |
|---|---|---|
| Web unit/integration (153 tests, 18 files) | `cd web && npx vitest run` | frame codec, finite-difference gradient check, solo vs 2/3/4/5-stage equivalence on both engines (reference CPU and TF.js CPU), TF.js engine vs reference (loss/gradients 1e-5, 3 Adam steps 1e-4), data-parallel R=2..5 vs R=1 (1e-4) with bit-identical replicas, uneven allocation, mixed direct/relay routes, early next-step frames, drift resync, divergence, peer leaving, fit probe (incl. optimizer rehearsal and GPU error collection), NaN divergence named as `diverged`, bf16 rounding (nearest even, tiny values kept, NaN) and bf16 frames at 2 bytes/value, bf16 runs with bit-identical replicas and half the bytes, swap-every-K (exchanges only on every K-th and the last step, identical weights, loss falls, equals plain training solo), exchange cost estimate, rejected frames attributed to the sender, serial worker queue, exchange-frame validation, chunked order-independent summation, mode-aware limits, intermediate-stage routing, bounded queues, IndexedDB persistence/filter/JSONL export, secret/tensor stripping, clock offset, timeline arrows |
| GPU parity | `cd web && npx tsx tests/gpu-script.ts` | TF.js WebGPU on a real GPU (Dawn/Metal in Node): solo and 2/3/5-stage pipelines vs the CPU reference solo (max diff ~1.2e-7), plus a 1024x4096 weight (beyond the old WGSL dispatch ceiling), and pooled GPU buffers released between runs. Runs under tsx because Dawn segfaults inside vitest workers |
| Coordinator (83) | `cd server && uv run pytest` | data mode: replica planning, `microbatches < devices` rejected, route reconciliation, progress-based stall with scaled timeout, checksum-verified completion and `divergence`, data-mode benchmark summary, mode/frame mismatches, relay fan-out only to relay-routed peers, backpressure (slow reader pauses the sender, released on run end), weights_sync only from replica 0, `rtc_signal` scoped to the run and never logged, `peer_lost`, invalid frames blame the sender over either route, stalls over direct links name no device, `gradientPrecision`/`syncEvery` limits and defaults, per-frame dtype (bf16 only on gradient frames of a bf16 run), bf16 frames relayed, benchmark `exchange` label, `diverged` blames no device, `does_not_fit`, limits files identical, mode-specific limits; and, as before: | planner, sixth-participant rejection, wrong secret, 3-stage relay, spoofed source stage, shape/in-flight validation, disconnect + GPU error + Stop attribution, fresh run after failure, combined log export + telemetry opt-in + secret exclusion, benchmark summary |
| Browser smoke | `cd web && npx tsx e2e/smoke.ts <1-5> [disconnect\|sweep]` | the real stack: WebGPU workers in Chromium, real WebSocket relay, UI flows |

## Data-parallel mode (2026-12-03, one Apple M-series Mac, Chromium contexts, coordinator on localhost)
| Scenario (`make smoke N=... SCENARIO=...`) | Result |
|---|---|
| `N=2 data` (direct WebRTC over loopback) | pass: complete, routes `0-1:direct`, 4751 tokens/s, loss 3.35→2.92 (same as the pipeline run with the same seed), sync 25 ms/step, both downloads byte-identical, no ICE candidates in logs |
| `N=2 data-relay` (`?rtc=off`) | pass: routes `0-1:relay`, 4894 tokens/s, same loss, identical downloads |
| `N=3 data-disconnect` | pass: closing one tab mid-run shows "failing replica 2" on the host |
| `N=2 big` (~67M parameters) | pass: completes with no cap, 257 MB identical downloads; **gradient exchange took 26.4 s per step over loopback WebRTC (~10 MB/s with 64 KB messages)**, so this size is network-bound even on one machine |
| Pipeline `N=2` on the TF.js engine | pass (25/25 checks), 2510 tokens/s |
| `N=2 data`, bf16 gradients (default since 2026-12-05) | pass: routes `0-1:direct`, 6089 tokens/s, sync 17 ms/step, loss 3.35→2.92, identical downloads |
| `N=2 big`, bf16 gradients | pass: **sync 14.0 s per step (was 26.4 s with f32)**, 4 tokens/s (was 2), same loss curve as f32 (3.73→6.70: 2 steps of a deep MLP-only stress model, not a training-quality test), 257 MB identical downloads |

Not tested for data mode: `syncEvery > 1` in a real browser (unit-tested only), separate physical devices, devices on different networks (STUN/NAT), GPUs other
than Apple's, the benchmark sweep in data mode, a real out-of-memory on the fit probe (the classification is
unit-tested; the browser path is not), drift between different GPU vendors (resync is tested with injected drift).

## Configurations exercised
| Configuration | Physical separate devices | Local multi-client |
|---|---|---|
| Solo (1) | n/a | pass |
| 2, 3, 4, 5 stages | **not tested** | pass (N isolated Chromium contexts, one machine, one Apple M-series GPU shared by all workers, coordinator and web on localhost) |
| Sixth participant rejected | **not tested** | pass |
| Disconnect mid-run -> failing stage named -> fresh run with remainder | **not tested** | pass (3 devices; 1 of ~6 runs timed out once on a UI wait, cause not investigated) |
| Benchmark sweep 1..5 | **not tested** | pass |

**Not tested at all:** Vercel deployment, HTTPS/WSS, any GPU other than Apple Metal, Firefox/Safari,
real network latency, throttled background tabs, mid-run `device.lost` on real hardware (the code path
exists and the coordinator side is tested, the browser trigger is not).

## Benchmark result (local only; do not read as a speed-up claim)
All stages shared one GPU and a loopback network, so pipelining *cannot* win here; it measures overhead.

| Devices | Tokens/s | vs solo | Step ms | Bytes/step | Limiting stage |
|---|---|---|---|---|---|
| 1 (solo) | 5697 | 1.00x | 180 | 0 | 0 |
| 2 | 5411 | 0.95x | 189 | 1 MB | 0 |
| 3 | 4905 | 0.86x | 209 | 2 MB | 1 |
| 4 | 4052 | 0.71x | 253 | 3 MB | 1 |
| 5 | 3973 | 0.70x | 258 | 4 MB | 0 |

Measured with the old built-in corpus (since removed; runs now use the host's text, so absolute loss differs). Loss was 3.44 -> 2.97 in every configuration (8 steps), matching solo. Real multi-machine results need
the smoke test below.

## Layer kinds (attention, mlp, conv)
- Finite-difference gradcheck runs on a model containing all three kinds.
- Solo vs 2/3/4/5-stage equivalence (CPU, jittered transport) and CPU-vs-GPU parity (about 5e-7) both use a
  mixed six-layer model, so every kind is exercised on both sides of stage boundaries.
- `conv` has hand-computed value, causality and no-leak-across-batch tests.
- Browser smoke (1, 2, 5 devices and a 3-device disconnect) uploads a mixed attention+mlp+conv model.
- Not tested: models near the 4M-parameter cap on a real low-memory GPU, and any separate physical devices.
