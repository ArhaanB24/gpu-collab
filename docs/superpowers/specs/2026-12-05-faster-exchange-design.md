# Faster gradient exchange: 16-bit gradients and swap every K steps

Status: approved in conversation 2026-12-05. Extends the data-parallel design (2026-12-03, rev 3).

## Why
In data mode, every step each device sends its whole gradient (4 bytes per parameter) to every other
device. Big models and devices far apart spend most of each step on that exchange. The user asked for
three speed-ups: larger WebRTC messages, 16-bit gradients, and swapping every few steps.

## Finding that changed the plan: message size does not matter
Measured in headless Chromium on the development Mac, 2026-12-05 (128–256 MB per test):

| Test | Throughput |
|---|---|
| one data channel, 16 KB / 64 KB / 256 KB messages | 24.1 / 24.8 / 24.6 MB/s |
| 4 channels on one connection, or 4 connections | 24.5 / 23.3 MB/s total |
| sender and receiver in separate browser processes, 64 KB | 19.0 MB/s |

Chromium's data channels top out at about 20–24 MB/s regardless of message size or parallelism, and
`maxMessageSize` is 256 KB. The app's measured ~10 MB/s per direction while both directions run at once
is already close to that ceiling. **Larger messages are dropped from scope**: the lever is sending fewer
bytes.

## Decisions
1. **16-bit gradients, on by default in data mode** (`training.gradientPrecision`: `"bf16"` default, or
   `"f32"`).
   - bfloat16, not float16. Gradients here are often around 1e-8; float16 flushes those to zero, while
     bfloat16 keeps the float32 exponent range and drops mantissa bits only.
   - Each device rounds its own gradient chunk to bfloat16 (round to nearest even) and adds the
     rounded values to its own sum. Every device therefore sums identical values in the same order and
     weights stay bit-identical across devices. Results differ slightly from a single device.
   - Rounding only happens when there are two or more devices: with one device nothing is sent, and
     solo runs stay exact.
   - Only gradient frames use bfloat16. Resyncs, weight averaging and checksums stay float32.
2. **Swap every K steps, default K = 1** (`training.syncEvery`: 1–16). With K > 1:
   - Each device trains its share of every step's batch (the same microbatch split as K = 1) and
     applies Adam to its own gradient. Adam's update is nearly independent of gradient scale, so the
     local gradient isn't rescaled.
   - On every K-th step, and always on the last step, devices exchange their **weights** (float32)
     through the same chunked, fixed-order sum used for gradients, then divide by the number of
     devices. Every device ends a swap step with bit-identical weights.
   - Adam's moments stay per device. Averaging them too would triple the traffic.
   - Weights are sent as float32. Rounding them to bfloat16 would lose small updates; sending 16-bit
     deltas from the last swap is a follow-up.
   - Periodic drift checksums run only when K = 1, because weights legitimately differ between swaps.
     The final checksum round still runs and must agree.
   - Loss on non-swap steps is the reporting device's own share.
   - Off by default because it changes how training behaves: a larger K can train noticeably worse.
3. **Defaults when `model.json` omits the keys:** `"bf16"` and `1`. Pipeline mode ignores
   `gradientPrecision` and requires `syncEvery` to be 1.
4. **UI:** the mode picker shows a "16-bit gradients" checkbox (checked) and "swap every K steps" (1, 2,
   4, 8, 16). The network-cost line reflects both. A hint suggests a larger K when the benchmark's
   Sync ms is larger than its compute time.
5. **Coordinator:** it validates `dtype` per frame. `param_grad` uses `"bf16"` when the run is bf16
   with K = 1; every other frame is `"f32"`. Payload bytes per value follow the dtype.

## Bytes per step per device (P parameters, R devices, direct links)

| Setting | Sent per step |
|---|---|
| f32, K = 1 (before) | 4P × (R − 1) |
| bf16, K = 1 (new default) | 2P × (R − 1) |
| f32 weights, K = 4 | P × (R − 1) on average |

## Out of scope / follow-ups
- 16-bit weight deltas for K > 1.
- Higher WebRTC throughput (would need a different transport, for example WebTransport via a server).
