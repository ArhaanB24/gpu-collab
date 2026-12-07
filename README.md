# GPU Collab

Train one neural network on several computers' GPUs at once, from a web browser. Nothing to install
on the participating machines: open a link, click **Enable my GPU**, and the browser trains its share
using WebGPU.

Up to five devices join a room. The host uploads a model definition and some training text, then picks
how the devices share the work:

| Mode | What each device does | Use it when |
|---|---|---|
| **Split by data** (data parallel) | Holds the whole model and trains on part of every batch. Devices swap gradients after each step, so every copy stays identical. | You want training to go **faster** and the model fits on each device. |
| **Split by layers** (pipeline) | Holds a slice of the layers and passes activations to the next device. | The model is **too big** for one device. It is not faster than one device. |

Either way, the result is the same model one device would have trained with the same settings, and
you download it as a `.safetensors` file.

> **Status: experimental.** It works end to end in Chrome, and the test suite checks that both modes
> train exactly what a single device would. But it has so far only been measured with several browsers
> on **one** computer, never on separate machines. See [What has been measured](#what-has-been-measured)
> before expecting a speed-up.

## Contents

- [Quick start (one computer)](#quick-start-one-computer)
- [Try it with two computers on one network](#try-it-with-two-computers-on-one-network)
- [Defining a model](#defining-a-model)
- [Will it be faster than one computer?](#will-it-be-faster-than-one-computer)
- [What has been measured](#what-has-been-measured)
- [How it works](#how-it-works)
- [Getting the trained model](#getting-the-trained-model)
- [Deploying](#deploying)
- [Privacy and security](#privacy-and-security)
- [Development](#development)
- [Contributing](#contributing)
- [License](#license)

## Quick start (one computer)

You need:
- Node.js 20.9 or newer
- Python 3.12 or newer
- [uv](https://docs.astral.sh/uv/)
- Chrome or Edge 113 or newer (for WebGPU)

```bash
make install
cd server && uv run uvicorn app.main:app --port 8000        # terminal 1: coordinator
cd web && cp .env.example .env.local && npm run dev          # terminal 2: web app
```

1. Open http://localhost:3000 and click **Create room as host**, then **Enable my GPU**.
2. Open the join link in a second browser profile. Each participant needs its own browser storage, so a
   second tab in the same profile won't work. Click **Join room** and **Enable my GPU** there too.
3. As host, choose a model preset, paste JSON, or upload a `model.json`. Add a plain-text training file (see [Defining a model](#defining-a-model)),
   choose a mode, and click **Start training**.

There is no built-in model or dataset; you bring both.

## Try it with two computers on one network

The coordinator and web app run on one computer (call it A). The other computers open the site over
your local network.

1. Find A's local IP address, for example `192.168.1.20`. On macOS, run `ipconfig getifaddr en0`.
2. On A, build the web app pointed at that address and start both servers on all interfaces:

   ```bash
   cd web && NEXT_PUBLIC_API_URL=http://192.168.1.20:8000 npx next build && npx next start -H 0.0.0.0 -p 3000
   cd server && ALLOWED_ORIGINS=http://192.168.1.20:3000 uv run uvicorn app.main:app --host 0.0.0.0 --port 8000
   ```

   Use the production build (`next build` and `next start`). The dev server blocks requests from other machines.
3. **On every computer, allow WebGPU on this address.** Browsers only enable WebGPU on secure pages, and
   a plain `http://` address on your network doesn't count. In Chrome:
   - open `chrome://flags/#unsafely-treat-insecure-origin-as-secure`
   - enter `http://192.168.1.20:3000`
   - set it to **Enabled** and relaunch Chrome.
4. On A, open `http://192.168.1.20:3000` (the IP, not `localhost`, so the join link works for others)
   and create a room. Open the join link on the other computers.
5. For a fair comparison, first train the model with only one device in the room. Then train it again
   with every device using **Split by data**. The **Benchmark** panel shows both runs side by side.

If a computer says WebGPU is not available, the Chrome flag did not apply. Check the address and that
Chrome was relaunched. If macOS asks whether to accept incoming connections, allow it.

## Train a feed-forward classifier

Select **Feed-forward classifier** in the model editor. Supply a headerless numeric CSV,
one labeled example per line. Supply your chosen, preprocessed features in a consistent order,
followed by an integer class ID starting at zero. Keep your own class mapping and held-out rows.
The app uses feature values as supplied. For example, two features and two classes could use:

```csv
-0.83,0.12,0
1.20,-0.30,1
```

In the classifier JSON, set `model.inputs` to the number of feature columns, `model.hidden`
to the hidden layer widths (for example `[256, 128]`), and `model.classes` to the number of classes.
Each hidden layer applies an affine projection and its selected activation. ReLU is the default.
Set `model.activations` to one name for all hidden layers or an array such as
`["tanh", "sigmoid"]` for two different layers. The available choices are `relu`, `leaky_relu`
(slope 0.01), `elu`, `gelu`, `silu` (Swish), `softplus`, `sigmoid`, `tanh`, `linear`, and `softmax`.
Adam trains the model from logits. The default output uses categorical cross-entropy; setting
`model.outputActivation` to `"sigmoid"` with two classes uses one output and binary cross-entropy. An empty hidden list trains a linear
classifier. Devices split examples using data parallelism, with microbatch size measured in rows.
The safetensors export stores the architecture plus weights in [input, output] order and biases.
At inference, apply the exported output activation to the logits. A single sigmoid gives the probability of class 1.

## Defining a model

The room editor keeps the JSON and model controls in sync. Start with a preset or import your own
configuration, adjust settings or layers, and copy the resulting JSON to reuse it in another room.

The host uploads two files. Both are read as data; nothing is executed.

**`model.json`** describes a stack of layers. Every key is required. This is a 6-block Transformer:

```json
{
  "format": "gpu-collab/model@1",
  "model": {
    "dModel": 128,
    "seqLen": 64,
    "initStd": 0.02,
    "layers": [
      { "repeat": 6, "layers": [{ "type": "attention", "heads": 4 }, { "type": "mlp", "hidden": 512 }] }
    ]
  },
  "training": {
    "parallelism": "data",
    "microbatchSize": 2,
    "microbatches": 8,
    "steps": 20,
    "seed": 1234,
    "lr": 0.003,
    "adamEps": 1e-8
  }
}
```

- **Tokenization:** Character tokenization is the default. Select BPE in the editor or add a top-level `"tokenizer": {"type":"bpe","vocabSize":512}`. Byte-level BPE starts with the 256 UTF-8 bytes and learns frequent pairs from the first 64 KiB, up to the requested vocabulary size (256–512). Encoding uses 1024-byte blocks. The weights store the ordered merges, with merge i assigned token ID 256+i. Sequence length counts encoded tokens.
- **Linear projection:** `{"type":"nn.Linear","bias":false}` applies a standalone width-preserving matrix multiplication. Bias defaults to true. Exported `linear.w` tensors use [input, output] layout; transpose when loading into PyTorch.
- **Layer types:** `dense` (width-preserving affine projection), `gelu` (activation), `attention` (`heads`), `mlp` (`hidden`), `conv` (`kernel`). Use
  `{ "repeat": n, "layers": [...] }` to repeat a group.
- **Data-mode exchange options** (optional; the lobby also has controls for them):
  - `gradientPrecision`: `"bf16"` (default) sends 16-bit gradients, half the data, with results that
    differ very slightly from one device. `"f32"` is exact.
  - `syncEvery`: 1–16, default 1. Above 1, each device trains on its own between swaps, and every
    `syncEvery` steps the devices average their weights. That is less traffic, but it can train worse.
- **One step** is `microbatches × microbatchSize` sequences of `seqLen` tokens. In data mode, each device
  gets at least one microbatch, so `microbatches` must be at least the number of devices.
- **Limits** are in [`web/src/lib/train/limits.json`](web/src/lib/train/limits.json); the server enforces
  the same file. There is no parameter limit. Before a run starts, every device trains one microbatch to
  check that its share fits on its GPU, and the run reports clearly if it doesn't.
- **Training text:** UTF-8 TXT or CSV, with no application character-count cap. CSV is trained as text, including headers, delimiters, and quoted fields. Each participating browser and the coordinator must fit the corpus in memory. Each distinct character becomes one token (a
  character-level language model).

Not supported yet: other layer types (such as recurrent layers), different widths between layers,
pretrained weights, a text-generation UI.

## Will it be faster than one computer?

Only in data mode, and only if sending gradients is cheaper than the computing it saves.

Each step, every device trains its share of the batch, then sends its whole gradient to the other
devices: 2 bytes per parameter with the default 16-bit gradients, 4 with `"f32"`. With two devices:

```
speed-up ≈ 2 × C / (C + 2 × T)
C = time for one device to compute a full step alone
T = time to send one gradient
```

| Model size | Gradient per step (16-bit) | Home internet (~5 MB/s up) | Same Wi-Fi (~20 MB/s) |
|---|---|---|---|
| 4M parameters | 8 MB | ~1.6 s | ~0.4 s |
| 67M parameters | 134 MB | ~27 s | ~7 s |

Browser-to-browser links (WebRTC) in Chromium top out at about 20–24 MB/s, whatever the message size.
If the exchange still dominates, set **swap every K steps** to 4 or 8: the average data per step
drops by that factor, at some cost to how well the model trains.

In practice:
- **Likely faster:** computers on the same network, small or medium models, many microbatches per step
  (more computing for the same gradient).
- **Likely slower:** computers in different places, or large models. The gradient exchange dominates.

Before you start, the lobby shows the gradient size and an estimated exchange time. The **Sync ms**
column in the benchmark table shows what it actually cost.

## What has been measured

All numbers below come from one MacBook, with several Chrome windows sharing a single GPU. A run on two
real computers has not been done yet; results are welcome (see [Contributing](#contributing)).

| Setup (same Mac) | Tokens per second |
|---|---|
| One device alone | 5,697 |
| Split by data, 2 browsers, 32-bit gradients | 4,751 |
| Split by data, 2 browsers, 16-bit gradients (default) | 6,089 |
| Split by layers, 2 browsers | 2,510 |

Two browsers sharing one GPU are not a fair test of scaling, so treat these as "the modes work", not
as a speed-up figure. The exchange is the real limit: a 67M-parameter model spent 26.4 s per step
swapping 32-bit gradients, and 14.0 s with 16-bit ones.

What the automated tests verify, and what they don't, is listed in [docs/TESTING.md](docs/TESTING.md).

## How it works

```
 browser (each device)                      coordinator (FastAPI)
 ┌─────────────────────────────┐            ┌──────────────────────────────┐
 │ UI (Next.js)                │◄─WebSocket─►│ rooms, planning, validation, │
 │ GPU worker: TensorFlow.js   │            │ relay for frames, stall and  │
 │ on WebGPU                   │            │ failure detection, logs      │
 └──────────────┬──────────────┘            └──────────────────────────────┘
                │ WebRTC data channel (direct, when the network allows)
                ▼
         other devices
```

- **Web app** (`web/`): Next.js, TypeScript, Tailwind. Training runs in a dedicated Web Worker on
  TensorFlow.js with the WebGPU backend, so the page stays responsive.
- **Coordinator** (`server/`): FastAPI over WebSockets. It manages rooms, assigns work, validates every
  message against the run's settings, relays data when devices can't connect directly, and names the
  device at fault when something fails.
- **Data mode:**
  - Devices connect to each other directly over WebRTC where they can; any pair that can't connect
    uses the coordinator relay instead.
  - Gradients are streamed in chunks and summed in a fixed device order, so every device ends each step
    with bit-identical weights.
  - Every 20 steps the devices compare checksums; a device that has drifted is resynced from device 0.
- **Pipeline mode:** activations and their gradients pass from device to device through the
  coordinator, using a 1F1B (one forward, one backward) schedule.

Design decisions and their reasons are in [docs/DESIGN.md](docs/DESIGN.md).

## Getting the trained model

Weights stay in the browser. Download them before closing the tab.

- **Data mode:** every device ends with the identical full model; the run checks this before it
  completes. Any device's **Download full model** file is the whole model.
- **Pipeline mode:** each device downloads the layers it trained. Merge the files:

  ```bash
  python server/scripts/merge_weights.py merged.safetensors stage1.safetensors stage2.safetensors
  ```

Tensor names (for example `l3.qkv.w`) don't depend on how the model was split. Each file's metadata
includes the model definition and the character vocabulary, which you need to map tokens back to text.

## Deploying

The deployed UI uses the configured coordinator automatically. Benchmarks, sweeps, trace views,
device log exports, and telemetry controls are available only when opening the local development
app through the configured ngrok hostname. Set `DEV_TUNNEL_HOST` in `web/.env.local` if your hostname
differs from the current default. Point the tunnel at the Next.js dev server on port 3000. Next.js
proxies coordinator requests to port 8000. If the coordinator has an origin allowlist, include
the tunnel's full HTTPS origin.

**Web app (any static-capable Next.js host, for example Vercel):**
- Set the root directory to `web`.
- Set `NEXT_PUBLIC_API_URL=https://<coordinator-host>`. It must be `https`: a page served over https
  cannot open an unencrypted WebSocket.
- Optional: `NEXT_PUBLIC_STUN_URLS` (comma separated) lets devices on different networks find a direct
  route. The STUN server sees each device's public IP address.

**Coordinator on Render:** the repo includes a [`render.yaml`](render.yaml) Blueprint. In the Render
dashboard choose **New → Blueprint**, pick this repo, and enter `ALLOWED_ORIGINS` (your web app's URL)
when asked. Its health check is `/healthz`. On the free plan the service sleeps after 15 idle minutes
(about a minute to wake) and can restart at any time, which ends open rooms.

**Coordinator elsewhere (any host with long-lived WebSockets and TLS):**

```bash
cd server && docker build -t gpu-collab-server . && docker run -p 8000:8000 \
  -e ALLOWED_ORIGINS=https://<web-app-domain> gpu-collab-server
```

- Terminate TLS in a proxy in front of it. The proxy must pass `Upgrade`/`Connection` headers and allow
  idle WebSockets for at least 60 s.
- `ALLOWED_ORIGINS` restricts CORS and the WebSocket `Origin`. If it is unset, any origin is accepted.
  That is fine locally; set it in production.
- `DATA_OUTBOX_BYTES` (default 32 MiB) caps how much relayed data may queue for one participant before
  the sender is paused.
- Health check: `GET /healthz`.

Limits of the coordinator:
- Rooms live in memory, so run a single instance; rooms disappear on restart.
- There is no rate limiting. Put it behind a proxy that limits requests if it is public.

## Privacy and security

- **Training text** goes to the coordinator and every participant. Don't upload anything private.
- **Trained weights** never pass through the coordinator in pipeline mode. In data mode, gradients go
  through it whenever a pair of devices can't connect directly.
- **Room links** contain a secret. Anyone with the link can join until the room is full (five devices).
- **Logs** never contain room secrets, the host token, weights, tensors or training text. The coordinator
  validates and sanitises every log event.
- **Trust:** participants are assumed to be cooperating. A malicious participant can disrupt a run or
  corrupt the result; there is no defence against that.

Please report security issues privately to the maintainers rather than in a public issue.

## Development

```bash
make install   # server (uv) and web (npm) dependencies
make test      # server tests, web tests, and a GPU check (skipped without WebGPU)
make lint      # ruff, and the TypeScript compiler
make smoke N=2 SCENARIO=data   # drives real Chromium browsers; also: data-disconnect, big, disconnect
```

Use `WEB=https://<ngrok-host>` for the diagnostic-only `data-relay` and `sweep` smoke scenarios.

| Path | What lives there |
|---|---|
| `web/src/lib/train/` | model format, engines (TensorFlow.js and a small reference engine used as ground truth in tests), pipeline runtime |
| `web/src/lib/train/data/` | data-parallel runtime: work allocation, chunked gradient exchange, checksums |
| `web/src/lib/room/` | room client, WebRTC links, frame routing |
| `web/src/workers/` | the GPU worker |
| `server/app/` | coordinator: rooms, planning, relay, data-mode handlers |
| `docs/` | design notes ([DESIGN.md](docs/DESIGN.md)) and test coverage ([TESTING.md](docs/TESTING.md)) |

## Contributing

Issues and pull requests are welcome. Especially useful:
- **Measurements from separate computers:** devices, GPUs, network, model size, tokens per second alone
  and together. Add them to [docs/TESTING.md](docs/TESTING.md).
- **Faster exchange:** 16-bit weight deltas for swap-every-K, or a transport faster than WebRTC
  data channels (they cap at about 20–24 MB/s in Chromium).
- **More layer types and a text-generation UI.**

Before opening a pull request, run `make lint` and `make test`. Behaviour changes need a test, and the
docs should be updated in the same pull request.

## License

Licensed under the [Apache License 2.0](LICENSE).
