# GPU Collab

Up to five people join a room and train one model together on their own GPUs. The host picks how
devices share the work:
- **Split by data (data parallel):** every device holds the whole model and trains part of each step;
  devices average gradients once per step. Use this to train faster when the model fits on each device.
- **Split by layers (pipeline):** each device holds some of the layers. Use this when the model is too
  big for one device; it is not faster than one device.

There is no parameter limit: before a run starts, every device trains one microbatch to check that its
share fits on its GPU. Frontend: Next.js + TypeScript + Tailwind, TensorFlow.js on WebGPU in a dedicated
worker. Coordinator: FastAPI WebSocket relay.
See [docs/DESIGN.md](docs/DESIGN.md) and [docs/TESTING.md](docs/TESTING.md) (read this for what is and is not verified).

## Local setup
Needs Node >= 20.9 (built on 24), Python >= 3.12, `uv`, and a WebGPU browser (Chrome/Edge 113+).
```bash
make install
cd server && uv run uvicorn app.main:app --port 8000      # terminal 1
cd web && cp .env.example .env.local && npm run dev        # terminal 2
```
Open http://localhost:3000, **Create room as host**, copy the join link, open it in other
browsers/profiles (each needs its own storage; use separate profiles or machines). Everyone clicks
**Enable my GPU**; the host uploads `model.json` and a training text file (**How do I define my model?** lists the layer types `attention`, `mlp` and `conv` and an example), chooses **Split by data** or **Split by layers** (or sets `training.parallelism` in `model.json`), then
clicks **Start training** or **Benchmark sweep**. There is no built-in model or dataset.
`make test`, `make lint`, `make smoke N=3 [SCENARIO=data|data-relay|data-disconnect|big|disconnect|sweep]` run the checks.

### When data parallel is faster
Each step, every device sends its whole gradient (4 bytes × parameters) to the others. That costs
little between devices on the same network (direct WebRTC links) and a lot over home internet uploads
(often 1-6 MB/s, through the coordinator). The lobby shows the gradient size and an estimated exchange
time before you start, and the benchmark table's **Sync ms** column shows the measured cost. Larger steps
(more microbatches per step) spread the exchange over more training. Over the internet, models above
roughly 10-20M parameters will spend most of each step on the exchange.

Direct links: same-network devices connect directly; anything else falls back to the coordinator relay,
decided per pair. Add `?rtc=off` to a room URL to force the relay (debugging, tests).

## Deploy the frontend (Vercel)
1. Import the repo, set **Root Directory** to `web`.
2. Env var `NEXT_PUBLIC_API_URL=https://<your-coordinator-host>` (https, not http: a page served over https cannot open `ws://`).
   Optional `NEXT_PUBLIC_STUN_URLS=stun:stun.l.google.com:19302` (comma separated) lets devices on different networks find
   a direct route; without it only same-network devices connect directly. STUN servers see the devices' public IP addresses.
3. Deploy. Nothing else is needed; there are no server features.

## Deploy the coordinator (HTTPS/WSS)
Any host that supports long-lived WebSockets and TLS termination (Fly.io, Render, Railway, a VM behind Caddy/nginx).
```bash
cd server && docker build -t gpu-collab-server . && docker run -p 8000:8000 \
  -e ALLOWED_ORIGINS=https://<your-vercel-domain> gpu-collab-server
```
- Terminate TLS in front (the app speaks plain HTTP/WS; the browser then uses `wss://` automatically because the API URL is `https://`).
- Proxy must pass `Upgrade`/`Connection` headers and allow idle WebSockets (>= 60 s).
- `ALLOWED_ORIGINS` (comma separated) restricts both CORS and the WebSocket `Origin`. If unset, CORS is `*` and Origin is unchecked: fine locally, set it in production.
- `DATA_OUTBOX_BYTES` (default 33554432): in data mode, how many bytes may queue for one participant before the relay
  pauses the sender. Coordinator memory per room is about participants × this, whatever the model size.
- Check: `curl https://<host>/healthz` returns `{"ok":true,...}`.

**Scaling limits:** rooms are in process memory, so run exactly one instance and expect rooms to vanish on restart. Rooms are single-use sessions, not durable storage. There is no rate limiting on room creation or join attempts; put the service behind a proxy limit if exposed publicly.

## Multi-computer smoke test
Needs 2+ computers with WebGPU browsers and the deployed (or LAN-reachable) coordinator and frontend.
1. Computer A: open the frontend, **Create room as host**, **Join room**, **Enable my GPU**. Copy the join link (button under Participants).
2. Computers B..E: open the join link, **Join room**, **Enable my GPU** (tick telemetry so the host sees timings).
3. Host sees N/5 ready and the stage preview. Upload `model.json` and a training text file (every participant then sees the model summary and the text's size and hash), then click **Start training** (N devices); expect state Initialising -> Training -> Complete, a falling loss curve, per-device logs, and the combined log + timeline.
4. Click **Benchmark sweep** for the 1..N table. Check the limiting stage matches the slowest machine.
5. Failure drill: start a long run, close one computer's tab; every screen must say "failing stage K"; host starts a fresh run with the rest.
6. Press **Stop run** on a non-host device; the run stops on all devices.
7. A sixth browser joining must be refused with a clear message.
Record which machines/GPUs/networks you used in docs/TESTING.md; the "separate physical devices" column there is empty today.

## Trained weights

**Data mode:** every device ends with the identical full model (checked before the run completes), so any one
device's **Download full model** file is the whole model; no merging needed.

**Pipeline mode:** when a run completes, every participant gets a **Download** button for the layers their GPU trained (a `.safetensors` file; tensor names like `l3.qkv.w` are the same however the model was split). The coordinator never sees weights. Each file's metadata carries the model definition and the character vocabulary, which token ids are meaningless without. Combine the files from all devices into one model:

```
python server/scripts/merge_weights.py merged.safetensors stage1.safetensors stage2.safetensors ...
```

Weights live only in the browser, so download before closing the tab. There is no text-generation UI yet.

## Logs
- Every device: live panel, persisted in IndexedDB (survives refresh/disconnect), filter, JSONL export.
- Host: combined coordinator + opted-in telemetry, filters for device/stage/run/step/microbatch/type/severity, download view or full server-side log. Never contains room secrets, host token, weights, tensors or training text (allow-listed schema, sanitised on device and again on the coordinator).
# gpu-collab
