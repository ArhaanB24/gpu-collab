/**
 * Multi-client browser smoke test: N isolated browser contexts (separate storage, one WebGPU
 * worker each) join a room against a running coordinator + web server.
 *
 * Usage: tsx e2e/smoke.ts <devices 1-5> [disconnect|sweep|data|data-relay|data-disconnect|data-csv|big]
 * data-relay adds ?rtc=off to every page, forcing the coordinator relay for every pair.
 * Env: WEB=http://localhost:3000  HEADLESS=0 to watch.
 * Every context here runs on ONE physical machine; see docs/TESTING.md for what that proves.
 */
import { execFileSync } from "node:child_process";
import { mkdtempSync, readFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import type { LayerSpec } from "../src/lib/train/config";
import { Browser, BrowserContext, Page, chromium } from "playwright";

const WEB = process.env.WEB ?? "http://localhost:3000";
const n = Number(process.argv[2] ?? 3);
const scenario = process.argv[3] ?? "complete";
const DATA = scenario.startsWith("data") || scenario === "big";
const STEPS = scenario.endsWith("disconnect") ? 400 : scenario === "sweep" ? 8 : 4;
const withRtcOff = (url: string) => (scenario === "data-relay" ? url.replace(/(\?[^#]*)/, "$1&rtc=off") : url);

/** model.json for data-parallel scenarios; `big` is ~67M parameters (no cap, no dispatch ceiling). */
function dataModel(steps: number): string {
  if (scenario === "data-classifier") return JSON.stringify({
    format: "gpu-collab/classifier@1", model: { inputs: 2, hidden: [8, 4], activations: ["tanh", "sigmoid"], outputActivation: "sigmoid", classes: 2, initStd: 0.1 },
    training: { microbatchSize: 8, microbatches: 4, steps: 25, seed: 1234, lr: 0.03, adamEps: 1e-8 },
  });
  const model = scenario === "big"
    ? { dModel: 1024, seqLen: 32, initStd: 0.02, layers: [{ repeat: 8, layers: [{ type: "mlp", hidden: 4096 }] }] }
    : { dModel: 64, seqLen: 32, initStd: 0.02, layers: [{ repeat: 2, layers: [{ type: "attention", heads: 4 }, { type: "mlp", hidden: 128 }, { type: "conv", kernel: 3 }] }] };
  const csvLayers: LayerSpec[] = [{ type: "dense" }, { type: "gelu" }];
  const layers = scenario === "data-csv" ? csvLayers : scenario === "data-bpe" ? [{ type: "nn.Linear", bias: false }] : model.layers;
  const training = scenario === "big" ? { microbatchSize: 1, microbatches: 2, steps: 2 } : { microbatchSize: 2, microbatches: 6, steps };
  return JSON.stringify({ format: "gpu-collab/model@1", model: { ...model, layers }, ...(scenario === "data-bpe" ? { tokenizer: { type: "bpe", vocabSize: 272 } } : {}), training: { parallelism: "data", seed: 1234, lr: 0.003, adamEps: 1e-8, ...training } });
}

/** Every replica holds the identical model, so every replica's download must be byte-identical. */
async function checkIdenticalDownloads(pages: Page[]) {
  const dir = mkdtempSync(join(tmpdir(), "gpu-collab-dp-"));
  const files: Buffer[] = [];
  for (const page of pages) {
    const [download] = await Promise.all([page.waitForEvent("download", { timeout: 60_000 }), page.getByTestId("weights-download").getByRole("button").click()]);
    const path = join(dir, `${files.length}-${download.suggestedFilename()}`);
    await download.saveAs(path);
    files.push(readFileSync(path));
  }
  if (scenario === "data-classifier") checkClassifierExport(files[0]);
  check(files.every((f) => f.equals(files[0])), `all ${pages.length} replicas downloaded byte-identical weights (${(files[0].length / 2 ** 20).toFixed(1)} MB)`);
}

/** Run inference independently from the training engine using only the exported tensors. */
function checkClassifierExport(bytes: Buffer) {
  const body = 8 + Number(bytes.readBigUInt64LE(0));
  const header = JSON.parse(bytes.subarray(8, body).toString());
  const metadata = header.__metadata__;
  check(metadata.task === "classification" && metadata.output_activation === "sigmoid" && metadata.output === "logits", "classifier metadata describes inference");
  const model = JSON.parse(metadata.model);
  const widths: number[] = [model.dModel, ...model.hiddenWidths, 1];
  for (const [features, expected] of [[[-1.5, -0.75], 0], [[1.5, 0.75], 1]] as const) {
    let input: number[] = [...features];
    for (let i = 1; i < widths.length; i++) {
      const w = body + header[`l${i - 1}.linear.w`].data_offsets[0];
      const b = body + header[`l${i - 1}.linear.b`].data_offsets[0];
      input = Array.from({ length: widths[i] }, (_, j) => {
        const sum = input.reduce((v, x, k) => v + x * bytes.readFloatLE(w + 4 * (k * widths[i] + j)), bytes.readFloatLE(b + 4 * j));
        return i === widths.length - 1 ? sum : model.activations[i - 1] === "tanh" ? Math.tanh(sum) : 1 / (1 + Math.exp(-sum));
      });
    }
    check(Number(input[0] >= 0) === expected, `exported classifier predicts class ${expected} on a held-out row`);
  }
}

async function runData(host: Page, guests: { ctx: BrowserContext; page: Page }[], api: string, roomId: string, hostToken: string) {
  await uploadModel(host, STEPS, dataModel(STEPS));
  await host.getByTestId("stage-plan").getByText(`replica ${n - 1}`).waitFor({ timeout: 15_000 });
  const preview = await host.getByTestId("stage-plan").innerText();
  check((preview.match(/replica \d/g) ?? []).length === n, `${n} device(s): data-parallel replicas previewed`);
  await host.getByTestId("start-button").click();
  if (scenario === "data-disconnect") {
    await host.getByTestId("room-state").getByText("Training").waitFor({ timeout: 120_000 });
    await guests.at(-1)!.ctx.close();
    await host.getByTestId("run-outcome").waitFor({ timeout: 60_000 });
    const outcome = await host.getByTestId("run-outcome").innerText();
    check(outcome.includes(`${n - 1}`), `disconnect names replica ${n - 1}: "${outcome.split("\n")[0]}"`);
    return;
  }
  await host.getByTestId("room-state").getByText("Complete").waitFor({ timeout: 600_000 });
  check(true, `${n}-device data-parallel run completed`);
  const bench = (await (await fetch(`${api}/api/rooms/${roomId}/benchmarks`, { headers: { "x-host-token": hostToken } })).json()).runs.at(-1);
  const expectedRoute = scenario === "data-relay" ? "relay" : "direct";
  check(n === 1 || String(bench?.routes ?? "").includes(`:${expectedRoute}`), `routes include ${expectedRoute}: ${bench?.routes}`);
  check(bench?.complete && bench.mode === "data", `benchmark: ${bench?.tokensPerSec?.toFixed(0)} tokens/s, sync ${bench?.meanSyncMs?.toFixed(0)} ms, loss ${bench?.firstLoss?.toFixed(2)}→${bench?.lastLoss?.toFixed(2)}, routes ${bench?.routes}`);
  if (scenario === "data-classifier") check(bench.lastLoss < bench.firstLoss, "classification cross-entropy decreased");
  await checkIdenticalDownloads([host, ...guests.map((g) => g.page)]);
}

const check = (ok: boolean, what: string) => {
  console.log(`${ok ? "PASS" : "FAIL"} ${what}`);
  if (!ok) process.exitCode = 1;
};

async function newClient(browser: Browser, url: string, name: string): Promise<{ ctx: BrowserContext; page: Page }> {
  const ctx = await browser.newContext();
  const page = await ctx.newPage();
  page.on("pageerror", (e) => console.log(`[${name}] pageerror: ${e.message}`));
  await page.goto(withRtcOff(url));
  await page.getByLabel("display name").fill(name);
  await page.getByRole("button", { name: "Join room" }).click();
  return { ctx, page };
}

async function enableGpu(page: Page) {
  await page.getByRole("button", { name: "Enable my GPU and mark ready" }).click();
  await page.getByText(/Ready ·/).waitFor({ timeout: 60_000 });
}

const CORPUS = ["a pipeline is a line of workers where each one does a single job and hands the result to the next.",
  "learning means making many small mistakes and keeping the corrections, one tiny step at a time.",
  "five friends shared one table and one lamp, and by evening the table held a clock and a kite."].join("\n");

/** Host picks files exactly like a user would, so the upload path is covered end to end. */
async function uploadModel(host: Page, steps: number, modelJson?: string) {
  const json = modelJson ?? JSON.stringify({
    format: "gpu-collab/model@1",
    // Mixed on purpose: the smoke test exercises every layer kind over the real network path.
    model: { dModel: 64, seqLen: 32, initStd: 0.02, layers: [{ repeat: 2, layers: [{ type: "attention", heads: 4 }, { type: "mlp", hidden: 128 }, { type: "conv", kernel: 3 }] }] },
    training: { microbatchSize: 2, microbatches: 6, steps, seed: 1234, lr: 0.003, adamEps: 1e-8 },
  });
  if (scenario === "data-classifier") {
    await host.getByLabel("Replace with preset").selectOption("classifier");
    await host.getByLabel("Input features").fill("2");
    await host.getByLabel("Output classes").fill("2");
    await host.getByRole("button", { name: "Add hidden layer" }).click();
    const editor = host.getByRole("textbox", { name: "model.json", exact: true });
    check(JSON.parse(await editor.inputValue()).model.hidden.length === 3, "classifier preset controls update the model");
    await host.getByLabel("Hidden 1 activation").selectOption("tanh");
    await host.getByLabel("Output activation", { exact: true }).selectOption("sigmoid");
    const selected = JSON.parse(await editor.inputValue()).model;
    check(selected.activations[0] === "tanh" && selected.outputActivation === "sigmoid", "activation selectors update the model JSON");
    await editor.fill(json);
  } else await host.getByLabel("model.json file").setInputFiles({ name: "model.json", mimeType: "application/json", buffer: Buffer.from(json) });
  const file = scenario === "data-classifier"
    ? { name: "features.csv", mimeType: "text/csv", buffer: Buffer.from("-1,-1,0\n1,1,1\n-2,-1,0\n2,1,1") }
    : scenario === "data-csv"
    ? { name: "train.csv", mimeType: "text/csv", buffer: Buffer.from("id,text\n" + '1,"hello, world"\n'.repeat(90000)) }
    : { name: "train.txt", mimeType: "text/plain", buffer: Buffer.from(CORPUS) };
  await host.getByLabel("training text file").setInputFiles(file);
}

/** Every device downloads its stage; merging them must give a complete model (embeddings, 6 layers, head). */
async function checkWeightDownloads(pages: Page[]) {
  const dir = mkdtempSync(join(tmpdir(), "gpu-collab-weights-"));
  const files: string[] = [];
  for (const page of pages) {
    const [download] = await Promise.all([
      page.waitForEvent("download", { timeout: 30_000 }),
      page.getByTestId("weights-download").getByRole("button").click(),
    ]);
    const path = join(dir, download.suggestedFilename());
    await download.saveAs(path);
    files.push(path);
  }
  const merged = join(dir, "merged.safetensors");
  execFileSync("python3", ["../server/scripts/merge_weights.py", merged, ...files], { stdio: "pipe" });
  const bytes = readFileSync(merged);
  const headerLen = Number(bytes.readBigUInt64LE(0));
  const header = JSON.parse(bytes.subarray(8, 8 + headerLen).toString());
  const names = Object.keys(header).filter((k) => k !== "__metadata__");
  const expected = ["tok_emb", "pos_emb", "lnf.g", "lnf.b", "head.w", ...[0, 1, 2, 3, 4, 5].map((i) => `l${i}.ln.g`)];
  const missing = expected.filter((e) => !names.includes(e));
  check(missing.length === 0, `merged weights from ${pages.length} device(s) contain the whole model (${names.length} tensors, missing: ${missing.join(",") || "none"})`);
  const floats = new Float32Array(bytes.subarray(8 + headerLen).buffer.slice(bytes.byteOffset + 8 + headerLen, bytes.byteOffset + bytes.length));
  check(floats.every(Number.isFinite), "merged weights are all finite numbers");
}

/** The invite link must carry no host token, and copy/help controls must respond visibly. */
async function checkInviteAndHelp(host: Page) {
  const link = await host.getByTestId("join-link").inputValue();
  check(link.includes("#s=") && !link.includes("h="), "invite link has the room secret and no host token");
  await host.getByRole("button", { name: "Copy join link" }).click();
  await host.getByRole("button", { name: "Copied ✓" }).waitFor({ timeout: 5_000 });
  const clip = await host.evaluate(() => navigator.clipboard.readText());
  check(clip === link, "copy join link puts the invite link on the clipboard and confirms it");
  await host.getByRole("button", { name: "How do I define my model?" }).click();
  await host.getByTestId("model-help").waitFor();
  await host.keyboard.press("Escape");
  await host.getByTestId("model-help").waitFor({ state: "detached", timeout: 5_000 });
  check(true, "help dialog opens and closes with Escape");
}

async function main() {
  const browser = await chromium.launch({ headless: process.env.HEADLESS !== "0", args: ["--enable-unsafe-webgpu", "--enable-features=WebGPU", "--use-angle=metal"] });
  const hostCtx = await browser.newContext({ permissions: ["clipboard-read", "clipboard-write"] });
  const host = await hostCtx.newPage();
  host.on("pageerror", (e) => console.log(`[host] pageerror: ${e.message}`));
  await host.goto(WEB);
  const [createRequest] = await Promise.all([
    host.waitForRequest(req => req.method() === "POST" && new URL(req.url()).pathname === "/api/rooms"),
    host.getByRole("button", { name: "Create room as host" }).click(),
  ]);
  await host.waitForURL(/\/room\?/);
  const hostUrl = host.url();
  const hostToken = new URLSearchParams(new URL(hostUrl).hash.slice(1)).get("h")!;
  const roomId = new URL(hostUrl).searchParams.get("id")!;
  const api = new URL(createRequest.url()).origin;
  const joinUrl = hostUrl.replace(/&h=[^&]*/, "").replace(/#h=[^&]*&/, "#");
  if (scenario === "data-relay") await host.goto(withRtcOff(hostUrl));
  await host.getByText("connected", { exact: true }).waitFor({ timeout: 15_000 });
  check(true, "host joins automatically after creating the room");
  const diagnostics = await host.getByTestId("benchmark").isVisible();
  if (!diagnostics && ["sweep", "data-relay"].includes(scenario)) {
    throw new Error("This scenario requires WEB to point at the configured ngrok development origin.");
  }
  await checkInviteAndHelp(host);
  await enableGpu(host);

  const guests: { ctx: BrowserContext; page: Page }[] = [];
  for (let i = 1; i < n; i++) {
    const g = await newClient(browser, joinUrl, `guest${i}`);
    await enableGpu(g.page);
    guests.push(g);
  }
  await host.getByRole("button", { name: new RegExp(`Start training \\(${n} device`) }).waitFor();
  if (DATA) {
    await runData(host, guests, api, roomId, hostToken);
    await browser.close();
    return;
  }
  await uploadModel(host, 5, "{ not json");
  // File reading is async in the page, so wait for the error rather than sampling it.
  await host.getByTestId("config-errors").waitFor({ timeout: 10_000 });
  check(await host.getByRole("button", { name: /Start training/ }).isDisabled(), "invalid model.json shows an error and blocks Start");
  await uploadModel(host, STEPS);
  await host.getByTestId("config-summary").getByText(/Model: \(attention \(4 heads\) → mlp \(hidden 128\) → conv \(kernel 3\)\) × 2/).waitFor({ timeout: 10_000 });
  const preview = await host.getByTestId("stage-plan").innerText();
  check(preview.includes("(preview)") && (preview.match(/stage \d/g) ?? []).length === n, `${n} device(s): stage assignment previewed before start`);

  if (n === 5) {
    const sixth = await newClient(browser, joinUrl, "sixth");
    await sixth.page.getByTestId("connection-problem").waitFor({ timeout: 15_000 });
    const msg = await sixth.page.getByTestId("connection-problem").innerText();
    check(/refused|full|maximum/i.test(msg), `sixth participant rejected clearly: "${msg.slice(0, 90).replace(/\n/g, " ")}"`);
    await sixth.ctx.close();
  }

  if (scenario === "sweep") {
    await host.getByRole("button", { name: "Benchmark sweep" }).click();
    await host.getByTestId("benchmark").locator("tbody tr").nth(n - 1).waitFor({ timeout: 600_000 });
    await host.waitForTimeout(1500);
    console.log(await host.getByTestId("benchmark").innerText());
    check((await host.getByTestId("benchmark").locator("tbody tr").count()) === n, `sweep produced a row for each of 1..${n} devices`);
    await browser.close();
    return;
  }
  await host.getByTestId("start-button").click();
  await host.getByTestId("room-state").getByText(/Initialising|Training/).waitFor({ timeout: 30_000 });

  if (scenario === "disconnect") {
    await host.getByTestId("room-state").getByText("Training").waitFor({ timeout: 60_000 });
    const victim = guests[guests.length - 1];
    await victim.ctx.close();
    await host.getByTestId("run-outcome").waitFor({ timeout: 30_000 });
    const outcome = await host.getByTestId("run-outcome").innerText();
    check(outcome.includes(`failing stage ${n - 1}`), `disconnect identifies failing stage ${n - 1}: "${outcome.split("\n")[0]}"`);
    const [log] = await Promise.all([
      host.waitForEvent("download"),
      host.getByRole("button", { name: "Download this device’s run log" }).click(),
    ]);
    const events = readFileSync((await log.path())!, "utf8").trim().split("\n").map(line => JSON.parse(line));
    check(events.some(e => e.kind === "plan") && events.some(e => e.kind === "error")
      && events.every(e => e.run && log.suggestedFilename().includes(e.run)), "device log includes the assignment and failure for this run");
    if (n > 2) {
      await uploadModel(host, 3);
      await host.getByRole("button", { name: new RegExp(`Start training \\(${n - 1} device`) }).click();
      await host.getByTestId("room-state").getByText("Complete").waitFor({ timeout: 180_000 });
      check(true, `fresh run with remaining ${n - 1} participants completed`);
    }
  } else {
    await host.getByTestId("room-state").getByText("Complete").waitFor({ timeout: 240_000 });
    check(true, `${n}-device run completed`);
    await host.getByTestId("loss-chart").waitFor({ timeout: 10_000 });
    await checkWeightDownloads([host, ...guests.map((g) => g.page)]);
    if (diagnostics) {
      await host.waitForTimeout(2500); // telemetry batches upload every second

      const logRes = await fetch(`${api}/api/rooms/${roomId}/log.jsonl`, { headers: { "x-host-token": hostToken } });
      const events = (await logRes.text()).trim().split("\n").map((l) => JSON.parse(l));
      const devices = new Set(events.filter((e) => e.source === "device").map((e) => e.device));
      check(devices.size === n, `combined log has telemetry from ${devices.size}/${n} devices`);
      for (const kind of ["gpu_caps", "plan", "fwd_end", "bwd_end", "optimizer", "tensor_send", "tensor_recv", "wait", "loss", "throughput"]) {
        const ok = events.some((e) => e.kind === kind);
        // Solo fuses forward+loss+backward in one task and has no network edges to log.
        if (!ok && n === 1 && ["fwd_end", "tensor_send", "tensor_recv", "wait"].includes(kind)) continue;
        check(ok, `combined log contains '${kind}' events`);
      }
      const text = JSON.stringify(events);
      const secret = new URLSearchParams(new URL(hostUrl).hash.slice(1)).get("s")!;
      check(!text.includes(secret) && !text.includes(hostToken), "combined log contains no room secret or host token");
      check(!text.includes("hands the result to the next"), "combined log contains no training text");
      check(events.every((e) => typeof e.tShared === "number"), "every combined event carries a clock-corrected shared timestamp");

    }

    const bench = await (await fetch(`${api}/api/rooms/${roomId}/benchmarks`, { headers: { "x-host-token": hostToken } })).json();
    const run = bench.runs.at(-1);
    check(run?.complete && run.tokensPerSec > 0 && run.stageStats.length === n, `benchmark: ${run?.tokensPerSec?.toFixed(0)} tokens/s, limiting stage ${run?.limitingStage}, loss ${run?.firstLoss?.toFixed(2)}→${run?.lastLoss?.toFixed(2)}`);

    if (diagnostics) {
      const last = guests.at(-1)?.page ?? host;
      await last.reload();
      await last.getByTestId("log-device").locator("div.mono div").filter({ hasText: /gpu_caps|bwd_end/ }).first().waitFor({ timeout: 15_000 });
      check(true, "device log persisted in IndexedDB and visible after page refresh");
      if (n >= 3) {
        await host.getByTestId("timeline").locator("rect").first().waitFor({ timeout: 10_000 });
        check((await host.getByTestId("timeline").locator("line[marker-end]").count()) > 0, "timeline draws activation/gradient arrows for microbatch 0");
      }
    }
  }
  await browser.close();
}

main().catch((e) => { console.error(e); process.exit(1); });
