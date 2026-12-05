/**
 * The main-thread half of one data-parallel run: forms direct links while the worker runs the
 * fit probe, reports both to the coordinator, applies the settled route table, and moves frames
 * between the worker, the WebSocket relay and the data channels. Separate from roomClient.ts
 * so the room client stays about the room, and this run-scoped state dies with the run.
 */
import { GoMessage } from "./types";
import { PeerLinks, SignalKind } from "./peerLinks";
import { acceptDirectFrame, iceServersFromEnv, routeTable } from "./frameRouter";
import { Route, ToWorker } from "../train/workerProtocol";

const RTC_CONNECT_TIMEOUT_MS = 5000;

export interface DataSessionDeps {
  runId: string;
  me: number;
  replicas: number;
  sendJson(msg: object): void;
  toWorker(m: ToWorker, transfer?: Transferable[]): void;
  log(msg: string, sev?: "info" | "warn" | "error"): void;
  /** `?rtc=off` in the page URL forces every pair onto the relay (used by tests and for debugging). */
  rtcDisabled: boolean;
}

export class DataSession {
  private links: PeerLinks;
  private routesReady: Promise<Record<number, Route>>;

  constructor(private d: DataSessionDeps) {
    const peers = Array.from({ length: d.replicas }, (_, i) => i).filter((i) => i !== d.me);
    this.links = new PeerLinks({
      me: d.me,
      peers,
      iceServers: iceServersFromEnv(process.env.NEXT_PUBLIC_STUN_URLS),
      sendSignal: (to, kind, payload) => d.sendJson({ t: "rtc_signal", to, kind, payload }),
      onFrame: (from, buf) => this.onDirectFrame(from, buf),
      onClose: (peer) => d.sendJson({ t: "peer_lost", runId: d.runId, peer }),
      timeoutMs: RTC_CONNECT_TIMEOUT_MS,
      disabled: d.rtcDisabled,
    });
    this.routesReady = this.links.connect();
  }

  /** Worker finished its fit probe: report it with this replica's view of every link. */
  async onStageReady(msPerMb: number): Promise<void> {
    const routes = await this.routesReady;
    const direct = Object.values(routes).filter((r) => r === "direct").length;
    this.d.log(`links: ${direct} direct, ${Object.keys(routes).length - direct} via relay`);
    this.d.sendJson({ t: "stage_ready", runId: this.d.runId, msPerMb, routes });
  }

  onSignal(from: number, kind: SignalKind, payload: string): void {
    this.links.handleSignal(from, kind, payload).catch((e) => this.d.log(`signalling with replica ${from} failed: ${(e as Error).message}`, "warn"));
  }

  onGo(go: GoMessage): void {
    const table = routeTable(go.routes ?? [], this.d.me);
    this.links.applyRoutes(table);
    this.d.toWorker({ t: "go", msPerMb: go.msPerMb, routes: table });
  }

  sendDirect(peer: number, buf: ArrayBuffer): void {
    this.links.send(peer, buf).catch((e) => this.d.log(`send to replica ${peer} failed: ${(e as Error).message}`, "error"));
  }

  onStep(step: number): void {
    this.d.sendJson({ t: "progress", runId: this.d.runId, step });
  }

  private onDirectFrame(from: number, buf: ArrayBuffer) {
    const verdict = acceptDirectFrame(buf, from, this.d.me);
    if (verdict.ok) this.d.toWorker({ t: "frame", buffer: buf }, [buf]);
    else this.d.sendJson({ t: "peer_lost", runId: this.d.runId, peer: from, reason: verdict.error });
  }

  close(): void {
    this.links.close();
  }
}
