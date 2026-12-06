/**
 * Direct WebRTC data channels between data-parallel replicas, so gradients between laptops on
 * one network never leave it. Lives on the main thread because RTCPeerConnection is not
 * available in dedicated workers. Signalling goes through the coordinator; any pair that does
 * not connect within the timeout uses the coordinator relay instead, decided per pair.
 */
import { EXCHANGE_CHUNK_VALUES } from "../train/data/exchange";
import { Route } from "../train/workerProtocol";

export type SignalKind = "offer" | "answer" | "candidate";

export interface PeerLinkOptions {
  me: number;
  peers: number[];
  iceServers: RTCIceServer[];
  sendSignal(to: number, kind: SignalKind, payload: string): void;
  onFrame(from: number, buf: ArrayBuffer): void;
  onClose(peer: number): void;
  timeoutMs: number;
  /** Test hook / user choice: never attempt direct links. */
  disabled: boolean;
}

/** One exchange chunk plus generous room for its JSON header. */
const MIN_MESSAGE_BYTES = EXCHANGE_CHUNK_VALUES * 4 + 4096;
const HIGH_WATER_BYTES = 8 * 1024 * 1024;
const LOW_WATER_BYTES = 1024 * 1024;

interface Link {
  pc: RTCPeerConnection;
  channel?: RTCDataChannel;
  open: Promise<void>;
  markOpen(): void;
  pendingCandidates: RTCIceCandidateInit[];
  remoteSet: boolean;
  queue: Promise<void>;
}

export class PeerLinks {
  private links = new Map<number, Link>();
  private routes: Record<number, Route> = {};
  private running = false;
  private closed = false;

  constructor(private o: PeerLinkOptions) {}

  /** Resolves within timeoutMs with this replica's view of every pair. */
  async connect(): Promise<Record<number, Route>> {
    const relayAll = Object.fromEntries(this.o.peers.map((p) => [p, "relay" as Route]));
    if (this.o.disabled || !this.o.peers.length || typeof RTCPeerConnection === "undefined") return relayAll;
    for (const peer of this.o.peers) this.links.set(peer, this.createLink(peer));
    for (const peer of this.o.peers) if (this.o.me < peer) void this.offer(peer);
    const results = await Promise.all(this.o.peers.map(async (peer) => [peer, await this.routeFor(peer)] as const));
    return Object.fromEntries(results);
  }

  private async routeFor(peer: number): Promise<Route> {
    const link = this.links.get(peer)!;
    const opened = await Promise.race([link.open.then(() => true), new Promise<boolean>((r) => setTimeout(() => r(false), this.o.timeoutMs))]);
    const big = (link.pc.sctp?.maxMessageSize ?? MIN_MESSAGE_BYTES) >= MIN_MESSAGE_BYTES;
    return opened && big ? "direct" : "relay";
  }

  private createLink(peer: number): Link {
    const pc = new RTCPeerConnection({ iceServers: this.o.iceServers });
    let markOpen!: () => void;
    const link: Link = { pc, open: new Promise((r) => (markOpen = r)), markOpen, pendingCandidates: [], remoteSet: false, queue: Promise.resolve() };
    pc.onicecandidate = (e) => e.candidate && this.o.sendSignal(peer, "candidate", JSON.stringify(e.candidate.toJSON()));
    pc.ondatachannel = (e) => this.attach(peer, link, e.channel);
    return link;
  }

  private attach(peer: number, link: Link, channel: RTCDataChannel) {
    link.channel = channel;
    channel.binaryType = "arraybuffer";
    channel.bufferedAmountLowThreshold = LOW_WATER_BYTES;
    channel.onopen = () => link.markOpen();
    channel.onmessage = (e) => this.o.onFrame(peer, e.data as ArrayBuffer);
    channel.onclose = () => {
      if (this.running && !this.closed && this.routes[peer] === "direct") this.o.onClose(peer);
    };
  }

  private async offer(peer: number) {
    const link = this.links.get(peer)!;
    this.attach(peer, link, link.pc.createDataChannel("gradients", { ordered: true }));
    await link.pc.setLocalDescription(await link.pc.createOffer());
    this.o.sendSignal(peer, "offer", JSON.stringify(link.pc.localDescription));
  }

  async handleSignal(from: number, kind: string, payload: string): Promise<void> {
    const link = this.links.get(from);
    if (!link || this.closed) return;
    const body = JSON.parse(payload);
    if (kind === "candidate") {
      if (link.remoteSet) await link.pc.addIceCandidate(body);
      else link.pendingCandidates.push(body);
      return;
    }
    await link.pc.setRemoteDescription(body);
    link.remoteSet = true;
    for (const c of link.pendingCandidates.splice(0)) await link.pc.addIceCandidate(c);
    if (kind === "offer") {
      await link.pc.setLocalDescription(await link.pc.createAnswer());
      this.o.sendSignal(from, "answer", JSON.stringify(link.pc.localDescription));
    }
  }

  /** The coordinator's settled table; links it routed via the relay are closed. */
  applyRoutes(routes: Record<number, Route>): void {
    this.routes = routes;
    this.running = true;
    for (const [peer, link] of this.links) {
      if (routes[peer] === "direct") continue;
      link.channel?.close();
      link.pc.close();
      this.links.delete(peer);
    }
  }

  /** Sends in order per peer, waiting while the channel's buffer is above the high-water mark. */
  send(peer: number, buf: ArrayBuffer): Promise<void> {
    const link = this.links.get(peer);
    if (!link?.channel) return Promise.reject(new Error(`no direct channel to replica ${peer}`));
    const channel = link.channel;
    const sent = link.queue.then(async () => {
      if (channel.bufferedAmount > HIGH_WATER_BYTES) {
        await new Promise<void>((r) => channel.addEventListener("bufferedamountlow", () => r(), { once: true }));
      }
      if (channel.readyState !== "open") throw new Error(`direct channel to replica ${peer} is ${channel.readyState}`);
      channel.send(buf);
    });
    // One failed send must not poison every later send on this channel.
    link.queue = sent.catch(() => undefined);
    return sent;
  }

  close(): void {
    this.closed = true;
    for (const link of this.links.values()) {
      link.channel?.close();
      link.pc.close();
    }
    this.links.clear();
  }
}
