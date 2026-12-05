"use client";

/** Landing page: create a room (becomes host) or paste a join link. */
import { useState } from "react";
import { buildLink, defaultApiBase, parseLink } from "@/lib/room/links";

export default function Home() {
  const [api, setApi] = useState(defaultApiBase());
  const [joinLink, setJoinLink] = useState("");
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);

  async function create() {
    setBusy(true);
    setError("");
    try {
      const res = await fetch(`${api}/api/rooms`, { method: "POST" });
      if (!res.ok) throw new Error(`coordinator returned ${res.status}`);
      const room = await res.json();
      window.location.href = buildLink(window.location.origin, { roomId: room.roomId, apiBase: api, secret: room.joinSecret, hostToken: room.hostToken }, true);
    } catch (e) {
      setError(`Could not reach the coordinator at ${api}: ${(e as Error).message}`);
      setBusy(false);
    }
  }

  function join() {
    try {
      const url = new URL(joinLink.trim());
      if (!parseLink(url.search, url.hash)) throw new Error("not a room link");
      window.location.href = url.toString();
    } catch {
      setError("That does not look like a room link.");
    }
  }

  return (
    <main className="mx-auto max-w-2xl space-y-6 p-8">
      <h1 className="text-3xl font-semibold">GPU Collab</h1>
      <p className="text-white/70">Up to five people train one small model together. The host uploads a model definition and a training text; one device runs the whole model, and with two to five it is split into one pipeline stage per GPU. All GPU math runs in your browser with WebGPU.</p>
      <section className="panel space-y-3">
        <h2 className="font-medium">Create a room</h2>
        <label className="block text-sm text-white/60">Coordinator URL
          <input className="input mt-1 w-full" value={api} onChange={(e) => setApi(e.target.value)} />
        </label>
        <button className="btn" onClick={create} disabled={busy}>{busy ? "Creating…" : "Create room as host"}</button>
      </section>
      <form className="panel space-y-3" onSubmit={(e) => { e.preventDefault(); join(); }}>
        <h2 className="font-medium">Join a room</h2>
        <input className="input w-full" placeholder="Paste the join link" value={joinLink} onChange={(e) => setJoinLink(e.target.value)} aria-label="join link" />
        <button className="btn-ghost" type="submit" disabled={!joinLink.trim()}>Join</button>
      </form>
      {error && <p className="text-red-400">{error}</p>}
    </main>
  );
}
