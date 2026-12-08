"use client";

/** Landing page: create a room (becomes host) or paste a join link. */
import { useState } from "react";
import { buildLink, defaultApiBase, isDevTunnel, parseLink } from "@/lib/room/links";

export default function Home() {
  const [joinLink, setJoinLink] = useState("");
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);

  async function create() {
    const api = isDevTunnel(window.location.hostname) ? window.location.origin : defaultApiBase();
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
      <p className="text-white/70">Train one model with up to five people, using the GPU in each person’s laptop. Set up your model, add training data, and share an invite. Everyone joins from their browser.</p>
      <section className="panel space-y-3">
        <h2 className="font-medium">Create a room</h2>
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
