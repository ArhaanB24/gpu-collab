"use client";

/**
 * Copy-to-clipboard button with visible feedback. navigator.clipboard only exists on secure
 * origins (https or localhost), so a room opened over a LAN IP needs the execCommand fallback.
 */
import { useState } from "react";

const FEEDBACK_MS = 2000;

async function copyText(text: string): Promise<boolean> {
  try {
    await navigator.clipboard.writeText(text);
    return true;
  } catch {
    const area = Object.assign(document.createElement("textarea"), { value: text });
    area.style.position = "fixed";
    area.style.opacity = "0";
    document.body.appendChild(area);
    area.select();
    const ok = document.execCommand("copy");
    area.remove();
    return ok;
  }
}

export function CopyButton({ text, label, className = "btn-ghost" }: { text: string; label: string; className?: string }) {
  const [status, setStatus] = useState<"idle" | "copied" | "failed">("idle");
  const onClick = async () => {
    setStatus((await copyText(text)) ? "copied" : "failed");
    setTimeout(() => setStatus("idle"), FEEDBACK_MS);
  };
  return (
    <button type="button" className={className} onClick={onClick} aria-live="polite">
      {status === "copied" ? "Copied ✓" : status === "failed" ? "Copy failed — select the text" : label}
    </button>
  );
}
