function download(filename: string, blob: Blob): void {
  const url = URL.createObjectURL(blob);
  const a = Object.assign(document.createElement("a"), { href: url, download: filename });
  a.click();
  URL.revokeObjectURL(url);
}

export const downloadText = (filename: string, text: string) =>
  download(filename, new Blob([text], { type: "application/x-ndjson" }));

/** Parts become one Blob without first being copied into a single buffer (large models). */
export const downloadParts = (filename: string, parts: ArrayBuffer[]) =>
  download(filename, new Blob(parts, { type: "application/octet-stream" }));
