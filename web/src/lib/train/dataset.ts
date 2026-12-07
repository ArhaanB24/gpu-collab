/**
 * Character-level corpus built from the host's uploaded text. Separate from the runtime so batch
 * sampling stays a pure function of (corpus, seed, step, microbatch), identical on every device.
 */
import { fnv1a, mulberry32 } from "./rng";

export interface Batch {
  ids: Uint32Array;
  targets: Uint32Array;
}

export class Corpus {
  readonly vocab: number;
  /** Token id i is chars[i]; needed to interpret saved weights. */
  readonly chars: string[];
  private readonly tokens: Uint16Array;

  constructor(text: string, tokenizer?: import("./bpe").ByteBpe) {
    if (tokenizer) {
      this.chars = [];
      this.vocab = 256 + tokenizer.merges.length;
      this.tokens = new Uint16Array(text.length);
      for (let i = 0; i < text.length; i++) this.tokens[i] = text.charCodeAt(i);
      return;
    }
    const chars = [...new Set(text)].sort();
    const index = new Map(chars.map((c, i) => [c, i]));
    this.chars = chars;
    this.vocab = chars.length;
    // Count Unicode code points without allocating a second array of the whole corpus.
    let length = 0;
    for (const _char of text) length++;
    this.tokens = new Uint16Array(length);
    let offset = 0;
    for (const char of text) this.tokens[offset++] = index.get(char)!;
  }

  get length(): number {
    return this.tokens.length;
  }

  /** Deterministic batch: same (seed, step, mb) yields the same tokens on every device. */
  sampleBatch(seed: number, step: number, mb: number, batch: number, seqLen: number): Batch {
    const rand = mulberry32(fnv1a(`${seed}:${step}:${mb}`));
    const ids = new Uint32Array(batch * seqLen);
    const targets = new Uint32Array(batch * seqLen);
    const maxStart = this.tokens.length - seqLen - 1;
    for (let b = 0; b < batch; b++) {
      const start = Math.floor(rand() * maxStart);
      for (let t = 0; t < seqLen; t++) {
        ids[b * seqLen + t] = this.tokens[start + t];
        targets[b * seqLen + t] = this.tokens[start + t + 1];
      }
    }
    return { ids, targets };
  }
}
