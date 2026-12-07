import { fnv1a, mulberry32 } from "./rng";

/** Prepared CSV: numeric features in training order, followed by a zero-based class ID. */
export class ClassificationRows {
  private values: Float32Array;
  private labels: Uint32Array;

  constructor(text: string, private inputs: number, classes: number) {
    const lines = text.trim().split(/\r?\n/);
    this.values = new Float32Array(lines.length * inputs);
    this.labels = new Uint32Array(lines.length);
    for (const [i, line] of lines.entries()) {
      const cells = line.split(",");
      if (cells.length !== inputs + 1) throw new Error(`CSV row ${i + 1} needs ${inputs} features and one class ID`);
      for (const [j, cell] of cells.entries()) {
        const raw = cell.trim();
        const value = Number(raw);
        if (!/^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:e[+-]?\d+)?$/i.test(raw) || !Number.isFinite(Math.fround(value))) throw new Error(`Invalid number at row ${i + 1}, column ${j + 1}`);
        if (j < inputs) this.values[i * inputs + j] = value;
        else {
          if (!Number.isInteger(value) || value < 0 || value >= classes) throw new Error(`Row ${i + 1} needs a class ID from 0 to ${classes - 1}`);
          this.labels[i] = value;
        }
      }
    }
  }

  sampleBatch(seed: number, step: number, mb: number, batch: number) {
    const random = mulberry32(fnv1a(`${seed}:${step}:${mb}`));
    const features = new Float32Array(batch * this.inputs);
    const targets = new Uint32Array(batch);
    for (let i = 0; i < batch; i++) {
      const row = Math.floor(random() * this.labels.length);
      const offset = row * this.inputs;
      features.set(this.values.subarray(offset, offset + this.inputs), i * this.inputs);
      targets[i] = this.labels[row];
    }
    return { features, targets };
  }
}
