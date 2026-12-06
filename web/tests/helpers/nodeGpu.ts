/** Node WebGPU (Dawn) device for running TF.js on the real GPU in scripts; null when unavailable. */
import { requestGpu } from "@/lib/train/webgpuBackend";

// Dawn's Node bindings crash if the GPU instance is garbage-collected while a device is alive.
const keepAlive: unknown[] = [];

export async function tryNodeGpuDevice(): Promise<GPUDevice | null> {
  try {
    const { create, globals } = await import("webgpu");
    Object.assign(globalThis, globals);
    const gpu = create([]) as unknown as GPU;
    // TF.js refuses to construct its WebGPU backend unless navigator.gpu exists, as it does in browsers.
    Object.defineProperty(globalThis.navigator, "gpu", { value: gpu, configurable: true });
    const { device } = await requestGpu(gpu);
    keepAlive.push(gpu, device);
    return device;
  } catch (e) {
    console.warn("Node WebGPU unavailable:", (e as Error).message);
    return null;
  }
}
