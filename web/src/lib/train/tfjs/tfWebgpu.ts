/**
 * Points TF.js's WebGPU backend at a GPUDevice we created ourselves. Owning the device keeps our
 * device.lost / uncapturederror handling and lets us request the adapter's full limits. The
 * backend's kernels are registered under the name "webgpu", so ours must replace that entry:
 * a backend under a new name would find no kernels (verified in Chromium, 2026-12-03).
 */
import * as tf from "@tensorflow/tfjs";
import { WebGPUBackend } from "@tensorflow/tfjs-backend-webgpu";

export async function installTfWebgpu(device: GPUDevice): Promise<void> {
  if (tf.findBackendFactory("webgpu")) tf.removeBackend("webgpu");
  tf.registerBackend("webgpu", () => new WebGPUBackend(device));
  if (!(await tf.setBackend("webgpu"))) throw new Error("TF.js could not start its WebGPU backend on this device");
}

/**
 * Disposed tensors go to the backend's buffer pool, which only destroys them when the backend
 * itself is disposed; re-registering it does that. Without this, a big run's (or a failed
 * probe's) memory stays held and the next run can be wrongly reported as not fitting.
 */
export async function releaseGpuMemory(device: GPUDevice): Promise<void> {
  await installTfWebgpu(device);
}
