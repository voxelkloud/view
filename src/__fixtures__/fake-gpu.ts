// A WebGPU that accepts every call and performs none, for tests that need the
// view to get through `init` without a device. Which is, usefully, also how a
// LOST device behaves.
import { vi } from "vitest";

const plain: unknown = anything();
function child(): unknown {
  return plain ?? anything();
}

function anything(overrides: Record<string | symbol, unknown> = {}): unknown {
  const target = function () {} as unknown as Record<string | symbol, unknown>;
  const proxy: unknown = new Proxy(target, {
    get(_t, key) {
      if (key in overrides) return overrides[key];
      // NOT a thenable: `await proxy` must hand the proxy back, not call it.
      if (key === "then") return undefined;
      if (key === Symbol.toPrimitive) return () => 1;
      if (key === Symbol.iterator) return undefined;
      // A CHILD, not this object again: a buffer the device handed out must
      // not answer `destroy()` with the device's own spy.
      return child();
    },
    apply: () => child(),
    construct: () => child() as object,
  });
  return proxy;
}

export function fakeGpu() {
  const destroy = vi.fn();
  const device = anything({
    destroy,
    // Never lost, never resolved.
    lost: new Promise(() => {}),
    features: { has: () => false },
    limits: { maxStorageBufferBindingSize: 1 << 27, maxBufferSize: 1 << 28 },
    addEventListener: () => {},
    createShaderModule: () =>
      anything({ getCompilationInfo: () => Promise.resolve({ messages: [] }) }),
  });
  const adapter = {
    features: { has: () => false },
    limits: { maxStorageBufferBindingSize: 1 << 27, maxBufferSize: 1 << 28 },
    info: { vendor: "fake" },
    requestDevice: async () => device,
  };
  const gpu = {
    requestAdapter: async () => adapter,
    getPreferredCanvasFormat: () => "bgra8unorm",
  };
  const context = { configure: () => {}, getCurrentTexture: () => anything() };
  const canvas = {
    width: 100,
    height: 100,
    clientWidth: 100,
    clientHeight: 100,
    getContext: (kind: string) => (kind === "webgpu" ? context : null),
  } as unknown as HTMLCanvasElement;
  return { gpu, canvas, destroy };
}

/** The WebGPU flag namespaces the compute path reads as globals. */
export const GPU_FLAG_GLOBALS = ["GPUBufferUsage", "GPUShaderStage", "GPUTextureUsage", "GPUMapMode"] as const;

/** Stub the flag namespaces and `navigator.gpu`. Undo with `vi.unstubAllGlobals()`. */
export function stubGpuGlobals(gpu: unknown): void {
  for (const name of GPU_FLAG_GLOBALS) vi.stubGlobal(name, new Proxy({}, { get: () => 1 }));
  vi.stubGlobal("navigator", { gpu });
}
