// `dispose`, and the race with `init`, over a device that records what was
// done to it.
//
// The fake accepts every WebGPU call and performs none — which is, usefully,
// also how a LOST device behaves. It is enough to answer the two questions a
// leak turns on: was the device destroyed, and was the reader released.
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { GPU_FLAG_GLOBALS, fakeGpu } from "./__fixtures__/fake-gpu.js";
import { PointCloudView } from "./view.js";

/** Anything, callable and indexable, that returns more of itself. */
const FLAGS = GPU_FLAG_GLOBALS;

describe("PointCloudView.dispose", () => {
  beforeEach(() => {
    for (const name of FLAGS) vi.stubGlobal(name, new Proxy({}, { get: () => 1 }));
  });
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it("destroys the device it opened", async () => {
    const { gpu, canvas, destroy } = fakeGpu();
    vi.stubGlobal("navigator", { gpu });
    const view = new PointCloudView({ canvas, quality: false });
    await view.init();
    expect(view.rasterizer).toBe("compute");
    expect(destroy).not.toHaveBeenCalled();

    view.dispose();
    expect(destroy).toHaveBeenCalledOnce();
    // Idempotent: nothing left to release, and nothing thrown for trying.
    view.dispose();
    expect(destroy).toHaveBeenCalledOnce();
  });

  it("destroys a device that init created AFTER dispose had already run", async () => {
    const { gpu, canvas, destroy } = fakeGpu();
    vi.stubGlobal("navigator", { gpu });
    const view = new PointCloudView({ canvas, quality: false });

    // The unmount-before-the-effect-settled case: `init` is parked on the
    // adapter when `dispose` runs, and finds nothing to release.
    const pending = view.init();
    view.dispose();
    expect(destroy).not.toHaveBeenCalled();

    await pending;
    expect(destroy).toHaveBeenCalledOnce();
    // And the view stays inert rather than half-alive.
    expect(view.needsRender).toBe(false);
    expect(view.renderFrame()).toBe(false);
  });

  it("releases each cloud's reader, and aborts what is in flight", () => {
    const { canvas } = fakeGpu();
    const view = new PointCloudView({ canvas, quality: false });
    const reader = { dispose: vi.fn() };
    const controller = new AbortController();
    const sink = { dispose: vi.fn() };
    (view as unknown as { clouds: unknown[] }).clouds.push({
      inFlight: new Map([[3, controller]]),
      pending: [{}],
      queued: new Set([3]),
      reader,
      sink,
      cut: { dispose: vi.fn() },
      object: {},
    });

    view.dispose();
    expect(reader.dispose).toHaveBeenCalledOnce();
    expect(sink.dispose).toHaveBeenCalledOnce();
    expect(controller.signal.aborted).toBe(true);
  });
});
