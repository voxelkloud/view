// `needsRender` and `renderIfNeeded`, without a GPU.
//
// Both are pure reads of the view's own state, so a view built over a canvas
// stub and marked initialised is enough to reach every branch. What this
// cannot cover is that `renderFrame` leaves that state the way these tests set
// it up — that half is checked in a browser.
import { describe, expect, it, vi } from "vitest";
import { PointCloudView } from "./view.js";

interface Internals {
  initialized: boolean;
  disposed: boolean;
  dirty: boolean;
  lostInfo: unknown;
  lastCam: Float64Array;
  lastProj: Float64Array;
  lastFrameAt: number;
  frame: number;
  stillFrames: number;
  auto: { settled: boolean } | undefined;
  clouds: unknown[];
}

/** A view that has just drawn a frame of a converged, still scene. */
function settledView(options: Record<string, unknown> = {}) {
  const canvas = { width: 100, height: 100, clientWidth: 100, clientHeight: 100 };
  const view = new PointCloudView({
    canvas: canvas as unknown as HTMLCanvasElement,
    quality: false,
    ...options,
  });
  const i = view as unknown as Internals;
  i.initialized = true;
  i.dirty = false;
  const snapshot = (): void => {
    const p = view.camera.position;
    const q = view.camera.quaternion;
    i.lastCam.set([p.x, p.y, p.z, q.x, q.y, q.z, q.w]);
    i.lastProj.set(view.camera.projectionMatrix.elements);
  };
  snapshot();
  i.stillFrames = 1_000;
  return { view, i, snapshot };
}

function cloud(over: Record<string, unknown> = {}) {
  return {
    pending: [],
    retryAt: new Map<number, number>(),
    lastSeen: new Map<number, number>(),
    selection: { needsExpandCount: 0 },
    ...over,
  };
}

describe("needsRender", () => {
  it("is false for a still camera over a converged scene", () => {
    const { view, i } = settledView();
    i.clouds.push(cloud());
    expect(view.needsRender).toBe(false);
  });

  it("is false before init, after dispose and after the device is lost", () => {
    const a = settledView();
    a.i.initialized = false;
    a.i.dirty = true;
    expect(a.view.needsRender).toBe(false);

    const b = settledView();
    b.i.dirty = true;
    b.i.disposed = true;
    expect(b.view.needsRender).toBe(false);

    const c = settledView();
    c.i.dirty = true;
    c.i.lostInfo = { reason: "destroyed", message: "", afterSeconds: 1 };
    expect(c.view.needsRender).toBe(false);
  });

  it("is true after invalidate", () => {
    const { view } = settledView();
    view.invalidate();
    expect(view.needsRender).toBe(true);
  });

  it("notices the camera moving and turning", () => {
    const moved = settledView();
    moved.view.camera.position.x += 0.001;
    expect(moved.view.needsRender).toBe(true);

    const turned = settledView();
    turned.view.camera.rotateY(0.001);
    expect(turned.view.needsRender).toBe(true);
  });

  it("notices the projection changing without the camera moving", () => {
    const { view } = settledView();
    view.camera.fov += 5;
    view.camera.updateProjectionMatrix();
    expect(view.needsRender).toBe(true);
  });

  it("is true after a setter", () => {
    const { view } = settledView();
    view.setPointBudget(1_000_000);
    expect(view.needsRender).toBe(true);
  });

  it("keeps drawing while decoded nodes wait for the upload budget", () => {
    const { view, i } = settledView();
    i.clouds.push(cloud({ pending: [{}] }));
    expect(view.needsRender).toBe(true);
  });

  it("keeps drawing while a failed node that is still selected waits out its backoff", () => {
    const { view, i } = settledView();
    i.frame = 40;
    i.clouds.push(cloud({ retryAt: new Map([[7, 120]]), lastSeen: new Map([[7, 40]]) }));
    expect(view.needsRender).toBe(true);
  });

  it("does not keep drawing for a retry on a node the camera has left", () => {
    const { view, i } = settledView();
    i.frame = 40;
    // Failed at frame 12, last selected then, and never since.
    i.clouds.push(cloud({ retryAt: new Map([[7, 120]]), lastSeen: new Map([[7, 12]]) }));
    expect(view.needsRender).toBe(false);
  });

  it("keeps drawing while a hierarchy page is awaited", () => {
    const { view, i } = settledView();
    i.clouds.push(cloud({ selection: { needsExpandCount: 2 } }));
    expect(view.needsRender).toBe(true);
  });

  it("keeps drawing until automatic quality has settled", () => {
    const { view, i } = settledView();
    i.auto = { settled: false };
    expect(view.needsRender).toBe(true);
    i.auto = { settled: true };
    expect(view.needsRender).toBe(false);
  });

  it("keeps drawing while GPU timing is on, since readbacks lag the frame", () => {
    const { view } = settledView({ gpuTiming: true });
    expect(view.needsRender).toBe(true);
  });

  it("draws the frames that restore the moving budget, and then stops", () => {
    const { view, i } = settledView({ movingBudgetScale: 0.5, movingSettleFrames: 6 });
    i.stillFrames = 2;
    expect(view.needsRender).toBe(true);
    i.stillFrames = 6;
    expect(view.needsRender).toBe(false);
  });

  it("ignores the settle counter when no moving budget is configured", () => {
    const { view, i } = settledView();
    i.stillFrames = 0;
    expect(view.needsRender).toBe(false);
  });
});

describe("renderIfNeeded", () => {
  it("skips the frame and forgets the last frame time", () => {
    const { view, i } = settledView();
    const draw = vi.spyOn(view, "renderFrame").mockReturnValue(true);
    i.lastFrameAt = 1234;
    expect(view.renderIfNeeded()).toBe(false);
    expect(draw).not.toHaveBeenCalled();
    // A gap is not a slow frame: the next sample must not span it.
    expect(i.lastFrameAt).toBe(0);
  });

  it("draws when the picture is stale and reports what renderFrame reports", () => {
    const { view, i } = settledView();
    const draw = vi.spyOn(view, "renderFrame").mockReturnValue(true);
    i.lastFrameAt = 1234;
    view.invalidate();
    expect(view.renderIfNeeded()).toBe(true);
    expect(draw).toHaveBeenCalledOnce();
    expect(i.lastFrameAt).toBe(1234);
  });
});
