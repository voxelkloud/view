// The `nearFar` option: who decides `camera.near`.
//
// By default the view does, at ten point pitches. That is right for depth
// precision and wrong for a camera flown low over a sparse cloud, where ten
// pitches is tens of metres of nothing — and until this option existed the app
// could not say otherwise, because the view overwrote whatever it set.
import { describe, expect, it } from "vitest";
import { PointCloudView } from "./view.js";
import type { PointCloudViewOptions } from "./view.js";

/** autzen's COPC leaf pitch, the case that showed the problem. */
const PITCH = 2.27;

function view(options: Partial<PointCloudViewOptions> = {}) {
  const canvas = { width: 100, height: 100, clientWidth: 100, clientHeight: 100 };
  const v = new PointCloudView({
    canvas: canvas as unknown as HTMLCanvasElement,
    quality: false,
    ...options,
  });
  v.camera.position.set(0, 0, 50);
  const apply = (pitch: number): void =>
    (v as unknown as { applyNearFar(p: number): void }).applyNearFar(pitch);
  return { v, apply };
}

describe("nearFar", () => {
  it("puts the near plane ten pitches out by default", () => {
    const { v, apply } = view();
    apply(PITCH);
    expect(v.camera.near).toBeCloseTo(22.7, 6);
    expect(v.camera.far).toBeGreaterThan(v.camera.near + 9_000);
  });

  it("takes a smaller multiple", () => {
    const { v, apply } = view({ nearFar: { nearSpacingMultiple: 1 } });
    apply(PITCH);
    expect(v.camera.near).toBeCloseTo(PITCH, 6);
  });

  it("takes a ceiling in metres, for a walk-through", () => {
    const { v, apply } = view({ nearFar: { maxNear: 0.5 } });
    apply(PITCH);
    expect(v.camera.near).toBeCloseTo(0.5, 6);
  });

  it("honours a named ceiling even inside the 2x dead band", () => {
    // The camera starts at near = 1, and 0.5 is exactly 2x away: the
    // hysteresis alone would leave it at 1, twice what was asked for.
    const { v, apply } = view({ nearFar: { maxNear: 0.5 } });
    expect(v.camera.near).toBe(1);
    apply(PITCH);
    expect(v.camera.near).toBeLessThanOrEqual(0.5);
  });

  it("leaves the frustum alone when the app owns it", () => {
    const { v, apply } = view({ nearFar: false });
    v.camera.near = 0.25;
    v.camera.far = 777;
    v.camera.updateProjectionMatrix();
    const before = v.camera.projectionMatrix.clone();

    apply(PITCH);
    apply(PITCH / 64);

    expect(v.camera.near).toBe(0.25);
    expect(v.camera.far).toBe(777);
    expect(v.camera.projectionMatrix.equals(before)).toBe(true);
  });

  it("writes the projection it changed", () => {
    const { v, apply } = view();
    const before = v.camera.projectionMatrix.clone();
    apply(PITCH);
    expect(v.camera.projectionMatrix.equals(before)).toBe(false);
  });

  it("does not chase a change smaller than 2x", () => {
    const { v, apply } = view();
    apply(PITCH);
    const near = v.camera.near;
    // Half a level finer: a real change in the selection, and not enough to
    // be worth a new projection.
    apply(PITCH * 0.7);
    expect(v.camera.near).toBe(near);
    // A full two levels: now it moves.
    apply(PITCH / 4);
    expect(v.camera.near).toBeCloseTo((PITCH / 4) * 10, 6);
  });
});
