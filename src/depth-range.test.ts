// The near plane the SCHEDULER culls against has to be the near plane of the
// matrix it was handed.
//
// The matrix is three's, and three builds a camera for WebGL depth (-1..1)
// unless its own renderer switches it. The compute path has no three renderer
// and used to declare 0..1 anyway, because the API it draws with is WebGPU —
// which moved the scheduler's near plane out to roughly twice `near` and
// culled every node in between. A small cloud close to the camera drew a
// tenth of itself and reported `limitedBy: "complete"`.
import { PerspectiveCamera, WebGLCoordinateSystem, WebGPUCoordinateSystem } from "three";
import { afterEach, describe, expect, it, vi } from "vitest";
import { fakeGpu, stubGpuGlobals } from "./__fixtures__/fake-gpu.js";
import { depthRangeOf, extractFrustumPlanes, intersectsAabb } from "./lod/frustum.js";
import type { DepthRange } from "./lod/frustum.js";
import { PointCloudObject3D } from "./object.js";
import { PointCloudView } from "./view.js";

const NEAR = 1;

/** A camera at the origin looking down -Z, and its clip-from-world matrix. */
function camera(coordinateSystem: number): PerspectiveCamera {
  const cam = new PerspectiveCamera(60, 1, NEAR, 100);
  cam.coordinateSystem = coordinateSystem as typeof cam.coordinateSystem;
  cam.updateProjectionMatrix();
  cam.updateMatrixWorld(true);
  return cam;
}

/** Is a small box centred `depth` in front of the camera inside the frustum? */
function sees(cam: PerspectiveCamera, range: DepthRange, depth: number): boolean {
  const m = cam.projectionMatrix.clone().multiply(cam.matrixWorldInverse);
  const planes = extractFrustumPlanes(m.elements, new Float64Array(24), range);
  const h = 0.05;
  return intersectsAabb(planes, -h, -h, -depth - h, h, h, -depth + h);
}

describe("depthRangeOf", () => {
  it("reads the convention off three's own constants", () => {
    expect(depthRangeOf(WebGLCoordinateSystem)).toBe("minus-one-to-one");
    expect(depthRangeOf(WebGPUCoordinateSystem)).toBe("zero-to-one");
  });

  it.each([
    ["WebGL", WebGLCoordinateSystem],
    ["WebGPU", WebGPUCoordinateSystem],
  ])("keeps what sits between near and twice near, for a %s camera", (_name, cs) => {
    const cam = camera(cs);
    const range = depthRangeOf(cam.coordinateSystem);
    // The band the bug removed.
    expect(sees(cam, range, NEAR * 1.2)).toBe(true);
    expect(sees(cam, range, NEAR * 1.8)).toBe(true);
    // And the near plane is still a near plane.
    expect(sees(cam, range, NEAR * 0.5)).toBe(false);
    expect(sees(cam, range, NEAR * 10)).toBe(true);
  });

  it("documents the failure: a WebGL matrix read as 0..1 loses that band", () => {
    const cam = camera(WebGLCoordinateSystem);
    expect(sees(cam, "zero-to-one", NEAR * 1.2)).toBe(false);
    expect(sees(cam, "zero-to-one", NEAR * 1.8)).toBe(false);
  });
});

describe("PointCloudView, the planes it hands the scheduler", () => {
  /** Run the view's own per-cloud camera fold and return the planes it wrote. */
  function planesFor(configure: (view: PointCloudView) => void): Float64Array {
    const canvas = { width: 100, height: 100, clientWidth: 100, clientHeight: 100 };
    const view = new PointCloudView({
      canvas: canvas as unknown as HTMLCanvasElement,
      quality: false,
    });
    configure(view);
    view.camera.near = NEAR;
    view.camera.far = 100;
    view.camera.position.set(0, 0, 0);
    view.camera.lookAt(0, 0, -1);
    view.camera.updateProjectionMatrix();
    view.camera.updateMatrixWorld(true);
    const origin = [0, 0, 0] as const;
    const object = new PointCloudObject3D(origin, origin);
    object.updateMatrixWorld(true);
    const handle = {
      object,
      hierarchy: { pointSpacingAt: () => 0.01, maxLevel: 3, nodeCount: 1 },
      minPitchWorld: 1,
      scannedNodes: 0,
      cam: { clipFromAbs: new Float64Array(16), reversedDepth: false },
      scratch: { planes: new Float64Array(24) },
    };
    (view as unknown as { buildCameraState(h: unknown): void }).buildCameraState(handle);
    return handle.scratch.planes;
  }

  const band = (planes: Float64Array): boolean =>
    intersectsAabb(planes, -0.05, -0.05, -1.25, 0.05, 0.05, -1.15);

  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it("keeps the near band after a real compute init, which has no three renderer", async () => {
    // THE REGRESSION. `init` over a device is what used to declare 0..1 for a
    // camera three had built for -1..1, so this goes through `init` itself
    // rather than setting up the state it is supposed to leave behind.
    const { gpu, canvas } = fakeGpu();
    stubGpuGlobals(gpu);
    const view = new PointCloudView({ canvas, quality: false });
    await view.init();
    expect(view.rasterizer).toBe("compute");

    view.camera.near = NEAR;
    view.camera.far = 100;
    view.camera.position.set(0, 0, 0);
    view.camera.lookAt(0, 0, -1);
    view.camera.updateProjectionMatrix();
    view.camera.updateMatrixWorld(true);
    const origin = [0, 0, 0] as const;
    const object = new PointCloudObject3D(origin, origin);
    object.updateMatrixWorld(true);
    const handle = {
      object,
      hierarchy: { pointSpacingAt: () => 0.01, maxLevel: 3, nodeCount: 1 },
      minPitchWorld: 1,
      scannedNodes: 0,
      cam: { clipFromAbs: new Float64Array(16), reversedDepth: false },
      scratch: { planes: new Float64Array(24) },
    };
    (view as unknown as { buildCameraState(h: unknown): void }).buildCameraState(handle);
    expect(band(handle.scratch.planes)).toBe(true);
    view.dispose();
  });

  it("keeps it on the WebGL 2 points path", () => {
    expect(band(planesFor((view) => (view.rasterizer = "points")))).toBe(true);
  });

  it("follows the camera when three's renderer has switched it to WebGPU depth", () => {
    // The instanced path, after its first render.
    const planes = planesFor((view) => {
      view.rasterizer = "instanced";
      view.camera.coordinateSystem = WebGPUCoordinateSystem;
    });
    expect(band(planes)).toBe(true);
    // Still culling in front of the near plane, so this is not a frustum that
    // simply lets everything through.
    expect(intersectsAabb(planes, -0.05, -0.05, -0.55, 0.05, 0.05, -0.45)).toBe(false);
  });
});
