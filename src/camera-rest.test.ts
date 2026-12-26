// A camera that is standing still has to be SEEN to be standing still.
//
// The exact comparison this replaces never rests under OrbitControls, and the
// first describe below shows it with the real controls rather than asserting
// it: more than half of an arbitrary set of poses flip their last digit on
// every `update()`. The rest is the other half of the bargain — a tolerance
// must not swallow motion, however slow.
import { PerspectiveCamera, Vector3 } from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { describe, expect, it } from "vitest";
import { CAMERA_REST_EPSILON, cameraAtRest } from "./camera-rest.js";
import { PointCloudView } from "./view.js";

/** Enough of a DOM element for OrbitControls to attach to and never hear from. */
function element(): HTMLElement {
  const quiet = { addEventListener() {}, removeEventListener() {} };
  return {
    style: {},
    ...quiet,
    getRootNode: () => quiet,
    ownerDocument: quiet,
    clientWidth: 800,
    clientHeight: 600,
  } as unknown as HTMLElement;
}

const snapshot = (cam: PerspectiveCamera): number[] => [
  cam.position.x, cam.position.y, cam.position.z,
  cam.quaternion.x, cam.quaternion.y, cam.quaternion.z, cam.quaternion.w,
];

const atRest = (last: ArrayLike<number>, cam: PerspectiveCamera): boolean =>
  cameraAtRest(
    last,
    cam.position.x, cam.position.y, cam.position.z,
    cam.quaternion.x, cam.quaternion.y, cam.quaternion.z, cam.quaternion.w,
  );

/** Pose `k` of an arbitrary spread: Z up, a survey-sized offset from the origin. */
function orbiting(k: number, cam = new PerspectiveCamera(60, 1.5, 1, 1e5)) {
  cam.up.set(0, 0, 1);
  const a = k * 0.7391;
  const b = 0.2 + (k % 13) * 0.1;
  const r = 50 + k * 37.3;
  const target = new Vector3(1713.3 + k, 2343.7 - k * 0.3, 18.2);
  cam.position.set(
    target.x + r * Math.cos(a) * Math.sin(b),
    target.y + r * Math.sin(a) * Math.sin(b),
    target.z + r * Math.cos(b),
  );
  const controls = new OrbitControls(cam, element());
  controls.enableDamping = true;
  controls.dampingFactor = 0.08;
  controls.target.copy(target);
  // Let the damping run out, so what is left is the round trip and nothing else.
  for (let i = 0; i < 50; i++) controls.update();
  return { cam, controls };
}

describe("OrbitControls, standing still", () => {
  it("does not hold the camera bit-for-bit still, which is the whole problem", () => {
    let restless = 0;
    for (let k = 0; k < 100; k++) {
      const { cam, controls } = orbiting(k);
      const start = snapshot(cam);
      let changed = false;
      for (let i = 0; i < 50 && !changed; i++) {
        controls.update();
        changed = snapshot(cam).some((v, j) => v !== start[j]);
      }
      if (changed) restless++;
    }
    // Measured at 54 of 100 on three 0.180. The exact number is three's
    // business; that it is not zero is the reason this module exists.
    expect(restless).toBeGreaterThan(0);
  });

  it("is at rest by the tolerant test, in every pose and on every update", () => {
    for (let k = 0; k < 100; k++) {
      const { cam, controls } = orbiting(k);
      const drawn = snapshot(cam);
      for (let i = 0; i < 200; i++) {
        controls.update();
        // Against the DRAWN pose throughout, as the view compares: a jitter
        // that wandered would add up here and eventually fail.
        expect(atRest(drawn, cam)).toBe(true);
      }
    }
  });
});

describe("cameraAtRest", () => {
  const far = [2900.123, -4100.456, 80.789, 0.1, 0.2, 0.3, 0.9273618495495703];
  const moved = (dp: number, dq = 0): boolean =>
    !cameraAtRest(far, far[0]! + dp, far[1]!, far[2]!, far[3]! + dq, far[4]!, far[5]!, far[6]!);

  it("is at rest when nothing changed", () => {
    expect(moved(0)).toBe(false);
  });

  it("ignores a flip in the last digits", () => {
    expect(moved(far[0]! * 2e-15)).toBe(false);
    expect(moved(0, 2e-16)).toBe(false);
  });

  it("sees a micrometre of real travel, kilometres from the origin", () => {
    expect(moved(1e-6)).toBe(true);
  });

  it("sees a rotation far too small to show", () => {
    // 1e-9 in a quaternion component is 2e-9 rad: a millionth of a pixel.
    expect(moved(0, 1e-9)).toBe(true);
  });

  it("measures the noise against the camera's distance, not each component's own size", () => {
    // z is small and x is large: noise the size of x's last digit, landing in
    // z, is still noise.
    const noise = far[0]! * 2e-15;
    expect(cameraAtRest(far, far[0]!, far[1]!, far[2]! + noise, far[3]!, far[4]!, far[5]!, far[6]!)).toBe(true);
  });

  it("is not fooled near the origin, where a relative test would be too tight or too loose", () => {
    const origin = [0, 0, 0, 0, 0, 0, 1];
    expect(cameraAtRest(origin, 1e-13, 0, 0, 0, 0, 0, 1)).toBe(true);
    expect(cameraAtRest(origin, 1e-6, 0, 0, 0, 0, 0, 1)).toBe(false);
  });

  it("catches a drift too slow to see in any one frame", () => {
    // A nanometre a frame is below the tolerance here (2.9e-8 m), so no single
    // step is a move. Measured against the pose last drawn, they add up.
    const step = 1e-9;
    expect(moved(step)).toBe(false);
    let frames = 0;
    while (!moved(step * frames) && frames < 10_000) frames++;
    expect(frames).toBeLessThan(100);
    // And once drawn, the reference moves up: from the new pose the camera is
    // at rest again, rather than permanently "moving".
    const now = [...far];
    now[0] = far[0]! + step * frames;
    expect(cameraAtRest(now, now[0]!, now[1]!, now[2]!, now[3]!, now[4]!, now[5]!, now[6]!)).toBe(true);
  });

  it("keeps a tolerance that is small", () => {
    expect(CAMERA_REST_EPSILON).toBeLessThanOrEqual(1e-9);
    expect(CAMERA_REST_EPSILON).toBeGreaterThan(1e-14);
  });
});

describe("PointCloudView under OrbitControls", () => {
  /** A view that has just drawn a frame of a converged scene, with controls on its camera. */
  function settled(k: number) {
    const canvas = { width: 100, height: 100, clientWidth: 100, clientHeight: 100 };
    const view = new PointCloudView({
      canvas: canvas as unknown as HTMLCanvasElement,
      quality: false,
    });
    const { controls } = orbiting(k, view.camera);
    const i = view as unknown as {
      initialized: boolean;
      dirty: boolean;
      lastCam: Float64Array;
      lastProj: Float64Array;
    };
    i.initialized = true;
    i.dirty = false;
    i.lastCam.set(snapshot(view.camera));
    view.camera.updateProjectionMatrix();
    i.lastProj.set(view.camera.projectionMatrix.elements);
    return { view, controls };
  }

  it("stops asking for frames once the camera rests, in the poses that never sit still", () => {
    let checked = 0;
    for (let k = 0; k < 100; k++) {
      const { view, controls } = settled(k);
      for (let n = 0; n < 60; n++) {
        controls.update();
        expect(view.needsRender).toBe(false);
        checked++;
      }
    }
    expect(checked).toBe(6000);
  });

  it("asks for a frame the moment the controls really turn the camera", () => {
    const { view, controls } = settled(7);
    // The smallest step a wheel or a drag could plausibly produce.
    controls.target.x += 1e-4;
    controls.update();
    expect(view.needsRender).toBe(true);
  });

  it("asks for a frame after a creep it would not have noticed one step at a time", () => {
    const { view } = settled(7);
    let frames = 0;
    while (!view.needsRender && frames < 10_000) {
      view.camera.position.x += 1e-9;
      frames++;
    }
    expect(view.needsRender).toBe(true);
    expect(frames).toBeGreaterThan(1);
    expect(frames).toBeLessThan(200);
  });
});
