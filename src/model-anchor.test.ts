// A scene with a MODEL and no cloud: the model answers for cloud 0.
//
// A converted floor plan opens on its own, with no point cloud beside it. A
// viewer written around "cloud 0" asks the view where to orbit, where the
// ground is and what to frame — and used to be told the origin, `undefined`
// and nothing, over a model that was right there.
import { BoxGeometry, Group, Mesh, MeshBasicMaterial } from "three";
import { describe, expect, it } from "vitest";
import { PointCloudView } from "./view.js";

function view(): PointCloudView {
  const canvas = { width: 100, height: 100, clientWidth: 100, clientHeight: 100 };
  return new PointCloudView({
    canvas: canvas as unknown as HTMLCanvasElement,
    quality: false,
  });
}

/** A 4 x 6 x 2 box centred on (10, 20, 5): spans z 4..6. */
function box(): Mesh {
  const mesh = new Mesh(new BoxGeometry(4, 6, 2), new MeshBasicMaterial());
  mesh.position.set(10, 20, 5);
  return mesh;
}

describe("a model with no cloud", () => {
  it("is the orbit target", () => {
    const v = view();
    expect(v.setModel(box())).toBeGreaterThan(0);
    const t = v.targetFor(0);
    expect([t.x, t.y, t.z]).toEqual([10, 20, 5]);
  });

  it("gives its floor as the ground", () => {
    const v = view();
    v.setModel(box());
    expect(v.groundZ(0)).toBeCloseTo(4, 6);
  });

  it("is what frameCloud and frameClouds frame", () => {
    for (const frame of ["frameCloud", "frameClouds"] as const) {
      const v = view();
      v.setModel(box());
      const before = v.camera.position.clone();
      v[frame]();
      // The camera moved, and it is now looking at the model from outside it.
      expect(v.camera.position.equals(before)).toBe(false);
      const t = v.targetFor(0);
      expect(v.camera.position.distanceTo(t)).toBeGreaterThan(3);
      const c = v.targetForClouds();
      expect([c.x, c.y, c.z]).toEqual([10, 20, 5]);
    }
  });

  it("reads the model where the scene graph puts it, not where its geometry was built", () => {
    const v = view();
    const parent = new Group();
    parent.position.set(100, 0, 0);
    parent.add(box());
    v.setModel(parent);
    const t = v.targetFor(0);
    expect([t.x, t.y, t.z]).toEqual([110, 20, 5]);
  });

  it("answers for index 0 only", () => {
    const v = view();
    v.setModel(box());
    const t = v.targetFor(1);
    expect([t.x, t.y, t.z]).toEqual([0, 0, 0]);
    expect(v.groundZ(1)).toBeUndefined();
  });
});

describe("no model and no cloud", () => {
  it("answers as it always did", () => {
    const v = view();
    const t = v.targetFor(0);
    expect([t.x, t.y, t.z]).toEqual([0, 0, 0]);
    expect(v.groundZ(0)).toBeUndefined();
    const before = v.camera.position.clone();
    v.frameCloud(0);
    expect(v.camera.position.equals(before)).toBe(true);
  });

  it("is not anchored by a model with no geometry", () => {
    const v = view();
    expect(v.setModel(new Group())).toBe(0);
    expect(v.groundZ(0)).toBeUndefined();
  });
});

describe("a model beside a cloud", () => {
  it("is a guest: the cloud answers, even when it has nothing to say yet", () => {
    const v = view();
    v.setModel(box());
    // A cloud whose ground estimate is not in yet. The model's floor must not
    // be offered in its place: with a cloud in the scene the cloud defines
    // origin, ground and framing.
    (v as unknown as { clouds: unknown[] }).clouds.push({
      groundLevel: { get: () => undefined },
    });
    expect(v.groundZ(0)).toBeUndefined();
  });
});
