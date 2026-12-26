import { describe, expect, it } from "vitest";
import { createStandInScratch, markStandIns } from "./stand-in.js";
import type { StandInNode } from "./stand-in.js";

// root(0) -> a(1) -> b(2) -> c(3); root -> d(4)
function tree(): StandInNode[] {
  const root: StandInNode = { index: 0, parent: undefined };
  const a: StandInNode = { index: 1, parent: root };
  const b: StandInNode = { index: 2, parent: a };
  const c: StandInNode = { index: 3, parent: b };
  const d: StandInNode = { index: 4, parent: root };
  return [root, a, b, c, d];
}

function run(resident: number[], selected: number[], unexpected: number[] = []) {
  const nodes = tree();
  const s = createStandInScratch(0);
  const n = markStandIns(
    nodes.length,
    (i) => nodes[i],
    Int32Array.from(selected),
    selected.length,
    (i) => resident.includes(i),
    (i) => !unexpected.includes(i),
    s,
  );
  const marked = nodes.map((x) => x.index).filter((i) => s.stamp[i] === s.epoch);
  return { n, marked };
}

describe("markStandIns", () => {
  it("marks nothing once every selected node is resident", () => {
    expect(run([0, 1, 2, 3, 4], [0, 1, 2, 3, 4])).toEqual({ n: 0, marked: [] });
  });

  it("marks the parent of a selected node that has not landed", () => {
    expect(run([0, 1], [0, 1, 2])).toEqual({ n: 1, marked: [1] });
  });

  it("marks the NEAREST resident ancestor when several levels are missing", () => {
    expect(run([0], [0, 1, 2, 3])).toEqual({ n: 1, marked: [0] });
  });

  it("counts a node once however many descendants it covers for", () => {
    expect(run([0], [0, 1, 4])).toEqual({ n: 1, marked: [0] });
  });

  it("does not cover for a node nothing will arrive for", () => {
    expect(run([0, 1], [0, 1, 2], [2])).toEqual({ n: 0, marked: [] });
  });

  it("marks nothing when no ancestor is resident", () => {
    expect(run([], [0, 1])).toEqual({ n: 0, marked: [] });
  });

  it("forgets last frame's marks", () => {
    const nodes = tree();
    const s = createStandInScratch(0);
    const sel = Int32Array.from([0, 1, 2]);
    let resident = [0, 1];
    const go = () =>
      markStandIns(nodes.length, (i) => nodes[i], sel, 3, (i) => resident.includes(i), () => true, s);
    expect(go()).toBe(1);
    resident = [0, 1, 2];
    expect(go()).toBe(0);
    expect(s.stamp[1] === s.epoch).toBe(false);
  });
});
