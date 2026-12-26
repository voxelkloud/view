// A node that loads with NO points is remembered, not fetched again.
//
// The tree promised points and the reader found none — the ordinary case under
// a GPS-time window, where a node holds two passes either side of it. Nothing
// is attached, so the node never becomes resident, and before this it was
// simply dispatched again on the next frame it was selected: one request per
// frame, for bytes already known to decode to nothing.
//
// The streaming loop needs a device to run end to end, so these drive its two
// halves directly over a hand-built cloud handle. No GPU, no network.
import { describe, expect, it, vi } from "vitest";
import { PointCloudView } from "./view.js";

const NODE = 5;

function setup() {
  const canvas = { width: 100, height: 100, clientWidth: 100, clientHeight: 100 };
  const view = new PointCloudView({
    canvas: canvas as unknown as HTMLCanvasElement,
    quality: false,
  });
  const read = vi.fn(() => new Promise<never>(() => {}));
  const attach = vi.fn(() => 64);
  const node = { index: NODE, level: 1, numPoints: 1000, minX: 0, minY: 0, minZ: 0, maxX: 1, maxY: 1, maxZ: 1 };
  const handle = {
    selection: { indices: Int32Array.from([NODE]), count: 1, needsExpandCount: 0 },
    scratch: { planes: new Float64Array(24) },
    lastSeen: new Map<number, number>(),
    // Something already on the GPU, so the dispatch is at full width rather
    // than serialised behind the first node.
    resident: new Set<number>([0]),
    inFlight: new Map<number, AbortController>(),
    queued: new Set<number>(),
    failed: new Set<number>(),
    empty: new Set<number>(),
    attempts: new Map<number, number>(),
    retryAt: new Map<number, number>(),
    pending: [] as Array<{ index: number; data: { numPoints: number }; level: number }>,
    hierarchy: { node: (i: number) => (i === NODE ? node : undefined), root: { index: 0 } },
    reader: { hasPayload: () => true, read },
    sink: { attach, residentBytes: 0, residentPoints: 0 },
    splatSink: undefined,
  };
  const internals = view as unknown as {
    stream(h: unknown): void;
    drainPending(h: unknown): void;
    isExpected(h: unknown, i: number): boolean;
  };
  return { view, handle, read, attach, internals };
}

describe("a node that loads empty", () => {
  it("is recorded as empty and never handed to the sink", () => {
    const { handle, attach, internals } = setup();
    handle.pending.push({ index: NODE, data: { numPoints: 0 }, level: 1 });
    handle.queued.add(NODE);

    internals.drainPending(handle);

    expect(handle.empty.has(NODE)).toBe(true);
    expect(attach).not.toHaveBeenCalled();
    expect(handle.resident.has(NODE)).toBe(false);
    // Out of the queue as well: it is finished, not waiting.
    expect(handle.queued.has(NODE)).toBe(false);
    expect(handle.pending).toHaveLength(0);
    // Not a FAILURE either — nothing went wrong, and it must not be counted
    // toward the attempts that end in a permanent hole.
    expect(handle.failed.has(NODE)).toBe(false);
    expect(handle.attempts.has(NODE)).toBe(false);
  });

  it("is not fetched again, however long it stays selected", () => {
    const { handle, read, internals } = setup();
    handle.empty.add(NODE);

    for (let frame = 0; frame < 10; frame++) internals.stream(handle);

    expect(read).not.toHaveBeenCalled();
    expect(handle.inFlight.size).toBe(0);
  });

  it("would have been fetched, were it not recorded", () => {
    // The control: the same handle without the record dispatches the node, so
    // the test above is measuring the record and not a handle that cannot
    // dispatch at all.
    const { handle, read, internals } = setup();

    internals.stream(handle);

    expect(read).toHaveBeenCalledOnce();
    expect(handle.inFlight.has(NODE)).toBe(true);
  });

  it("is not something its parent has to cover for", () => {
    const { handle, internals } = setup();
    expect(internals.isExpected(handle, NODE)).toBe(true);
    handle.empty.add(NODE);
    // Nothing is coming, so no ancestor is a stand-in on its account — and no
    // splat stays enlarged waiting for data that does not exist.
    expect(internals.isExpected(handle, NODE)).toBe(false);
  });
});
