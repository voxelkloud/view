// STAND-INS: which drawn nodes are covering for data that has not arrived.
//
// PURE. No three, no GPU — the residency test is passed in, so a test can
// reach every branch without a device.
//
// The scheduler selects before anything is fetched, so for as long as a fetch
// takes the picture is drawn from whatever ancestors are already resident. The
// cut handles half of that correctly: it is built over RESIDENT nodes, so a
// coarse splat is sized by the coarse pitch and not by the pitch of data that
// is still a promise. The other half is the pixel clamp. `maxPixelSize` exists
// so that a camera pushed past the resolution of the DATA shows honest points
// rather than blobs — but a camera pushed past the resolution of what has
// LOADED hits the same clamp, and there it is wrong: the surface falls apart
// into dots, stays that way for the seconds the fetch takes, and then fills.
// Measured on autzen over a slow uplink, after a 10x zoom jump: 64% of the
// final picture was background until the first child landed seven seconds in.
//
// So the two cases are told apart here, per node, and a sink may lift the
// clamp for the second one. A node is a stand-in when it is resident and is
// the NEAREST resident ancestor of a selected node that is still expected.

export interface StandInNode {
  readonly index: number;
  readonly parent: StandInNode | undefined;
}

export interface StandInScratch {
  /** `stamp[i] === epoch` means node `i` is a stand-in this frame. */
  stamp: Int32Array;
  epoch: number;
}

export function createStandInScratch(capacity = 4096): StandInScratch {
  return { stamp: new Int32Array(capacity), epoch: 0 };
}

/**
 * Stamp every stand-in for this frame's selection. Returns how many DISTINCT
 * nodes were stamped, which is zero in the settled state — the caller can skip
 * handing the sink a predicate at all.
 *
 * @param isResident the node's points are on the GPU.
 * @param isExpected the node is selected, not resident, and still has a
 *   payload on its way or worth waiting for. A node that loaded EMPTY, or has
 *   no payload of its own, must answer false: nothing is coming, so its parent
 *   is not covering for anything and blowing its splats up would never end.
 *   A FAILED node should answer true — the hole it leaves is permanent, and a
 *   coarse cover over it is the better permanent state.
 */
export function markStandIns(
  nodeCount: number,
  node: (index: number) => StandInNode | undefined,
  indices: Int32Array,
  count: number,
  isResident: (index: number) => boolean,
  isExpected: (index: number) => boolean,
  scratch: StandInScratch,
): number {
  if (scratch.stamp.length < nodeCount) {
    let cap = Math.max(scratch.stamp.length, 16);
    while (cap < nodeCount) cap *= 2;
    scratch.stamp = new Int32Array(cap);
    scratch.epoch = 0;
  }
  const stamp = scratch.stamp;
  // Wrap safely rather than overflow into a stale match after 2^31 frames.
  if (++scratch.epoch === 0x7fffffff) {
    stamp.fill(0);
    scratch.epoch = 1;
  }
  const epoch = scratch.epoch;
  let marked = 0;
  for (let k = 0; k < count; k++) {
    const i = indices[k]!;
    if (isResident(i) || !isExpected(i)) continue;
    // The NEAREST resident ancestor, not merely the parent: after a long jump
    // several levels are missing at once, and the cover is whatever is closest
    // above the gap.
    let p = node(i)?.parent;
    while (p !== undefined && !isResident(p.index)) p = p.parent;
    if (p === undefined) continue;
    if (p.index < stamp.length && stamp[p.index] !== epoch) {
      stamp[p.index] = epoch;
      marked++;
    }
  }
  return marked;
}
