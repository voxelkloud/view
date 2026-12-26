// HAS THE CAMERA MOVED — to a tolerance, because the exact test never rests.
//
// PURE. Seven numbers against seven numbers.
//
// The view decides whether a frame is worth drawing by comparing the camera's
// position and quaternion against the ones it last drew with. Compared exactly,
// that is a test OrbitControls fails standing still: every `update()` rebuilds
// the position from spherical coordinates and the quaternion from a look-at,
// and in some poses the round trip does not land on the same double — the
// last digit or two flips back and forth, frame after frame. Nothing on screen
// moves, and the view drew fifty frames a second of it.
//
// The tolerance is five orders of magnitude above that noise and far below
// anything a pixel can show. What makes it safe for SLOW motion is what it is
// measured against: the pose last DRAWN, not the pose one frame ago. A camera
// creeping a nanometre a frame is not at rest — the gap to the drawn pose
// grows until it crosses the line, a frame is drawn, and the reference moves
// up to it. Nothing is ignored for longer than it takes to matter.

/**
 * Relative tolerance on position, absolute on the unit quaternion.
 *
 * The noise is at the 14th to 16th significant digit. At 1e-11, a camera
 * 10 km from the scene origin has 0.1 micrometres of slack — against a near
 * plane of a centimetre, a hundredth of a pixel at the very worst.
 */
export const CAMERA_REST_EPSILON = 1e-11;

/**
 * Whether the camera is where it was when `last` was taken.
 *
 * @param last `[px, py, pz, qx, qy, qz, qw]`, the pose last drawn with.
 */
export function cameraAtRest(
  last: ArrayLike<number>,
  px: number,
  py: number,
  pz: number,
  qx: number,
  qy: number,
  qz: number,
  qw: number,
): boolean {
  const lx = last[0]!;
  const ly = last[1]!;
  const lz = last[2]!;
  // ONE scale for the three axes: the noise in each component is relative to
  // the size of the numbers the arithmetic passed through, which is the
  // camera's distance from the origin and not that component's own value. A
  // camera at (5000, 0, 3) has x-sized noise in its z.
  const scale = Math.max(
    1,
    Math.abs(px), Math.abs(py), Math.abs(pz),
    Math.abs(lx), Math.abs(ly), Math.abs(lz),
  );
  const tp = CAMERA_REST_EPSILON * scale;
  if (Math.abs(px - lx) > tp || Math.abs(py - ly) > tp || Math.abs(pz - lz) > tp) return false;
  const tq = CAMERA_REST_EPSILON;
  return (
    Math.abs(qx - last[3]!) <= tq &&
    Math.abs(qy - last[4]!) <= tq &&
    Math.abs(qz - last[5]!) <= tq &&
    Math.abs(qw - last[6]!) <= tq
  );
}
