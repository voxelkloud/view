// THE SEAM IS CLOSED. This file used to import the Potree driver outright,
// because the node payload was the one step no neutral contract covered.
// `PointReader` is that contract: a renderer walks a neutral tree and asks a
// reader for a node's vertices, and Potree, COPC and EPT answer the same way.
// Nothing here names a format any more.
import { VoxelkloudError, isVoxelkloudError } from "@voxelkloud/core";
import type {
  DecodedPointData,
  NodeDecompress,
  PointCloudNode,
  PointCloudSourceBase,
  PointCloudTreeBase,
  PointReader,
  PointReaderFactory,
} from "@voxelkloud/core";
import {
  Color,
  Matrix4,
  PerspectiveCamera,
  Scene,
  Vector2,
  Vector3,
} from "three";
// TYPE only, and that is the whole point: `three/webgpu` is three's WebGPU
// build — 357 kB gzipped against 115 kB for the core — and it reaches the
// bundle through any VALUE import. Compute and points never render through it
// (both draw straight to the swapchain; see overlay.ts), so it is loaded on
// demand, in the one branch that needs it.
import type { WebGPURenderer } from "three/webgpu";
import { cameraAtRest } from "./camera-rest.js";
import { OctreeCut } from "./cut.js";
import { createStandInScratch, markStandIns } from "./stand-in.js";
import type { StandInScratch } from "./stand-in.js";
import { orthoSampleClouds, type OrthoSample } from "./ortho.js";
// The NUMBERS half, statically: every rasteriser sizes splats from these.
import {
  CLASS_ATTRIBUTE,
  resolvePointMaterialOptions,
  scalarAttributeFor,
} from "./material-options.js";
import type { PointMaterialOptions } from "./material-options.js";
// The MATERIAL half is a type here and a dynamic import in `init`. It builds a
// `NodeMaterial` out of TSL, so importing it for its value is what pulled the
// whole WebGPU build into bundles that only ever drew through raw WebGL 2.
import type { PointCloudMaterial, createPointMaterial } from "./material.js";
import { depthRangeOf, extractFrustumPlanes, intersectsAabb } from "./lod/frustum.js";
import {
  MAX_LOAD_ATTEMPTS,
  nextRetryFrame,
  shouldAbortFetch,
} from "./stream-policy.js";
import type { DepthRange } from "./lod/frustum.js";
import { suggestNearFar } from "./lod/metric.js";
import type { NearFarOptions } from "./lod/metric.js";
import {
  createLodScratch,
  createLodSelection,
  resolveExpansions,
  resolveLodOptions,
  selectVisible,
} from "./lod/select.js";
import type {
  LodCameraState,
  LodOptions,
  LodScratch,
  LodSelection,
  ResolvedLodOptions,
} from "./lod/select.js";
// `createEdlPipeline` is imported dynamically where it is used. Statically it
// would drag `PostProcessing` — and with it the whole WebGPU build — into every
// bundle, including the WebGL-only ones that have their own EDL in the
// rasteriser.
import type { EdlOptions, EdlPipeline } from "./edl.js";
import { PointCloudObject3D, type CloudPlacement } from "./object.js";
import { pickPoint as pickPointOnClouds } from "./pick.js";
import type { PickPointOptions, PickResult } from "./pick.js";
import { GroundIndex, type GroundIndexOptions } from "./ground.js";
import { GROUND_TAIL, GroundLevel } from "./ground-level.js";
import { extractProfile as extractProfileFromCloud } from "./profile/index.js";
import type {
  ProfileBatch,
  ProfileExtractionOptions,
  ProfileQuery,
} from "./profile/index.js";
import { createReplaceScratch, filterReplacedParents } from "./replace.js";
import type { ReplaceScratch, ReplaceTreeView } from "./replace.js";
import { ArenaSink } from "./sink-arena.js";
import {
  buildTriangleBvh,
  clusterDeviation,
  distanceToBvh,
  raycastBvh,
  trianglesFromObject,
} from "./deviation.js";
import type { DeviationCluster, TriangleBvh } from "./deviation.js";
import { OverlayRenderer } from "./overlay.js";
import {
  ComputeRasterizer,
  ComputeSink,
  OVERLAY_DEPTH_FORMAT,
  Z_RANGE_OFF,
} from "./sink-compute.js";
import { PointsRasterizer, PointsSink } from "./sink-points.js";
import type { GpuTimings } from "./gpu-timing.js";
import {
  QUALITY_LEVELS,
  QualityController,
  DEFAULT_QUALITY_INDEX,
  ceilingForOptions,
  clampIndex,
  initialQualityIndex,
  resolveQualityIndex,
} from "./quality.js";
import type { DeviceProfile, QualityLevel } from "./quality.js";
import { SplatSink } from "./sink-splat.js";
import { PerNodeSink } from "./sink.js";
import type { PointSink } from "./sink.js";

/**
 * The elevation ramp's domain, in the frame `pointOffset.z` actually lives in.
 *
 * Task 4 emits positions RELATIVE to `metadata.boundingBox.min`, but
 * `tightBoundingBox` is absolute CRS. Feeding the absolute range to the shader
 * subtracts an absolute elevation from a relative one, so `t` clamps to 0 for
 * every point and the whole cloud renders as the ramp's first stop. On the
 * az-usfs survey that is (0 - 1972.67) / 621.94; on autzen (0 - 406) / 209.
 *
 * It only shows on a cloud with NO RGB, since every other cloud uses vertex
 * colour — which is why it survived until a 3DEP survey turned up.
 */
export function cloudRelativeElevationRange(
  source: PointCloudSourceBase,
): [number, number] {
  const originZ = source.bounds.min[2];
  const tight = source.tightBoundingBox;
  return [tight.min[2] - originZ, tight.max[2] - originZ];
}

/** The slice of a tree the pitch helpers read. */
export interface PitchSource {
  pointSpacingAt(level: number): number;
  readonly nodePointSpacing?: Float64Array | undefined;
}

/**
 * ONE node's point pitch: the dense per-node array when the tree has one, the
 * level's closed form otherwise.
 *
 * The array wins because it is the exception a driver goes to the trouble of
 * filling. Task A2 split the refinement error from the point pitch and wired
 * this into the scheduler; every consumer on the RENDER side — the pitch a slab
 * is stamped with, the near-plane floor — kept reading the closed form, which
 * is correct only while the two agree. They agree on every octree and on
 * nothing else.
 *
 * Declared against a STRUCTURAL slice rather than `PointCloudTreeBase`, the
 * same move `lod/select.ts` makes with `LodTreeView`: it is what lets the test
 * hand this a hand-built tree with a pitch array that is deliberately not
 * `s0 / 2 ** level`.
 */
export function pitchOf(
  tree: PitchSource,
  index: number,
  level: number,
): number {
  const arr = tree.nodePointSpacing;
  if (arr === undefined) return tree.pointSpacingAt(level);
  const v = arr[index];
  return v !== undefined && v > 0 ? v : tree.pointSpacingAt(level);
}

/**
 * The scalar ramp's domain, in the units the DECODED lane actually carries.
 *
 * The manifest's `min`/`max` are in source units, but Task 4's `f32` lane
 * applies the attribute's own `normalization` constants when it has any:
 * `f32 = (v - offset) * scale`. Handing the shader the raw range would then
 * compare a normalised value against an un-normalised domain — on a 16-bit
 * intensity that is `t = 0.7 / 65535`, i.e. the whole cloud at the ramp's first
 * stop, which is the exact shape of the elevation bug above.
 *
 * The transform is read off the READER rather than recomputed, so this cannot
 * drift from what the decoder did.
 */
export function scalarRangeFor(
  source: PointCloudSourceBase,
  reader: PointReader,
  name: string,
): [number, number] {
  const attribute = source.attributesByName.get(name);
  const lo = attribute?.min[0] ?? 0;
  const hi = attribute?.max[0] ?? 1;
  const pack = reader.packingFor(name);
  const apply = (v: number) =>
    pack === undefined ? v : (v - pack.offset) * pack.scale;
  const a = apply(lo);
  const b = apply(hi);
  // A degenerate or absent declared range (min === max, or a manifest that
  // simply did not fill them in) would make every point land at ramp stop 0.
  // Classification ignores the range entirely; intensity gets the 16-bit LAS
  // default, which is right far more often than a collapsed one.
  if (!(b > a)) return [0, 65535];
  return [a, b];
}

/** What to decode, as the fragment of `PointDataOptions` that says it. */
export interface PointDecodeSelection {
  readonly attributes?: readonly string[];
  readonly scalarFormat?: "gpu";
  readonly lanes?: Readonly<Record<string, "f32">>;
}

/**
 * Which per-point attributes come off the file.
 *
 * The class is decoded whenever the cloud HAS one, not only when a colour mode
 * paints by it: a class the user hid must stay hidden after switching to RGB,
 * and a value never read off the file cannot reach the GPU to be filtered. It
 * costs one 4-byte lane per point on a cloud carrying both RGB and classes.
 *
 * The trap this exists to keep shut: naming ANY attribute REPLACES the default
 * selection of position + colour instead of adding to it, so once the class is
 * asked for the colour has to be named back or an RGB cloud silently loses its
 * colour. Naming the scalar still deselects colour, which stays right — no mode
 * reads both, and not fetching it halves the bytes per point on a cloud that
 * has both.
 *
 * `scalarAttribute` is the one the colour mode reads, already checked to exist.
 */
export function pointDecodeSelection(
  source: PointCloudSourceBase,
  scalarAttribute: string | undefined,
): PointDecodeSelection {
  const classAttribute = source.attributesByName.has(CLASS_ATTRIBUTE)
    ? CLASS_ATTRIBUTE
    : undefined;
  // Deduped, because the classification mode names the same attribute twice:
  // once as the thing it paints by, once as the thing it hides by.
  const scalars = [
    ...new Set(
      [scalarAttribute, classAttribute].filter((a): a is string => a !== undefined),
    ),
  ];
  // Nothing to add means the DEFAULT selection, spelled by saying nothing —
  // which is exactly position + colour, and provably what this did before.
  if (scalars.length === 0) return {};
  const color = source.attributes.find((a) => a.role === "color");
  return {
    attributes:
      scalarAttribute === undefined && color !== undefined
        ? [color.name, ...scalars]
        : scalars,
    scalarFormat: "gpu",
    lanes: Object.fromEntries(scalars.map((a) => [a, "f32" as const])),
  };
}

/**
 * Quem um corte atinge.
 *
 * `"all"` é o DEC-B6 — pontos e modelo juntos, que é o que uma SEÇÃO tem de
 * fazer. `"model"` corta só o BIM e deixa o levantamento intacto: é o "tirar o
 * telhado para ver dentro", uma vista de apresentação e não uma medição.
 */
export type ClipTarget = "all" | "model";

/** What the browser says it is drawing on. Every field is optional because
 *  `GPUAdapter.info` is, and a missing field is more useful than a guessed one. */
export interface GpuAdapterInfo {
  readonly vendor?: string;
  readonly architecture?: string;
  readonly device?: string;
  readonly description?: string;
}

/** Why the GPU device died. `reason` is the browser's, verbatim. */
export interface DeviceLostInfo {
  readonly reason: string;
  readonly message: string;
  /** Seconds of wall clock the view had been alive. */
  readonly afterSeconds: number;
}

export interface ViewStats {
  frameMs: number;
  selectMs: number;
  visibleNodes: number;
  visiblePoints: number;
  residentNodes: number;
  residentMB: number;
  drawCalls: number;
  /** Slabs in the arena, or 0 under `sinkMode: "per-node"`. */
  slabs: number;
  /** Decoded nodes waiting for their turn at the per-frame upload budget. */
  /**
   * Instance slots dispatched per frame, live or not.
   *
   * Against `visiblePoints` this is the compaction headroom: the arena masks
   * dead points instead of compacting them out, so the gap between the two is
   * vertex work spent on points nobody is looking at.
   */
  residentPoints: number;
  pendingAttach: number;
  /**
   * Drawn nodes covering for a selected descendant that has not landed yet,
   * whose splats may therefore outgrow `maxPixelSize`. Zero once the picture
   * has converged; non-zero is "what you see is coarser than what was asked
   * for, and the difference is in flight".
   */
  standInNodes: number;
  /** True on frames where the reduced moving-camera budget was in force. */
  movingBudget: boolean;
  loading: number;
  maxLevel: number;
  /**
   * The first node-load failure, if any. Surfaced rather than swallowed: a
   * BROTLI cloud with no decompressor otherwise renders as an empty scene with
   * no explanation, which is exactly the failure the loader's actionable error
   * message exists to prevent.
   */
  lastError: string | undefined;
  /**
   * Node fetches cancelled since the view was created, cumulative.
   *
   * Almost all of them are the frustum tier doing its job, and the number
   * worth watching is this one against `loading`: a cancel rate near the
   * dispatch rate means the camera is outrunning the pipe, and the answer is a
   * smaller `pointBudget` or a coarser `targetScreenError`, not more slots.
   */
  abortedLoads: number;
  /**
   * Nodes given up on after every retry — each one a hole in the picture that
   * will not fill. Non-zero here is the first thing to check when a region of
   * a cloud stays empty; `lastError` says why the first one went.
   */
  failedNodes: number;
  /**
   * True when eviction had nothing to free but the CURRENT selection, so
   * `residentMB` is over `maxResidentBytes` and staying there.
   *
   * Not a failure — it is the honest report that the working set does not fit
   * the budget. The alternative is evicting what is about to be drawn, which
   * is a hole in this frame to save memory for the next one.
   */
  evictionStalled: boolean;
  /**
   * Which constraint stopped refinement. `"error"` means the target spacing was
   * met — the good case. The reference has no such field, which is why nobody
   * noticed its quality knob was inert at the shipped defaults.
   */
  limitedBy: LodSelection["limitedBy"];
  /**
   * Worst projected geometric error left un-refined this frame, device px —
   * across every cloud, so it describes the sloppiest region on screen.
   *
   * The number that makes {@link limitedBy} actionable: `"budget"` at 3.0 px is
   * a picture worth spending on, `"budget"` at 1.4 px against a 1.35 target is
   * a ceiling that is doing its job.
   */
  achievedScreenError: number;
}

export interface PointCloudViewOptions {
  readonly canvas: HTMLCanvasElement;
  readonly lod?: LodOptions;
  readonly material?: PointMaterialOptions;
  /** Concurrent node fetches. Default 12. */
  readonly maxConcurrentLoads?: number;
  /** Evict least-recently-selected nodes past this. Default 512 MiB. */
  readonly maxResidentBytes?: number;
  /**
   * Decoded bytes staged into the sink per frame. Default 8 MiB.
   *
   * Uncapped, a burst of completions all upload in one frame: measured on
   * autzen at target 0.5, p50 sits at 19.8 ms while p95 reaches 72 ms, and the
   * spike follows resident node count rather than anything being drawn.
   */
  readonly maxAttachBytesPerFrame?: number;
  /**
   * How the view chooses `camera.near` and `camera.far`, or `false` to leave
   * both to the app.
   *
   * By default the near plane sits ten point pitches from the eye — ten times
   * the finest spacing currently selected — which is what keeps a 24-bit depth
   * buffer resolving neighbouring points across a survey kilometres deep. The
   * price is that nothing nearer than that is drawn. On a dense scan it is
   * centimetres and nobody meets it. On a sparse one it is not: a cloud whose
   * finest level is declared at 2.27 m has its near plane at 22.7 m, and a
   * camera flown lower than that sees the ground vanish.
   *
   * Pass options to move the rule — `nearSpacingMultiple: 2`, or a `maxNear`
   * in metres for a walk-through — and see `suggestNearFar` for what each
   * trades. Pass `false` when the app owns the frustum: the view then never
   * writes `near` or `far`, and the app calls `updateProjectionMatrix()` itself
   * after changing them.
   */
  readonly nearFar?: NearFarOptions | false;
  /**
   * A whole-payload decompressor, for a driver that needs one supplied from
   * outside: a BROTLI Potree cloud or a zstandard EPT one, neither of which any
   * current browser can decode on its own.
   *
   * ```ts
   * const { brotliDecompress } = await import("@voxelkloud/format-potree/brotli");
   * ```
   *
   * Passed straight through to the reader factory `addCloud` was given.
   */
  readonly decompress?: NodeDecompress;
  /**
   * How many workers a driver may decode node payloads on. `false` keeps every
   * decode on the main thread.
   *
   * Left alone it is the driver's own default, which for COPC is
   * `min(4, hardwareConcurrency - 1)`. The measurement behind that default:
   * laszip decode of a point format 6/7/8 record runs at roughly 0.5 million
   * points a second, so a 100k-point node is ~190 ms of SYNCHRONOUS work, and
   * with twelve fetches in flight several of those land in one frame. Filling
   * a 3M budget costs about six seconds of blocked main thread — delivered as
   * jank, not as a pause, because it arrives in 50-200 ms pieces spread across
   * the load.
   *
   * A driver that decodes inline ignores this, and one that cannot start a
   * worker falls back to inline rather than failing. Set `false` to measure
   * the two paths against each other.
   */
  readonly decodeWorkers?: number | false;
  /**
   * Make the compute rasteriser dispatch over DRAWN POINTS rather than over
   * resident slots. Default off.
   *
   * What it fixes: the two compute passes launch one thread per slot below the
   * allocator's extent, and that extent is the session's peak residency rather
   * than what is on screen. Nodes stay resident on purpose — re-fetching them
   * over a thin uplink costs far more than holding them — so a view that has
   * orbited a large cloud can be launching several times more threads than it
   * has points to draw, twice a frame, for ever.
   *
   * OFF BY DEFAULT because it has never drawn a frame: it was written and
   * unit-tested on a machine with no WebGPU device. The CPU half — the block
   * table every thread maps itself through — is covered by tests; the shader
   * half is not. Turn it on, check the image against the default path, and
   * read `dispatchPoints` against `residentPoints` in the sink.
   */
  readonly compactDispatch?: boolean;
  /**
   * Automatic quality, the way a video player does it. ON by default.
   *
   * `"auto"` measures the interval between presented frames and moves along
   * {@link QUALITY_LEVELS} — render scale, point budget and screen error
   * together — until the renderer is making the display's refresh rate. A
   * level name or index pins one rung and stops measuring. `false` leaves
   * every knob exactly where the caller put it.
   *
   * IT CANNOT COST YOU MORE THAN YOU ASKED FOR. The ceiling is whatever `lod`
   * you passed, resolved to a rung: name a `pointBudget` and auto will never
   * exceed it. Pass no `lod` at all and the ceiling is one rung above the
   * library defaults — enough for a workstation to be worth having, short of
   * the rung whose budget would quadruple what a page pulls over the network
   * on the strength of a frame-rate measurement that says nothing about the
   * network.
   *
   * Going DOWN has no such limit, and that is the half that matters: the
   * defaults in this library were calibrated on a machine holding 59.9 fps at
   * a 3M budget, and the same settings on an integrated GPU at a 2x device
   * pixel ratio are drawing four times the fragments with a fraction of the
   * fill rate.
   */
  readonly quality?: "auto" | QualityLevel["name"] | number | false;
  /**
   * Time the GPU passes with `timestamp-query`. Off by default.
   *
   * The only instrument in this library that can see inside a frame that made
   * vsync — which is most frames, and every frame worth optimising. Wall clock
   * cannot: a splat-size sweep from 2 to 12 pixels, a 40-fold change in
   * covered pixels, reads 16.7 ms at every stop.
   *
   * Costs a query set, a buffer map every thirty frames, and nothing on the
   * frames between. Read it from {@link gpuTimings}. Silently inert on a device
   * or a browser without the feature, which is the right failure for something
   * nothing depends on.
   */
  readonly gpuTiming?: boolean;
  /** Frames between timing readbacks when {@link gpuTiming} is on. Default 30. */
  readonly gpuTimingEvery?: number;
  /**
   * Called whenever the rung changes, including the first time it is set.
   *
   * The UI that shows "Automático (Média)" reads this. It fires on the frame
   * the change is applied, not a frame later, so a menu cannot show the rung
   * the viewer has just left.
   */
  readonly onQualityChange?: (level: QualityLevel, index: number, auto: boolean) => void;
  /**
   * How point data reaches the GPU.
   *
   * `"arena"` (default) packs nodes into level-partitioned slabs: one draw call
   * per slab instead of one per node, which on autzen is ~20-40 rather than the
   * measured 338-1184. It also bounds a leak — three's `Bindings.delete` never
   * destroys the per-object uniform buffer, so per-node meshes leak one per node
   * ever attached.
   *
   * `"per-node"` is the simpler fallback, kept because it is the reference the
   * arena is checked against.
   */
  /**
   * Which rasteriser draws the points. Default `"auto"`, which is the COMPUTE
   * one wherever WebGPU gives us a device.
   *
   * That default is a measurement, not a preference: at a 3M budget INP is
   * ~320 ms through the instanced path and 56-72 ms through compute, against
   * Potree's 136 ms, at the same idle fps and the same point count. The cost
   * the instanced path cannot shed is per INSTANCE, established by elimination
   * rather than guessed — see {@link ComputeSink}.
   *
   * `"auto"` resolves in order: COMPUTE on WebGPU, POINTS on WebGL 2, and the
   * instanced arena only if neither is reachable. All three were measured on one
   * host in one window, same camera and same selected points:
   *
   * | | INP | idle fps |
   * | --- | --- | --- |
   * | compute (WebGPU) | 72 ms | 59.9 |
   * | points (WebGL 2) | 72 ms | 59.9 |
   * | Potree 1.8, for scale | 88 ms | 59.9 |
   * | instanced (WebGL 2) | 656 ms | 7.5 |
   *
   * `"arena"` and `"per-node"` are the instanced paths, and they are NOT
   * obsolete — they are the only ones that draw through three's scene graph, so
   * they are the only ones that compose with other three content: gizmos,
   * meshes, overlays that need to occlude and be occluded. They are the
   * COMPOSITION path now, not the performance one. Name one explicitly to pin
   * it.
   */
  readonly sinkMode?: "auto" | "arena" | "per-node" | "compute" | "points";
  /**
   * Clear colour for the compute rasteriser, linear 0..1. Ignored by the
   * instanced paths, which clear through three.
   */
  readonly background?: readonly [number, number, number];
  /**
   * Use the WebGL 2 backend even where WebGPU is available.
   *
   * The fallback path, made reachable on purpose. Compute shaders are WebGPU
   * only, so this also forces the instanced rasteriser regardless of
   * {@link sinkMode} — `view.rasterizer` will say `"instanced"`.
   */
  readonly forceWebGL?: boolean;
  /**
   * Called when the WebGPU device dies, with the reason the browser gives.
   *
   * There is nothing to recover automatically — every buffer went with it — but
   * there is everything to SAY. Without this the failure is invisible: the
   * library keeps submitting to a dead device, every submit is dropped without
   * throwing, the canvas simply stops updating, and the console stays empty.
   * "It went black and nothing appeared" is what that looks like from outside.
   */
  readonly onDeviceLost?: (info: DeviceLostInfo) => void;
  /**
   * Cancel an in-flight node fetch once the SCHEDULER has stopped selecting it
   * and the fetch queue is saturated. Default `false`.
   *
   * Off, and the default is measured rather than chosen. The node is still in
   * front of the camera — it was declined at the error threshold, not culled —
   * and under a panning camera those come back. Cancelling them saves 0.58 MB
   * of 105.79 (0.5%) and cost ~64 ms of INP in an A/B on a quiet host (320/344
   * on, 280/256 off). Trading the one Core Web Vital already behind for half a
   * percent of bytes is a bad deal.
   *
   * NOT the same decision as {@link abortOutsideFrustum}, which is on by
   * default because it acts on a fact rather than on a guess.
   */
  readonly abortSuperseded?: boolean;
  /**
   * Cancel an in-flight node fetch once the node's box leaves the frustum.
   * Default `true`.
   *
   * The bytes of an off-screen node cannot change a pixel, this frame or any
   * frame until the camera turns back — so the fetch is holding a slot, and on
   * a thin uplink a share of the pipe, that a node ON screen is waiting for.
   * That is the whole mechanism behind "it loaded everything except the part I
   * was looking at": a fast orbit leaves twelve fetches in flight for geometry
   * that is now behind the camera, and the visible frontier queues behind them.
   *
   * Unlike {@link abortSuperseded} this is not a prediction about what the
   * camera will do next, which is why it ships on and why it waits two frames
   * rather than eight — `ABORT_OUTSIDE_FRAMES` in `stream-policy.ts`, where
   * the hysteresis is explained. A node that comes back into view is
   * re-dispatched in priority order on the frame it does.
   */
  readonly abortOutsideFrustum?: boolean;
  /**
   * Node liveness flips the arena may perform per frame. Default 128.
   *
   * Each flip rewrites one node's alpha bytes AND marks that node's whole
   * colour range for re-upload — `4 * count` bytes for a flag change. Under a
   * damped camera nodes cross the selection threshold continuously, so this
   * ceiling is also the per-frame upload ceiling.
   */
  readonly maxLivenessOpsPerFrame?: number;
  /**
   * Fraction of `pointBudget` to spend while the camera is moving. Default 0.35;
   * 1 disables the behaviour.
   *
   * Interaction to Next Paint scales with the number of points drawn, and the
   * cost is fill rate rather than anything on the CPU. Measured on autzen at a
   * 0.25 framing over 20 Mbit, a scripted orbit drag: 3.0M points gives an INP
   * of 280-344 ms, 1.0M gives 112-128 — the difference between failing the
   * 200 ms threshold and matching the fastest arm in the benchmark. Seven other
   * mechanisms were eliminated by measurement before this one was found: input
   * delay, handler cost, long tasks, per-frame CPU, the attach budget, the
   * arena's liveness re-uploads, and the decode backlog.
   *
   * DEFAULT 1 — OFF — because it was implemented, measured, and did not work.
   * Shrinking the SELECTION during motion changed INP not at all (328-368 ms
   * against 328-344 before), while shrinking the whole budget to 1M moved it to
   * 112-128. The difference between those two experiments is resident versus
   * selected, and it is the answer: the arena MASKS rather than compacts, so
   * `setVisible` zeroes a point's alpha but `geometry.instanceCount` still
   * covers every resident point. Hiding removes fragment work and leaves vertex
   * work untouched, and INP here is bound by the latter.
   *
   * The knob stays because a fill-rate-bound GPU would benefit where this one
   * did not. The real lever is compacting the draw range — see the note on
   * `setVisible` in sink-arena.ts.
   */
  readonly movingBudgetScale?: number;
  /**
   * Frames the camera must hold still before the full budget returns. Default 6.
   */
  readonly movingSettleFrames?: number;
  /**
   * Eye-dome lighting. Omitted means off.
   *
   * Off by default because it costs a full-screen pass and a depth-texture
   * round trip that a cloud with good RGB does not need. It earns its keep on
   * the colourless ones — an intensity or single-hue cloud has no other cue for
   * shape.
   */
  readonly edl?: EdlOptions;
}

export interface ViewProfileOptions extends ProfileExtractionOptions {
  readonly cloudIndex?: number;
}

interface CloudHandle {
  /**
   * Escondida por `setCloudVisible`. Mutável: é uma decisão de quadro, não uma
   * propriedade da nuvem, e nada em disco muda.
   */
  hidden: boolean;
  readonly source: PointCloudSourceBase;
  readonly hierarchy: PointCloudTreeBase;
  readonly object: PointCloudObject3D;
  /** Present only on the instanced path; see `makeMaterial` on the view. */
  readonly material: PointCloudMaterial | undefined;
  /**
   * The selected cut, rebuilt every frame and read by the vertex stage to size
   * each splat by the pitch of the finest data at its own position rather than
   * by the level of the node it came from.
   */
  readonly cut: OctreeCut;
  readonly sink: PointSink & { residentBytes: number; nodeCount: number };
  /** Set when this cloud draws through the compute rasteriser. */
  readonly computeSink: ComputeSink | undefined;
  /** Set when this cloud draws through the WebGL 2 points rasteriser. */
  readonly pointsSink: PointsSink | undefined;
  /**
   * Set alongside `computeSink`, never instead of it — see `sink-splat.ts`'s
   * own docstring. A node without gaussian extra dims (scale/rot/opacity)
   * just no-ops on `attach`, so this is safe to hand every node of every
   * compute-path cloud and it only ever holds data for the ones that are
   * real Gaussian splats.
   */
  readonly splatSink: SplatSink | undefined;
  readonly reader: PointReader;
  readonly scratch: LodScratch;
  readonly selection: LodSelection;
  readonly cam: LodCameraState;
  /** index -> last frame it was selected. Drives eviction. */
  readonly lastSeen: Map<number, number>;
  readonly resident: Set<number>;
  /**
   * The draw list, when it is not the selection itself.
   *
   * Only allocated for a tree that marks REPLACE refinement; every octree
   * format hands `selection.indices` straight through.
   */
  visible: Int32Array;
  replaceScratch: ReplaceScratch;
  /** Which drawn nodes are covering for data still in flight. See `stand-in.ts`. */
  readonly standIns: StandInScratch;
  /** Reads {@link standIns}. Built once so the frame loop allocates nothing. */
  readonly isStandIn: (index: number) => boolean;
  readonly inFlight: Map<number, AbortController>;
  /**
   * Nodes given up on after {@link MAX_LOAD_ATTEMPTS}. TERMINAL, and it has to
   * be earned: a node in here is a permanent hole in the picture.
   */
  readonly failed: Set<number>;
  /**
   * Nodes that loaded and turned out to hold no points, so there is nothing
   * to attach and nothing to fetch again. The tree said they had points; a
   * reader filtering by GPS time can still find none of them in its window —
   * a node holding two passes either side of it — and without this the node
   * would be fetched again on every frame it stays selected.
   */
  readonly empty: Set<number>;
  /** Load attempts so far, per node. Cleared the moment one succeeds. */
  readonly attempts: Map<number, number>;
  /**
   * Frame at which a failed node may be dispatched again.
   *
   * Exists because the failures that leave holes are mostly TRANSIENT — a 503
   * from one CDN edge, a connection dropped mid-flight, a sink with no room
   * until the next eviction — and blacklisting on the first one leaves a
   * region of the cloud that never loads again however long the user stares at
   * it. Backed off rather than retried per frame; see `retryDelayFrames`.
   */
  readonly retryAt: Map<number, number>;
  /**
   * Decoded nodes waiting to be staged into the sink.
   *
   * Attaching is a memcpy into a slab plus an update range three uploads on the
   * next render. Doing every completion in the frame it lands makes the upload
   * cost a burst: measured on autzen at target 0.5, frame p50 stays near vsync
   * at 19.8 ms while p95 hits 72 ms, and the spike tracks RESIDENT node count
   * (109 -> 926), not visible points or draw calls. Spreading the staging over
   * frames is what turns that burst into a slope.
   */
  readonly pending: Array<{ index: number; data: DecodedPointData; level: number }>;
  /**
   * Indices sitting in `pending`.
   *
   * Residency is only marked at DRAIN time, so without this a node that has
   * finished loading but not yet been staged is neither in flight nor resident
   * — and `stream` dispatches it a second time. The duplicate then finds its
   * block already allocated, the attach returns 0, and it is reported as a sink
   * refusal.
   */
  readonly queued: Set<number>;
  prevMinSpacing: number;
  /**
   * The finest point pitch seen anywhere in this cloud so far, world units.
   *
   * A PROPERTY OF THE CLOUD, never of a selection — feeding a per-frame
   * quantity back into `cam.nearFloor` closes the loop documented at
   * `updateCamera`. It only ever DECREASES, as lazy expansion discovers deeper
   * nodes and as attached tiles report their measured pitch, so it converges
   * instead of oscillating.
   *
   * Replaces `pointSpacingAt(maxLevel)`, which is that same number only while
   * the pitch is a closed form of the level. A tileset carries a per-node pitch
   * and the deepest level is not the finest one.
   */
  minPitchWorld: number;
  /** How far `minPitchWorld` has scanned `nodePointSpacing`. */
  scannedNodes: number;
  /**
   * Where this cloud's ground is, refined as nodes stream in.
   *
   * A PROPERTY OF THE CLOUD, like `minPitchWorld`: the header's floor is a
   * single bad return away from being useless, so anything that has to place
   * geometry under the survey asks here instead. See {@link GroundLevel}.
   */
  readonly groundLevel: GroundLevel;
}

/**
 * The cloud-wide point-pitch floor, refreshed incrementally.
 *
 * On a closed-form tree this is `pointSpacingAt(maxLevel)` and nothing changed:
 * that number only ever falls as expansion discovers deeper chunks, so folding
 * it into a running minimum returns exactly the same value.
 *
 * On a per-node tree the deepest level is NOT the finest, so the floor is the
 * minimum over the array. Each node is scanned once ever — O(nodes added) per
 * frame, not O(nodeCount) — and entries a driver fills LATER, after a tile is
 * decoded, are folded in at attach time instead. Both paths only ever lower it,
 * which is the invariant `updateCamera` depends on.
 */
export function cloudPitchFloor(h: {
  readonly hierarchy: PitchSource & {
    readonly nodeCount: number;
    readonly maxLevel: number;
  };
  minPitchWorld: number;
  scannedNodes: number;
}): number {
  const arr = h.hierarchy.nodePointSpacing;
  if (arr === undefined) {
    const closed = h.hierarchy.pointSpacingAt(h.hierarchy.maxLevel);
    if (closed < h.minPitchWorld) h.minPitchWorld = closed;
    return h.minPitchWorld;
  }
  const n = Math.min(h.hierarchy.nodeCount, arr.length);
  for (let i = h.scannedNodes; i < n; i++) {
    const v = arr[i]!;
    if (v > 0 && v < h.minPitchWorld) h.minPitchWorld = v;
  }
  h.scannedNodes = n;
  return h.minPitchWorld;
}

/**
 * A point cloud viewer over three's WebGPU renderer.
 *
 * Construction is synchronous and touches no GPU; `init()` is the async,
 * cancellable step that creates the device. Nothing happens at module scope, so
 * importing this package is safe under SSR and in Node.
 */
/**
 * The instanced sinks draw through three and cannot exist without the material,
 * which arrives with three's renderer in `init`. Reaching here without one
 * means `addCloud` ran first — a sequencing mistake, and one worth naming: the
 * alternative was a cloud that silently drew nothing.
 */
function requireMaterial(m: PointCloudMaterial | undefined): PointCloudMaterial {
  if (m === undefined) {
    throw new VoxelkloudError(
      "webgpu-unavailable",
      "The instanced rasteriser needs a material, which `init` loads together " +
        "with three's renderer. Await `view.init()` before `addCloud`.",
    );
  }
  return m;
}

export class PointCloudView {
  readonly scene = new Scene();
  readonly camera: PerspectiveCamera;
  /**
   * three's renderer, present ONLY on the instanced path.
   *
   * It was non-optional and always constructed. Now compute and points open
   * their own device or GL 2 context and never build one, so a caller reaching
   * for it has to check — the type says so.
   */
  get renderer(): WebGPURenderer | undefined {
    return this.threeRenderer;
  }
  readonly stats: ViewStats = {
    frameMs: 0,
    selectMs: 0,
    visibleNodes: 0,
    visiblePoints: 0,
    residentNodes: 0,
    residentMB: 0,
    drawCalls: 0,
    slabs: 0,
    residentPoints: 0,
    pendingAttach: 0,
    standInNodes: 0,
    movingBudget: false,
    loading: 0,
    maxLevel: 0,
    lastError: undefined,
    abortedLoads: 0,
    failedNodes: 0,
    evictionStalled: false,
    limitedBy: "complete",
    achievedScreenError: 0,
  };

  private readonly clouds: CloudHandle[] = [];
  private readonly groundIndices = new Map<number, GroundIndex>();
  /**
   * Whether the CALLER named a target. Only when they did not may a cloud's
   * format-native `defaultScreenError` take over — an explicit 1.35 must not be
   * silently replaced by a driver's 16.
   */
  private readonly targetNamed: boolean;
  /** Set once, by the first cloud that carries a format default. */
  private targetAdopted = false;
  private readonly lodOptions: { -readonly [K in keyof ResolvedLodOptions]: ResolvedLodOptions[K] };
  private readonly materialOptions;
  private readonly maxConcurrent: number;
  private readonly maxResidentBytes: number;
  private readonly maxAttachBytes: number;
  private readonly abortSuperseded: boolean;
  private readonly abortOutsideFrustum: boolean;
  private readonly movingBudgetScale: number;
  private readonly movingSettleFrames: number;
  /** Camera world matrix as of the last frame, to detect motion without an API. */
  private readonly lastCam = new Float64Array(16);
  /** The projection as of the last frame: fov, aspect and zoom all land here. */
  private readonly lastProj = new Float64Array(16);
  /** Frames since the camera last changed. */
  private stillFrames = 0;
  /** `lodOptions`, or a budget-reduced copy while the camera is moving. */
  private frameLodOptions!: ResolvedLodOptions;
  private readonly scratchMatrix = new Matrix4();
  private readonly scratchInverse = new Matrix4();
  private readonly scratchVec = new Vector3();
  private readonly drawSize = new Vector2();
  private readonly clipFromCloudM = new Matrix4();
  private readonly viewFromCloudM = new Matrix4();
  /**
   * The screen-sized half of the compute path, shared by every cloud so they
   * accumulate into ONE depth buffer and therefore occlude each other. Created
   * after `init`, because it needs the device three opened.
   */
  private raster: ComputeRasterizer | undefined;
  /** The WebGL 2 points path's frame-level half, and the context it draws with. */
  private pointsRaster: PointsRasterizer | undefined;
  private gl: WebGL2RenderingContext | undefined;
  /**
   * three's renderer, and ONLY for the instanced path.
   *
   * It used to own the canvas for all three rasterisers, which meant every
   * consumer downloaded and initialised three's WebGPU build even to draw a
   * single point through raw WebGL. Measured: `WebGPURenderer.init()` alone
   * costs 27 ms against 3 ms for `requestAdapter` + `requestDevice` +
   * `configure`, on top of 62 kB gzipped that never had to arrive.
   */
  private threeRenderer: WebGPURenderer | undefined;
  /**
   * `createPointMaterial`, loaded with three's renderer or not at all.
   *
   * `addCloud` is synchronous and cannot await an import, so the instanced
   * branch of `init` puts it here first. A caller who adds a cloud before
   * awaiting `init` therefore gets no material — which is already true of the
   * rasteriser choice itself, and is reported the same way.
   */
  private makeMaterial: typeof createPointMaterial | undefined;
  /**
   * Set once the device dies, and never cleared: a lost device cannot come back,
   * and pretending otherwise would have the render loop spin on a corpse.
   */
  private lostInfo: DeviceLostInfo | undefined;
  /** Non-null once the device is gone. Read it before trusting a black frame. */
  get deviceLost(): DeviceLostInfo | undefined {
    return this.lostInfo;
  }
  /**
   * What the GPU spent on each pass, in milliseconds, or `undefined` when
   * {@link PointCloudViewOptions.gpuTiming} was off or unavailable.
   *
   * Averaged over samples taken every thirtieth frame, so it lags the work it
   * describes by a few frames and is useless for anything that steers. It is
   * for answering "where did the frame go", which nothing else here can.
   */
  get gpuTimings(): GpuTimings | undefined {
    return this.raster?.timings;
  }

  /** First few uncaptured GPU errors, in order. Validation failures land here. */
  readonly gpuErrors: string[] = [];
  /**
   * Shader compilation messages that were NOT errors.
   *
   * A module that compiles with warnings still runs, and on some drivers what
   * warns here is what draws nothing there. They are worth collecting for the
   * same reason the errors are: nothing about them throws.
   */
  readonly gpuWarnings: string[] = [];
  /**
   * Which GPU won. Undefined until `init`, and on any browser whose adapter
   * declines to say.
   *
   * This is the field that turns "it went black on my machine" into something
   * actionable: the same code is fine on one vendor's driver and not another's,
   * and without this every report is indistinguishable.
   */
  adapterInfo: GpuAdapterInfo | undefined;
  private readonly bornAt = typeof performance !== "undefined" ? performance.now() : 0;
  /** The device and swapchain the compute path draws into. Ours, not three's. */
  private device: GPUDevice | undefined;
  private gpuContext: GPUCanvasContext | undefined;
  /** The EFFECTIVE ratio: what the caller asked for, times the render scale. */
  private pixelRatio = 1;
  /**
   * What the caller last passed to {@link setSize}, and the ceiling the render
   * scale multiplies.
   *
   * Kept apart from {@link pixelRatio} so the two owners never fight. The page
   * owns the CSS box and the device pixel ratio, through a ResizeObserver it
   * calls whenever the layout moves; the quality controller owns the fraction
   * of that ratio actually rendered. Collapsing them into one number means the
   * next resize silently undoes the last quality decision — which presents as
   * a viewer that is smooth until you drag the window, and never again.
   */
  private requestedPixelRatio = 1;
  private cssWidth = 1;
  private cssHeight = 1;
  /** 1 unless the quality ladder is asking for less than the full ratio. */
  private renderScale = 1;
  /** Undefined when the caller pinned a level or turned the ladder off. */
  private auto: QualityController | undefined;
  /** The rung in force, whether auto chose it or the caller pinned it. */
  private qualityIndex = -1;
  /** Timestamp of the previous `renderFrame`, for the presented interval. */
  private lastFrameAt = 0;
  private get onQuality():
    | ((level: QualityLevel, index: number, auto: boolean) => void)
    | undefined {
    return this.options.onQualityChange;
  }
  private overlay: OverlayRenderer | undefined;
  /** What actually drew, after capability resolution. Public so a caller can
   *  see that a compute request fell back rather than guess from a frame time. */
  rasterizer: "compute" | "points" | "instanced" = "instanced";
  /**
   * The depth convention of the matrix the camera holds RIGHT NOW.
   *
   * It used to be a field set once per rasteriser, and both settings that
   * mattered were wrong. Compute declared "zero-to-one" because WebGPU is —
   * but the camera's matrix stays -1..1 on that path, which has no three
   * renderer to switch it, so the scheduler culled every node between `near`
   * and twice `near`. A 17,500-point cloud close to the camera drew 1,500 and
   * reported itself complete. And the instanced path compared against 2000,
   * which is three's WebGL constant, so it had the two answers swapped.
   *
   * The DRAW was never affected: the compute sink and the overlay remap the
   * matrix themselves (`toZeroToOneDepth`). Only the selection read it raw.
   */
  private get depthRange(): DepthRange {
    return depthRangeOf(this.camera.coordinateSystem);
  }
  private frame = 0;
  private initialized = false;
  private disposed = false;
  private dirty = true;
  private edl: EdlPipeline | undefined;
  /** Held so a cloud added after the cut still gets it. */
  private clipPlanes: Float32Array | undefined;
  private clipTarget: ClipTarget = "all";
  /** O teto onde o kernel para; a verificação compara contra o mínimo com ele. */
  private deviationCeiling = 5;
  /** A árvore da última medição, para agrupar o desvio sem a reconstruir. */
  private deviationBvh: TriangleBvh | undefined;

  constructor(private readonly options: PointCloudViewOptions) {
    this.camera = new PerspectiveCamera(60, 1, 1, 20_000);
    // Potree v2 data is Z-up CRS; three defaults to Y-up, which puts every
    // terrain cloud on its side.
    this.camera.up.set(0, 0, 1);
    // NO renderer here. Which one exists — if any — is a capability question,
    // and capability is only knowable in `init`, which is async. The background
    // is held instead of pushed, and applied by whichever path wins.
    this.pixelRatio = 1;
    this.targetNamed =
      options.lod?.targetScreenError !== undefined ||
      options.lod?.targetPixelSpacing !== undefined;
    this.lodOptions = resolveLodOptions(options.lod);
    this.materialOptions = options.material ?? {};
    this.maxConcurrent = options.maxConcurrentLoads ?? 12;
    this.maxResidentBytes = options.maxResidentBytes ?? 512 * 1024 * 1024;
    this.maxAttachBytes = options.maxAttachBytesPerFrame ?? 8 * 1024 * 1024;
    this.abortSuperseded = options.abortSuperseded ?? false;
    this.abortOutsideFrustum = options.abortOutsideFrustum ?? true;
    this.movingBudgetScale = Math.min(Math.max(options.movingBudgetScale ?? 1, 0.05), 1);
    this.movingSettleFrames = Math.max(options.movingSettleFrames ?? 6, 1);
  }

  /** Whether the caller asked for compute, explicitly or by taking the default. */
  private wantsCompute(): boolean {
    const mode = this.options.sinkMode ?? "auto";
    return (mode === "auto" || mode === "compute") && this.options.forceWebGL !== true;
  }

  /** Points is the WebGL 2 answer, so `"auto"` reaches it only where compute
   *  did not — which `forceWebGL` also makes reachable on purpose. */
  private wantsPoints(): boolean {
    const mode = this.options.sinkMode ?? "auto";
    return mode === "points" || (mode === "auto" && this.raster === undefined);
  }

  async init(): Promise<void> {
    if (this.initialized) return;
    const canvas = this.options.canvas;
    const bg = this.options.background ?? [0, 0, 0];
    const edlOpts =
      this.options.edl !== undefined
        ? {
            edl: {
              strength: this.options.edl.strength ?? 1,
              radius: this.options.edl.radius ?? 1.4,
            },
          }
        : {};

    // COMPUTE first, on a device we open ourselves. Nothing here goes through
    // three: the rasteriser writes its own WGSL and the overlay draws straight
    // to the swapchain.
    if (this.wantsCompute() && typeof navigator !== "undefined" && navigator.gpu !== undefined) {
      try {
        const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
        // The default maxStorageBufferBindingSize is 128 MiB, which a point
        // budget past ~11M points overruns on the position buffer alone. The
        // adapter almost always offers more — ask for all of it, and let the
        // sink clamp its capacity to whatever the device actually granted.
        // `timestamp-query` is OPTIONAL and asked for only when the caller
        // wants it: a required feature the adapter lacks makes `requestDevice`
        // reject outright, which would turn a diagnostic into a viewer that
        // does not open.
        const wantsTiming =
          this.options.gpuTiming === true && adapter?.features.has("timestamp-query") === true;
        const device = await adapter?.requestDevice({
          requiredLimits: {
            maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize,
            maxBufferSize: adapter.limits.maxBufferSize,
          },
          ...(wantsTiming ? { requiredFeatures: ["timestamp-query" as const] } : {}),
        });
        if (adapter !== null && adapter !== undefined) {
          // `info` is a plain object on Chrome and absent elsewhere; spread
          // rather than keep the adapter, which should not outlive this scope.
          const i = (adapter as unknown as { info?: GpuAdapterInfo }).info;
          if (i !== undefined) {
            this.adapterInfo = {
              ...(i.vendor !== undefined ? { vendor: i.vendor } : {}),
              ...(i.architecture !== undefined ? { architecture: i.architecture } : {}),
              ...(i.device !== undefined ? { device: i.device } : {}),
              ...(i.description !== undefined ? { description: i.description } : {}),
            };
          }
        }
        if (device !== undefined) {
          // The context is claimed LAST, and only once the device is in hand: a
          // canvas gives out one context type for its lifetime, so claiming
          // "webgpu" before knowing compute can run would make the WebGL 2
          // fallback unreachable on the same canvas.
          const ctx = canvas.getContext("webgpu") as GPUCanvasContext | null;
          if (ctx !== null) {
            const format = navigator.gpu.getPreferredCanvasFormat();
            ctx.configure({ device, format, alphaMode: "opaque" });
            this.device = device;
            this.gpuContext = ctx;
            // BEFORE the first submit. A device can be lost at any moment —
            // a driver reset, the machine sleeping, another process taking the
            // VRAM — and the only signal is this promise.
            void device.lost.then((info) => {
              this.lostInfo = {
                reason: String(info.reason),
                message: String(info.message),
                afterSeconds:
                  Math.round(((performance.now() - this.bornAt) / 1000) * 10) / 10,
              };
              this.options.onDeviceLost?.(this.lostInfo);
            });
            // Validation errors do not throw and do not reject anything: they
            // are delivered here or nowhere, and a shader that fails validation
            // simply draws nothing.
            device.addEventListener("uncapturederror", (e) => {
              if (this.gpuErrors.length >= 24) return;
              const err = (e as GPUUncapturedErrorEvent).error;
              this.gpuErrors.push(String(err?.message ?? err));
            });
            this.raster = new ComputeRasterizer(device, ctx, format, {
              background: bg,
              warnings: this.gpuWarnings,
              ...(this.options.gpuTiming === true
                ? {
                    timing: true,
                    ...(this.options.gpuTimingEvery !== undefined
                      ? { timingEvery: this.options.gpuTimingEvery }
                      : {}),
                  }
                : {}),
              ...edlOpts,
            });
            this.rasterizer = "compute";
          }
        }
      } catch {
        // A refused adapter or device is a FALLBACK, not a failure: points and
        // instanced are both still reachable, and a throw here would take the
        // whole view down over a capability question.
        this.device = undefined;
        this.gpuContext = undefined;
      }
    }

    // POINTS, where compute did not reach. A plain WebGL 2 context, opened
    // directly rather than borrowed from a renderer we would otherwise be
    // paying 62 kB to construct.
    if (this.raster === undefined && this.wantsPoints()) {
      const gl = canvas.getContext("webgl2", {
        alpha: false,
        antialias: false,
        depth: true,
        // The capture harness reads pixels back after the frame, and without
        // this the buffer is undefined by then on some drivers.
        preserveDrawingBuffer: false,
        powerPreference: "high-performance",
      }) as WebGL2RenderingContext | null;
      if (gl !== null) {
        this.pointsRaster = new PointsRasterizer(gl, {
          background: bg,
          warnings: this.gpuWarnings,
          ...edlOpts,
        });
        this.gl = gl;
        this.rasterizer = "points";
      }
    }

    // INSTANCED, the last fallback, and the ONLY path that needs three's
    // renderer — it draws `NodeMaterial` through three, and EDL here is three's
    // `PostProcessing`. Both live in the WebGPU build, so both arrive now or
    // never.
    if (this.raster === undefined && this.pointsRaster === undefined) {
      const { WebGPURenderer } = await import("three/webgpu");
      const renderer = new WebGPURenderer({
        canvas,
        antialias: false,
        // Forcing the fallback is how it gets TESTED. A path that only runs on
        // hardware nobody on the team has is a path nobody finds out is broken.
        ...(this.options.forceWebGL === true ? { forceWebGL: true } : {}),
      });
      // NOT optional. Without it the model-view product is computed in float32
      // IN THE SHADER, and cloud-relative positions come out WORSE than
      // absolute ones — a measured 34.1 px of jitter against 29.2 px. With it,
      // 0.46 px.
      renderer.highPrecision = true;
      renderer.setClearColor(new Color(bg[0], bg[1], bg[2]), 1);
      renderer.setPixelRatio(this.pixelRatio);
      await renderer.init();
      this.threeRenderer = renderer;
      this.rasterizer = "instanced";
      ({ createPointMaterial: this.makeMaterial } = await import("./material.js"));
      if (this.options.edl !== undefined) {
        const { createEdlPipeline } = await import("./edl.js");
        this.edl = createEdlPipeline(renderer, this.scene, this.camera, this.options.edl);
      }
    }

    // DISPOSED WHILE THIS WAS AWAITING. Everything above was created after
    // `dispose` had already run and found nothing to release, so it is released
    // here — and the view stays uninitialised, which is what makes
    // `renderFrame` and `addCloud` on it the no-ops they already are.
    if (this.disposed) {
      this.releaseGpu();
      return;
    }
    this.initialized = true;
    // LAST, because every signal it reads is decided above: which rasteriser
    // won, and what the adapter admitted to being. Seeding quality before this
    // point would probe a device that does not exist yet and always answer
    // with the default rung.
    this.startQuality();
    this.dirty = true;
  }

  /**
   * Put the quality option into force, once, at the end of `init`.
   *
   * THE DEFAULT DEPENDS ON WHETHER THE CALLER TUNED ANYTHING. With no `lod` it
   * is `"auto"`: nobody expressed an opinion, and the honest thing is to fit
   * the machine. With an `lod` it is OFF, because someone who set a budget and
   * a screen error by hand has already answered this question, and an
   * automatic setting that rounds their 5,000,000 down to the ladder's nearest
   * 3,000,000 would be a regression wearing a feature's clothes. They can still
   * ask for `"auto"` explicitly, and then the ceiling applies.
   */
  private startQuality(): void {
    const asked = this.options.quality;
    const mode = asked ?? (this.options.lod === undefined ? "auto" : false);
    if (mode === false) return;
    this.setQuality(mode);
  }

  /**
   * Add a cloud. `hierarchy` must already have its root expanded.
   *
   * `openPoints` is the driver's reader factory — `loadPointCloud` returns one
   * bound to the source, or take it from `format.openPoints`. It is a FACTORY
   * rather than a ready reader because the attribute selection depends on this
   * view's colour mode, which the caller does not know.
   */
  addCloud(
    source: PointCloudSourceBase,
    hierarchy: PointCloudTreeBase,
    openPoints: PointReaderFactory,
  ): PointCloudObject3D {
    const origin = source.bounds.min;
    const sceneOrigin =
      this.clouds.length === 0 ? origin : this.clouds[0]!.object.getSceneOrigin();
    const object = new PointCloudObject3D(origin, sceneOrigin);

    // A colour mode that reads a per-point scalar needs that attribute both
    // DECODED and in a lane three can bind. `_getVertexFormat` has no entry for
    // a 1-component Uint8Array, so a raw uint8 classification resolves to
    // `undefined` in the pipeline descriptor and the device rejects the draw —
    // Task 4's `scalarFormat: "gpu"` with an `f32` lane is what avoids that.
    const colorMode = this.materialOptions.colorMode;
    const scalarAttribute =
      colorMode === undefined ? undefined : scalarAttributeFor(colorMode);
    if (
      scalarAttribute !== undefined &&
      !source.attributesByName.has(scalarAttribute)
    ) {
      throw new VoxelkloudError(
        "unsupported-point-data",
        `Colour mode ${JSON.stringify(colorMode?.kind)} reads a per-point ` +
          `attribute named ${JSON.stringify(scalarAttribute)}, which this ` +
          `cloud does not have. It has: ` +
          `${source.attributes.map((a) => JSON.stringify(a.name)).join(", ")}.`,
      );
    }

    // Task 4 writes the SOURCE alpha when the colour attribute has four
    // elements, so whether the arena must stamp it is a per-cloud fact, decided
    // here rather than sniffed per node.
    const color = source.attributes.find((a) => a.role === "color");
    const needsAlphaStamp = (color?.numElements ?? 3) >= 4;

    const reader = openPoints({
      computeBounds: true,
      ...(this.options.decompress !== undefined
        ? { decompress: this.options.decompress }
        : {}),
      ...(this.options.decodeWorkers !== undefined
        ? { decodeWorkers: this.options.decodeWorkers }
        : {}),
      ...pointDecodeSelection(source, scalarAttribute),
    });

    const materialOptions = {
      // CLOUD-RELATIVE, because that is the frame `pointOffset` is in. The tight
      // bounds are absolute CRS, and feeding those straight in subtracts an
      // absolute elevation from a relative one: on autzen that is (0 - 406) /
      // 209, clamped to 0 for every point, so the whole cloud renders as the
      // ramp's first stop. It only shows on a cloud with no RGB, which is why it
      // survived until a 3DEP survey turned up.
      elevationRange: cloudRelativeElevationRange(source),
      ...(scalarAttribute !== undefined
        ? { scalarRange: scalarRangeFor(source, reader, scalarAttribute) }
        : {}),
      ...this.materialOptions,
    };
    // Only the instanced path has one, because only it renders through three.
    // Compute and points take their splat sizing from `resolved` below — the
    // same numbers the material would have derived — and never touch it.
    const material = this.makeMaterial?.(materialOptions);
    // The compute path needs the SAME resolved numbers the material derived —
    // splat multiplier, pixel clamps, ramp ranges — so both rasterisers size a
    // splat identically and a comparison between them is a comparison.
    const resolved = resolvePointMaterialOptions(materialOptions);
    const cut = new OctreeCut(this.lodOptions.maxNodes);
    if (material !== undefined) material.uCutMap.value = cut.map;

    // Resolved here, not in `init`: a caller who never awaited `init` has no
    // device yet, and silently drawing through a different rasteriser than the
    // one they asked for is worse than saying so. `rasterizer` reports what won.
    const useCompute = this.raster !== undefined;
    if (this.wantsCompute() && !useCompute) {
      this.rasterizer = "instanced";
      console.warn(
        "voxelkloud: compute rasteriser unavailable, falling back to instanced. " +
          "`await view.init()` before `addCloud` if the device was simply not ready yet.",
      );
    }
    const root0 = hierarchy.root;
    const computeSink = useCompute
      ? new ComputeSink(
          this.device!,
          this.raster!,
          cut,
          {
            // CLOUD-LOCAL, the same frame `pointOffset` and the arena use.
            min: [root0.minX - origin[0], root0.minY - origin[1], root0.minZ - origin[2]],
            size: [root0.maxX - root0.minX, root0.maxY - root0.minY, root0.maxZ - root0.minZ],
          },
          {
            pointBudget: this.lodOptions.pointBudget,
            // The budget is a VIEW-wide number and this sink serves ONE cloud.
            // Handing it the cloud's own count is what stops a page of small
            // clouds from reserving the budget once per panel — see
            // `initialCapacity`.
            cloudPoints: source.pointCount,
            colorMode: resolved.colorMode,
            sizeMultiplier: resolved.sizeMultiplier,
            minPixelSize: resolved.minPixelSize,
            maxPixelSize: resolved.maxPixelSize,
            elevationRange: resolved.elevationRange,
            scalarRange: resolved.scalarRange,
            background: this.options.background ?? [0, 0, 0],
            ...(this.options.compactDispatch !== undefined
              ? { compactDispatch: this.options.compactDispatch }
              : {}),
          },
          scalarAttribute,
        )
      : undefined;
    // Uma nuvem que chega depois adota o corte vigente — mas só se ele for
    // dela. Sem isto, abrir uma segunda nuvem com um corte "model" activo
    // fatiaria a nuvem nova e nenhuma das outras.
    computeSink?.setClipPlanes(this.clipTarget === "all" ? this.clipPlanes : undefined);
    // Mesma condição do computeSink (`useCompute`): o rasterizador de splat é
    // WebGPU-only, e sem device não há pra onde desenhar. Qual nuvem de fato
    // TEM gaussianas só se sabe nó a nó, dentro de `attach` — ver o campo.
    const splatSink = useCompute
      ? new SplatSink(this.device!, navigator.gpu.getPreferredCanvasFormat())
      : undefined;
    const pointsSink =
      this.pointsRaster !== undefined && this.gl !== undefined
        ? new PointsSink(
            this.gl,
            cut,
            {
              // CLOUD-LOCAL, the same frame `pointOffset` and the arena use.
              min: [root0.minX - origin[0], root0.minY - origin[1], root0.minZ - origin[2]],
              size: [root0.maxX - root0.minX, root0.maxY - root0.minY, root0.maxZ - root0.minZ],
            },
            {
              pointBudget: this.lodOptions.pointBudget,
              cloudPoints: source.pointCount,
              colorMode: resolved.colorMode,
              sizeMultiplier: resolved.sizeMultiplier,
              minPixelSize: resolved.minPixelSize,
              maxPixelSize: resolved.maxPixelSize,
              elevationRange: resolved.elevationRange,
              scalarRange: resolved.scalarRange,
              background: this.options.background ?? [0, 0, 0],
            },
            scalarAttribute,
            this.pointsRaster.pointProg,
          )
        : undefined;
    const sink =
      computeSink ??
      pointsSink ??
      ((this.options.sinkMode ?? "auto") === "per-node"
        ? new PerNodeSink(object, requireMaterial(material), scalarAttribute)
        : new ArenaSink(
            object,
            requireMaterial(material),
            (l) => hierarchy.pointSpacingAt(l),
            (l) => hierarchy.boundingRadiusAt(l),
            needsAlphaStamp,
            this.options.maxLivenessOpsPerFrame !== undefined
              ? { maxLivenessOpsPerFrame: this.options.maxLivenessOpsPerFrame }
              : {},
            scalarAttribute,
          ));

    // A tile format's error is not a point pitch, so its calibrated threshold is
    // not 1.35 px. Adopt it only when the caller named none, and only once: two
    // clouds with different defaults would otherwise fight over a knob that is
    // global to the view.
    if (
      !this.targetNamed &&
      !this.targetAdopted &&
      hierarchy.defaultScreenError !== undefined
    ) {
      this.lodOptions.targetScreenError = hierarchy.defaultScreenError;
      this.targetAdopted = true;
    }

    // CLOUD-LOCAL, the frame `pointOffset` is in. `origin` is `source.bounds.min`
    // and the root node's box IS `source.bounds`, so this reduces to a zero
    // corner and the cube extent — written out rather than assumed, so a format
    // whose root box is not the indexing volume still walks the right box.
    const standIns = createStandInScratch(0);
    const root = hierarchy.root;
    if (material !== undefined) {
      material.uRootMin.value = {
        x: root.minX - origin[0],
        y: root.minY - origin[1],
        z: root.minZ - origin[2],
      };
      material.uRootSize.value = {
        x: root.maxX - root.minX,
        y: root.maxY - root.minY,
        z: root.maxZ - root.minZ,
      };
    }

    this.scene.add(object);
    this.clouds.push({
      hidden: false,
      source,
      hierarchy,
      object,
      material,
      cut,
      sink,
      computeSink,
      pointsSink,
      splatSink,
      reader,
      scratch: createLodScratch(),
      selection: createLodSelection(this.lodOptions.maxNodes),
      cam: {
        clipFromAbs: new Float64Array(16),
        camX: 0,
        camY: 0,
        camZ: 0,
        slope: 1,
        viewportHeightPx: 1,
        orthographic: false,
        orthoProjFactor: 0,
        nearFloor: 1,
        depthRange: this.depthRange,
        reversedDepth: false,
      },
      lastSeen: new Map(),
      resident: new Set(),
      visible: new Int32Array(0),
      replaceScratch: createReplaceScratch(0),
      standIns,
      isStandIn: (i) => standIns.stamp[i] === standIns.epoch,
      inFlight: new Map(),
      failed: new Set(),
      empty: new Set(),
      attempts: new Map(),
      retryAt: new Map(),
      pending: [],
      queued: new Set(),
      prevMinSpacing: pitchOf(hierarchy, hierarchy.root.index, 0),
      minPitchWorld: pitchOf(hierarchy, hierarchy.root.index, 0),
      scannedNodes: 0,
      // The same cloud-relative range the elevation ramp is given, for the same
      // reason: `positions` are relative to `source.bounds.min`, and the tight
      // bounds are absolute CRS.
      groundLevel: new GroundLevel(
        ...cloudRelativeElevationRange(source),
        source.pointCount,
      ),
    });
    this.dirty = true;
    return object;
  }

  /**
   * Posiciona a câmera quase de topo sobre `(cx, cy, cz)`, a uma distância
   * proporcional a `span`.
   *
   * Quase — não exatamente de topo: `camera.up` fica em (0, 0, 1), e olhar
   * EXATAMENTE ao longo do eixo `up` é o polo onde a órbita esférica dos
   * `OrbitControls` perde a noção de azimute. Um resto de 10° de inclinação
   * evita o polo sem se notar, e mantém a órbita normal (Z para cima) a
   * funcionar desde o primeiro quadro — a alternativa, pôr `up` em (0,1,0)
   * como a vista 2D faz, prenderia toda a navegação 3D depois disso ao eixo
   * errado.
   *
   * O azimute é fixo a partir de -Y, e não mais a diagonal de antes
   * (`cx+d, cy-d`): uma nuvem cujas paredes já estão nos eixos X/Y lê-se reta
   * assim ao abrir; a diagonal antiga fazia até uma nuvem bem alinhada
   * parecer torta.
   */
  private frameBox(cx: number, cy: number, cz: number, span: number): void {
    const ELEVATION = (80 * Math.PI) / 180;
    const r = span * 1.3;
    this.camera.position.set(cx, cy - r * Math.cos(ELEVATION), cz + r * Math.sin(ELEVATION));
    this.camera.lookAt(cx, cy, cz);
    this.camera.near = Math.max(span / 5000, 0.1);
    this.camera.far = span * 20;
    this.camera.updateProjectionMatrix();
    this.dirty = true;
  }

  /** Frame the camera on a cloud's TIGHT bounds — never the cubic octree box,
   *  which on autzen is 22x taller than the data and would aim at empty sky. */
  frameCloud(index = 0): void {
    const h = this.clouds[index];
    if (h === undefined) {
      if (this.modelAsAnchor(index) !== undefined) this.frameClouds();
      return;
    }
    const b = h.source.tightBoundingBox;
    // A caixa JÁ NA CENA: uma nuvem colocada noutro sistema tem a sua caixa
    // rodada e escalada, e enquadrá-la pelos números crus apontaria a câmera
    // para onde ela estaria se não tivesse sido colocada.
    const box = new Float64Array(6);
    h.object.frame().sceneBox(
      b.min[0], b.min[1], b.min[2], b.max[0], b.max[1], b.max[2], box,
    );
    const span = Math.max(box[3]! - box[0]!, box[4]! - box[1]!, box[5]! - box[2]!);
    this.frameBox((box[0]! + box[3]!) / 2, (box[1]! + box[4]!) / 2, (box[2]! + box[5]!) / 2, span);
  }

  /**
   * A união das bordas de TODAS as nuvens, em coordenadas de cena.
   *
   * `undefined` quando não há nenhuma. Todas partilham a origem de cena — a
   * primeira a abrir define-a e as seguintes herdam-na — mas NÃO partilham
   * necessariamente o sistema de coordenadas, e por isso cada uma converte
   * pela sua própria `frame` em vez de todas pela mesma subtração.
   */
  private allCloudsBox():
    | { min: [number, number, number]; max: [number, number, number] }
    | undefined {
    if (this.clouds.length === 0) return this.modelBox;
    const min: [number, number, number] = [Infinity, Infinity, Infinity];
    const max: [number, number, number] = [-Infinity, -Infinity, -Infinity];
    const box = new Float64Array(6);
    for (const h of this.clouds) {
      const b = h.source.tightBoundingBox;
      h.object.frame().sceneBox(
        b.min[0], b.min[1], b.min[2], b.max[0], b.max[1], b.max[2], box,
      );
      for (let i = 0; i < 3; i++) {
        min[i] = Math.min(min[i]!, box[i]!);
        max[i] = Math.max(max[i]!, box[3 + i]!);
      }
    }
    return { min, max };
  }

  /**
   * Enquadrar TODAS as nuvens de uma vez.
   *
   * Existe à parte de {@link frameCloud} porque um projeto de vários ladrilhos
   * abre em todos eles: enquadrar o primeiro deixaria os vizinhos fora do ecrã
   * e a pessoa a arrastar à procura do resto do levantamento.
   */
  frameClouds(): void {
    const b = this.allCloudsBox();
    if (b === undefined) return;
    const span = Math.max(
      b.max[0] - b.min[0],
      b.max[1] - b.min[1],
      b.max[2] - b.min[2],
    );
    this.frameBox((b.min[0] + b.max[0]) / 2, (b.min[1] + b.max[1]) / 2, (b.min[2] + b.max[2]) / 2, span);
  }

  /** Onde {@link frameClouds} aponta — o alvo de órbita com várias nuvens. */
  targetForClouds(): Vector3 {
    const b = this.allCloudsBox();
    if (b === undefined) return new Vector3();
    return new Vector3(
      (b.min[0] + b.max[0]) / 2,
      (b.min[1] + b.max[1]) / 2,
      (b.min[2] + b.max[2]) / 2,
    );
  }

  /**
   * A cloud's GROUND, in scene units — where imagery under the survey belongs.
   *
   * `undefined` until the cloud has streamed in far enough for the answer to be
   * FINAL — deliberately, so a caller can WAIT rather than place something on a
   * first guess and move it a second later. Ask again on a timer; when it
   * answers, the number does not move afterwards.
   *
   * A caller that cannot wait falls back to `tightBoundingBox.min[2]`, which is
   * the same answer on a clean cloud and a far worse one on a noisy survey.
   * See {@link GroundLevel} for why the declared floor is not usable on its own.
   */
  groundZ(index = 0): number | undefined {
    const h = this.clouds[index];
    if (h === undefined) return this.modelAsAnchor(index)?.min[2];
    const relative = h.groundLevel.get();
    if (relative === undefined) return undefined;
    // Cloud-relative to scene: the frame carries that, and it is the identity
    // for the cloud that DEFINED the scene origin.
    return h.object.frame().localZToScene(relative);
  }

  /** Where `frameCloud` aims — the orbit target for controls. */
  targetFor(index = 0): Vector3 {
    const h = this.clouds[index];
    if (h === undefined) {
      const m = this.modelAsAnchor(index);
      return m === undefined
        ? new Vector3()
        : new Vector3((m.min[0] + m.max[0]) / 2, (m.min[1] + m.max[1]) / 2, (m.min[2] + m.max[2]) / 2);
    }
    const b = h.source.tightBoundingBox;
    const c = { x: 0, y: 0, z: 0 };
    h.object.frame().absToScene(
      (b.min[0] + b.max[0]) / 2,
      (b.min[1] + b.max[1]) / 2,
      (b.min[2] + b.max[2]) / 2,
      c,
    );
    return new Vector3(c.x, c.y, c.z);
  }

  /**
   * The overlay renderer, or undefined when the scene holds nothing to draw.
   *
   * Checked per frame so an app that adds nothing pays nothing beyond a walk
   * of the scene's direct children.
   */
  private overlayFor(): OverlayRenderer | undefined {
    if (this.scene.children.length === 0) return undefined;
    // Our device now, not one reached out of three's backend. The overlay is
    // WebGPU-only either way, so a WebGL 2 view simply has none.
    const device = this.device;
    if (device === undefined) return undefined;
    this.overlay ??= new OverlayRenderer(
      device,
      navigator.gpu.getPreferredCanvasFormat(),
      OVERLAY_DEPTH_FORMAT,
    );
    // Nobody else updates these. On the compute path `renderer.render(scene)`
    // never runs, so three never walks the graph — a mesh whose local
    // transform was set still has an IDENTITY world matrix, and draws at the
    // scene origin instead of where the app put it. That cost an afternoon.
    this.scene.updateMatrixWorld(true);
    const clouds = new Set(this.clouds.map((h) => h.object as unknown as object));
    return this.overlay.collect(this.scene, clouds) ? this.overlay : undefined;
  }

  /**
   * A synchronous height/obstacle index over the points currently resident.
   *
   * Exists for callers that run inside a frame — a vehicle, a first-person
   * walker, a collision probe — and cannot await a traversal. It answers from
   * the cut the scheduler has already chosen, so the answer is as detailed as
   * what is on screen and no more; `support` on each sample says how much data
   * stood behind it.
   *
   * The index rebuilds itself only when the resident set changes, so calling
   * this every frame is free after the first.
   */
  groundIndex(cloudIndex = 0, options?: GroundIndexOptions): GroundIndex | undefined {
    const h = this.clouds[cloudIndex];
    if (h === undefined) return undefined;
    let index = this.groundIndices.get(cloudIndex);
    if (index === undefined) {
      index = new GroundIndex();
      this.groundIndices.set(cloudIndex, index);
    }
    // The selected-node count and the newest node index together change
    // whenever the cut does, and both are already maintained per frame.
    const token =
      h.selection.count * 1_000_003 +
      (h.selection.count > 0 ? h.selection.indices[h.selection.count - 1]! : 0);
    index.rebuild(
      {
        selection: h.selection.indices,
        selectionCount: h.selection.count,
        frame: h.object.frame(),
        node: (i: number) => h.hierarchy.node(i),
        readPoints: (i: number) => h.sink.readPoints(i),
      },
      token,
      options ?? {},
    );
    return index;
  }

  /**
   * B4 — regista o modelo e constrói a árvore uma vez.
   *
   * Separado de `setDeviationMesh` de propósito: o alinhamento precisa da
   * árvore ANTES de existir medição nenhuma — é ela que responde "onde no
   * projeto o cursor caiu". Construir duas seria construir a mesma.
   */
  setModel(model: { updateMatrixWorld(force?: boolean): void; traverse(cb: (o: unknown) => void): void }): number {
    this.scene.updateMatrixWorld(true);
    const g = trianglesFromObject(model as unknown as Parameters<typeof trianglesFromObject>[0]);
    this.deviationBvh = buildTriangleBvh(g.tris, g.features);
    this.modelBox = boxOfTriangles(g.tris);
    return this.deviationBvh.triCount;
  }

  /**
   * A caixa do MODELO em cena, guardada por {@link setModel}.
   *
   * É o que responde por uma cena SEM nuvem nenhuma — uma prancha convertida
   * que se abre sozinha. `targetFor`, `groundZ` e `frameClouds` respondem
   * pelo índice 0 como se o modelo fosse a nuvem: o centro dele é o alvo de
   * órbita, o piso dele é o chão do basemap, e é ele que se enquadra. Sem
   * isto cada um devolvia a origem ou `undefined`, e um visualizador escrito
   * à volta da nuvem 0 abria uma tela vazia sobre um modelo que estava lá.
   *
   * Só vale quando NÃO HÁ nuvens: com uma nuvem na cena, é ela que define a
   * origem, o chão e o enquadramento, e o modelo é convidado.
   */
  private modelBox: { min: [number, number, number]; max: [number, number, number] } | undefined;

  /** O modelo a fazer de nuvem 0 — ver {@link modelBox}. */
  private modelAsAnchor(index: number): typeof this.modelBox {
    return index === 0 && this.clouds.length === 0 ? this.modelBox : undefined;
  }

  /**
   * Onde o cursor encontra o MODELO, em coordenadas de cena.
   *
   * A outra metade do alinhamento manual: `pickPoint` diz onde o cursor caiu na
   * nuvem, este diz onde caiu no projeto, e um par dos dois é uma restrição.
   *
   * Raio na CPU contra a árvore, e não leitura de profundidade da GPU: a
   * árvore já existe, a resposta é exata em vez de reconstruída de um buffer de
   * profundidade quantizado, e funciona com a página parada.
   */
  pickModelPoint(screenX: number, screenY: number): { point: [number, number, number]; feature: number } | undefined {
    const bvh = this.deviationBvh;
    if (bvh === undefined || this.drawSize.x === 0) return undefined;
    const ndcX = (screenX * this.pixelRatio / this.drawSize.x) * 2 - 1;
    const ndcY = 1 - (screenY * this.pixelRatio / this.drawSize.y) * 2;
    const origin = this.camera.position;
    const dir = new Vector3(ndcX, ndcY, 0.5).unproject(this.camera).sub(origin).normalize();
    const hit = raycastBvh(bvh, origin.x, origin.y, origin.z, dir.x, dir.y, dir.z);
    return hit === undefined ? undefined : { point: hit.point, feature: hit.feature };
  }

  /**
   * B5 — mede a nuvem contra esta malha.
   *
   * Constrói a BVH uma vez, entrega-a a cada nuvem e corre o kernel. O
   * resultado entra no lugar do escalar, então desenhar o desvio é
   * `setColorMode("scalar")` com a faixa que a tolerância pedir — a rampa, a
   * legenda e o relatório já existem (DEC-B8).
   *
   * `maxDistance` corta a travessia cedo E limita a rampa: um telhado a 40 m do
   * modelo não é um desvio, é outro prédio.
   *
   * Devolve quantos pontos foram medidos, ou 0 se não havia malha nem pontos.
   */
  setDeviationMesh(model: { updateMatrixWorld(force?: boolean): void; traverse(cb: (o: unknown) => void): void }, maxDistance = 5): number {
    if (this.disposed) return 0;
    // A CENA inteira, e não só o modelo. `trianglesFromObject` atualiza a
    // matriz a partir do nó que recebe, mas essa matriz é `pai.matrixWorld *
    // local` — e o pai é quem carrega o alinhamento da B4. Chamado antes do
    // primeiro frame, o pai ainda tem matriz IDENTIDADE, e a BVH sai construída
    // na origem, a mais de um quilômetro dos pontos.
    //
    // Foi exatamente o que aconteceu, e quem acusou foi o oráculo em CPU: o
    // kernel dizia 0,39 m onde a referência dizia 1.208 m para o mesmo ponto.
    // Sem essa comparação, o mapa de cores estaria plausível e errado.
    this.scene.updateMatrixWorld(true);
    const geo = trianglesFromObject(model as unknown as Parameters<typeof trianglesFromObject>[0]);
    const bvh = buildTriangleBvh(geo.tris, geo.features);
    this.deviationBvh = bvh;
    let measured = 0;
    for (const h of this.clouds) {
      const e = h.object.matrixWorld.elements;
      h.computeSink?.setDeviationMesh(bvh.nodes, bvh.tris, [e[12]!, e[13]!, e[14]!], maxDistance);
      this.deviationCeiling = maxDistance;
      measured += h.computeSink?.runDeviation() ?? 0;
    }
    this.dirty = true;
    return measured;
  }

  /**
   * Confere o kernel do desvio contra a referência em CPU, num punhado de
   * pontos. O erro devolvido é em METROS: acima de um milímetro alguma coisa
   * discorda, e o mapa de cores está a mentir por essa margem.
   */
  async checkDeviation(
    model: { updateMatrixWorld(force?: boolean): void; traverse(cb: (o: unknown) => void): void },
    samples = 200_000,
  ): Promise<
    | {
        meanDeviation: number;
        checked: number;
        informative: number;
        maxError: number;
        meanError: number;
        sampleGpu: number[];
        sampleCpu: number[];
      }
    | undefined
  > {
    const h = this.clouds[0];
    if (h?.computeSink === undefined) return undefined;
    const got = await h.computeSink.readDeviationSample(samples);
    if (got === undefined) return undefined;

    const g = trianglesFromObject(model as unknown as Parameters<typeof trianglesFromObject>[0]);
    const bvh = buildTriangleBvh(g.tris, g.features);
    // O MESMO offset que o kernel usou, lido do sink, e não relido da matriz:
    // a matriz pode ter sido atualizada entre a medição e a verificação, e aí a
    // comparação mede duas cenas diferentes.
    const t = h.computeSink.deviationToScene;
    const ceiling = this.deviationCeiling;

    let maxError = 0;
    let sum = 0;
    let checked = 0;
    let informative = 0;
    // Procura os pontos ABAIXO DO TETO em vez de amostrar às cegas. Num
    // ladrilho de 1 km os pontos perto do prédio são uma fração minúscula: um
    // passo uniforme apanhava 12 informativos em 2000 e o resto só confirmava o
    // clamp. Aqui o teste vai atrás justamente de quem exercita a travessia.
    const near: number[] = [];
    const far: number[] = [];
    for (let i = 0; i < got.deviations.length; i++) {
      const d = got.deviations[i]!;
      if (!Number.isFinite(d)) continue;
      if (d < ceiling * 0.999) {
        if (near.length < 1500) near.push(i);
      } else if (far.length < 500 && far.length * 97 < i) far.push(i);
    }
    for (const i of [...near, ...far]) {
      const gpu = got.deviations[i]!;
      const cpu = distanceToBvh(
        bvh,
        got.positions[i * 3]! + t[0],
        got.positions[i * 3 + 1]! + t[1],
        got.positions[i * 3 + 2]! + t[2],
      );
      // O kernel para no teto por desenho, logo a expectativa é o MÍNIMO entre
      // a distância verdadeira e o teto. Comparar contra a verdadeira acusaria
      // um erro que não existe — foi o filtro errado da primeira tentativa, que
      // descartou 300 de 300 amostras e reportou "0 conferidos".
      const expected = Math.min(cpu, ceiling);
      if (expected < ceiling) informative++;
      const err = Math.abs(expected - gpu);
      if (err > maxError) maxError = err;
      sum += err;
      checked++;
    }
    // A média do desvio dos informativos — não do ERRO. É este número que o
    // critério de aceite move: deslocar o alinhamento 20 cm tem de o mover
    // 20 cm.
    let devSum = 0;
    let devN = 0;
    for (const i of near) {
      const d = got.deviations[i]!;
      if (Number.isFinite(d) && d < ceiling * 0.999) {
        devSum += d;
        devN++;
      }
    }
    return {
      meanDeviation: devN === 0 ? 0 : devSum / devN,
      checked,
      informative,
      maxError,
      meanError: checked === 0 ? 0 : sum / checked,
      sampleGpu: Array.from(got.deviations.slice(0, 6)),
      sampleCpu: Array.from({ length: 6 }, (_, k) =>
        distanceToBvh(bvh, got.positions[k * 3]! + t[0], got.positions[k * 3 + 1]! + t[1], got.positions[k * 3 + 2]! + t[2]),
      ),
    };
  }

  /**
   * As regiões fora da tolerância, prontas para virar tópicos.
   *
   * Devolve posições em coordenadas de CENA. Quem exporta soma a origem da
   * nuvem antes de escrever no BCF: o destinatário abre num Revit que nunca
   * ouviu falar da nossa origem.
   */
  async deviationClusters(options: {
    tolerance: number;
    cell?: number;
    minPoints?: number;
  }): Promise<DeviationCluster[]> {
    const h = this.clouds[0];
    if (h?.computeSink === undefined) return [];
    const got = await h.computeSink.readDeviationSample(400_000);
    if (got === undefined) return [];
    const t = h.computeSink.deviationToScene;
    // As posições vêm em coordenadas locais da nuvem; o agrupamento e a BVH
    // falam coordenadas de cena.
    const scene = new Float32Array(got.positions.length);
    for (let i = 0; i < got.positions.length; i += 3) {
      scene[i] = got.positions[i]! + t[0];
      scene[i + 1] = got.positions[i + 1]! + t[1];
      scene[i + 2] = got.positions[i + 2]! + t[2];
    }
    return clusterDeviation(scene, got.deviations, {
      tolerance: options.tolerance,
      ceiling: this.deviationCeiling,
      ...(options.cell !== undefined ? { cell: options.cell } : {}),
      ...(options.minPoints !== undefined ? { minPoints: options.minPoints } : {}),
      ...(this.deviationBvh !== undefined ? { bvh: this.deviationBvh } : {}),
    });
  }

  /** Os desvios crus da GPU, para quem quiser comparar duas medições. */
  async readDeviations(n = 200_000): Promise<Float32Array | undefined> {
    return (await this.clouds[0]?.computeSink?.readDeviationSample(n))?.deviations;
  }

  /** Remede depois de a nuvem ter carregado mais pontos. */
  refreshDeviation(): number {
    let n = 0;
    for (const h of this.clouds) n += h.computeSink?.runDeviation() ?? 0;
    this.dirty = true;
    return n;
  }

  /**
   * Cross-section planes, in SCENE coordinates: `[nx, ny, nz, d]` each, four at
   * most. The positive half-space survives, which is three's convention.
   *
   * By default they cut the POINTS and the MODEL with one call, and that is
   * DEC-B6: a SECTION that slices the scan and leaves the wall standing is
   * worse than no section, because it looks like an answer.
   *
   * `target: "model"` is the deliberate exception, and it is a different
   * feature wearing the same maths — taking the roof off the BIM to look
   * inside, with the scan left alone. It does not claim to be a section and no
   * measurement reads from it, which is exactly why it escapes DEC-B6. Keep the
   * two apart in the UI: a control that silently switches between them would
   * reintroduce the misleading answer the decision exists to prevent.
   */
  /**
   * Cortar UMA nuvem, sem tocar nas outras.
   *
   * Existe para a cortina entre épocas: o levantamento antigo de um lado do
   * ecrã, o novo do outro, ambos na mesma câmera. Duas nuvens com planos
   * OPOSTOS dão isso, e não há outra forma de o conseguir com um só canvas.
   *
   * O sink sempre soube cortar por nuvem — {@link setClipPlanes} é que aplicava
   * o mesmo plano a todas num laço. Isto expõe o que já lá estava.
   *
   * PRECEDÊNCIA, e é preciso sabê-la: uma chamada a {@link setClipPlanes}
   * DEPOIS desta reescreve o plano de todas as nuvens e apaga o que aqui foi
   * posto. É a ordem certa — o corte do projeto é global e deve ganhar — e quem
   * usa a cortina reaplica-a por quadro na mesma, porque o plano dela depende
   * da câmera.
   */
  setCloudClipPlanes(cloudIndex: number, planes: Float32Array | undefined): void {
    const h = this.clouds[cloudIndex];
    if (h === undefined) return;
    // COMPUTE e SPLAT, tal como {@link setClipPlanes}: o rasterizador WebGL2
    // de recurso não sabe cortar, e fingir que sabe deixaria a cortina a não
    // fazer nada numa máquina sem WebGPU em vez de o dizer.
    h.computeSink?.setClipPlanes(planes);
    h.splatSink?.setClipPlanes(planes);
    this.dirty = true;
  }

  setClipPlanes(planes: Float32Array | undefined, target: ClipTarget = "all"): void {
    this.clipPlanes = planes;
    this.clipTarget = target;
    // The overlay is cut either way — it is the one geometry both targets
    // include. The points are cut only when the section is theirs too.
    this.overlay?.setClipPlanes(planes);
    const forPoints = target === "all" ? planes : undefined;
    for (const h of this.clouds) {
      h.computeSink?.setClipPlanes(forPoints);
      h.splatSink?.setClipPlanes(forPoints);
    }
    this.dirty = true;
  }

  /**
   * Which BIM elements are drawn: one entry per dense feature index, zero to
   * hide. `undefined` shows everything. This is how isolating a storey or a
   * class of element works — the geometry never moves.
   */
  setElementVisibility(mask: Uint32Array | undefined): void {
    this.overlay?.setVisibility(mask);
    this.dirty = true;
  }

  /**
   * Mostrar ou esconder uma nuvem inteira.
   *
   * Existe porque a razão para carregar um modelo BIM é OLHAR PARA ELE, e um
   * levantamento de 28 milhões de pontos por cima torna isso impossível. Não
   * descarrega nada: a nuvem fica residente e volta no quadro seguinte.
   */
  setCloudVisible(cloudIndex: number, visible: boolean): void {
    const h = this.clouds[cloudIndex];
    if (h === undefined || h.hidden === !visible) return;
    h.hidden = !visible;
    this.dirty = true;
  }

  /**
   * Esconder classes ASPRS na vista por classificação.
   *
   * Recebe os CÓDIGOS escondidos (2 = solo, 6 = edificação…); qualquer código
   * fora de 0..18 cai no balde "outros" — o mesmo que o material pinta com a
   * cor de classe desconhecida.
   *
   * Vale em QUALQUER modo de cor no rasterizador compute, porque ali o código
   * viaja no byte de topo do `nmeta` e não no lane que muda de significado com
   * o modo. O material instanciado ainda só filtra no modo classificação: lá o
   * código chega pelo `scalarValue`, que os outros modos usam para outra coisa.
   */
  /**
   * A faixa de ALTURA em que uma nuvem é desenhada, em unidades de CENA.
   *
   * `undefined` desliga. Existe para o ruído que não vem classificado: num
   * levantamento aéreo da NOAA os retornos que voam já chegam em classe 18 e
   * {@link setHiddenClasses} resolve exatamente, sem falso positivo nenhum; num
   * scan terrestre cru, num E57 convertido ou numa nuvem de fotogrametria não
   * há classificação, e a altura é a única coisa que separa o que voa do
   * levantamento.
   *
   * NÃO é uma limpeza: é um corte, e um corte não sabe distinguir um retorno
   * ruim de uma torre legítima. Quem chama tem de o mostrar e deixar mexer —
   * ver {@link robustZRange} para um ponto de partida honesto.
   *
   * Vale nos três braços do rasterizador. Um filtro que só agisse num deles
   * viraria um bug de "funciona na minha máquina", que é a razão de o filtro de
   * classes também os cobrir todos.
   */
  setZRange(range: readonly [number, number] | undefined, cloudIndex = 0): void {
    const h = this.clouds[cloudIndex];
    if (h === undefined) return;
    // De cena para local-da-nuvem. Só o Z interessa: o yaw roda em torno da
    // vertical e por isso não lhe toca, e a escala é o que a `frame` desfaz.
    const f = h.object.frame();
    const lo = range === undefined ? Z_RANGE_OFF[0] : f.sceneZToLocal(range[0]);
    const hi = range === undefined ? Z_RANGE_OFF[1] : f.sceneZToLocal(range[1]);
    if (h.material !== undefined) {
      h.material.uZLo.value = lo;
      h.material.uZHi.value = hi;
    }
    h.computeSink?.setZRange(lo, hi);
    h.pointsSink?.setZRange(lo, hi);
    h.splatSink?.setZRange(lo, hi);
    this.dirty = true;
  }

  /** A ultima foto projetada, para {@link setPhotoOpacity} nao a reenviar. */
  private photo:
    | {
        readonly image: ImageBitmap;
        readonly clipFromScene: Float32Array | Float64Array;
        readonly opacity?: number;
      }
    | undefined;

  /**
   * Projeta uma foto sobre a cena — textura projetiva, e nao uma imagem por cima.
   *
   * `clipFromScene` leva um ponto de CENA ao espaco de recorte da camera que
   * tirou a foto; quem a constroi e quem sabe a pose. Cada ponto pergunta que
   * pixel o fotografou, entao a foto assenta no relevo REAL em vez de num plano,
   * e como a cor passa a viver no ponto ela e oclusa pela nuvem e orbita como
   * geometria. Uma imagem em DOM por cima da tela nunca podia fazer nenhuma das
   * duas coisas, e era por isso que parecia flutuar.
   *
   * `undefined` desliga. `opacity` mistura com a cor que o modo ja dava, entao
   * meio caminho mostra foto e nuvem ao mesmo tempo — que e como se confere
   * alinhamento.
   *
   * VALE PARA A CENA, nao para uma nuvem: uma foto aerea cobre o que estiver
   * debaixo dela, e num projeto com varias nuvens escolher uma seria arbitrario.
   * Cada nuvem converte a matriz para o seu proprio referencial.
   *
   * O braco de material instanciado NAO desenha isto. Ele e o ultimo recurso
   * para quem nao tem WebGPU nem os pontos em WebGL 2, e uma feature que exige
   * amostrar textura por ponto nao lhe pertence.
   */
  setPhoto(
    photo:
      | {
          readonly image: ImageBitmap;
          readonly clipFromScene: Float32Array | Float64Array;
          readonly opacity?: number;
        }
      | undefined,
  ): void {
    const mix = photo === undefined ? 0 : (photo.opacity ?? 1);
    for (const h of this.clouds) {
      if (h === undefined) continue;
      let m: Float32Array | undefined;
      if (photo !== undefined && photo.clipFromScene.length === 16) {
        // De cena para local-da-nuvem. Era uma TRANSLACAO, e a composicao
        // mexia so na quarta coluna; com uma colocacao ha rotacao e escala no
        // meio, e a quarta coluna deixa de contar a historia toda.
        //
        // `matrixWorld` JA E essa transformacao — e a mesma que o rasterizador
        // usa para desenhar —, por isso compor com ela em vez de a reconstruir
        // e o que garante que a foto assenta onde os pontos assentam.
        // Matrizes locais, e não os scratch da câmera: estes são reescritos
        // por `buildCameraState` a cada quadro, e emprestá-los a um setter é
        // guardar um alias que um dia se cruza com o laço de desenho.
        const clipFromScene = new Matrix4().fromArray(
          photo.clipFromScene as ArrayLike<number>,
        );
        m = new Float32Array(
          clipFromScene.multiply(h.object.matrixWorld).elements,
        );
      }
      h.computeSink?.setPhoto(photo?.image, m, mix);
      h.pointsSink?.setPhoto(photo?.image, m, mix);
    }
    this.photo = photo;
    this.dirty = true;
  }

  /**
   * So a mistura da foto, sem lhe tocar na imagem nem na matriz.
   *
   * Separado de {@link setPhoto} porque um cursor de opacidade dispara a cada
   * pixel arrastado, e reenviar doze megapixels por evento e a diferenca entre
   * o controlo responder e engasgar. Os sinks ja so reenviam quando a IMAGEM
   * muda, e isto garante que ela nao muda.
   */
  setPhotoOpacity(opacity: number): void {
    const p = this.photo;
    if (p === undefined) return;
    this.setPhoto({ image: p.image, clipFromScene: p.clipFromScene, opacity });
  }

  /**
   * Uma faixa de altura de partida que descarta o rabo, em unidades de cena.
   *
   * Os mesmos 0,2% de cada ponta que {@link groundZ} usa para achar o chão, e
   * pela mesma razão: o mínimo e o máximo de um arquivo são justamente os dois
   * retornos que ninguém quer. `undefined` enquanto a nuvem não transmitiu o
   * suficiente para a resposta ser final — ver {@link GroundLevel}.
   *
   * É um PONTO DE PARTIDA para uma UI, não um valor a aplicar sozinho: numa
   * nuvem limpa ela corta 0,4% de dados legítimos, e quem a aplicar sem mostrar
   * está a apagar coisa boa em silêncio.
   */
  robustZRange(cloudIndex = 0): [number, number] | undefined {
    const h = this.clouds[cloudIndex];
    if (h === undefined) return undefined;
    const lo = h.groundLevel.get();
    const hi = h.groundLevel.get(1 - GROUND_TAIL);
    if (lo === undefined || hi === undefined) return undefined;
    const f = h.object.frame();
    return [f.localZToScene(lo), f.localZToScene(hi)];
  }

  setHiddenClasses(codes: Iterable<number>, cloudIndex = 0): void {
    const h = this.clouds[cloudIndex];
    if (h === undefined) return;
    let mask = 0;
    for (const code of codes) {
      mask |= 1 << (code >= 0 && code <= 18 ? code : 31);
    }
    // TODOS os braços do rasterizador, porque um filtro que só age num deles
    // vira um bug de "funciona na minha máquina": compute é o caminho vivo do
    // produto, points é o fallback WebGL 2 que o "auto" escolhe quando não há
    // WebGPU, e o material instanciado é o último recurso.
    if (h.material !== undefined) h.material.uClassHidden.value = mask >>> 0;
    h.computeSink?.setClassHidden(mask >>> 0);
    h.pointsSink?.setClassHidden(mask >>> 0);
    this.dirty = true;
  }

  /**
   * Que códigos ASPRS esta nuvem realmente contém, crescente.
   *
   * Para a UI listar as classes que existem em vez das vinte do padrão. Só
   * conhece o que já foi anexado, então cresce enquanto o streaming corre — e
   * nunca encolhe, para a lista não piscar quando um nó é descarregado.
   *
   * Vazio no braço instanciado, que não faz esta contagem: quem depende dela
   * tem de tratar vazio como "não sei", e não como "esta nuvem não tem classes".
   */
  presentClasses(cloudIndex = 0): readonly number[] {
    const h = this.clouds[cloudIndex];
    return h?.computeSink?.presentClasses ?? h?.pointsSink?.presentClasses ?? [];
  }

  /**
   * A origem da cena: o que se subtrai de uma coordenada do CRS para chegar ao
   * espaço em que a cena vive.
   *
   * Existe porque as coordenadas de um levantamento são grandes — 92.500 m em
   * RD New — e float32 não as segura: a geometria treme a metros da câmera. A
   * cena trabalha perto de zero e a origem é a diferença.
   *
   * Quem grava uma colocação PRECISA disto: uma matriz em coordenadas de cena
   * só vale enquanto esta nuvem estiver aberta, e é a de CRS que se guarda.
   */
  /**
   * Put a cloud somewhere other than where its own coordinates say.
   *
   * The case this exists for: a project whose layers arrive in DIFFERENT
   * coordinate systems. Every cloud in a scene is positioned by subtracting one
   * shared scene origin, which is exactly right while they all mean the same
   * thing by a coordinate and catastrophically wrong when they do not — two
   * projections put the same ground thousands of kilometres apart, so the
   * second cloud lands off in the void, the camera frames both, and every cloud
   * becomes a sub-pixel dot. No error is raised anywhere, because no step did
   * anything wrong; the assumption was never checked.
   *
   * The caller supplies the {@link CloudPlacement} — this package has no
   * projection database and should not grow one. Fitting it is the host's job:
   * project a grid of control points from the cloud's system into the
   * project's, fit a similarity by least squares, and REPORT THE RESIDUAL, so
   * that a pair of systems the fit cannot reconcile is refused rather than
   * drawn a metre out of place.
   *
   * A setter and not an `addCloud` argument, deliberately: resolving two
   * projections may need a network round trip to a registry, and blocking the
   * load of a cloud that will very likely need no placement at all would make
   * every single-system project pay for the rare multi-system one.
   *
   * `undefined` puts the cloud back in its own coordinates.
   */
  setCloudPlacement(cloudIndex: number, placement: CloudPlacement | undefined): void {
    const h = this.clouds[cloudIndex];
    if (h === undefined) return;
    h.object.setPlacement(placement);
    // A seleção do quadro anterior foi decidida com a nuvem noutro sítio: as
    // caixas dos nós projetam-se noutros pixels agora, logo o erro de ecrã de
    // cada nó mudou e o corte tem de ser refeito.
    this.dirty = true;
  }

  /** What {@link setCloudPlacement} last stored, or `undefined`. */
  cloudPlacement(cloudIndex = 0): CloudPlacement | undefined {
    return this.clouds[cloudIndex]?.object.getPlacement();
  }

  sceneOrigin(cloudIndex = 0): [number, number, number] | undefined {
    const h = this.clouds[cloudIndex];
    return h === undefined ? undefined : (h.object.getSceneOrigin() as [number, number, number]);
  }

  /**
   * Raio-x: o modelo desenha POR CIMA da nuvem em vez de ser ocultado por ela.
   *
   * É o modo que todo visualizador AEC tem, e aqui custa um flag no uniform
   * porque a oclusão entre malha e pontos é nossa: é o mesmo teste de
   * profundidade, saltado. O elemento também fica clicável em raio-x — um modo
   * em que se olha para uma parede e o clique atravessa seria pior que não ter
   * o modo.
   */
  setModelXray(on: boolean): void {
    this.overlay?.setXray(on);
    this.dirty = true;
  }

  /**
   * Highlight one BIM element, by the same dense index `pickElement` returns.
   * `undefined` clears it. Takes effect on the next frame.
   */
  setSelectedElement(feature: number | undefined): void {
    this.overlay?.setSelected(feature);
    this.dirty = true;
  }

  /**
   * Which BIM element is under the cursor, as the dense feature index the
   * converter wrote. `undefined` when there is no model there — including when
   * the point cloud is in front of it, which is deliberate: an element hidden
   * behind the scan should not be selectable.
   *
   * Only answers on the compute path, because that is where the mesh is drawn
   * and where the points' depth buffer exists to test against.
   *
   * Coordinates are CSS pixels, as an event gives them; the pixel ratio is
   * applied here so a caller never has to remember it.
   */
  async pickElement(screenX: number, screenY: number): Promise<number | undefined> {
    if (this.disposed) return undefined;
    const depth = this.raster?.depth;
    if (depth === undefined) return undefined;
    const overlay = this.overlayFor();
    if (overlay === undefined) return undefined;
    const ratio = this.pixelRatio;
    return overlay.pickFeature(
      this.camera,
      depth,
      this.drawSize.x,
      this.drawSize.y,
      screenX * ratio,
      screenY * ratio,
    );
  }

  /**
   * Pick the closest point currently selected by the scheduler.
   */
  pickPoint(
    screenX: number,
    screenY: number,
    options: PickPointOptions = {},
  ): PickResult | undefined {
    if (this.disposed) return undefined;
    if (!(this.drawSize.x > 0) || !(this.drawSize.y > 0)) return undefined;
    return pickPointOnClouds(
      this.camera,
      this.drawSize.x,
      this.drawSize.y,
      screenX,
      screenY,
      this.clouds.map((h, cloudIndex) => ({
        cloudIndex,
        frame: h.object.frame(),
        selection: h.selection.indices,
        selectionCount: h.selection.count,
        node: (index: number) => h.hierarchy.node(index),
        readPoints: (index: number) => h.sink.readPoints(index),
      })),
      options,
    );
  }

  /**
   * Uma vista de cima da cor da nuvem sobre um retângulo do chão.
   *
   * Serve o alinhamento automático de fotos: a correlação precisa das duas
   * imagens na mesma grelha, e a nuvem só existe em pontos. Ver {@link
   * orthoSampleClouds} para o porquê de o ponto mais alto ganhar a célula.
   *
   * Lê a SELEÇÃO ATUAL, e não o arquivo: é o que está na GPU neste instante,
   * logo o detalhe depende de quanto a câmera já revelou. Uma vista de topo
   * sobre a pegada de uma foto tem o bastante; uma câmera longe não teria, e
   * quem chamar isto sem olhar para o que está carregado alinha contra uma
   * versão grosseira sem nada a dizê-lo.
   */
  orthoSample(
    min: readonly [number, number],
    size: readonly [number, number],
    width: number,
    height: number,
    cloudIndex?: number,
  ): OrthoSample {
    return orthoSampleClouds(
      this.clouds.map((h, i) => ({
        cloudIndex: i,
        frame: h.object.frame(),
        selection: h.selection.indices,
        selectionCount: h.selection.count,
        readPoints: (index: number) => h.sink.readPoints(index),
      })),
      min,
      size,
      width,
      height,
      cloudIndex,
    );
  }

  /**
   * Extract a profile independently from the current LOD selection.
   *
   * The returned async iterable yields point batches as nodes are read, so a
   * caller can progressively fill a 2D profile view instead of waiting for the
   * whole query to finish.
   */
  extractProfile(
    query: ProfileQuery,
    options: ViewProfileOptions = {},
  ): AsyncGenerator<ProfileBatch> {
    const { cloudIndex = 0, ...profileOptions } = options;
    const h = this.clouds[cloudIndex];
    if (h === undefined) {
      throw new RangeError(`No point cloud exists at index ${cloudIndex}.`);
    }
    return extractProfileFromCloud(
      {
        source: h.source,
        hierarchy: h.hierarchy,
        // The view's own reader, which already has this cloud's decompressor
        // and attribute selection. A profile that wants a different selection
        // passes `pointData` and gets its own.
        openPoints: () => h.reader,
        readPoints: (index: number) => h.sink.readPoints(index),
      },
      query,
      profileOptions,
    );
  }

  /**
   * Whether the EDL pass exists on this view.
   *
   * Surfaced because {@link setEdl} is a no-op without it, and a measurement
   * run that swept EDL strength against a view built without the pass produced
   * three identical stops that read as "EDL is free". A caller measuring
   * anything about EDL must be able to assert this first.
   */
  get hasEdl(): boolean {
    return this.edl !== undefined;
  }

  /**
   * Eye-dome lighting knobs, live.
   *
   * Uniform writes, so none of these recompile a shader or rebuild the pass.
   * Whether EDL exists AT ALL is fixed at construction: turning it on later
   * would mean building a render target mid-frame.
   */
  setEdl(o: EdlOptions): void {
    if (this.edl === undefined) return;
    if (o.strength !== undefined) this.edl.setStrength(o.strength);
    if (o.radius !== undefined) this.edl.setRadius(o.radius);
    if (o.opacity !== undefined) this.edl.setOpacity(o.opacity);
    this.dirty = true;
  }

  setSize(width: number, height: number, pixelRatio = 1): void {
    this.cssWidth = width;
    this.cssHeight = height;
    this.requestedPixelRatio = pixelRatio;
    this.applySize();
  }

  /**
   * Push the CSS box and the effective ratio at whichever backend owns them.
   *
   * Separate from {@link setSize} because the render scale changes without the
   * layout changing, and the layout changes without the render scale changing.
   */
  private applySize(): void {
    const width = this.cssWidth;
    const height = this.cssHeight;
    // Never below a quarter: past that the picture is not lower quality, it is
    // a different picture, and no frame rate is worth it.
    const pixelRatio = Math.max(0.25, this.requestedPixelRatio * this.renderScale);
    this.pixelRatio = pixelRatio;
    if (this.threeRenderer !== undefined) {
      this.threeRenderer.setPixelRatio(pixelRatio);
      this.threeRenderer.setSize(width, height, false);
    } else {
      // What three did for us, and no more: back buffer in device pixels, CSS
      // box left to the page. `false` for `updateStyle` was already the call,
      // so the layout contract does not change.
      const c = this.options.canvas;
      c.width = Math.max(1, Math.floor(width * pixelRatio));
      c.height = Math.max(1, Math.floor(height * pixelRatio));
    }
    this.drawSize.set(width * pixelRatio, height * pixelRatio);
    this.camera.aspect = width / Math.max(height, 1);
    this.camera.updateProjectionMatrix();
    this.dirty = true;
  }

  /**
   * The rung in force, and whether anything is still choosing it.
   *
   * `index` addresses {@link QUALITY_LEVELS}. `auto` is false once a caller
   * has pinned a level, which is also the moment measurement stops.
   */
  get quality(): { readonly index: number; readonly level: QualityLevel; readonly auto: boolean } {
    const index = this.qualityIndex < 0 ? DEFAULT_QUALITY_INDEX : this.qualityIndex;
    return { index, level: QUALITY_LEVELS[index]!, auto: this.auto !== undefined };
  }

  /**
   * Pin a rung, or hand control back to the measurement.
   *
   * `"auto"` restarts the controller FROM THE RUNG NOW IN FORCE rather than
   * from the device guess. Someone who dropped to a low level by hand and then
   * switched back to automatic has told us something about this machine that
   * no probe could; throwing it away and starting from the guess would jump
   * the picture and then walk it back down.
   */
  setQuality(quality: "auto" | QualityLevel["name"] | number): void {
    if (quality === "auto") {
      const from = this.qualityIndex < 0 ? this.initialIndex() : this.qualityIndex;
      this.auto = new QualityController({
        startIndex: from,
        maxIndex: ceilingForOptions(this.options.lod),
      });
      this.applyQuality(this.auto.current, true);
      return;
    }
    this.auto = undefined;
    this.applyQuality(resolveQualityIndex(quality), false);
  }

  /** Where the device probe says to start. Also used to seed a restart. */
  private initialIndex(): number {
    const profile: DeviceProfile = {
      rasterizer: this.rasterizer,
      pixelRatio: this.requestedPixelRatio,
      pixels: Math.max(
        1,
        this.cssWidth * this.requestedPixelRatio * this.cssHeight * this.requestedPixelRatio,
      ),
      ...(typeof navigator !== "undefined" && navigator.hardwareConcurrency > 0
        ? { cores: navigator.hardwareConcurrency }
        : {}),
      ...(typeof navigator !== "undefined" &&
      typeof (navigator as { deviceMemory?: number }).deviceMemory === "number"
        ? { memoryGb: (navigator as { deviceMemory?: number }).deviceMemory }
        : {}),
      ...(this.adapterInfo?.architecture !== undefined
        ? { architecture: this.adapterInfo.architecture.toLowerCase() }
        : {}),
      ...(this.adapterInfo?.vendor !== undefined
        ? { vendor: this.adapterInfo.vendor.toLowerCase() }
        : {}),
    };
    return Math.min(initialQualityIndex(profile), ceilingForOptions(this.options.lod));
  }

  /**
   * Put one rung into force. Idempotent, and cheap when nothing moved.
   *
   * The budget and the screen error go through the same setters a caller would
   * use, so there is exactly one path that changes them. The render scale is
   * the only one that needs a resize, and it only takes one when the number
   * actually changed — a `setSize` per frame would reallocate the depth and
   * accumulation buffers per frame.
   */
  private applyQuality(index: number, auto: boolean): void {
    const next = clampIndex(index);
    if (next === this.qualityIndex) return;
    this.qualityIndex = next;
    const level = QUALITY_LEVELS[next]!;
    this.lodOptions.pointBudget = level.pointBudget;
    this.lodOptions.targetScreenError = level.targetScreenError;
    if (level.renderScale !== this.renderScale) {
      this.renderScale = level.renderScale;
      if (this.initialized) this.applySize();
    }
    this.dirty = true;
    this.onQuality?.(level, next, auto);
  }

  /**
   * Change the LOD quality target at runtime — the primary control, in device
   * pixels of projected geometric error. On a point octree that error IS the
   * inter-point spacing; on a tile format it is not, which is why the parameter
   * is no longer named for a spacing.
   *
   * Lower refines further. Worth turning down when `stats.limitedBy` reports
   * `"error"` while frame time is flat: that combination means the target was
   * met, the bonus tier ran down to `minScreenError`, and there is still budget
   * and frame to spare.
   */
  setTargetScreenError(px: number): void {
    this.lodOptions.targetScreenError = px;
    this.dirty = true;
  }

  /** @deprecated Renamed to {@link setTargetScreenError}. */
  setTargetPixelSpacing(px: number): void {
    this.setTargetScreenError(px);
  }

  /**
   * Points drawn per frame.
   *
   * Raise this BEFORE lowering `targetScreenError`: measured on autzen at a
   * 0.25 framing, the 3M default binds at a target of 1.0 and below, so the
   * quality knob does nothing until the budget has room. `stats.limitedBy`
   * reports which of the two is actually holding — `"headroom"` means this
   * ceiling, `"budget"` means it bound before the target was even met.
   */
  setPointBudget(points: number): void {
    this.lodOptions.pointBudget = points;
    this.dirty = true;
  }

  renderFrame(): boolean {
    if (!this.initialized || this.disposed) return false;
    // A lost device accepts every call and performs none of them. Returning
    // false here makes the caller's loop report "did not draw" instead of
    // reporting sixty successful frames a second onto a canvas that has stopped
    // changing — which is the difference between a diagnosable failure and a
    // black screen with nothing in the console.
    if (this.lostInfo !== undefined) return false;
    const t0 = performance.now();
    // THE PRESENTED INTERVAL, and it is measured here rather than around the
    // draw because the draw is not what the user waits for. `frameMs` below is
    // CPU time and reads 1-2 ms on a machine that is dropping half its frames;
    // the gap between one `renderFrame` and the next is the rate the display
    // actually served, which is the only quantity that knows the difference
    // between a renderer with headroom and one without.
    //
    // It is fed BEFORE this frame's work so the interval it reports is the one
    // that has already been presented, not one that is still being built.
    //
    // NOT WHILE THE CLOUD IS STILL CONVERGING. `pendingAttach` is decoded nodes
    // queued for their turn at the per-frame upload budget, and a frame that
    // spends that budget is slow for a reason no rung can fix: the bytes have
    // to reach the GPU whatever quality is asked for. Measured on nijmegen at
    // a 2x ratio, the four seconds where the backlog drains read 21 fps while
    // the steady state either side of them reads 30 and 40 — so a controller
    // that counted those frames would walk two rungs down to fix a problem
    // that was about to fix itself, and then need five seconds and a clean run
    // to earn each one back.
    if (this.auto !== undefined && this.lastFrameAt > 0 && this.stats.pendingAttach === 0) {
      const decision = this.auto.sample(t0 - this.lastFrameAt, t0);
      if (decision.changed) this.applyQuality(decision.index, true);
    }
    this.lastFrameAt = t0;
    this.frame++;
    // Camera motion, detected from the world matrix rather than announced by
    // the app: a viewer embedded behind React or Vue has no reliable place to
    // call setInteracting, and the matrix is the ground truth either way.
    {
      // position + quaternion, NOT matrixWorld: three only refreshes
      // matrixWorld inside render(), so at the top of renderFrame it still
      // describes the PREVIOUS frame. Controls write position and quaternion
      // synchronously, so they are the honest "has the camera moved" test.
      const cp = this.camera.position;
      const cq = this.camera.quaternion;
      const c = this.lastCam;
      // To a tolerance, and against the pose last DRAWN WITH: see
      // `camera-rest.ts` for why the exact test never rests under
      // OrbitControls and why this one still catches a slow drift.
      const moved = !cameraAtRest(c, cp.x, cp.y, cp.z, cq.x, cq.y, cq.z, cq.w);
      if (moved) {
        this.stillFrames = 0;
        c[0] = cp.x; c[1] = cp.y; c[2] = cp.z;
        c[3] = cq.x; c[4] = cq.y; c[5] = cq.z; c[6] = cq.w;
      } else if (this.stillFrames < this.movingSettleFrames) {
        this.stillFrames++;
      }
      const moving = this.stillFrames < this.movingSettleFrames;
      this.stats.movingBudget = moving;
      this.frameLodOptions =
        moving && this.movingBudgetScale < 1
          ? {
              ...this.lodOptions,
              pointBudget: Math.max(
                1,
                Math.round(this.lodOptions.pointBudget * this.movingBudgetScale),
              ),
            }
          : this.lodOptions;
    }

    this.camera.updateMatrixWorld(true);
    if (this.threeRenderer !== undefined) this.threeRenderer.getDrawingBufferSize(this.drawSize);
    else this.drawSize.set(this.options.canvas.width, this.options.canvas.height);

    let selectMs = 0;
    let visibleNodes = 0;
    let visiblePoints = 0;
    let residentNodes = 0;
    let residentBytes = 0;
    let loading = 0;
    let maxLevel = 0;
    let slabs = 0;
    let limitedBy: LodSelection["limitedBy"] = "complete";
    let achievedScreenError = 0;

    for (const h of this.clouds) {
      // Near/far FIRST, from the previous frame's selection, so the culling
      // frustum and the render frustum are the same matrix within a frame. The
      // reference writes camera.near at the END of its traversal, closing an
      // oscillating feedback loop on a stationary camera.
      this.applyNearFar(h.prevMinSpacing);

      this.buildCameraState(h);

      const ts = performance.now();
      selectVisible(h.hierarchy, h.cam, this.frameLodOptions, h.scratch, h.selection);
      selectMs += performance.now() - ts;
      resolveExpansions(h.hierarchy, h.selection);

      // AFTER the selection and BEFORE the draw, from the same frame's epoch
      // stamps. A cut built from last frame's selection would size splats
      // against nodes the sink is about to hide.
      h.cut.build(
        h.hierarchy.root,
        (i) => h.hierarchy.node(i),
        h.scratch.visibleEpoch,
        h.selection.frame,
        this.lodOptions.maxNodes,
        h.resident,
      );
      // Cheap and unconditional: `OctreeCut` replaces its texture only when
      // `maxNodes` grows, and re-assigning the same object is a no-op.
      if (h.material !== undefined) h.material.uCutMap.value = h.cut.map;

      this.stream(h);
      this.drainPending(h);
      // THE REPLACE FILTER, and it sits here rather than in the scheduler
      // because the fact it turns on — whether a node's children are RESIDENT —
      // is only known at this point in the frame. See `replace.ts`.
      const drawn = this.drawList(h);
      // Esconder é desenhar ZERO nós, não descarregar a nuvem. Os dados ficam
      // residentes, o octree continua a decidir o que seria visível, e voltar a
      // mostrar é um quadro — não um novo download de centenas de megabytes.
      // AFTER `drainPending`, so a node that landed this frame has already
      // stopped being waited for. Zero in the settled state, and then the
      // sink is handed no predicate at all.
      const standIns = markStandIns(
        h.hierarchy.nodeCount,
        (i) => h.hierarchy.node(i),
        h.selection.indices,
        h.selection.count,
        (i) => h.resident.has(i),
        (i) => this.isExpected(h, i),
        h.standIns,
      );
      this.stats.standInNodes = standIns;
      h.sink.setVisible(
        drawn.indices,
        h.hidden ? 0 : drawn.count,
        standIns > 0 ? h.isStandIn : undefined,
      );
      h.sink.commit();
      h.splatSink?.setVisible(drawn.indices, h.hidden ? 0 : drawn.count);
      h.splatSink?.commit();

      h.prevMinSpacing = h.selection.minPointSpacingWorld;
      visibleNodes += h.selection.count;
      visiblePoints += h.selection.points;
      residentNodes += h.sink.nodeCount;
      residentBytes += h.sink.residentBytes + (h.splatSink?.residentBytes ?? 0);
      loading += h.inFlight.size;
      if (h.sink instanceof ArenaSink) slabs += h.sink.slabCount;
      maxLevel = Math.max(maxLevel, h.selection.maxSelectedLevel);
      if (h.selection.limitedBy !== "complete") limitedBy = h.selection.limitedBy;
      // The WORST region across every cloud, which is what the number means.
      if (h.selection.achievedScreenError > achievedScreenError) {
        achievedScreenError = h.selection.achievedScreenError;
      }
    }

    // THREE RASTERISERS, one draw. The compute path replaces `renderer.render`
    // rather than running beside it: with a compute sink the scene holds an
    // empty group per cloud, so three would only clear what compute just drew.
    //
    // Clear once, let every cloud accumulate into the shared depth and colour
    // buffers — which is what makes clouds occlude each other — then resolve
    // once. EDL lives inside that resolve, so there is no post-process here.
    if (this.raster !== undefined) {
      const enc = this.raster.begin(this.drawSize.x, this.drawSize.y);
      if (enc !== undefined) {
        for (const h of this.clouds) {
          h.object.updateMatrixWorld();
          h.computeSink?.dispatch(
            enc,
            this.camera,
            h.object.matrixWorld,
            this.drawSize.x,
            this.drawSize.y,
          );
        }
        // Anything the app put in the scene, composited INSIDE the resolve
        // pass: mutual occlusion with the points, because the fragment shader
        // reads their depth buffer directly.
        const overlay = this.overlayFor();
        // Mesma pass que o overlay, pela mesma razão: `SplatSink.draw` lê o
        // depth do resolve como storage read-only, o que só é permitido numa
        // pass separada da que o escreveu — ver o comentário de `end()` em
        // `sink-compute.ts`.
        const splatClouds = this.clouds.filter((h) => (h.splatSink?.nodeCount ?? 0) > 0);
        this.raster.end(
          enc,
          overlay === undefined && splatClouds.length === 0
            ? undefined
            : (pass) => {
                overlay?.record(pass, this.camera, this.raster!.depth!, this.drawSize.x, this.drawSize.y);
                for (const h of splatClouds) {
                  h.object.updateMatrixWorld();
                  h.splatSink!.draw(
                    pass,
                    this.camera,
                    h.object.matrixWorld,
                    this.raster!.depth!,
                    this.drawSize.x,
                    this.drawSize.y,
                  );
                }
              },
        );
      }
    }
    // THE POINTS PATH, same shape as compute: clear once, every cloud draws into
    // the shared depth buffer — which is what makes clouds occlude each other —
    // then one resolve. EDL lives in that resolve.
    else if (this.pointsRaster !== undefined) {
      this.pointsRaster.begin(this.drawSize.x, this.drawSize.y);
      for (const h of this.clouds) {
        if (h.pointsSink === undefined) continue;
        h.object.updateMatrixWorld();
        this.clipFromCloudM
          .multiplyMatrices(this.camera.projectionMatrix, this.camera.matrixWorldInverse)
          .multiply(h.object.matrixWorld);
        this.viewFromCloudM.multiplyMatrices(this.camera.matrixWorldInverse, h.object.matrixWorld);
        h.pointsSink.draw(this.camera, this.clipFromCloudM, this.viewFromCloudM, this.drawSize.y);
      }
      this.pointsRaster.end(this.camera, this.drawSize.x, this.drawSize.y);
    }
    // EDL owns the draw when it is on: it renders the scene into its own target
    // and composites, so calling `renderer.render` as well would draw the frame
    // twice and throw the first one away.
    else if (this.edl !== undefined) this.edl.render();
    else this.threeRenderer?.render(this.scene, this.camera);

    this.stats.frameMs = performance.now() - t0;
    this.stats.selectMs = selectMs;
    this.stats.visibleNodes = visibleNodes;
    this.stats.visiblePoints = visiblePoints;
    this.stats.residentNodes = residentNodes;
    this.stats.residentMB = residentBytes / (1024 * 1024);
    // three counts its own draw calls. The direct paths issue a FIXED number
    // and know it: compute resolves in one dispatch chain, points is a single
    // `drawArrays` — the number that made the WebGL fallback worth building.
    this.stats.drawCalls =
      this.threeRenderer?.info.render.drawCalls ?? (this.raster !== undefined ? 0 : 1);
    this.stats.slabs = slabs;
    this.stats.loading = loading;
    this.stats.maxLevel = maxLevel;
    this.stats.limitedBy = limitedBy;
    this.stats.achievedScreenError = achievedScreenError;
    // AFTER the near/far write above, so the frame's own adjustment to the
    // projection is not mistaken for the app changing it.
    this.lastProj.set(this.camera.projectionMatrix.elements);
    this.dirty = false;
    return true;
  }

  /**
   * Mark the picture stale. For changes the view cannot see for itself.
   *
   * The view notices its own camera moving, its own setters, and its own
   * streaming. It does not notice what the app does to objects it merely
   * draws: a model animated in the scene, a parent of the camera moved, a
   * material uniform written directly. Call this after any of those when
   * rendering through {@link renderIfNeeded}.
   */
  invalidate(): void {
    this.dirty = true;
  }

  /**
   * Whether {@link renderFrame} would draw a different picture than the one
   * on screen.
   *
   * True while the camera is moving, while anything is streaming, decoding or
   * waiting to retry, after any setter, and while automatic quality still has
   * something to measure. False for a still camera over a converged cloud —
   * which is most of the time anyone spends looking at one, and the time a
   * loop that draws regardless spends re-rasterising millions of points into
   * the frame it already has.
   */
  get needsRender(): boolean {
    if (!this.initialized || this.disposed || this.lostInfo !== undefined) return false;
    if (this.dirty) return true;
    // The same test `renderFrame` runs, against the same snapshot. Local
    // position and quaternion, for the reason written there.
    const cp = this.camera.position;
    const cq = this.camera.quaternion;
    const c = this.lastCam;
    if (!cameraAtRest(c, cp.x, cp.y, cp.z, cq.x, cq.y, cq.z, cq.w)) return true;
    const pe = this.camera.projectionMatrix.elements;
    for (let i = 0; i < 16; i++) if (pe[i] !== this.lastProj[i]) return true;
    // The reduced moving budget is restored a few frames AFTER the camera
    // rests, and those frames have to happen for it to be restored.
    if (this.movingBudgetScale < 1 && this.stillFrames < this.movingSettleFrames) return true;
    // GPU timings come back a few frames after the passes they measured.
    if (this.options.gpuTiming === true) return true;
    if (this.auto !== undefined && !this.auto.settled) return true;
    for (const h of this.clouds) {
      // Decoded nodes waiting for the upload budget, failures waiting out a
      // backoff that is counted in frames, and hierarchy pages whose arrival
      // nothing announces. A fetch in flight is NOT here: its landing marks
      // the view dirty, and until then no frame would differ.
      if (h.pending.length > 0 || h.selection.needsExpandCount > 0) return true;
      // ONLY a retry the picture is still waiting on. A node that failed once
      // and then left the selection keeps its entry until it is selected again
      // — which may be never — and counting it would hold a still camera at
      // full frame rate for the rest of the session over a node nobody is
      // looking at. Seen on a two-cloud scene: one dropped request during the
      // overview, and the view never idled again after the camera moved on.
      for (const i of h.retryAt.keys()) {
        if (h.lastSeen.get(i) === this.frame) return true;
      }
    }
    return false;
  }

  /**
   * {@link renderFrame}, skipped when the picture would not change.
   *
   * The loop to write is the obvious one — call this every animation frame and
   * let it decide. Returns whether it drew.
   *
   * READING THE CANVAS BACK — `toDataURL`, `drawImage`, a screenshot — needs a
   * frame drawn in the same task, and a skipped frame is not one. The screen
   * stays correct, but the buffer behind it is not kept once presented: on the
   * WebGL 2 path a capture taken on a skipped frame is black, and on WebGPU it
   * is whatever the browser left there. Call {@link renderFrame} immediately
   * before capturing.
   */
  renderIfNeeded(): boolean {
    if (!this.needsRender) {
      // The next frame follows a gap, not a slow frame, and automatic quality
      // must not be told otherwise.
      this.lastFrameAt = 0;
      return false;
    }
    return this.renderFrame();
  }

  /**
   * Write `camera.near` and `camera.far` from the finest pitch last selected,
   * unless the app has taken the frustum for itself. See the `nearFar` option.
   *
   * Only when the answer has moved by more than 2x: a near plane that follows
   * every small change in the selection changes the projection every frame,
   * and with it every depth the frame before wrote.
   */
  private applyNearFar(minPointSpacingWorld: number): void {
    const options = this.options.nearFar;
    if (options === false) return;
    const viewDepth = this.camera.position.distanceTo(this.targetFor(0)) * 2;
    const { near, far } = suggestNearFar(minPointSpacingWorld, viewDepth, options);
    // A bound the app NAMED is not subject to the hysteresis. Asked for a near
    // plane no farther than half a metre, a camera sitting at one metre is
    // exactly 2x away from the answer — inside the dead band, and wrong.
    const outOfBounds =
      this.camera.near > (options?.maxNear ?? Infinity) ||
      this.camera.near < (options?.minNear ?? 0);
    if (outOfBounds || near / this.camera.near > 2 || this.camera.near / near > 2) {
      this.camera.near = near;
      this.camera.far = Math.max(far, near + 10);
      this.camera.updateProjectionMatrix();
    }
  }

  /**
   * The ONE float64 fold: one 4x4 chain and one inverse per cloud per frame.
   *
   * Node boxes are then read verbatim with zero per-node arithmetic. Subtracting
   * the cloud origin from every node box inside the selection loop would be six
   * subtractions across up to 4377 nodes AND would put a rounding decision in
   * the hot path.
   */
  private buildCameraState(h: CloudHandle): void {
    const origin = h.object.cloudOrigin;
    // The cloud's local space is ABS minus its own origin — the frame Task 4
    // emits float32 offsets in.
    const localFromAbs = this.scratchInverse.makeTranslation(
      -origin[0],
      -origin[1],
      -origin[2],
    );

    const m = this.scratchMatrix
      .multiplyMatrices(
        this.camera.projectionMatrix,
        this.camera.matrixWorldInverse,
      )
      .multiply(h.object.matrixWorld)
      .multiply(localFromAbs);
    // three's Matrix4.elements are ordinary JS doubles, so this whole chain is
    // exact even at 635 km.
    h.cam.clipFromAbs.set(m.elements);

    // Camera eye, expressed in ABSOLUTE CRS so it can be differenced against
    // node boxes directly.
    const absFromWorld = this.scratchInverse
      .copy(h.object.matrixWorld)
      .multiply(
        new Matrix4().makeTranslation(-origin[0], -origin[1], -origin[2]),
      )
      .invert();
    this.scratchVec
      .setFromMatrixPosition(this.camera.matrixWorld)
      .applyMatrix4(absFromWorld);
    h.cam.camX = this.scratchVec.x;
    h.cam.camY = this.scratchVec.y;
    h.cam.camZ = this.scratchVec.z;

    h.cam.slope = Math.tan(((this.camera.fov * Math.PI) / 180) / 2);
    // DEVICE pixels, matching what the material reads from viewportSize.y. The
    // reference uses CSS pixels and silently halves every threshold on a 2x
    // display.
    h.cam.viewportHeightPx = this.drawSize.y;
    // NOT `this.camera.near`, which is where this used to come from and which
    // closed a feedback loop through the scheduler:
    //
    //   selection -> minPointSpacingWorld (view.ts, end of renderFrame)
    //             -> suggestNearFar -> camera.near
    //             -> cam.nearFloor
    //             -> the `d` clamp in select.ts, which sets the prune threshold
    //             -> selection
    //
    // `d` is the denominator of the projected-spacing key, so the previous
    // frame's selection decided this frame's prune threshold, with positive
    // gain in both directions: deeper selection lowered the floor and went
    // deeper still, shallower raised it to the 100 ceiling and collapsed. The
    // 2x gate on writing camera.near did not open the loop, it just turned
    // oscillation into a latch. MEASURED on autzen at a fixed camera, sweeping
    // only targetScreenError: 1.35 -> 1.10M points at level 5, 1.0 -> 4.17M at
    // level 6, 0.7 -> 1.25M at level FOUR. A stricter target selecting less
    // detail is not a tuning problem, it is the loop latching.
    //
    // This floor is a property of the CLOUD, so nothing the scheduler decides
    // can feed back into it. It still moves as lazy expansion discovers deeper
    // chunks, but only ever downward, so it converges instead of oscillating —
    // and a caller that ran `expandAll()` has it constant from the first frame.
    h.cam.nearFloor = cloudPitchFloor(h);
    h.cam.depthRange = this.depthRange;

    extractFrustumPlanes(
      h.cam.clipFromAbs,
      h.scratch.planes,
      h.cam.depthRange,
      h.cam.reversedDepth,
    );
  }

  /**
   * The selection, minus every node its children have taken over.
   *
   * Returns the selection's own array untouched for an additive tree, which is
   * every octree format — so the common case costs one undefined check and no
   * copy.
   *
   * NOTE: `h.cut` is built from the per-frame epoch stamps the SELECTION wrote,
   * not from this list, so a node hidden here still contributes to the cut.
   * That is the existing behaviour and left alone deliberately; on a tileset it
   * is worth a look, and on an octree it cannot arise.
   */
  /**
   * Whether a selected, non-resident node is still worth covering for.
   *
   * False only when nothing will ever arrive: the node loaded empty, the tree
   * says it holds no points, or it has no payload of its own. A FAILED node answers true on purpose — see
   * `markStandIns`.
   */
  private isExpected(h: CloudHandle, i: number): boolean {
    if (h.empty.has(i)) return false;
    const node = h.hierarchy.node(i);
    if (node === undefined || node.numPoints === 0) return false;
    return h.reader.hasPayload(node);
  }

  private drawList(h: CloudHandle): { indices: Int32Array; count: number } {
    const tree = h.hierarchy as unknown as ReplaceTreeView;
    if (tree.nodeReplaces === undefined) {
      return { indices: h.selection.indices, count: h.selection.count };
    }
    if (h.visible.length < h.selection.indices.length) {
      h.visible = new Int32Array(h.selection.indices.length);
    }
    const count = filterReplacedParents(
      tree,
      h.selection.indices,
      h.selection.count,
      (i) => h.resident.has(i),
      h.replaceScratch,
      h.visible,
    );
    return { indices: h.visible, count };
  }

  private stream(h: CloudHandle): void {
    const now = this.frame;
    for (let k = 0; k < h.selection.count; k++) {
      h.lastSeen.set(h.selection.indices[k]!, now);
    }

    // CANCELLATION, two tiers, and the difference between them is fact versus
    // guess. See `stream-policy.ts`, which owns the rule and the measurements.
    //
    //  - The node's box left the FRUSTUM: cancel. Its bytes cannot change a
    //    pixel until the camera turns back, so the slot — and on a thin uplink
    //    the share of the pipe — belongs to a node that is on screen.
    //  - The SCHEDULER stopped selecting it while it is still in front of the
    //    camera: only under saturation, only after eight frames, and only when
    //    the caller asked. Those nodes come back.
    //
    // The walk is over `inFlight`, which is bounded by `maxConcurrent` — twelve
    // boxes against six planes, not a traversal.
    if (this.abortOutsideFrustum || this.abortSuperseded) {
      const saturated = h.inFlight.size >= this.maxConcurrent;
      // Only the frustum tier reads a box, and only when it is enabled at all.
      const planes = h.scratch.planes;
      for (const [i, c] of h.inFlight) {
        const stale = now - (h.lastSeen.get(i) ?? 0);
        // Short-circuits before `node(i)` for everything selected this frame,
        // which under a still camera is every entry in the map.
        if (stale <= 0) continue;
        let outside = false;
        if (this.abortOutsideFrustum) {
          const box = h.hierarchy.node(i);
          // A node whose box we cannot read is not one we can call off-screen.
          outside =
            box !== undefined &&
            !intersectsAabb(
              planes,
              box.minX,
              box.minY,
              box.minZ,
              box.maxX,
              box.maxY,
              box.maxZ,
            );
        }
        if (
          !shouldAbortFetch(outside, stale, {
            abortOutsideFrustum: this.abortOutsideFrustum,
            abortSuperseded: this.abortSuperseded,
            saturated,
          })
        ) {
          continue;
        }
        c.abort();
        h.inFlight.delete(i);
        this.stats.abortedLoads++;
      }
    }

    // ONE fetch until the first node lands, then the full width.
    //
    // Dispatch is already in strict priority order, so the node that turns the
    // canvas from black to drawn is always first in this loop — but with twelve
    // fetches in flight it gets a twelfth of the pipe. Measured on autzen over
    // 20 Mbit: the root's own request takes 583 ms at width 12 and 203 ms at
    // width 1, and time-to-first-pixel moves 1224 -> 866 ms.
    //
    // The narrowing is scoped to `resident.size === 0` because holding it for
    // the whole load is a bad trade in the other direction: a permanent width
    // of 1 costs 15.7 s of visual completeness (33.9 -> 49.6 s) and 24 s of
    // stream time. One node serialised, everything after it parallel.
    const width = h.resident.size === 0 ? 1 : this.maxConcurrent;
    for (let k = 0; k < h.selection.count; k++) {
      if (h.inFlight.size >= width) break;
      const i = h.selection.indices[k]!;
      if (
        h.resident.has(i) ||
        h.inFlight.has(i) ||
        h.queued.has(i) ||
        h.failed.has(i) ||
        h.empty.has(i)
      ) {
        continue;
      }
      // Backing off from an earlier failure. Not a blacklist — the whole point
      // is that it expires, so a node the network dropped once fills its hole
      // on the retry instead of staying empty for the session.
      const due = h.retryAt.get(i);
      if (due !== undefined && now < due) continue;
      // Where the seam used to be. `hasPayload` is the driver's answer to
      // "does this node have bytes at all", which is a real question with three
      // different answers: 47 of autzen's nodes carry no payload of their own,
      // a COPC placeholder has none until its hierarchy page lands, and an EPT
      // node always does. Asking beats discovering it in a catch.
      const node: PointCloudNode | undefined = h.hierarchy.node(i);
      if (node === undefined || node.numPoints === 0) continue;
      if (!h.reader.hasPayload(node)) continue;

      const controller = new AbortController();
      h.inFlight.set(i, controller);
      void h.reader
        .read(node, { signal: controller.signal, computeBounds: true })
        .then((data) => {
          h.inFlight.delete(i);
          if (this.disposed) return;
          // The node arrived, so whatever went wrong before did not stick.
          h.attempts.delete(i);
          h.retryAt.delete(i);
          // Queued, not staged: see CloudHandle.pending.
          h.pending.push({ index: i, data, level: node.level });
          h.queued.add(i);
          this.dirty = true;
        })
        .catch((err: unknown) => {
          h.inFlight.delete(i);
          // An abort is US cancelling, not the node being unreadable. It must
          // never count as an attempt and never reach `failed`, or a camera
          // that panned away would blacklist exactly the nodes it is about to
          // pan back to.
          if (err instanceof Error && err.name === "AbortError") return;
          this.retryOrFail(h, i, isVoxelkloudError(err)
            ? `${err.code}: ${err.message}`
            : String(err));
        });
    }

    if (h.sink.residentBytes + (h.splatSink?.residentBytes ?? 0) > this.maxResidentBytes) {
      this.evict(h);
    } else {
      this.stats.evictionStalled = false;
    }
  }

  /**
   * Book one failed load, and decide whether the node gets another go.
   *
   * THE HOLE THIS CLOSES. A node that is neither resident nor retriable is a
   * region of the cloud with nothing in it, for as long as the page is open —
   * and the failures that put it there are overwhelmingly transient: one CDN
   * edge returning 503, a connection dropped mid-range-request, a sink with no
   * room until the next eviction. Blacklisting on the first one converts a
   * blip into permanent missing geometry, which is what "it loaded with holes
   * and never filled them in" is.
   *
   * Terminal only after {@link MAX_LOAD_ATTEMPTS}, and backed off in between,
   * so a URL that is going to 404 all day costs two extra requests once rather
   * than sixty a second.
   */
  private retryOrFail(h: CloudHandle, i: number, message: string): void {
    const attempts = (h.attempts.get(i) ?? 0) + 1;
    h.attempts.set(i, attempts);
    if (attempts >= MAX_LOAD_ATTEMPTS) {
      h.failed.add(i);
      h.retryAt.delete(i);
      this.stats.failedNodes++;
      this.stats.lastError ??= message;
      // One more frame, so a loop on `renderIfNeeded` sees the failure in
      // `stats` instead of a `loading` count frozen at the last frame drawn.
      this.dirty = true;
      return;
    }
    h.retryAt.set(i, nextRetryFrame(this.frame, attempts));
    // A retry that nothing wakes up is a retry that never happens: under a
    // still camera this is the only thing asking for another frame.
    this.dirty = true;
  }

  /**
   * Stage queued nodes into the sink under a per-frame byte budget.
   *
   * Ordered by the CURRENT selection: a node the camera still wants goes in
   * before one it has already moved past, so a pan that outruns streaming
   * spends its upload budget on what is actually on screen rather than on a
   * backlog nobody is looking at.
   */
  private drainPending(h: CloudHandle): void {
    if (h.pending.length === 0) return;
    const frame = this.frame;
    for (let k = 0; k < h.selection.count; k++) {
      h.lastSeen.set(h.selection.indices[k]!, frame);
    }
    // Most recently selected first; anything not in this frame's selection
    // sorts last.
    h.pending.sort(
      (a, b) => (h.lastSeen.get(b.index) ?? 0) - (h.lastSeen.get(a.index) ?? 0),
    );

    let staged = 0;
    let n = 0;
    /**
     * Decoded nodes the sink had no room for, kept to be offered again.
     *
     * NEVER re-fetched: the bytes are already here and already decoded, and on
     * the uplinks this library actually runs over, paying for them twice to
     * fill the same hole is the expensive mistake.
     */
    let refused: CloudHandle["pending"] | undefined;
    while (n < h.pending.length && staged < this.maxAttachBytes) {
      const p = h.pending[n]!;
      n++;
      h.queued.delete(p.index);
      if (p.data.numPoints === 0) {
        h.empty.add(p.index);
        continue;
      }
      const pitch = pitchOf(h.hierarchy, p.index, p.level);
      // The floor moves DOWNWARD here too, not only as the hierarchy grows: a
      // driver that measures a tile's pitch from its decoded points can only
      // learn it at this moment.
      if (pitch < h.minPitchWorld) h.minPitchWorld = pitch;
      // Folded in HERE, the one place every decoded node of every cloud passes
      // through on its way to a sink — so the estimate does not have to be
      // built twice, once per rasteriser. Guarded on the frame rather than
      // assumed: this reads Z as a float relative to the cloud origin, which is
      // what the view's own `openPoints` asks for and not what an `int32`
      // caller would get.
      if (p.data.frame.format === "float32" && p.data.frame.originPolicy === "cloud")
        h.groundLevel.add(
          p.data.positions as Float32Array,
          p.data.numPoints,
          // A classe, quando a nuvem tem uma: o histograma mede o LEVANTAMENTO,
          // e um retorno que o arquivo rotulou de ruído não é o levantamento.
          p.data.attributesByName.get(CLASS_ATTRIBUTE)?.array,
        );
      const bytes = h.sink.attach(p.index, p.data, pitch, p.level);
      // No mesmo pé, não `bytes > 0`: um nó pode ser gaussiano E residente no
      // sink normal ao mesmo tempo — são desenhos separados, não um `else`.
      h.splatSink?.attach(p.index, p.data, pitch, p.level);
      if (bytes > 0) {
        h.resident.add(p.index);
        h.attempts.delete(p.index);
        staged += bytes;
      } else if (p.data.numPoints > 0 && !h.resident.has(p.index)) {
        // A refusal used to be doubly silent: nothing drew, and the node was
        // still counted resident, so the HUD agreed everything was fine. It
        // was then also terminal, which is worse — the commonest refusal is
        // "no room right now", and the eviction that makes room happens two
        // lines below. Hand it back to the sink on a later frame instead.
        const attempts = (h.attempts.get(p.index) ?? 0) + 1;
        h.attempts.set(p.index, attempts);
        if (attempts >= MAX_LOAD_ATTEMPTS) {
          h.failed.add(p.index);
          this.stats.failedNodes++;
          this.stats.lastError ??=
            `sink refused ${p.data.nodeName} (${p.data.numPoints} points)`;
        } else {
          (refused ??= []).push(p);
          h.queued.add(p.index);
          // The refusal IS the signal that the resident set is over its
          // working size, whatever `residentBytes` says — a slot-exhausted
          // sink reports no bytes at all.
          this.evict(h);
          this.dirty = true;
        }
      }
    }
    h.pending.splice(0, n);
    // At the FRONT, not the back: `drainPending` sorts by `lastSeen` on every
    // call, so position only decides this frame's order, and a node the camera
    // is still looking at should be first to see the room eviction just freed.
    if (refused !== undefined) h.pending.unshift(...refused);
    this.stats.residentPoints = h.sink.residentPoints + (h.splatSink?.residentPoints ?? 0);
    this.stats.pendingAttach = h.pending.length;
    if (h.pending.length > 0) this.dirty = true;
  }

  /**
   * Drop the least-recently-selected resident nodes, never the root and never
   * what this frame is about to draw.
   *
   * THE SELECTION IS OFF LIMITS, and that is the whole difference between a
   * budget and a thrash. Ordering by `lastSeen` alone already puts the current
   * selection last, so it is only ever reached when nothing else is left —
   * which is exactly the state where evicting it detaches a node that the very
   * next `stream` re-requests, to attach it by evicting its neighbour. The
   * picture that produces is holes moving around the screen while the network
   * stays busy, and it does not converge.
   *
   * Stopping there means `residentBytes` can sit above `maxResidentBytes`, by
   * at most the working set — which `pointBudget` already bounds. That
   * overshoot is reported through `evictionStalled` rather than paid for in
   * missing geometry.
   */
  private evict(h: CloudHandle): void {
    const frame = this.frame;
    const candidates: Array<[number, number]> = [];
    for (const i of h.resident) {
      if (i === h.hierarchy.root.index) continue;
      const seen = h.lastSeen.get(i) ?? 0;
      if (seen >= frame) continue;
      candidates.push([i, seen]);
    }
    candidates.sort((a, b) => a[1] - b[1]);
    const target = this.maxResidentBytes * 0.85;
    const bytes = () =>
      h.sink.residentBytes + (h.splatSink?.residentBytes ?? 0);
    for (const [i] of candidates) {
      if (bytes() <= target) break;
      h.sink.detach(i);
      h.splatSink?.detach(i);
      h.resident.delete(i);
    }
    // Against the HARD ceiling, not the 0.85 target: dropping to 0.87 is the
    // eviction hysteresis working, and only still being over the number the
    // caller set is worth reporting.
    this.stats.evictionStalled = bytes() > this.maxResidentBytes;
  }

  dispose(): void {
    // UNGATED, and first. `init` awaits an adapter, a device and possibly a
    // dynamic import, and a view disposed during any of those — a component
    // unmounted before its effect settled, which is the ordinary case under
    // React strict mode — creates its GPU objects AFTER this ran. `init` calls
    // back in here when it notices, and the early return below must not stand
    // between that call and the device it has to destroy.
    this.releaseGpu();
    if (this.disposed) return;
    this.disposed = true;
    for (const h of this.clouds) {
      for (const [, c] of h.inFlight) c.abort();
      h.inFlight.clear();
      h.pending.length = 0;
      h.queued.clear();
      // The view called `openPoints`, so the reader is the view's to release.
      // For COPC and EPT it holds the decode workers, and a page that swaps
      // clouds or remounts leaked a pool of them per view until this.
      h.reader.dispose();
      h.sink.dispose();
      h.cut.dispose();
      h.computeSink?.dispose();
      h.splatSink?.dispose();
      h.material?.dispose();
      this.scene.remove(h.object);
    }
    this.clouds.length = 0;
    this.releaseGpu();
  }

  /** Everything `init` creates. Idempotent, so both callers can be careless. */
  private releaseGpu(): void {
    this.raster?.dispose();
    this.raster = undefined;
    this.pointsRaster?.dispose();
    this.pointsRaster = undefined;
    this.overlay?.dispose();
    this.overlay = undefined;
    this.edl?.dispose();
    this.edl = undefined;
    this.threeRenderer?.dispose();
    this.threeRenderer = undefined;
    // Ours to destroy, since they are ours to create. A device left alive holds
    // every buffer it allocated.
    this.device?.destroy();
    this.device = undefined;
    this.gpuContext = undefined;
    this.gl = undefined;
  }
}

export function createPointCloudView(
  options: PointCloudViewOptions,
): PointCloudView {
  return new PointCloudView(options);
}

/**
 * A caixa de um conjunto de triângulos em cena. `undefined` sem geometria —
 * que é diferente de uma caixa nula, e é o que `modelBox` quer saber.
 */
function boxOfTriangles(
  tris: Float32Array,
): { min: [number, number, number]; max: [number, number, number] } | undefined {
  if (tris.length < 3) return undefined;
  const min: [number, number, number] = [Infinity, Infinity, Infinity];
  const max: [number, number, number] = [-Infinity, -Infinity, -Infinity];
  for (let i = 0; i < tris.length; i += 3) {
    for (let k = 0; k < 3; k++) {
      const v = tris[i + k]!;
      if (v < min[k]!) min[k] = v;
      if (v > max[k]!) max[k] = v;
    }
  }
  return { min, max };
}
