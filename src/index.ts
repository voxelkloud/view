// @voxelkloud/view — WebGPU point cloud rendering on three.js.
//
// The LOD scheduler is re-exported here for convenience, but it also has its own
// subpath, `@voxelkloud/view/lod`, whose module graph pulls in no three, no DOM
// and no GPU.
export * from "./lod/index.js";
export * from "./profile/index.js";

// The option helpers come from `material-options.js`, whose module graph is
// plain arithmetic. `createPointMaterial` and `createEdlPipeline` do NOT: both
// build on `three/webgpu`, three's WebGPU build, which is 357 kB gzipped
// against 115 kB for the core. Re-exported here as VALUES they put a static
// edge from this entry point into that build, and every consumer downloaded it
// — including the ones rendering through raw WebGL 2, which is most of them.
// `sideEffects: false` did not save them: three itself makes no such promise,
// so the bundler kept the whole graph.
//
// They live on subpaths now: `@voxelkloud/view/material` and
// `@voxelkloud/view/edl`. Types stay here, because types cost nothing.
export { resolvePointMaterialOptions, scalarAttributeFor } from "./material-options.js";
export type {
  ColorMode,
  PointMaterialOptions,
  ResolvedPointMaterialOptions,
} from "./material-options.js";
export type { PointCloudMaterial } from "./material.js";
export type { EdlOptions, EdlPipeline, ResolvedEdlOptions } from "./edl.js";

export { OctreeCut } from "./cut.js";
export { GpuTimer } from "./gpu-timing.js";
export type { GpuPassTiming, GpuTimings } from "./gpu-timing.js";
// Automatic quality. The ladder and the controller are exported so a host can
// build its own menu against the same names the engine uses, rather than
// hard-coding a list that drifts out of step with the levels.
export {
  AUTO_CEILING_INDEX,
  DEFAULT_QUALITY_INDEX,
  QUALITY_LEVELS,
  QualityController,
  ceilingForOptions,
  initialQualityIndex,
  resolveQualityIndex,
} from "./quality.js";
export type {
  DeviceProfile,
  QualityControllerOptions,
  QualityDecision,
  QualityLevel,
} from "./quality.js";
// The streaming policy: which in-flight fetch to cancel, and when a failed
// node gets another go. Pure, like `lod/`, and exported because the constants
// are the answer to "why did my node get cancelled" and because a caller
// tuning `abortOutsideFrustum` wants to read them.
export {
  ABORT_OUTSIDE_FRAMES,
  ABORT_STALE_FRAMES,
  MAX_LOAD_ATTEMPTS,
  nextRetryFrame,
  retryDelayFrames,
  shouldAbortFetch,
} from "./stream-policy.js";
export type { AbortPolicy } from "./stream-policy.js";
export {
  BlockAllocator,
  ComputeRasterizer,
  ComputeSink,
  DEAD_META,
  DEAD_SLOT,
  SlotPool,
} from "./sink-compute.js";
export type { ComputeSinkOptions } from "./sink-compute.js";
export { CloudFrame, PointCloudObject3D } from "./object.js";
export type { CloudPlacement, Vec3Out } from "./object.js";
export { loadModelLayer } from "./model.js";
export {
  BVH_NODE_STRIDE,
  BVH_TRI_STRIDE,
  buildTriangleBvh,
  clusterDeviation,
  nearestOnBvh,
  raycastBvh,
  solveAlignment,
  distanceToBvh,
  pointBoxDistanceSq,
  pointTriangleDistanceSq,
  trianglesFromObject,
} from "./deviation.js";
export type { Alignment, DeviationCluster, TriangleBvh } from "./deviation.js";
export type { ModelLayer } from "./model.js";
export { MESH_LOC, quantisedMeshLayout } from "./mesh-layout.js";
export type { MeshVertexLayout } from "./mesh-layout.js";
export { pickPoint } from "./pick.js";
export type { PickPointOptions, PickResult } from "./pick.js";
export { PerNodeSink } from "./sink.js";
export type { PointReadback, PointSink } from "./sink.js";
export { ArenaSink } from "./sink-arena.js";
export { GroundIndex } from "./ground.js";
export type { GroundIndexOptions, GroundNormal, GroundSample } from "./ground.js";
export { GroundLevel } from "./ground-level.js";
export { PointArena } from "./arena.js";
export { createReplaceScratch, filterReplacedParents } from "./replace.js";
export type { ReplaceScratch, ReplaceTreeView } from "./replace.js";
export type { ArenaBlock, ArenaOptions } from "./arena.js";

export {
  PointCloudView,
  cloudRelativeElevationRange,
  createPointCloudView,
  scalarRangeFor,
} from "./view.js";
export type {
  ClipTarget,
  DeviceLostInfo,
  PointCloudViewOptions,
  ViewProfileOptions,
  ViewStats,
} from "./view.js";

/** `true` when this environment can create a WebGPU device. Safe in Node. */
export function isWebGPUAvailable(): boolean {
  return (
    typeof navigator !== "undefined" &&
    (navigator as { gpu?: unknown }).gpu !== undefined
  );
}

declare const __VOXELKLOUD_VIEW_VERSION__: string | undefined;
/**
 * The published version of this package. Stamped from `package.json` at build
 * time; `"0.0.0-dev"` only when the source is run unbuilt.
 */
export const VOXELKLOUD_VIEW_VERSION: string =
  typeof __VOXELKLOUD_VIEW_VERSION__ === "string" ? __VOXELKLOUD_VIEW_VERSION__ : "0.0.0-dev";

export { orthoSampleClouds, type OrthoSample, type OrthoCloudContext } from "./ortho.js";
/**
 * The CPU-only half of `SplatSink`'s geometry — no `GPUDevice`, no octree
 * dependency, so a consumer that has its own flat (non-tiled) Gaussian set
 * can reuse the exact axis/sort math instead of re-deriving it. `LiveViewer`
 * (apps/site) is the first: one capture's worth of Gaussians, parsed
 * straight off a `.ply`, with no `DecodedPointData`/octree in sight.
 */
export {
  applySortOrder,
  cameraPositionSignature,
  rotationColumns,
  sortBackToFront,
  sourceSplatVectorToZUp,
} from "./sink-splat-geometry.js";
export type { GatheredGeometry, SplatNodeGeometry } from "./sink-splat-geometry.js";

/**
 * As ORTOFOTOS DE PAREDE de um cômodo, sobre o modelo 3D da planta.
 *
 * `wallQuadInModel` sai como valor e é a razão de o resto existir: é a troca de
 * referencial (pacote com Y para cima → modelo com Z para cima) que erra em
 * silêncio, e exportá-la deixa um consumidor com outro pipeline de malha
 * reutilizar a mesma matemática testada em vez de a re-derivar — e re-derivar
 * um `cross` é exactamente como a textura acaba espelhada.
 */
export {
  DEFAULT_ORTHO_INSET_M,
  PACKAGE_UP,
  fetchOrthoBitmap,
  loadRoomOrthoLayer,
  wallQuadInModel,
} from "./room-ortho.js";
export type {
  RoomOrtho,
  RoomOrthoLayer,
  RoomOrthoOptions,
  RoomOrthoSkip,
  RoomOrthoWall,
  WallQuad,
  WallRect,
} from "./room-ortho.js";
