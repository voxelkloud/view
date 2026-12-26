# @voxelkloud/view

## Unreleased

### A camera at rest under OrbitControls is seen to be at rest

`needsRender` compared the camera's position and quaternion exactly against
the pose last drawn. OrbitControls does not hold a camera bit-for-bit still:
every `update()` rebuilds the pose from spherical coordinates, and in more than
half of an arbitrary set of poses the last digit or two flips on every call.
Nothing on screen moves, and `renderIfNeeded()` drew every frame of it — about
fifty a second, in an app using the 1.0 loop exactly as documented.

The comparison now has a tolerance of 1e-11, relative to the camera's distance
from the origin: four orders of magnitude above that noise, and a hundredth of
a pixel at the very worst. It is measured against the pose last DRAWN, not the
pose one frame ago, so a slow drift is not swallowed — the gap grows until it
crosses the line, a frame is drawn, and the reference moves up.

### The app can say where the near plane goes

The view sets `camera.near` to ten point pitches and overwrote anything the app
set instead. On a dense scan that is centimetres. On a sparse one it is not: a
cloud whose finest level is declared at 2.27 m — autzen as COPC — has its near
plane at 22.7 m, and a camera flown lower than that sees the ground vanish with
nothing the caller could do about it.

`nearFar` on the view options takes the rule's own knobs
(`nearSpacingMultiple`, `minNear`, `maxNear`, `farHeadroom`, `minFarSpan`), or
`false` to leave `near` and `far` entirely to the app. The default is
unchanged. A `maxNear` or `minNear` you name is honoured exactly; the 2x
hysteresis that stops the projection changing every frame no longer applies to
a bound that was asked for.

### Wall orthophotos on a floor-plan model

`loadRoomOrthoLayer` hangs a room's rectified wall photographs on the 3D model
of its plan: one textured quad per wall, a hair inside the wall so it does not
fight the surface it covers. The capture app writes each wall's rectangle with
Y up; the model is Z up; and the change of frame between them is the part that
fails silently — a plain wall photographed head-on still looks like a plain
wall when its texture goes on mirrored, upside down, or on the opposite wall.

So the mathematics is a pure function, `wallQuadInModel`, exported alongside
the loader and tested without three or a browser, for a caller with its own
mesh pipeline to reuse instead of re-deriving a cross product.
`fetchOrthoBitmap`, `PACKAGE_UP`, `DEFAULT_ORTHO_INSET_M` and the `RoomOrtho*`,
`WallRect` and `WallQuad` types come with it.

### A model with no cloud answers for cloud 0

A converted floor plan opens on its own, with no point cloud beside it. A
viewer written around cloud 0 asked the view where to orbit, where the ground
was and what to frame, and was told the origin, `undefined` and nothing — an
empty screen over a model that was right there.

With no cloud in the scene, the model handed to `setModel` now answers:
`targetFor(0)` is its centre, `groundZ(0)` its floor, and `frameCloud(0)` and
`frameClouds()` frame it. With any cloud present nothing changes — the cloud
defines origin, ground and framing, and the model is a guest.

### `compactDispatch` no longer shows holes after a zoom

1.0 fixed the dots-on-background a zoom jump left while detail streamed in, by
letting a node that is covering for data still in flight outgrow the pixel
clamp. The compact dispatch did not get it: its per-frame table has no word per
node to carry the flag, and 49% of the final picture was still background right
after the jump. The flag now rides in the top bit of the table's slot column.

The instanced rasteriser — the last fallback, reached only with neither WebGPU
nor WebGL 2 — still has the old behaviour: about a third of the final picture
is background right after a zoom, until the detail lands. A known limit, listed
in the README.

### Known: Safari's WebGPU is slow on an Intel Mac

Not a change, a measurement. Safari 27 has WebGPU, `"auto"` picks compute
there, and the picture is correct — but on an Intel MacBook Pro with a Radeon
Pro 5300M, close up on autzen with automatic quality on, it runs at 8–15 fps
where Safari's own WebGL 2 runs at 22–23 and Chrome's WebGPU at 33–43. Safari's
adapter reports the Radeon, so it is not the integrated GPU. The cause is not
known and Apple Silicon was not measured, so the default stays;
`sinkMode: "points"` is the way out, and the README says so.

## 1.0.0

### A zoom no longer falls apart into dots while the detail loads

After a zoom jump the picture is drawn from whatever coarse nodes are already
on the GPU, and `maxPixelSize` held each of their points to 8 px — so a surface
turned into dots on background for as long as the finer nodes took to arrive,
then filled in. Measured on autzen, jumping the camera 10x closer:

| | picture missing right after the jump | hole-seconds until converged |
| --- | --- | --- |
| before | 63.7% | 6.44 |
| after, WebGPU | 0.1% | 0.013 |
| after, WebGL 2 | 0.1% | 0.013 |

A drawn node that is the nearest resident ancestor of a selected node still in
flight is now a STAND-IN, and its splats may grow to eight times `maxPixelSize`:
the region reads as a coarse closed surface and sharpens, which is what a
streaming viewer is supposed to do. The clamp still applies where the data
itself has run out. `stats.standInNodes` says how many nodes are covering.

### Render on demand

`view.renderIfNeeded()` draws only when the picture would change, and
`view.needsRender` says whether it would. Every loop so far called
`renderFrame()` on each animation frame and re-rasterised the whole budget into
a frame that was already on screen. Measured over a load, a zoom and five
seconds of rest: 4,875 animation frames, 76 drawn, none at rest.
`view.invalidate()` marks the picture stale for changes the view cannot see.

Automatic quality keeps drawing only while it still has an upshift to earn:
below its ceiling AND with the frames at the current rung making the display.
A device pushed down a rung during a drag can therefore earn it back, and a
machine that settles on a low rung because it cannot hold the display stops
drawing like any other — which is the machine that most needs to.

A capture (`toDataURL`, `drawImage`) needs a frame drawn in the same task: call
`renderFrame()` right before it. The buffer behind the canvas is not kept once
presented: on WebGL 2 a capture taken on a skipped frame is black, and on
WebGPU it is unreliable.

### three 0.180 through 0.188

The peer range was `^0.180.0`, which on a 0.x package means 0.180.x only.
Checked in Chrome against three 0.188 on all three rasterisers — compute,
points and instanced — and widened to `>=0.180.0 <0.189.0`. The versions in
between were not run. This package still BUILDS against the 0.180 typings: the
0.188 ones reject four TSL expressions in `material.ts` and `edl.ts` that run
correctly, and those want porting before the dev dependency moves.

### `VOXELKLOUD_VIEW_VERSION` is the version

It exported `"0.0.0"` from every release so far.

### Nothing between `near` and twice `near` is culled any more

On the compute path the scheduler read the camera's projection as WebGPU depth
(0..1), because that is the API it draws with. But three builds a camera for
WebGL depth (-1..1) and only its own renderer switches it, and that path has no
three renderer — so the near plane the SCHEDULER culled against sat at roughly
twice `near`, and every node in between was dropped before it was ever
requested. A 17,500-point cloud close to the camera drew 1,500 and reported
`limitedBy: "complete"`. The draw itself was always right; only the selection
was wrong.

The convention is now read off the camera each frame (`depthRangeOf`, exported
from `@voxelkloud/view/lod`). That also fixes the instanced path, which
compared against three's WebGL constant and had the two answers swapped.

### A node that loads empty is not fetched again

A node the tree says has points can still decode to none — a COPC node holding
two passes either side of a GPS-time window is the ordinary case. Nothing was
attached, so it never became resident, and it was requested again on every
frame it stayed selected. It is now remembered as empty.

### `dispose()` releases what it used to leak

- The point reader, and with it the COPC decode worker pool: one pool leaked
  per cloud swap or remount.
- Everything `init()` created when `dispose()` ran while it was still awaiting
  the adapter. The second `dispose()` returned early and the device lived on.

### Known limits

- Safari 27 on an Intel Mac draws slowly close up on WebGPU: 3 to 5 fps against
  19 to 21 on WebGL 2, at a fixed 3M points, 2560x1440, automatic quality off.
  `sinkMode: "points"` is the way out.
- `sinkMode: "arena"` and `compactDispatch` can still show gaps right after a
  zoom; the stand-ins above cover the other paths.
- `camera.near` is set by the view, at ten times the finest spacing.
- Not tested: Firefox, phones, and Safari on Apple silicon.

## 0.6.0

### WebGL 2 stops being unusable

Without WebGPU, 0.5.2 rendered at **7.5 fps** with 656 ms of INP at a 3M budget.
It also rendered nothing at all before 0.5.2, because its vertex shader failed to
compile — nobody noticed, since WebGPU is available on every machine we develop
on. A new `points` rasteriser replaces it:

| | backend | INP | idle fps |
| --- | --- | --- | --- |
| compute | WebGPU | 56 ms | 60.2 |
| **points** | WebGL 2 | **56 ms** | 60.2 |
| Potree 1.8, for scale | WebGL | 104 ms | 59.5 |
| instanced | WebGL 2 | 656 ms | 7.5 |

`sinkMode: "auto"` now resolves compute on WebGPU, points on WebGL 2, instanced
only if neither is reachable. `view.rasterizer` says which one ran.

It works by drawing `gl.POINTS` with a real `gl_PointSize` — what Potree does,
and what WGSL has no way to express. The cost the instanced path could not shed
was ~40 ns per point in three's WebGL-compat instanced draw: pinning the splat to
1 px changed nothing, and disabling the octree cut walk entirely changed nothing.
What makes it faster than Potree is draw calls, not per-point cost — Potree
creates a `THREE.Points` per octree NODE, about two thousand for a 3M frame,
where this keeps every point in one buffer and issues one.

### three's WebGPU build stopped being everyone's problem

`three/webgpu` is three's WebGPU bundle: **357 kB gzipped against 115 kB** for
the core. Every value imported from it pulls the whole thing, and this package
imported from it in fifteen files — so a page rendering through raw WebGL 2
downloaded the entire WebGPU node system in order not to use it. `sideEffects:
false` did not save anyone, because three makes no such promise and the bundler
kept the graph.

Measured on the benchmark page: the main chunk went from **279.7 kB gzipped to
118.7 kB**, with `three/webgpu` split into a chunk only the instanced path ever
requests. First ink fell from 743 ms to 522, first contentful paint from 554 to
324, and decoded JavaScript from 0.91 MB to 0.39.

Two changes made it possible. `createPointCloudView` no longer builds a
`WebGPURenderer` at all on the compute and points paths — it opens the device
or the GL 2 context itself, which is also **27 ms of `renderer.init()` replaced
by 3 ms** of `requestAdapter` + `requestDevice` + `configure`. Neither path ever
rendered through three (both draw straight to the swapchain), so the renderer
was only ever holding the canvas.

**Breaking, and the reason this is a minor rather than a patch:** two value
exports move off the package root, because building them needs `three/webgpu`
and a root export made that edge static for everyone.

```diff
- import { createPointMaterial } from '@voxelkloud/view'
+ import { createPointMaterial } from '@voxelkloud/view/material'

- import { createEdlPipeline, resolveEdlOptions } from '@voxelkloud/view'
+ import { createEdlPipeline, resolveEdlOptions } from '@voxelkloud/view/edl'
```

Every type stays on the root, along with `resolvePointMaterialOptions` and
`scalarAttributeFor`, which are arithmetic and always were. `view.renderer` is
now `WebGPURenderer | undefined` — it exists only on the instanced path.

### The WebGL 2 path stopped waiting for its own shader

`PointsSink` linked its program in its constructor, which runs inside
`addCloud`, which runs only after both the manifest and the hierarchy have
landed. The shader source is constant and never depended on the cloud, so it
moves to `PointsRasterizer`, built during `init` — the compile now overlaps the
network instead of following it, and every cloud shares one program.

It is also warmed there with a one-vertex draw behind a colour mask, because
`linkProgram` returning success does not mean the driver has generated machine
code: most defer that to the first draw, and the first draw is the frame the
user is waiting for. `addCloud` on this path went from **17–19 ms to 6.8**.

### A lost GPU says so

Nothing here listened for `device.lost`, and a lost device throws nothing: the
library keeps submitting, every submit is dropped in silence, the canvas stops
updating, and the console stays empty. "It went black and nothing appeared" is
what that looks like from outside, and it was indistinguishable from a camera
pointed at nothing.

`onDeviceLost` reports the browser's own reason and how long the view had been
alive. `view.deviceLost` holds the same, `view.gpuErrors` collects the first
uncaptured validation errors, and `renderFrame()` returns `false` afterwards
rather than reporting sixty successful frames a second onto a dead canvas.

### The instanced path changed roles

It is now the COMPOSITION path, not the performance one. Compute and points both
own their draw, which is what makes them fast and also what stops them composing
with other three content — a gizmo or a mesh that must occlude and be occluded
by the cloud needs the scene graph. Pick it with `sinkMode: "arena"` when a scene
needs that.

### `forceWebGL`

New option, and it exists because a fallback nobody can reach on purpose is a
fallback nobody finds out is broken — which is exactly what happened to this one.

### Also in 0.6.0

Landed after the sections above and worth naming, if not re-measuring here:

- **Top-down is a real projection.** `ortho.ts` gives the view an orthographic
  framing a cloud can compute for itself, rather than a perspective camera
  pushed far away and hoped at.
- **Ground level is a percentile, not a minimum.** One bad low return used to
  decide where the ground was for the whole cloud, which put every
  height-above-ground ramp on the wrong zero.
- **Photos are sampled in the shader.** Both rasterisers project imagery onto
  the points themselves; the CSS overlay that approximated it is gone.
- **The view says which GPU it got, and what the shaders warned about.** See the
  diagnostics section of the README.
- **An overlay can draw over the points instead of under them.**
- **Sinks no longer reserve for a cloud they will never hold.** Capacity is
  clamped to the cloud's own point count where the caller knows it: twelve
  panels at a 4M budget held **1.03 GB** of heap and now hold **178 MB**, with
  no other metric moving. The growth path is untouched — this removes a
  reservation, not the safety net.

## 0.5.2

### The compute rasteriser became the default in 0.5.1, and this says so

0.5.1 shipped a different renderer by default and no note explained it. If it
regresses on your hardware, `sinkMode: "arena"` is the way back to exactly what
0.5.0 did:

```ts
createPointCloudView({ canvas, sinkMode: "arena" });
```

`view.rasterizer` reports which one actually ran — `"compute"` or `"instanced"`
— so a fallback is visible rather than inferred.

Why it changed: at a 3M budget, on the same camera and the same selected points,
INP is 272–320 ms through the instanced path and 56–72 ms through compute, with
the worst CPU frame falling from 70.7 ms to 9.5 ms. Potree 1.8 measures 136 ms
on the same page. The cost the instanced path cannot shed is per instance, and
that was established by elimination — see the README.

Both paths share the LOD scheduler, the octree cut, the six colour modes, EDL
and `pickPoint`, and size a splat with the same numbers.

### Fixed: coverage fell as more data arrived

The octree cut shrinks a coarse point once finer data is resident under it, and
it was shrinking by the full level difference — which assumes the levels in
between deliver enough points to refill the area given up. They do not always.
Measured on autzen, 5.4% of the frame went from painted at 13 s to background at
25 s: the picture got HOLES as it loaded. Potree loses 1.2% over the same window
because it never shrinks.

Capping the shrink at one level takes that to 0.7%, and took the Speed Index
from 5083 to 1918 with visual completeness arriving at 21 s instead of 25 s.
Applied to both rasterisers, which share the cut.

### Sharper without opening holes

The colour pass now weights each point by a reconstruction filter with a fixed
0.7 px width, rather than averaging everything inside the splat radius equally.
A point centred on a pixel outweighs one 2 px away by ~50x, so overlapping
coarse splats stop blending into a wash; a floor keeps an isolated splat
painting its whole disc, which is what shrinking the splat could not do.

The depth tolerance moved from a fixed 1% to the pitch the cut resolved, in
world units. One percent at a kilometre is ten metres, which is how a tree came
to average with the ground behind it.

## 0.5.1

First release built and published from CI with provenance.
