# Decision log

## D-018 — RFT body velocity is taken at the body-frame origin

Date: 2026-12-01

`lizard_sand.py` passes each body's world-frame linear velocity at its frame
origin (`data.xpos`), obtained with `mj_objectVelocity(..., mjOBJ_XBODY, ...)`,
to `rft_3D_body_full_mat`. It previously used `mjOBJ_BODY`, which returns the
velocity of the centre of mass (`data.xipos`). `snake_sand.py` already used
the origin velocity (D-017); both now share `lizard_sand.body_origin_velocity`.

Reason: `rft_3D_body_full_mat` measures every triangle position from the
origin it is given (`data.xpos`), uses it for depth, and computes each
triangle velocity as `v + omega x r`. That is only correct when `v` is the
velocity of the same origin. With the COM velocity every triangle was off by
`omega x (xipos - xpos)`, where the offset is 28–65 mm on the lizard bodies.
Using the COM as the reference point instead would also be consistent, but
`rft_3D_body_full_mat` places the mesh at the reference point, so the origin
is the only reference that needs no change to the RFT solver.

Consequence: the lizard 6 s baseline changes from 217.7 mm forward /
−120.8 mm lateral to 197.1 mm / −50.3 mm, with peak force 88.214 / 0.627 N
and still no positive-power step. The 2026-07-27 run is kept as historical
evidence under `docs/regressions/2026-07-27-rft-mesh-rebuild/`; the new
baseline is under `docs/regressions/2026-12-01-rft-origin-velocity/`. The
tracked 6 s video matrix (`docs/media/video_matrix_production_6s/`) was
generated before this fix and shows the superseded sand dynamics.
`tests/test_lizard_sand.py` fails if the COM velocity is used again.

## D-017 — BladeSnake model boundary, joint convention and RFT envelope

Date: 2026-12-01

The BladeSnake (`BladeSnake/<N>mm Assembly`, N = 20, 40, 60, 80, 100, 120) is
a second robot that shares the lizard's RFT integration but not its model
files. `snake_model.py` builds its MuJoCo model at start-up from the Isaac
Sim `robot.usda` and embedded-buffer glTF meshes; no XML is checked in.

Model boundary:

- Rigid bodies, masses, centres of mass, principal inertia, joint anchors,
  ±80° limits and drives come from the USDA. Fixed joints become jointless
  child bodies, so each rigid segment is a bracket link plus the servo
  fastened to it; `link1` (head) is the free-joint root.
- World axes follow the project: head at +X, +Z up. The assembly is shifted
  so its rest-pose centre of mass is over x = y = 0 and its lowest vertex is
  2 mm above the RFT surface.
- USD drive stiffness, damping and torque limit (10, 0.35, 1.5) are read as
  N m/rad, N m s/rad and N m. The USD export carries no joint armature or
  friction; the lizard servo values (damping 0.005, armature 0.002,
  frictionloss 0.01) are used.
- Robot geoms collide only with the emergency floor (z = -0.25 m); the USD
  disables self-collision. The sand surface is z = 0, as for the lizard.

Joint convention: the USD authors `joint1` and `joint3` about world -Z and
`joint2`, `joint4` and `joint5` about +Z. Every MuJoCo hinge uses world +Z
at rest, so a positive angle bends the tail-side segment toward +Y. The USD
signs are recorded per run (`usd_axis_sign`). Without this, the shared
phase-offset wave would flip direction on two of the five joints.

Gait: `controllers/snake_controller.py` uses the lizard sine spine's spatial
phase `2*pi*k*wave_speed/(N-1)*i`, subtracted from the temporal phase so
that k > 0 sends the wave head -> tail.

RFT contact geometry: one closed external envelope per rigid segment,
attached to that segment's link body. It is reconstructed from points
sampled on the exterior of the segment's parts. Points inside another
welded part, or within 2 mm of one (mating seams and sub-edge gaps), are
discarded. Each servo is represented by its own-frame bounding box, because
its detailed CAD (connectors, ribs, bosses) folds under isotropic remeshing
and produced self-intersections in every tested variant. Reconstruction
uses single-thread Screened Poisson (0.75 mm cell), largest component and
isotropic remeshing to a 4 mm edge. A fixed, ordered fallback ladder of
cell size and remesh settings is tried, and the first variant that passes
the gates is used and recorded. The topology gates are absolute, as in
D-007: watertight, edge- and vertex-manifold, orientable, one component,
zero self-intersecting pairs and positive volume. The surface gate is
exterior-sample-to-envelope P95 ≤ 2 mm; observed values are 0.96–1.11 mm.
Envelopes are deterministic and cached under ignored
`outputs/snake_rft_cache/`, keyed by a SHA-256 of the USDA, the glTF
meshes, `snake_model.py`, the parameters and the tool versions. The cache
is never source.

Force application: per-triangle sand reactions are applied in one
`mj_applyFT` call per body (summed force at the body origin plus the summed
moment of each site force). Because `mj_applyFT` is linear, this gives the
same `qfrc_applied` as one call per site; a unit test checks the equality.
The force is still evaluated per triangle at its own site.

Reason: the USDA is the only authoritative description supplied for the
six sizes, and building from it keeps all sizes consistent without six
hand-edited XML files. The envelope rules carry D-007's intent (no internal
CAD faces; closed and correctly oriented surfaces) to a robot that has no
manually unified envelope. The servo box and the 2 mm seam rule are
automated simplifications, not a CAD-reviewed contact surface. The
envelopes need the same authoritative review that is still open for the
lizard. No lizard model, force convention or validation baseline changes.

## D-016 — this repository is the psu-LiBR/MuJoCo-RFT fork; Conda only

Date: 2026-11-20

This repository is the fork `https://github.com/psu-LiBR/MuJoCo-RFT.git` of
`https://github.com/wxy108/Lizard_robot.git`. The fork's Git root is the active
workspace. Historical records naming the upstream repository and its
`Lizard_Robot_MuJoCo` checkout are left unchanged as provenance; current
instructions use the fork's clone URL and `MuJoCo-RFT` directory name.

The Conda environment `lizard_rft` from `environment.yml` remains the only
supported runtime. A pip-only venv alternative (`requirements.txt`) was
briefly documented in commit `f80808b` and withdrawn the same day.

Reason: the project is shared among several people, and one Conda
environment that also installs the pinned Python 3.11 gives every
collaborator the same interpreter and package versions through one setup
script. Maintaining a second installation path and a second pin list adds
drift risk without a reproducibility benefit. No physics, mesh, controller,
force convention or version pin changes.

## D-015 — bundle the immutable RFT-SiM reference for public deployment

Date: 2026-10-08. Supersedes the submodule distribution choice in D-005.

Replace the `third_party/RFT-SiM` gitlink with the complete original tree at
`303283fae075cae4101ee3af102a36a4a5775998`. Preserve every upstream blob,
including the MIT License in its README, assets and two original example
MP4 files. The MP4 files are a bounded provenance exception to D-006; they
are not new experimental output or current lizard validation media.

Record commit, tree, original blob IDs, sizes and SHA-256 in
`third_party/RFT-SiM.snapshot.json`. Disable line-ending conversion for the
snapshot and verify its hashes during setup and canonical validation. Keep
first-party RFT integration outside the immutable snapshot.

Reason: the upstream URL currently returns `Repository not found`; ordinary
ZIP downloads never contained the old submodule contents, and recursive
clones/setup fail when the upstream is inaccessible. A locally preserved,
clean copy matches the pinned commit and passes Git object validation. The
upstream README grants MIT redistribution with the copyright/license notice
retained. Bundling this fixed tree makes public clones and ZIP downloads
self-contained without adding upstream Git history. No physics, mesh,
controller, environment pins or force conventions change.

Scope of evidence: the original crab examples are preserved, not newly
validated in `lizard_rft`. The verification record distinguishes fresh
GitHub source deployment in the existing environment from a new-environment
installation. See `docs/DEPLOYMENT_FIX_2026-10-08.md`.

## D-014 — invalid historical locomotion is visual evidence only

Date: 2026-07-27

Preserve the interrupted historical `legacy_sand.mp4` recording, its matching
H.264 SPS/PPS headers, a valid-container recovery, and an explicitly labelled
zoomed presentation. Recovery may decode complete historical frames and
discard an incomplete trailing frame. It must not rerun the rejected mesh,
infer missing motion, or attach force/performance claims to the video.

Reason: the recording uniquely shows the full moving robot with the former
uneven RFT force-site pattern. It is valuable root-cause evidence, but the
underlying non-watertight/self-intersecting mesh and unknown historical
integration state make it invalid as a physics or locomotion baseline.

## D-013 — master video is 3×3 views plus three row panels

Date: 2026-07-27

The master video contains three scenario rows. Its first three columns are
cropped pure Top, Side, and 45-degree camera frames. Its fourth column contains
one analysis dashboard per scenario, taken from the synchronized side-view
video. The compositor reads the nine generated MP4 files and never resimulates.

Reason: retaining the dashboard inside every 3×3 cell would repeat nine small
panels and make the robot views unreadable. One panel per row preserves all
requested COM/contact/penetration information while keeping comparisons clear.

## D-012 — reporting compares identical physical replays

Date: 2026-07-27

Simulate the rigid scenario once and the RFT scenario once. Render all camera
views from saved states. Render RFT sites hidden and visible from the same
saved RFT state sequence.

Reason: camera choice and diagnostic-site visibility are presentation
variables. Re-simulating each view would introduce avoidable numerical or
configuration differences and weaken visual comparisons.

## D-011 — component contact is a binary time series

Date: 2026-07-27

Report contact for the named whole components `Mid`, `Front`, `FR`, `FL`,
`Back`, `HR`, `HL`, and `Tail`. On rigid ground, a component is active if any
of its descendant geoms contacts the floor. In RFT sand, a component is active
if any of its triangles is active in the RFT calculation. Preserve raw counts
alongside the binary value.

Reason: the requested 0/1 diagram must show start/end timing at a stable,
human-readable component level. Counts retain diagnostic detail without
changing the meaning of the binary chart.

## D-010 — COM is mass-weighted across moving robot bodies

Date: 2026-07-27

Compute the displayed center of mass from MuJoCo body inertial positions
`data.xipos[1:]`, weighted by `model.body_mass[1:]`; exclude the world body.
Store the numeric trajectory in the run analysis arrays.

Reason: an average of geom or site positions would depend on mesh
discretization and would not be the robot's physical COM.

## D-001 — one MuJoCo environment, IsaacLab isolated

Date: 2026-07-27

Use `lizard_rft` for both the rigid-floor and RFT MuJoCo projects. It pins
MuJoCo 3.9.0, NumPy 1.26.4, and Open3D 0.19.0. `isaaclab_50` remains isolated
and is never modified by this project.

Reason: the RFT stack is a superset of the original MuJoCo runtime, while
IsaacLab has a more fragile and unrelated dependency graph.

## D-002 — sand surface and emergency floor are separate

Date: 2026-07-27

The RFT `sand_height` and non-colliding sand visualization are at z = 0. The
rigid contact floor is at z = -0.25 m and serves only as a numerical safety
catch.

Reason: a rigid floor at the sand surface prevented penetration and therefore
prevented the RFT model from becoming physically active.

## D-003 — explicit reaction-force sign

Date: 2026-07-27

`rft_3D_body_full_mat` retains the upstream body-on-sand convention.
`lizard_sand.py` negates that result before applying it to MuJoCo.

Reason: this preserves comparability with the upstream equations while making
the equal-and-opposite sand-on-body force explicit at the integration boundary.

## D-004 — MuJoCo rotation matrix is authoritative

Date: 2026-07-27

Runtime RFT transformations use `data.xmat`, the world-from-body matrix.
Euler angles remain only as a tested compatibility path.

Reason: the former roll/pitch/yaw versus yaw/pitch/roll mismatch corrupted
triangle positions, normals, and force directions.

## D-005 — upstream RFT-SiM is a pinned dependency

Date: 2026-07-27

Historical decision: the submodule distribution was superseded by D-015 on
2026-10-08. The upstream version and first-party integration boundary remain.

Keep upstream RFT-SiM as a Git submodule under `third_party/`, pinned to
`303283fae075cae4101ee3af102a36a4a5775998`. Keep local integration code in
this repository rather than modifying the upstream checkout.

Reason: a submodule records exact provenance without vendoring duplicate Git
history or blurring upstream and local behavior.

## D-006 — raw runs stay out of Git; curated evidence releases are bounded

Date: 2026-07-27

Keep new videos, optimizer databases, NPZ arrays, CSV tables, and raw runs
under ignored `outputs/`. Track compact regression summaries/configurations
and SHA-256 hashes under `docs/regressions/`.

The deliberate exceptions are explicitly reviewed, bounded evidence sets
under `docs/media/`:

- `video_matrix_production_6s/`: ten canonical locomotion MP4 files plus a
  preview, representative frame, and hashes;
- `failed_mesh_diagnostics/`: three geometry-only rejected/source comparison
  MP4 files plus a preview, contact sheet, exact audit manifest, and hashes.
- `legacy_incorrect_rft_locomotion/`: one recovered historical recording, one
  labelled zoomed copy, a contact sheet, and exact recovery/hashes. It is
  failure evidence only and carries no valid force or gait claim.

Adding or replacing a set requires a clean source commit, verified generator
manifest, tests, documentation, and an explicit decision. Rejected meshes are
never promoted into physics merely to produce a video.

Reason: raw experiments grow without bound and obscure source changes, but a
new user must be able to see the canonical behavior immediately after cloning.
Small, purpose-specific releases balance direct inspection with repository
size and traceability while raw experiments remain reproducible and ignored.

## D-007 — RFT contact geometry is one external envelope

Date: 2026-07-27

Do not triangulate or decimate the raw assembly-export STLs directly for RFT.
Use the tracked, manually unified Fusion external envelope as reconstruction
input. The active RFT surface for each body must be one closed component with
positive signed volume, consistent outward winding, zero boundary or
non-manifold edges, and zero self-intersecting triangle pairs.

Reason: seven raw CAD exports contain 13 overlapping subassemblies and
thousands of intersections, including internal hardware faces that are not
physical sand-contact surfaces. Decimation preserves or merges those errors;
it cannot infer the intended exterior. The Fusion source is materially safer,
but authoritative CAD review is still required to confirm that its chosen
envelope is physically correct.

## D-008 — candidate build and active promotion are separate

Date: 2026-07-27

`scripts/build_rft_mesh_candidates.py` may write only under ignored
`outputs/`. It uses the tracked recipe, deterministic sampling, single-thread
Screened Poisson reconstruction, isotropic remeshing, and hard geometry gates.
Only `scripts/promote_rft_mesh_candidate.py` may promote a completed build
after checking all body results, the recipe hash, and every candidate hash.

Reason: mesh reconstruction involves parameter choices and can fail on one
body even when the other seven are valid. Separating build from promotion
prevents partial or failed experiments from silently replacing the runtime
model. Single-thread Poisson is required because multi-thread reductions were
observed to produce different hashes and marginal self-intersections.

## D-009 — force-site density balances geometry and XML cost

Date: 2026-07-27

Use the per-body edge lengths in `configs/rft_mesh_recipe.json`, not a single
triangle-count target. The accepted model has 13,916 force sites. Topology and
zero self-intersection are absolute gates; distribution thresholds are
bounded engineering criteria recorded in the recipe.

Reason: a uniform 3.75 mm prototype produced exceptionally even 30,020-point
surfaces but made MuJoCo XML compilation take 99.53 s locally. The accepted
per-body recipe keeps difficult geometry finer and simpler bodies coarser,
loads in 21.52 s, and remains close to the former 12,097-site runtime size.
Triangle area weighting makes unequal per-body triangle counts physically
valid; identical triangle counts are an upstream implementation limitation,
not a requirement of this vectorized integration.
