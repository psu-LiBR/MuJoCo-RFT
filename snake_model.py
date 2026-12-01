"""Build a MuJoCo BladeSnake model directly from the Isaac Sim USDA exports.

Each ``BladeSnake/<N>mm Assembly`` folder holds one ``robot.usda`` file plus
glTF meshes with embedded buffers. This module reads only the subset of USD
needed for rigid-body dynamics, without requiring the ``pxr`` package:

* link world transforms, masses, centres of mass and principal inertia;
* revolute joints (anchor, axis and limits) and fixed joints;
* drive parameters (stiffness, damping and torque limit);
* each link's glTF triangle mesh (in metres, already in the link frame).

The model it builds follows the project invariants: +X forward (the snake
head is at +X), +Z up, an RFT ``sand_height`` site at z = 0 and an emergency
rigid floor at z = -0.25 m. Every revolute joint is re-expressed about +Z,
so a positive angle bends the tail-side body toward +Y (decision D-017).
"""

from __future__ import annotations

import base64
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parent
SNAKE_DIR = ROOT / "BladeSnake"
SNAKE_LENGTHS_MM = (20, 40, 60, 80, 100, 120)
JOINTS = ("joint1", "joint2", "joint3", "joint4", "joint5")  # head -> tail

SAND_Z = 0.0
FLOOR_Z = -0.25
FORCE_SITE_GROUP = 5
START_CLEARANCE_M = 0.002  # lowest vertex starts this far above the sand


# --------------------------------------------------------------------------
# USDA parsing
# --------------------------------------------------------------------------

_NUM = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"


@dataclass
class UsdLink:
    name: str
    mass: float
    com: np.ndarray            # link frame [m]
    diag_inertia: np.ndarray   # principal moments [kg m^2]
    principal_quat: np.ndarray  # w, x, y, z (link frame -> principal frame)
    world_rot: np.ndarray      # world-from-link rotation, 3x3
    world_pos: np.ndarray      # link origin in world [m]
    mesh_file: Path


@dataclass
class UsdJoint:
    name: str
    kind: str                  # "revolute" or "fixed"
    body0: str
    body1: str
    local_pos0: np.ndarray
    local_pos1: np.ndarray
    local_rot0: np.ndarray     # w, x, y, z
    local_rot1: np.ndarray
    axis: str = "Z"
    lower_deg: float = -180.0
    upper_deg: float = 180.0
    stiffness: float = 0.0
    damping: float = 0.0
    max_force: float = 0.0
    max_velocity_deg: float = 0.0


@dataclass
class UsdRobot:
    path: Path
    display_name: str
    links: dict = field(default_factory=dict)
    joints: dict = field(default_factory=dict)


def _vec(block, attr):
    # Match to end of line so nested tuples such as matrix4d are captured.
    match = re.search(
        rf"{re.escape(attr)}\s*=\s*\((.*)\)\s*$", block, re.M
    )
    if match is None:
        raise ValueError(f"USDA attribute not found: {attr}")
    return np.asarray([float(x) for x in re.findall(_NUM, match.group(1))])


def _scalar(block, attr, default=None):
    match = re.search(rf"{re.escape(attr)}\s*=\s*({_NUM})", block)
    if match is None:
        if default is None:
            raise ValueError(f"USDA attribute not found: {attr}")
        return default
    return float(match.group(1))


def _rel(block, attr):
    match = re.search(rf"{re.escape(attr)}\s*=\s*<([^>]*)>", block)
    if match is None:
        raise ValueError(f"USDA relationship not found: {attr}")
    return match.group(1).rsplit("/", 1)[-1]


def _orthonormalize(rot):
    u, _, vt = np.linalg.svd(rot)
    out = u @ vt
    if np.linalg.det(out) < 0:
        raise ValueError("USD link transform contains a reflection")
    return out


def _blocks(text, pattern):
    """Yield (name, header_match, body) for each ``def`` matching pattern.

    The body extends to the next ``def`` keyword, which contains every
    attribute of a joint and every physics attribute of a link.
    """
    defs = list(re.finditer(r"^\s*def\s+(\w+)\s+\"([^\"]+)\"", text, re.M))
    for index, match in enumerate(defs):
        if not re.fullmatch(pattern, match.group(1)):
            continue
        end = defs[index + 1].start() if index + 1 < len(defs) else len(text)
        yield match.group(2), match, text[match.end():end]


def parse_usda(path):
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    name_match = re.search(r'def Xform "robot"[^)]*displayName = "([^"]*)"', text, re.S)
    robot = UsdRobot(path=path, display_name=name_match.group(1) if name_match else path.parent.name)

    defs = list(re.finditer(r"^\s*def\s+(\w+)\s+\"([^\"]+)\"", text, re.M))
    for index, match in enumerate(defs):
        kind, name = match.group(1), match.group(2)
        if kind != "Xform" or "PhysicsRigidBodyAPI" not in text[match.end():match.end() + 200]:
            continue
        end = defs[index + 1].start() if index + 1 < len(defs) else len(text)
        block = text[match.end():end]
        matrix = _vec(block, "matrix4d xformOp:transform").reshape(4, 4)
        # USD stores row vectors: p_world = p_local @ M.
        world_rot = _orthonormalize(matrix[:3, :3].T)
        mesh_match = re.search(r"@\./(meshes/[^@]+\.gltf)@", text[match.end():])
        if mesh_match is None:
            raise ValueError(f"{path}: link {name} has no glTF mesh reference")
        quat = _vec(block, "quatf physics:principalAxes")
        robot.links[name] = UsdLink(
            name=name,
            mass=_scalar(block, "float physics:mass"),
            com=_vec(block, "point3f physics:centerOfMass"),
            diag_inertia=_vec(block, "float3 physics:diagonalInertia"),
            principal_quat=quat / np.linalg.norm(quat),
            world_rot=world_rot,
            world_pos=matrix[3, :3].copy(),
            mesh_file=path.parent / mesh_match.group(1),
        )

    for name, match, block in _blocks(text, r"Physics(Revolute|Fixed)Joint"):
        kind = "revolute" if "Revolute" in match.group(1) else "fixed"
        joint = UsdJoint(
            name=name,
            kind=kind,
            body0=_rel(block, "rel physics:body0"),
            body1=_rel(block, "rel physics:body1"),
            local_pos0=_vec(block, "point3f physics:localPos0"),
            local_pos1=_vec(block, "point3f physics:localPos1"),
            local_rot0=_vec(block, "quatf physics:localRot0"),
            local_rot1=_vec(block, "quatf physics:localRot1"),
        )
        if kind == "revolute":
            axis = re.search(r'physics:axis\s*=\s*"(\w)"', block)
            joint.axis = axis.group(1) if axis else "X"
            joint.lower_deg = _scalar(block, "float physics:lowerLimit")
            joint.upper_deg = _scalar(block, "float physics:upperLimit")
            joint.stiffness = _scalar(block, "drive:angular:physics:stiffness", 0.0)
            joint.damping = _scalar(block, "drive:angular:physics:damping", 0.0)
            joint.max_force = _scalar(block, "drive:angular:physics:maxForce", 0.0)
            joint.max_velocity_deg = _scalar(block, "physxJoint:maxJointVelocity", 0.0)
        robot.joints[name] = joint

    if not robot.links or not robot.joints:
        raise ValueError(f"{path}: no USD physics links/joints found")
    return robot


# --------------------------------------------------------------------------
# glTF meshes
# --------------------------------------------------------------------------

_GLTF_DTYPES = {5121: np.uint8, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
_GLTF_WIDTH = {"SCALAR": 1, "VEC3": 3}


def load_gltf_mesh(path):
    """Return (vertices [m], triangles) of a single-primitive glTF mesh."""
    gltf = json.loads(Path(path).read_text(encoding="utf-8"))
    buffers = []
    for buffer in gltf["buffers"]:
        uri = buffer["uri"]
        if not uri.startswith("data:"):
            buffers.append((Path(path).parent / uri).read_bytes())
        else:
            buffers.append(base64.b64decode(uri.split(",", 1)[1]))

    def accessor(index):
        acc = gltf["accessors"][index]
        view = gltf["bufferViews"][acc["bufferView"]]
        width = _GLTF_WIDTH[acc["type"]]
        values = np.frombuffer(
            buffers[view["buffer"]],
            dtype=_GLTF_DTYPES[acc["componentType"]],
            count=acc["count"] * width,
            offset=view.get("byteOffset", 0) + acc.get("byteOffset", 0),
        )
        return values.reshape(-1, width) if width > 1 else values

    for node in gltf.get("nodes", []):
        if any(key in node for key in ("matrix", "translation", "rotation", "scale")):
            raise ValueError(f"{path}: node transforms are not supported")
    vertices, triangles = [], []
    offset = 0
    for mesh in gltf["meshes"]:
        for primitive in mesh["primitives"]:
            if primitive.get("mode", 4) != 4:
                raise ValueError(f"{path}: only triangle primitives are supported")
            v = accessor(primitive["attributes"]["POSITION"]).astype(float)
            f = accessor(primitive["indices"]).astype(np.int64).reshape(-1, 3)
            vertices.append(v)
            triangles.append(f + offset)
            offset += len(v)
    return np.vstack(vertices), np.vstack(triangles)


# --------------------------------------------------------------------------
# Kinematic tree
# --------------------------------------------------------------------------


def _quat_to_mat(quat):
    mat = np.zeros(9)
    mujoco.mju_quat2Mat(mat, np.asarray(quat, dtype=float))
    return mat.reshape(3, 3)


def _mat_to_quat(mat):
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, np.asarray(mat, dtype=float).reshape(9))
    return quat


def assembly_path(length_mm):
    if int(length_mm) not in SNAKE_LENGTHS_MM:
        raise ValueError(
            f"BladeSnake length must be one of {SNAKE_LENGTHS_MM} mm, got {length_mm}"
        )
    return SNAKE_DIR / f"{int(length_mm)}mm Assembly" / "robot.usda"


def kinematic_tree(robot, root="link1"):
    """Return [(body, parent, joint)] in breadth-first order from ``root``."""
    if root not in robot.links:
        raise ValueError(f"root link {root} not in USD robot")
    order = [(root, None, None)]
    placed = {root}
    pending = dict(robot.joints)
    while pending:
        progressed = False
        for name, joint in list(pending.items()):
            if joint.body0 in placed and joint.body1 not in placed:
                parent, child = joint.body0, joint.body1
            elif joint.body1 in placed and joint.body0 not in placed:
                parent, child = joint.body1, joint.body0
            elif joint.body0 in placed and joint.body1 in placed:
                raise ValueError(f"USD joint {name} closes a kinematic loop")
            else:
                continue
            order.append((child, parent, joint))
            placed.add(child)
            del pending[name]
            progressed = True
        if not progressed:
            raise ValueError(f"USD joints not connected to {root}: {sorted(pending)}")
    missing = set(robot.links) - placed
    if missing:
        raise ValueError(f"USD links not connected to {root}: {sorted(missing)}")
    return order


def hinge_world_axis(robot, joint):
    """World axis of a revolute joint at the USD rest pose."""
    link = robot.links[joint.body0]
    frame = link.world_rot @ _quat_to_mat(joint.local_rot0)
    return frame[:, "XYZ".index(joint.axis)]


def joint_anchor_world(robot, joint):
    link = robot.links[joint.body0]
    return link.world_rot @ joint.local_pos0 + link.world_pos


def rigid_segments(robot, tree=None):
    """Group bodies welded by fixed joints: {rft_body: [member bodies]}.

    The RFT body of each segment is its link (``link1`` ... ``link6``); the
    servo fastened to it is a member, so its exposed surface takes part in
    the segment's single external envelope.
    """
    tree = tree or kinematic_tree(robot)
    owner = {}
    for name, parent, joint in tree:
        if parent is not None and joint.kind == "fixed":
            owner[name] = owner[parent]
        else:
            owner[name] = name
    segments = {}
    for name, _, _ in tree:
        segments.setdefault(owner[name], []).append(name)
    # Name each segment after its link so the RFT body is a link.
    renamed = {}
    for members in segments.values():
        links = [m for m in members if m.startswith("link")]
        if len(links) != 1:
            raise ValueError(f"segment {members} must contain exactly one link")
        renamed[links[0]] = members
    return renamed


# --------------------------------------------------------------------------
# RFT envelope (D-017)
# --------------------------------------------------------------------------

RFT_EDGE_M = 0.004               # isotropic target edge of the RFT surface
RFT_POISSON_CELL_M = 0.00075     # Poisson octree cell; depth follows size
RFT_SAMPLE_SPACING_M = 0.0008
# Samples closer than this to another welded part are a mating seam or a
# sub-edge gap (e.g. servo housing to bracket), not sand-contact surface.
RFT_CONTACT_TOLERANCE_M = 0.002
RFT_SEED = 20261201
RFT_MAX_SURFACE_P95_M = 0.002    # exterior samples -> envelope distance


def _o3d_mesh(vertices, triangles):
    import open3d as o3d

    mesh = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(np.asarray(vertices, dtype=float)),
        o3d.utility.Vector3iVector(np.asarray(triangles, dtype=np.int32)),
    )
    mesh.remove_duplicated_vertices()
    mesh.remove_degenerate_triangles()
    mesh.remove_unreferenced_vertices()
    mesh.compute_triangle_normals()
    return mesh


def signed_volume(vertices, triangles):
    p = np.asarray(vertices)[np.asarray(triangles)]
    return float(np.einsum("ij,ij->i", p[:, 0], np.cross(p[:, 1], p[:, 2])).sum() / 6.0)


def box_mesh(lower, upper):
    """Closed, outward-wound box between two corners."""
    x0, y0, z0 = lower
    x1, y1, z1 = upper
    vertices = np.array([
        [x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
        [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1],
    ])
    triangles = np.array([
        [0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7],
        [0, 1, 5], [0, 5, 4], [2, 3, 7], [2, 7, 6],
        [1, 2, 6], [1, 6, 5], [3, 0, 4], [3, 4, 7],
    ])
    return vertices, triangles


def rft_source_mesh(link):
    """Mesh used as RFT envelope input for one USD link, in its own frame.

    Servo CAD (connectors, ribs, screw bosses) folds under isotropic
    remeshing, so each servo is represented by its axis-aligned bounding
    box in its own frame; the XL430 housing is essentially that box.
    Bracket links use their own CAD surface.
    """
    vertices, triangles = load_gltf_mesh(link.mesh_file)
    if link.name.startswith("servo"):
        return box_mesh(vertices.min(axis=0), vertices.max(axis=0))
    return vertices, triangles


def exterior_samples(parts, seed=RFT_SEED):
    """Sample points/normals on the exposed exterior of welded parts.

    ``parts`` is a list of (vertices, triangles) already in one frame.
    Samples inside, or within the contact tolerance of, another part are
    internal mating surfaces and are discarded.
    """
    import open3d as o3d

    meshes = [_o3d_mesh(v, f) for v, f in parts]
    scenes = []
    for mesh in meshes:
        scene = o3d.t.geometry.RaycastingScene()
        scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
        scenes.append((scene, mesh.is_watertight()))

    points, normals = [], []
    for index, mesh in enumerate(meshes):
        o3d.utility.random.seed(seed + index)
        count = max(2000, int(mesh.get_surface_area() / RFT_SAMPLE_SPACING_M**2))
        cloud = mesh.sample_points_uniformly(
            number_of_points=count, use_triangle_normal=True
        )
        p = np.asarray(cloud.points)
        n = np.asarray(cloud.normals)
        keep = np.ones(len(p), dtype=bool)
        query = o3d.core.Tensor(p.astype(np.float32))
        for other, (scene, watertight) in enumerate(scenes):
            if other == index:
                continue
            keep &= scene.compute_distance(query).numpy() >= RFT_CONTACT_TOLERANCE_M
            if watertight:
                keep &= scene.compute_occupancy(query).numpy() < 0.5
        points.append(p[keep])
        normals.append(n[keep])
    return np.vstack(points), np.vstack(normals)


def mesh_quality(vertices, triangles, reference_points=None):
    """Topology and distribution metrics used as RFT surface gates."""
    import open3d as o3d

    mesh = _o3d_mesh(vertices, triangles)
    _, counts, _ = mesh.cluster_connected_triangles()
    tri = np.asarray(vertices)[np.asarray(triangles)]
    areas = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1) / 2
    metrics = {
        "triangles": int(len(triangles)),
        "area_m2": float(areas.sum()),
        "watertight": bool(mesh.is_watertight()),
        "edge_manifold": bool(mesh.is_edge_manifold(allow_boundary_edges=False)),
        "vertex_manifold": bool(mesh.is_vertex_manifold()),
        "orientable": bool(mesh.is_orientable()),
        "connected_components": int(len(counts)),
        "self_intersecting_triangle_pairs": int(len(mesh.get_self_intersecting_triangles())),
        "signed_volume_m3": signed_volume(vertices, triangles),
        "area_p95_p05": float(np.percentile(areas, 95) / np.percentile(areas, 5)),
    }
    if reference_points is not None:
        scene = o3d.t.geometry.RaycastingScene()
        scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
        distance = scene.compute_distance(
            o3d.core.Tensor(np.asarray(reference_points, dtype=np.float32))
        ).numpy()
        metrics["exterior_to_envelope_p95_m"] = float(np.percentile(distance, 95))
        metrics["exterior_to_envelope_max_m"] = float(np.max(distance))
    return metrics


def gate_failures(metrics):
    failures = [
        key for key in ("watertight", "edge_manifold", "vertex_manifold", "orientable")
        if not metrics[key]
    ]
    if metrics["connected_components"] != 1:
        failures.append(f"connected_components={metrics['connected_components']}")
    if metrics["self_intersecting_triangle_pairs"]:
        failures.append(f"self_intersections={metrics['self_intersecting_triangle_pairs']}")
    if metrics["signed_volume_m3"] <= 0:
        failures.append("non-positive volume")
    p95 = metrics.get("exterior_to_envelope_p95_m", 0.0)
    if p95 > RFT_MAX_SURFACE_P95_M:
        failures.append(f"exterior_to_envelope_p95_m={p95:.5f}")
    return failures


# Deterministic fallback ladder: (Poisson cell [m], remesh iterations,
# feature angle [deg]). The first variant that passes every gate is used.
RFT_VARIANTS = (
    (0.00075, 20, 180.0),
    (0.001, 20, 180.0),
    (0.0006, 20, 180.0),
    (0.00075, 10, 120.0),
    (0.001, 10, 120.0),
    (0.0005, 10, 120.0),
    (0.00125, 20, 180.0),
)


def build_rft_envelope(parts, edge_m=RFT_EDGE_M, seed=RFT_SEED):
    """Return (vertices, triangles, metrics) for one closed RFT envelope.

    Tries ``RFT_VARIANTS`` in order and returns the first gated result; the
    metrics record the chosen variant and every earlier failure.
    """
    points, normals = exterior_samples(parts, seed=seed)
    attempts = []
    for index, (cell, iterations, feature_deg) in enumerate(RFT_VARIANTS):
        vertices, faces, metrics = _reconstruct_envelope(
            points, normals, edge_m, cell, iterations, feature_deg
        )
        metrics["variant"] = index
        if not metrics["failures"]:
            metrics["rejected_variants"] = attempts
            return vertices, faces, metrics
        attempts.append({"variant": index, "failures": metrics["failures"]})
    metrics["rejected_variants"] = attempts
    return vertices, faces, metrics


def _reconstruct_envelope(points, normals, edge_m, cell, iterations, feature_deg):
    """Screened Poisson -> largest component -> isotropic remesh -> orient."""
    import pymeshlab

    extent = float(np.ptp(points, axis=0).max())
    depth = int(np.clip(np.ceil(np.log2(1.1 * extent / cell)), 6, 10))
    mesh_set = pymeshlab.MeshSet()
    mesh_set.add_mesh(pymeshlab.Mesh(vertex_matrix=points, v_normals_matrix=normals))
    mesh_set.generate_surface_reconstruction_screened_poisson(
        depth=depth, fulldepth=5, scale=1.1, samplespernode=1.5, pointweight=4.0,
        iters=8, confidence=False, preclean=True, threads=1,
    )
    mesh_set.meshing_remove_connected_component_by_diameter(
        mincomponentdiag=pymeshlab.PercentageValue(50), removeunref=True
    )
    mesh_set.meshing_isotropic_explicit_remeshing(
        iterations=iterations, adaptive=False, selectedonly=False,
        targetlen=pymeshlab.PureValue(edge_m), featuredeg=feature_deg, checksurfdist=True,
        maxsurfdist=pymeshlab.PureValue(0.25 * edge_m), splitflag=True,
        collapseflag=True, swapflag=True, smoothflag=True, reprojectflag=True,
    )
    current = mesh_set.current_mesh()
    mesh = _o3d_mesh(current.vertex_matrix(), current.face_matrix())
    if not mesh.orient_triangles():
        raise ValueError("RFT envelope cannot be oriented consistently")
    vertices = np.asarray(mesh.vertices).copy()
    faces = np.asarray(mesh.triangles).astype(np.int64).copy()
    if signed_volume(vertices, faces) < 0:
        faces[:, [1, 2]] = faces[:, [2, 1]]

    metrics = mesh_quality(vertices, faces, reference_points=points)
    metrics.update(
        poisson_cell_m=float(cell), poisson_depth=depth, target_edge_m=float(edge_m),
        remesh_iterations=int(iterations), feature_angle_deg=float(feature_deg),
    )
    metrics["failures"] = gate_failures(metrics)
    return vertices, faces, metrics


def build_rft_meshes(length_mm=20, edge_m=RFT_EDGE_M, seed=RFT_SEED):
    """Return ({link: (vertices, triangles)}, {link: metrics}) in link frames.

    Raises if any segment envelope fails its topology/deviation gates.
    """
    robot = parse_usda(assembly_path(length_mm))
    meshes, report = {}, {}
    for link_name, members in rigid_segments(robot).items():
        link = robot.links[link_name]
        parts = []
        for member in members:
            other = robot.links[member]
            v, f = rft_source_mesh(other)
            # member frame -> world -> segment (link) frame
            world = v @ other.world_rot.T + other.world_pos
            parts.append(((world - link.world_pos) @ link.world_rot, f))
        vertices, faces, metrics = build_rft_envelope(parts, edge_m, seed)
        metrics["members"] = list(members)
        if metrics["failures"]:
            raise ValueError(f"{link_name} RFT envelope failed gates: {metrics['failures']}")
        meshes[link_name] = (vertices, faces)
        report[link_name] = metrics
    return meshes, report


RFT_CACHE_DIR = ROOT / "outputs" / "snake_rft_cache"


def rft_cache_key(length_mm, edge_m=RFT_EDGE_M, seed=RFT_SEED):
    """SHA-256 over every input that determines the RFT envelopes."""
    import hashlib
    from importlib.metadata import version

    robot = parse_usda(assembly_path(length_mm))
    digest = hashlib.sha256()
    for path in [robot.path, Path(__file__)] + sorted(
        {link.mesh_file for link in robot.links.values()}
    ):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    digest.update(
        json.dumps(
            {
                "edge_m": float(edge_m),
                "seed": int(seed),
                # pymeshlab has no __version__; read installed metadata.
                "open3d": version("open3d"),
                "pymeshlab": version("pymeshlab"),
                "mujoco": mujoco.__version__,
                "numpy": np.__version__,
            },
            sort_keys=True,
        ).encode()
    )
    return digest.hexdigest()


def load_or_build_rft_meshes(
    length_mm=20, edge_m=RFT_EDGE_M, seed=RFT_SEED, cache_dir=RFT_CACHE_DIR, rebuild=False
):
    """Return (meshes, report, cache_path, cache_hit).

    Envelopes are deterministic, so a content-hashed copy under the ignored
    ``outputs/`` tree is reused when every input is byte-identical. The
    cache is never source: deleting it, or passing ``rebuild=True``, simply
    regenerates the same envelopes.
    """
    key = rft_cache_key(length_mm, edge_m, seed)
    path = Path(cache_dir) / f"bladesnake_{int(length_mm)}mm_{key[:16]}.npz"
    if path.is_file() and not rebuild:
        with np.load(path, allow_pickle=False) as stored:
            if str(stored["key"]) == key:
                report = json.loads(str(stored["report"]))
                meshes = {
                    name: (stored[f"{name}_vertices"], stored[f"{name}_triangles"])
                    for name in report
                }
                return meshes, report, path, True
    meshes, report = build_rft_meshes(length_mm, edge_m, seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {"key": np.asarray(key), "report": np.asarray(json.dumps(report))}
    for name, (vertices, triangles) in meshes.items():
        arrays[f"{name}_vertices"] = vertices
        arrays[f"{name}_triangles"] = triangles
    temporary = path.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, **arrays)
    temporary.replace(path)
    return meshes, report, path, False


# --------------------------------------------------------------------------
# MuJoCo model
# --------------------------------------------------------------------------


@dataclass
class SnakeModelInfo:
    length_mm: int
    usda_path: Path
    bodies: list               # every rigid body in tree order (head first)
    joints: list               # revolute joints, head -> tail
    usd_axis_sign: dict        # joint -> sign of the USD axis along world +Z
    rft_triangles: dict        # body -> triangle count
    body_length_m: float
    total_mass_kg: float
    root_offset_m: np.ndarray  # translation applied to the USD assembly


def rest_world_vertices(robot, name):
    link = robot.links[name]
    vertices, _ = load_gltf_mesh(link.mesh_file)
    return vertices @ link.world_rot.T + link.world_pos


def build_snake_spec(length_mm=20, rft_meshes=None):
    """Return (MjSpec, SnakeModelInfo) for one BladeSnake assembly.

    ``rft_meshes`` maps body name -> (vertices, triangles) in that body's
    frame. Every triangle receives one sequential force site named
    ``force_<body>_site_<i>`` in visual group 5.
    """
    rft_meshes = rft_meshes or {}
    usda = assembly_path(length_mm)
    robot = parse_usda(usda)
    tree = kinematic_tree(robot)
    bodies = [name for name, _, _ in tree]

    unknown = set(rft_meshes) - set(bodies)
    if unknown:
        raise ValueError(f"RFT meshes for unknown bodies: {sorted(unknown)}")

    # Rest-pose placement: centre of mass at x = y = 0 and the lowest
    # vertex START_CLEARANCE_M above the sand surface.
    masses = np.array([robot.links[n].mass for n in bodies])
    coms = np.array([
        robot.links[n].world_rot @ robot.links[n].com + robot.links[n].world_pos
        for n in bodies
    ])
    com = masses @ coms / masses.sum()
    all_vertices = np.vstack([rest_world_vertices(robot, n) for n in bodies])
    offset = np.array(
        [-com[0], -com[1], SAND_Z + START_CLEARANCE_M - all_vertices[:, 2].min()]
    )
    body_length = float(np.ptp(all_vertices[:, 0]))

    spec = mujoco.MjSpec()
    spec.modelname = f"bladesnake_{int(length_mm)}mm_sand"
    spec.compiler.degree = False
    spec.compiler.inertiafromgeom = mujoco.mjtInertiaFromGeom.mjINERTIAFROMGEOM_FALSE
    spec.option.timestep = 5e-4
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.gravity = [0.0, 0.0, -9.81]
    spec.visual.headlight.ambient = [0.4, 0.4, 0.4]
    spec.visual.headlight.diffuse = [0.6, 0.6, 0.6]
    spec.visual.map.znear = 0.001
    spec.visual.quality.shadowsize = 4096
    spec.visual.global_.offwidth = 1280
    spec.visual.global_.offheight = 720

    spec.add_texture(
        name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
        rgb1=[0.6, 0.75, 0.9], rgb2=[0.9, 0.95, 1.0], width=256, height=256,
    )
    spec.add_material(name="link_mat", rgba=[0.792, 0.820, 0.933, 1.0])
    spec.add_material(name="servo_mat", rgba=[0.25, 0.25, 0.28, 1.0])

    world = spec.worldbody
    world.add_light(
        type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL, pos=[0.5, -0.5, 1.5],
        dir=[-0.3, 0.3, -1.0], castshadow=True,
    )
    world.add_geom(
        name="sand_visual", type=mujoco.mjtGeom.mjGEOM_PLANE, pos=[0, 0, SAND_Z],
        size=[5, 5, 0.05], rgba=[0.68, 0.6, 0.49, 0.35], contype=0, conaffinity=0,
    )
    # Emergency floor only; robot geoms collide with it but not each other.
    world.add_geom(
        name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, pos=[0, 0, FLOOR_Z],
        size=[5, 5, 0.05], rgba=[0.35, 0.3, 0.25, 1.0], friction=[1.0, 0.005, 0.0001],
        contype=0, conaffinity=1,
    )
    half = max(0.7, body_length)
    world.add_site(
        name="sand_height", type=mujoco.mjtGeom.mjGEOM_BOX, pos=[0, 0, SAND_Z],
        size=[half, half, 0.0001], rgba=[0.68, 0.6, 0.49, 0.25],
    )
    scale = max(body_length, 0.25)
    for name, pos, xyaxes in (
        ("track_side", [0.0, -1.2 * scale, 0.65 * scale], [1, 0, 0, 0, 0.5, 0.9]),
        ("track_top", [0.0, 0.0, 1.4 * scale], [1, 0, 0, 0, 1, 0]),
        ("diag", [0.8 * scale, -0.8 * scale, 0.7 * scale], [0.7, 0.7, 0, -0.3, 0.3, 0.9]),
    ):
        world.add_camera(
            name=name, mode=mujoco.mjtCamLight.mjCAMLIGHT_TRACKCOM, pos=pos,
            xyaxes=xyaxes,
        )

    spec_bodies = {}
    axis_sign = {}
    joints = []
    for name, parent, joint in tree:
        link = robot.links[name]
        if parent is None:
            body = world.add_body(
                name=name, pos=link.world_pos + offset, quat=_mat_to_quat(link.world_rot)
            )
            body.add_freejoint(name="root")
        else:
            plink = robot.links[parent]
            body = spec_bodies[parent].add_body(
                name=name,
                pos=plink.world_rot.T @ (link.world_pos - plink.world_pos),
                quat=_mat_to_quat(plink.world_rot.T @ link.world_rot),
            )
        spec_bodies[name] = body
        body.mass = link.mass
        body.ipos = link.com
        body.iquat = link.principal_quat
        body.inertia = link.diag_inertia
        body.explicitinertial = True

        if joint is not None and joint.kind == "revolute":
            world_axis = hinge_world_axis(robot, joint)
            if abs(abs(world_axis[2]) - 1.0) > 1e-6:
                raise ValueError(
                    f"{joint.name}: expected a vertical (yaw) hinge, got {world_axis}"
                )
            lower, upper = np.deg2rad([joint.lower_deg, joint.upper_deg])
            # D-017: every hinge uses world +Z at rest, whatever the USD axis
            # sign. Symmetric USD limits are unchanged by that flip.
            if not np.isclose(lower, -upper):
                raise ValueError(f"{joint.name}: asymmetric USD limits are not supported")
            axis_sign[joint.name] = int(np.sign(world_axis[2]))
            anchor = joint_anchor_world(robot, joint)
            body.add_joint(
                name=joint.name,
                type=mujoco.mjtJoint.mjJNT_HINGE,
                pos=link.world_rot.T @ (anchor - link.world_pos),
                axis=link.world_rot.T @ np.array([0.0, 0.0, 1.0]),
                range=[lower, upper],
                limited=mujoco.mjtLimited.mjLIMITED_TRUE,
                # Same servo joint defaults as Lizard_Sand.xml; the USD
                # export carries no armature or joint friction.
                damping=0.005,
                armature=0.002,
                frictionloss=0.01,
            )
            joints.append(joint)

        vertices, triangles = load_gltf_mesh(link.mesh_file)
        mesh = spec.add_mesh(name=f"{name}_visual")
        mesh.uservert = vertices.astype(np.float32).ravel()
        mesh.userface = triangles.astype(np.int32).ravel()
        mesh.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_CONVEX
        body.add_geom(
            name=name, type=mujoco.mjtGeom.mjGEOM_MESH, meshname=mesh.name,
            material="servo_mat" if name.startswith("servo") else "link_mat",
            contype=1, conaffinity=0, friction=[1.0, 0.005, 0.0001], condim=3,
            solref=[0.002, 1.0], solimp=[0.9, 0.95, 0.001, 0.5, 2.0],
        )

    rft_counts = {}
    for name in bodies:
        if name not in rft_meshes:
            continue
        vertices, triangles = rft_meshes[name]
        centroids = np.asarray(vertices)[np.asarray(triangles)].mean(axis=1)
        for index, centroid in enumerate(centroids):
            spec_bodies[name].add_site(
                name=f"force_{name}_site_{index}", pos=centroid, size=[0.0015, 0, 0],
                type=mujoco.mjtGeom.mjGEOM_SPHERE, rgba=[1, 1, 1, 1],
                group=FORCE_SITE_GROUP,
            )
        rft_counts[name] = len(triangles)

    order = [j.name for j in joints]
    if tuple(order) != JOINTS:
        raise ValueError(f"unexpected revolute joint order {order}; expected {JOINTS}")

    for joint in joints:
        lower, upper = np.deg2rad([joint.lower_deg, joint.upper_deg])
        actuator = spec.add_actuator(
            name=joint.name,
            target=joint.name,
            trntype=mujoco.mjtTrn.mjTRN_JOINT,
            ctrlrange=[lower, upper],
            ctrllimited=mujoco.mjtLimited.mjLIMITED_TRUE,
            forcerange=[-joint.max_force, joint.max_force],
            forcelimited=mujoco.mjtLimited.mjLIMITED_TRUE,
        )
        # USD drive stiffness/damping are read as N m/rad and N m s/rad.
        actuator.set_to_position(kp=joint.stiffness, kv=joint.damping)

    qpos = np.zeros(7 + len(joints))
    qpos[:3] = robot.links[bodies[0]].world_pos + offset
    qpos[3:7] = _mat_to_quat(robot.links[bodies[0]].world_rot)
    spec.add_key(name="rest", qpos=qpos, ctrl=np.zeros(len(joints)))

    info = SnakeModelInfo(
        length_mm=int(length_mm),
        usda_path=usda,
        bodies=bodies,
        joints=order,
        usd_axis_sign=axis_sign,
        rft_triangles=rft_counts,
        body_length_m=body_length,
        total_mass_kg=float(masses.sum()),
        root_offset_m=offset,
    )
    return spec, info
