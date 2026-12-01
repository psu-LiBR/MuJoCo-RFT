#!/usr/bin/env python3
"""Run the BladeSnake on granular media using triangle-level 3D RFT.

The snake model is built at start-up from the Isaac Sim USDA export of the
selected size (``BladeSnake/<N>mm Assembly``; default 20 mm). A traveling-wave
controller with the lizard spine's phase-offset rule drives the five yaw
joints. Each rigid segment (bracket link plus fastened servo) carries one
closed RFT envelope; every envelope triangle below the sand surface is
evaluated by the RFT model, and the resulting forces act at that triangle's
own MuJoCo site. Headless runs save motion, penetration, force, power and
triangle-activation diagnostics.

Examples::

    python snake_sand.py --view
    python snake_sand.py --length 60 --duration 10
    python snake_sand.py --length 120 --video outputs/snake_120.mp4
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import mujoco
import numpy as np
import open3d as o3d
import yaml

from controllers import SnakeGaitController, apply_overrides, load_config
from lizard_sand import prepare_video_path, require_id
from sim_fxn_lib import body_from_mesh, initialize_sites_on_mesh, rft_3D_body_full_mat
from snake_model import (
    FORCE_SITE_GROUP,
    RFT_EDGE_M,
    SNAKE_LENGTHS_MM,
    build_snake_spec,
    load_or_build_rft_meshes,
)

ROOT = Path(__file__).resolve().parent

DEFAULT_LENGTH_MM = 20
RFTCOEFF = 3.75  # Quikrete play sand (Li et al.), as in lizard_sand.py
ALPHA = 0.5
RFT_BODIES = ["link1", "link2", "link3", "link4", "link5", "link6"]  # head -> tail


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="BladeSnake on sand (3D RFT-SiM)")
    parser.add_argument(
        "--length",
        type=int,
        default=DEFAULT_LENGTH_MM,
        choices=SNAKE_LENGTHS_MM,
        help="BladeSnake assembly size in mm (folder 'BladeSnake/<N>mm Assembly')",
    )
    parser.add_argument("--config", default=str(ROOT / "configs" / "snake_gait.yaml"))
    parser.add_argument("--duration", type=float, default=6.0)

    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--view", action="store_true", help="open the live MuJoCo viewer")
    mode.add_argument("--video", default=None, help="write an MP4 instead of opening a viewer")

    parser.add_argument("--camera", default="track_top")
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument(
        "--alpha",
        type=float,
        default=ALPHA,
        help="new-force weight for per-triangle exponential smoothing (0 < alpha <= 1)",
    )
    parser.add_argument(
        "--rft-coeff",
        type=float,
        default=RFTCOEFF,
        help="granular-material RFT coefficient (3.75 for Quikrete play sand)",
    )
    parser.add_argument(
        "--rft-edge-mm",
        type=float,
        default=RFT_EDGE_M * 1000,
        help="target triangle edge of the RFT envelopes [mm]",
    )
    parser.add_argument(
        "--rebuild-rft",
        action="store_true",
        help="rebuild the RFT envelopes instead of reusing the content-hashed cache",
    )
    parser.add_argument(
        "--show-force-sites",
        nargs="?",
        const="all",
        choices=["all", *RFT_BODIES],
        default=None,
        metavar="BODY",
        help="show one segment's force sites, or all sites if BODY is omitted",
    )
    parser.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="gait config override, e.g. --set spine.amplitude=0.5",
    )
    parser.add_argument("--no-save", action="store_true")
    args = parser.parse_args(argv)

    if args.duration <= 0:
        parser.error("--duration must be positive")
    if not 0 < args.alpha <= 1:
        parser.error("--alpha must satisfy 0 < alpha <= 1")
    if args.rft_coeff <= 0:
        parser.error("--rft-coeff must be positive")
    if not 1.0 <= args.rft_edge_mm <= 20.0:
        parser.error("--rft-edge-mm must be between 1 and 20")
    if args.fps <= 0:
        parser.error("--fps must be positive")
    return args


def setup(args):
    cfg = apply_overrides(load_config(args.config), args.overrides)

    print(f"BladeSnake {args.length} mm: RFT envelopes (edge {args.rft_edge_mm:.1f} mm)...")
    start = time.perf_counter()
    rft_meshes, mesh_report, cache_path, cache_hit = load_or_build_rft_meshes(
        args.length, edge_m=args.rft_edge_mm / 1000, rebuild=args.rebuild_rft
    )
    if list(rft_meshes) != RFT_BODIES:
        raise ValueError(f"unexpected RFT segments {list(rft_meshes)}; expected {RFT_BODIES}")
    print(
        f"  {'loaded from cache' if cache_hit else 'built'} in "
        f"{time.perf_counter() - start:.1f} s: {cache_path.relative_to(ROOT).as_posix()}"
    )

    spec, info = build_snake_spec(args.length, rft_meshes=rft_meshes)
    model = spec.compile()
    data = mujoco.MjData(model)
    print(
        f"  model: {model.nbody - 1} bodies, {len(info.joints)} joints, "
        f"{model.nsite} sites, mass {info.total_mass_kg:.3f} kg, "
        f"length {info.body_length_m * 1000:.0f} mm"
    )

    key = require_id(model, mujoco.mjtObj.mjOBJ_KEY, "rest")
    mujoco.mj_resetDataKeyframe(model, data, key)
    mujoco.mj_forward(model, data)
    controller = SnakeGaitController(model, cfg)

    sand_h_id = require_id(model, mujoco.mjtObj.mjOBJ_SITE, "sand_height")
    sand_z = float(data.site_xpos[sand_h_id, 2])
    print(f"sand surface z = {sand_z:.4f} m")
    floor_id = require_id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    floor_z = float(model.geom_pos[floor_id, 2])
    print(f"safety floor z = {floor_z:.4f} m")
    if floor_z >= sand_z:
        raise ValueError(
            "The rigid floor must be below the RFT sand surface; otherwise "
            "contact prevents the robot from entering the RFT region"
        )

    body_dict, body_ids, site_ids = {}, {}, {}
    for name in RFT_BODIES:
        vertices, triangles = rft_meshes[name]
        mesh = o3d.geometry.TriangleMesh(
            o3d.utility.Vector3dVector(vertices),
            o3d.utility.Vector3iVector(triangles.astype(np.int32)),
        )
        mesh.compute_triangle_normals()
        body_ids[name] = require_id(model, mujoco.mjtObj.mjOBJ_BODY, name)
        ids = initialize_sites_on_mesh(
            model, data, mesh, sitename=f"force_{name}", bodyname=name
        )
        if len(ids) != len(triangles) or np.any(np.diff(ids) != 1):
            raise ValueError(f"{name}: force sites are not sequential per triangle")
        body_dict[name] = body_from_mesh(mesh)
        site_ids[name] = ids
        model.site_group[ids] = FORCE_SITE_GROUP
        if args.show_force_sites in ("all", name):
            model.site_group[ids] = 0
        print(f"  {name}: {len(ids)} force sites, {len(triangles)} triangles "
              f"({'+'.join(mesh_report[name]['members'])}, "
              f"fallback variant {mesh_report[name]['variant']})")

    mujoco.mj_forward(model, data)
    mesh_report = {"cache": cache_path.relative_to(ROOT).as_posix(), "segments": mesh_report}
    return model, data, controller, cfg, info, mesh_report, sand_z, body_dict, site_ids, body_ids


def make_force_buffers(site_ids):
    return {name: np.zeros((len(site_ids[name]), 3)) for name in RFT_BODIES}


def body_origin_velocity(model, data, body_id):
    """World-frame (angular, linear) velocity at the body frame origin.

    ``rft_3D_body_full_mat`` measures triangle lever arms from ``data.xpos``,
    so the linear velocity must be that of ``xpos``. ``mjOBJ_XBODY`` gives
    exactly that; ``mjOBJ_BODY`` would give the centre-of-mass (``xipos``)
    velocity, which differs by ``omega x (xipos - xpos)``.
    """
    velocity = np.zeros(6)
    mujoco.mj_objectVelocity(
        model, data, mujoco.mjtObj.mjOBJ_XBODY, body_id, velocity, 0
    )
    return velocity[:3], velocity[3:]


def apply_site_forces(model, data, body_id, site_world, forces):
    """Apply per-site forces to one rigid body in a single call.

    ``mj_applyFT`` is linear in force, so applying the summed force at the
    body origin plus the summed moment ``(p_i - origin) x F_i`` produces the
    same ``qfrc_applied`` as one call per site (tested in
    ``tests/test_snake_model.py``).
    """
    origin = np.array(data.xpos[body_id])
    torque = np.cross(site_world - origin, forces).sum(axis=0)
    mujoco.mj_applyFT(
        model, data, forces.sum(axis=0), torque, origin, body_id, data.qfrc_applied
    )


def apply_sand_forces(
    model, data, sand_z, body_dict, site_ids, body_ids, smoothed, *, alpha, rft_coeff
):
    """Compute and apply RFT forces at the current state.

    Returns force, power, penetration and triangle diagnostics in
    ``RFT_BODIES`` order.
    """
    n = len(RFT_BODIES)
    body_forces = np.zeros((n, 3))
    body_powers = np.zeros(n)
    peak_site_forces = np.zeros(n)
    penetration = np.zeros(n)
    submerged_counts = np.zeros(n, dtype=int)
    active_counts = np.zeros(n, dtype=int)

    for index, name in enumerate(RFT_BODIES):
        ids = site_ids[name]
        site_z = data.site_xpos[ids, 2]
        penetration[index] = max(0.0, sand_z - float(np.min(site_z)))
        below_surface = site_z < sand_z
        submerged_counts[index] = int(np.count_nonzero(below_surface))
        if submerged_counts[index] == 0:
            smoothed[name].fill(0)
            continue

        body_id = body_ids[name]
        angular_velocity, linear_velocity = body_origin_velocity(model, data, body_id)

        _, _, _, _, include, force_matrix, _ = rft_3D_body_full_mat(
            body_dict[name],
            np.asarray(data.xpos[body_id]),
            None,
            linear_velocity,
            angular_velocity,
            RFTCOEFF=rft_coeff,
            sand_height_m=sand_z,
            rotation_matrix=np.asarray(data.xmat[body_id]).reshape(3, 3),
        )
        # Body-on-sand convention -> MuJoCo receives the sand-on-body reaction.
        force_matrix = -np.nan_to_num(force_matrix, nan=0.0, posinf=0.0, neginf=0.0)
        active_counts[index] = int(np.count_nonzero(include))

        # Never retain force on a face that is no longer intruding/leading.
        smoothed[name][~include] = 0
        smoothed[name][include] = (
            alpha * force_matrix[include] + (1.0 - alpha) * smoothed[name][include]
        )
        if not np.any(include):
            continue

        forces = smoothed[name][include]
        site_world = np.asarray(data.site_xpos[ids[include]])
        apply_site_forces(model, data, body_id, site_world, forces)

        point_velocity = linear_velocity + np.cross(
            angular_velocity, site_world - data.xpos[body_id]
        )
        body_powers[index] = float(np.sum(forces * point_velocity))
        body_forces[index] = forces.sum(axis=0)
        peak_site_forces[index] = float(np.max(np.linalg.norm(forces, axis=1)))

    return (
        body_forces,
        submerged_counts,
        active_counts,
        body_powers,
        peak_site_forces,
        penetration,
    )


def advance_simulation(
    model, data, sand_z, body_dict, site_ids, body_ids, smoothed, *, alpha, rft_coeff
):
    # Applied forces must be present before mj_step integrates the state.
    data.qfrc_applied[:] = 0
    diagnostics = apply_sand_forces(
        model, data, sand_z, body_dict, site_ids, body_ids, smoothed,
        alpha=alpha, rft_coeff=rft_coeff,
    )
    mujoco.mj_step(model, data)
    if not np.all(np.isfinite(data.qpos)) or not np.all(np.isfinite(data.qvel)):
        raise FloatingPointError(
            f"Non-finite MuJoCo state after stepping at t={data.time:.6f}s"
        )
    return diagnostics


def heading(data, body_id):
    """Yaw of a body's +X axis in the world XY plane [rad]."""
    xmat = data.xmat[body_id].reshape(3, 3)
    return float(np.arctan2(xmat[1, 0], xmat[0, 0]))


def build_summary(log, args, sand_z, info, controller):
    com = log["com_pos"]
    displacement = com[-1] - com[0]
    path = float(np.sum(np.linalg.norm(np.diff(com[:, :2], axis=0), axis=1)))
    duration = float(log["time"][-1] - log["time"][0] + log["dt"])
    moving = log["time"] >= controller.settle_time + controller.ramp_time
    force_norm = np.linalg.norm(log["rft_force"], axis=1)
    active_any = np.sum(log["active_triangles"], axis=1) > 0
    active_power = log["rft_power"][active_any]
    heading_change = np.unwrap(log["head_heading"])
    summary = {
        "length_mm": int(args.length),
        "usda": str(info.usda_path.relative_to(ROOT).as_posix()),
        "body_length_m": float(info.body_length_m),
        "total_mass_kg": float(info.total_mass_kg),
        "duration_s": duration,
        "com_displacement_x_m": float(displacement[0]),
        "com_displacement_y_m": float(displacement[1]),
        "com_path_length_m": path,
        "mean_com_speed_x_after_ramp_mps": (
            float(np.polyfit(log["time"][moving], com[moving, 0], 1)[0])
            if np.count_nonzero(moving) > 1 else 0.0
        ),
        "head_heading_change_rad": float(heading_change[-1] - heading_change[0]),
        "sand_surface_z_m": float(sand_z),
        "rft_coefficient": float(args.rft_coeff),
        "rft_edge_mm": float(args.rft_edge_mm),
        "force_smoothing_alpha": float(args.alpha),
        "rft_active_step_fraction": float(np.mean(active_any)),
        "peak_total_rft_force_N": float(np.max(force_norm)),
        "peak_site_rft_force_N": float(np.max(log["peak_site_force"])),
        "minimum_rft_power_W": float(np.min(log["rft_power"])),
        "maximum_rft_power_W": float(np.max(log["rft_power"])),
        "positive_rft_power_step_fraction": (
            float(np.mean(active_power > 1e-9)) if active_power.size else 0.0
        ),
        "segment_order": RFT_BODIES,
        "mean_penetration_mm": [
            float(v) for v in np.mean(log["penetration"], axis=0) * 1000
        ],
        "max_penetration_mm": [
            float(v) for v in np.max(log["penetration"], axis=0) * 1000
        ],
    }
    return summary


def print_summary(summary):
    print(f"\nCOM forward distance: {summary['com_displacement_x_m'] * 1000:.1f} mm")
    print(f"COM lateral distance: {summary['com_displacement_y_m'] * 1000:.1f} mm")
    print(f"COM path length:      {summary['com_path_length_m'] * 1000:.1f} mm")
    print(
        "Mean forward COM speed after ramp: "
        f"{summary['mean_com_speed_x_after_ramp_mps'] * 1000:.2f} mm/s  "
        f"head heading change: {np.degrees(summary['head_heading_change_rad']):.1f} deg"
    )
    print(
        "RFT active steps: "
        f"{summary['rft_active_step_fraction'] * 100:.1f}%  "
        f"peak total/site force: {summary['peak_total_rft_force_N']:.3f} / "
        f"{summary['peak_site_rft_force_N']:.4f} N"
    )
    print(
        "RFT power range: "
        f"{summary['minimum_rft_power_W']:.4f} to "
        f"{summary['maximum_rft_power_W']:.4f} W  "
        f"positive active steps: "
        f"{summary['positive_rft_power_step_fraction'] * 100:.2f}%"
    )
    print("Mean / max penetration per segment (mm):")
    for index, name in enumerate(summary["segment_order"]):
        print(
            f"  {name}: {summary['mean_penetration_mm'][index]:.2f} / "
            f"{summary['max_penetration_mm'][index]:.2f}"
        )


def main(argv=None):
    args = parse_args(argv)
    video_path = prepare_video_path(args.video) if args.video else None
    (
        model, data, controller, cfg, info, mesh_report,
        sand_z, body_dict, site_ids, body_ids,
    ) = setup(args)

    dt = float(model.opt.timestep)
    n_steps = max(1, int(round(args.duration / dt)))
    smoothed = make_force_buffers(site_ids)
    root_id = body_ids[RFT_BODIES[0]]
    step_kwargs = dict(alpha=args.alpha, rft_coeff=args.rft_coeff)

    if args.view:
        from mujoco import viewer as mj_viewer

        print("\nOpening viewer... close the window to stop.")
        with mj_viewer.launch_passive(model, data) as viewer:
            while viewer.is_running() and data.time < args.duration:
                start = time.perf_counter()
                controller.update(data)
                advance_simulation(
                    model, data, sand_z, body_dict, site_ids, body_ids, smoothed,
                    **step_kwargs,
                )
                viewer.sync()
                remaining = dt - (time.perf_counter() - start)
                if remaining > 0:
                    time.sleep(remaining)
        print("viewer closed.")
        return

    log = {key: [] for key in (
        "time", "base_pos", "base_quat", "com_pos", "head_heading", "qpos_joints",
        "ctrl", "penetration", "rft_force", "rft_force_by_body", "rft_power",
        "rft_power_by_body", "peak_site_force", "submerged_triangles",
        "active_triangles",
    )}

    renderer = None
    frames = []
    if video_path is not None:
        max_geom = max(10_000, model.nsite + model.ngeom + 1_000)
        renderer = mujoco.Renderer(model, height=720, width=1280, max_geom=max_geom)
        render_every = max(1, int(round(1.0 / (args.fps * dt))))

    print(
        f"\nRunning {n_steps} steps ({args.duration}s)  "
        f"alpha={args.alpha}  RFT={args.rft_coeff}..."
    )
    wall_start = time.perf_counter()
    for step in range(n_steps):
        controller.update(data)
        (
            body_forces, submerged_counts, active_counts,
            body_powers, peak_site_forces, penetration,
        ) = advance_simulation(
            model, data, sand_z, body_dict, site_ids, body_ids, smoothed, **step_kwargs
        )

        log["time"].append(float(data.time))
        log["base_pos"].append(np.array(data.qpos[:3]))
        log["base_quat"].append(np.array(data.qpos[3:7]))
        log["com_pos"].append(np.array(data.subtree_com[root_id]))
        log["head_heading"].append(heading(data, root_id))
        log["qpos_joints"].append(np.array(data.qpos[7:]))
        log["ctrl"].append(np.array(data.ctrl))
        log["penetration"].append(penetration)
        log["rft_force_by_body"].append(body_forces)
        log["rft_force"].append(np.sum(body_forces, axis=0))
        log["rft_power_by_body"].append(body_powers)
        log["rft_power"].append(np.sum(body_powers))
        log["peak_site_force"].append(peak_site_forces)
        log["submerged_triangles"].append(submerged_counts)
        log["active_triangles"].append(active_counts)

        if renderer is not None and step % render_every == 0:
            renderer.update_scene(data, camera=args.camera)
            frames.append(renderer.render())
        if step % 1000 == 0:
            print(
                f"  step {step}/{n_steps}  t={data.time:.2f}s  "
                f"com_x={data.subtree_com[root_id][0]:.3f}m  "
                f"active={int(np.sum(active_counts))}"
            )
    wall = time.perf_counter() - wall_start
    print(f"simulated {args.duration}s in {wall:.1f}s wall time")

    if renderer is not None:
        renderer.close()

    for key in log:
        log[key] = np.asarray(log[key])
    log["dt"] = np.asarray(dt)
    summary = build_summary(log, args, sand_z, info, controller)
    print_summary(summary)

    if video_path is not None:
        import imageio.v2 as imageio

        imageio.mimsave(str(video_path), frames, fps=args.fps, codec="libx264", quality=8)
        print(f"video: {video_path}")

    if not args.no_save:
        output = (
            ROOT / "outputs" / "snake_sand"
            / datetime.now().strftime(f"run_{args.length}mm_%m_%d_%Y_%H%M%S_%f")
        )
        output.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            output / "results.npz",
            **log,
            segment_order=np.asarray(RFT_BODIES),
            joint_order=np.asarray(info.joints),
            sand_surface_z=np.asarray(sand_z),
            rft_coefficient=np.asarray(args.rft_coeff),
            force_smoothing_alpha=np.asarray(args.alpha),
            length_mm=np.asarray(args.length),
        )
        resolved = dict(cfg)
        resolved["model"] = {
            "length_mm": int(args.length),
            "usda": str(info.usda_path.relative_to(ROOT).as_posix()),
            "rft_edge_mm": float(args.rft_edge_mm),
            "rft_coefficient": float(args.rft_coeff),
            "force_smoothing_alpha": float(args.alpha),
            "usd_axis_sign": info.usd_axis_sign,
            "rft_envelope_cache": mesh_report["cache"],
        }
        with open(output / "config.yaml", "w", encoding="utf-8") as stream:
            yaml.safe_dump(resolved, stream, sort_keys=False)
        with open(output / "summary.json", "w", encoding="utf-8") as stream:
            json.dump(summary, stream, indent=2)
        with open(output / "rft_mesh_report.json", "w", encoding="utf-8") as stream:
            json.dump(mesh_report, stream, indent=2)
        print(f"data: {output}")


if __name__ == "__main__":
    main()
