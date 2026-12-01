import math
import unittest

import mujoco
import numpy as np

from controllers import SnakeGaitController, load_config
from snake_model import (
    FLOOR_Z,
    FORCE_SITE_GROUP,
    JOINTS,
    ROOT,
    SAND_Z,
    SNAKE_LENGTHS_MM,
    START_CLEARANCE_M,
    assembly_path,
    box_mesh,
    build_snake_spec,
    joint_anchor_world,
    kinematic_tree,
    parse_usda,
    rigid_segments,
    signed_volume,
)
from lizard_sand import body_origin_velocity
from snake_sand import apply_site_forces


def yaw(xmat):
    xmat = np.asarray(xmat).reshape(3, 3)
    return math.atan2(xmat[1, 0], xmat[0, 0])


class SnakeUsdTests(unittest.TestCase):
    def test_every_size_parses_with_consistent_joints(self):
        for length in SNAKE_LENGTHS_MM:
            with self.subTest(length=length):
                robot = parse_usda(assembly_path(length))
                self.assertEqual(len(robot.links), 11)
                kinds = sorted(j.kind for j in robot.joints.values())
                self.assertEqual(kinds, ["fixed"] * 5 + ["revolute"] * 5)
                for joint in robot.joints.values():
                    a0 = joint_anchor_world(robot, joint)
                    other = robot.links[joint.body1]
                    a1 = other.world_rot @ joint.local_pos1 + other.world_pos
                    self.assertLess(np.linalg.norm(a0 - a1), 1e-9, joint.name)
                segments = rigid_segments(robot, kinematic_tree(robot))
                self.assertEqual(list(segments), [f"link{i}" for i in range(1, 7)])
                self.assertEqual(segments["link1"], ["link1"])
                self.assertEqual(segments["link2"], ["servo1", "link2"])


class SnakeModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.spec, cls.info = build_snake_spec(20)
        cls.model = cls.spec.compile()
        cls.data = mujoco.MjData(cls.model)
        mujoco.mj_resetDataKeyframe(cls.model, cls.data, 0)
        mujoco.mj_forward(cls.model, cls.data)

    def test_structure_and_world_invariants(self):
        m, d = self.model, self.data
        self.assertEqual(m.nu, 5)
        self.assertEqual(m.njnt, 6)  # free joint + five hinges
        self.assertEqual(self.info.joints, list(JOINTS))
        sand = m.site("sand_height").id
        self.assertAlmostEqual(float(d.site_xpos[sand, 2]), SAND_Z)
        self.assertAlmostEqual(float(m.geom("floor").pos[2]), FLOOR_Z)
        self.assertAlmostEqual(float(np.sum(m.body_mass)), self.info.total_mass_kg, places=9)
        # Head at +X, tail at -X; centre of mass starts over the origin.
        self.assertGreater(d.xpos[m.body("link1").id, 0], d.xpos[m.body("link6").id, 0])
        np.testing.assert_allclose(d.subtree_com[m.body("link1").id, :2], 0.0, atol=1e-9)

    def test_all_hinges_use_world_plus_z_at_rest(self):
        m, d = self.model, self.data
        for name in JOINTS:
            jid = m.joint(name).id
            np.testing.assert_allclose(d.xaxis[jid], [0, 0, 1], atol=1e-9)
        # The USD export authors joints 1 and 3 about -Z (recorded, D-017).
        self.assertEqual(self.info.usd_axis_sign["joint1"], -1)
        self.assertEqual(self.info.usd_axis_sign["joint2"], 1)
        self.assertEqual(self.info.usd_axis_sign["joint3"], -1)

    def test_positive_angle_turns_tail_side_toward_plus_y(self):
        m = self.model
        d = mujoco.MjData(m)
        mujoco.mj_resetDataKeyframe(m, d, 0)
        d.qpos[7 + 2] = 0.3  # joint3
        mujoco.mj_forward(m, d)
        # link4 (welded to servo3) shares link3's rest orientation.
        head_side = yaw(d.xmat[m.body("link3").id])
        tail_side = yaw(d.xmat[m.body("link4").id])
        self.assertAlmostEqual(tail_side - head_side, 0.3, places=9)

    def test_rest_pose_starts_just_above_the_sand(self):
        m, d = self.model, self.data
        lowest = np.inf
        for geom in range(m.ngeom):
            if m.geom_type[geom] != mujoco.mjtGeom.mjGEOM_MESH:
                continue
            mesh = m.geom_dataid[geom]
            start, count = m.mesh_vertadr[mesh], m.mesh_vertnum[mesh]
            local = m.mesh_vert[start:start + count]
            world = local @ d.geom_xmat[geom].reshape(3, 3).T + d.geom_xpos[geom]
            lowest = min(lowest, float(world[:, 2].min()))
        self.assertAlmostEqual(lowest, SAND_Z + START_CLEARANCE_M, places=6)

    def test_force_sites_are_sequential_hidden_and_on_centroids(self):
        vertices, triangles = box_mesh([-0.01, -0.01, -0.01], [0.01, 0.01, 0.01])
        self.assertGreater(signed_volume(vertices, triangles), 0)
        spec, info = build_snake_spec(20, rft_meshes={"link4": (vertices, triangles)})
        model = spec.compile()
        ids = [model.site(f"force_link4_site_{i}").id for i in range(len(triangles))]
        self.assertEqual(ids, list(range(ids[0], ids[0] + len(triangles))))
        self.assertTrue(np.all(model.site_group[ids] == FORCE_SITE_GROUP))
        self.assertTrue(np.all(model.site_bodyid[ids] == model.body("link4").id))
        np.testing.assert_allclose(
            model.site_pos[ids], vertices[triangles].mean(axis=1), atol=1e-12
        )
        self.assertEqual(info.rft_triangles, {"link4": len(triangles)})

    def test_batched_wrench_matches_per_site_application(self):
        m = self.model
        d = mujoco.MjData(m)
        mujoco.mj_resetDataKeyframe(m, d, 0)
        d.qpos[7:] = [0.2, -0.4, 0.3, -0.1, 0.5]
        mujoco.mj_forward(m, d)
        rng = np.random.default_rng(7)
        body = m.body("link4").id
        points = d.xpos[body] + rng.normal(scale=0.02, size=(25, 3))
        forces = rng.normal(scale=0.1, size=(25, 3))

        d.qfrc_applied[:] = 0
        for point, force in zip(points, forces):
            mujoco.mj_applyFT(m, d, force, np.zeros(3), point, body, d.qfrc_applied)
        expected = d.qfrc_applied.copy()

        d.qfrc_applied[:] = 0
        apply_site_forces(m, d, body, points, forces)
        np.testing.assert_allclose(d.qfrc_applied, expected, atol=1e-12)

    def test_rft_velocity_is_taken_at_the_body_origin(self):
        m = self.model
        d = mujoco.MjData(m)
        mujoco.mj_resetDataKeyframe(m, d, 0)
        d.qpos[7:] = [0.3, -0.2, 0.4, 0.1, -0.3]
        d.qvel[:] = np.random.default_rng(1).normal(size=m.nv)
        mujoco.mj_forward(m, d)
        body = m.body("link4").id
        self.assertGreater(np.linalg.norm(d.xipos[body] - d.xpos[body]), 0.005)

        h = 1e-7
        qpos = d.qpos.copy()
        mujoco.mj_integratePos(m, qpos, d.qvel, h)
        later = mujoco.MjData(m)
        later.qpos[:] = qpos
        mujoco.mj_forward(m, later)
        origin_velocity = (later.xpos[body] - d.xpos[body]) / h

        _, linear = body_origin_velocity(m, d, body)
        np.testing.assert_allclose(linear, origin_velocity, atol=1e-5)


class SnakeControllerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec, _ = build_snake_spec(20)
        cls.model = spec.compile()
        cls.cfg = load_config(ROOT / "configs" / "snake_gait.yaml")

    def test_phase_offset_matches_lizard_rule_and_travels_head_to_tail(self):
        controller = SnakeGaitController(self.model, self.cfg)
        k = controller.wavenumber * controller.wave_speed
        for index in range(5):
            self.assertAlmostEqual(
                controller.spatial_phase(index), 2 * math.pi * k / 4 * index
            )
        # After the ramp, joint i repeats joint i-1 one phase step later.
        f = controller.freq
        t = controller.settle_time + controller.ramp_time + 0.37
        lag = (2 * math.pi * k / 4) / (2 * math.pi * f)
        for index in range(1, 5):
            self.assertAlmostEqual(
                controller.target(index, t + lag), controller.target(index - 1, t)
            )

    def test_targets_are_zero_while_settling(self):
        controller = SnakeGaitController(self.model, self.cfg)
        data = mujoco.MjData(self.model)
        data.time = 0.5 * controller.settle_time
        controller.update(data)
        np.testing.assert_array_equal(data.ctrl, np.zeros(5))

    def test_amplitude_beyond_joint_limit_is_rejected(self):
        cfg = dict(self.cfg)
        cfg["spine"] = dict(self.cfg["spine"], amplitude=1.6)
        with self.assertRaises(ValueError):
            SnakeGaitController(self.model, cfg)


if __name__ == "__main__":
    unittest.main()
