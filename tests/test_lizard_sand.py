"""Regression tests for the lizard RFT velocity reference (decision D-018).

A small stand-in model with the lizard body names is used, because loading
``Lizard_Sand.xml`` takes about 20 s.
"""

import unittest

import mujoco
import numpy as np

from lizard_sand import BODIES, apply_sand_forces, body_origin_velocity
from sim_fxn_lib import rft_3D_body_full_mat

COM_OFFSET = np.array([0.05, 0.0, 0.0])
ORIGIN_Z = -0.01  # 1 cm below the sand surface at z = 0


def stand_in_model():
    """One free body per lizard body name, each with its COM 5 cm off its origin."""
    spec = mujoco.MjSpec()
    spec.option.gravity = [0, 0, 0]
    for index, name in enumerate(BODIES):
        body = spec.worldbody.add_body(name=name, pos=[0.3 * index, 0, ORIGIN_Z])
        body.add_freejoint()
        body.explicitinertial = True
        body.mass = 0.1
        body.ipos = COM_OFFSET
        body.inertia = [1e-4, 1e-4, 1e-4]
        body.add_site(name=f"force_{name}_site_0", group=5)
    model = spec.compile()
    return model, mujoco.MjData(model)


# A 1 cm^2 horizontal plate at the body origin with its normal pointing down.
PLATE = {
    "r": np.zeros((1, 3)),
    "n": np.array([[0.0, 0.0, -1.0]]),
    "A": np.array([1e-4]),
}


class LizardRftVelocityTests(unittest.TestCase):
    def setUp(self):
        self.model, self.data = stand_in_model()
        # Origin moves down at 0.1 m/s while the body pitches so that its
        # COM moves up at 0.1 m/s: omega x COM_OFFSET = (0, 0, +0.2).
        for name in BODIES:
            joint = self.model.body(name).jntadr[0]
            dof = self.model.jnt_dofadr[joint]
            self.data.qvel[dof : dof + 6] = [0, 0, -0.1, 0, -4.0, 0]
        mujoco.mj_forward(self.model, self.data)

    def test_velocity_is_taken_at_the_body_origin(self):
        body = self.model.body("Mid").id
        angular, linear = body_origin_velocity(self.model, self.data, body)
        np.testing.assert_allclose(angular, [0, -4.0, 0], atol=1e-12)
        np.testing.assert_allclose(linear, [0, 0, -0.1], atol=1e-12)

        com = np.zeros(6)
        mujoco.mj_objectVelocity(
            self.model, self.data, mujoco.mjtObj.mjOBJ_BODY, body, com, 0
        )
        np.testing.assert_allclose(com[3:], [0, 0, 0.1], atol=1e-12)

    def test_plate_at_origin_feels_origin_velocity(self):
        """The plate sinks with the origin, so it must feel an upward reaction.

        With the former COM velocity the plate would appear to rise out of the
        sand and receive no force.
        """
        site_ids = {
            name: np.array([self.model.site(f"force_{name}_site_0").id])
            for name in BODIES
        }
        body_ids = {name: self.model.body(name).id for name in BODIES}
        smoothed = {name: np.zeros((1, 3)) for name in BODIES}
        body_forces = apply_sand_forces(
            self.model,
            self.data,
            0.0,
            {name: PLATE for name in BODIES},
            site_ids,
            body_ids,
            smoothed,
            alpha=1.0,
            rft_coeff=3.75,
        )[0]

        raw, *_ = rft_3D_body_full_mat(
            PLATE,
            np.array([0.0, 0.0, ORIGIN_Z]),
            None,
            np.array([0.0, 0.0, -0.1]),
            np.array([0.0, -4.0, 0.0]),
            RFTCOEFF=3.75,
            sand_height_m=0.0,
            rotation_matrix=np.eye(3),
        )
        self.assertGreater(-raw[2], 0.0)
        for force in body_forces:
            np.testing.assert_allclose(force, -raw, rtol=1e-12, atol=1e-15)


if __name__ == "__main__":
    unittest.main()
