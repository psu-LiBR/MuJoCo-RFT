"""BladeSnake traveling-wave controller (lateral undulation).

Uses the same phase-offset rule as the lizard ``sine`` spine law
(``GaitController._spatial_phase``): joint ``i`` of ``N`` (head -> tail) is
offset in phase by

    phi_i = 2*pi * wavenumber * wave_speed / (N - 1) * i

and follows

    q_i(t) = offset_i + ramp(t) * (turn_trim + amplitude * sin(2*pi*f*t - phi_i))

The phase offset is subtracted so that, for ``wavenumber > 0``, each joint
lags the one ahead of it and the body wave travels head -> tail. That
backward wave is what pushes a lateral undulator forward (toward +X, the
head). A negative wavenumber reverses the wave. Every joint shares the
uniform +Z hinge convention of decision D-017, so the wave shape does not
depend on the USD export's per-joint axis signs.
"""

from __future__ import annotations

import math

TWO_PI = 2.0 * math.pi


def smooth_ramp(t, settle_time, ramp_time):
    """0 until settle_time, then a half-cosine rise to 1 over ramp_time."""
    if ramp_time <= 0.0:
        return 0.0 if t < settle_time else 1.0
    if t <= settle_time:
        return 0.0
    if t >= settle_time + ramp_time:
        return 1.0
    x = (t - settle_time) / ramp_time
    return 0.5 * (1.0 - math.cos(math.pi * x))


class SnakeGaitController:
    """Maps time -> position targets (ctrl) for the five snake joints."""

    def __init__(self, model, config):
        import mujoco

        gait = config["gait"]
        spine = config["spine"]
        self.freq = float(gait["frequency"])
        self.wave_speed = float(gait.get("wave_speed", 1.0))
        self.settle_time = float(gait.get("settle_time", 0.0))
        self.ramp_time = float(gait.get("ramp_time", 0.0))
        self.amplitude = float(spine["amplitude"])
        self.wavenumber = float(spine["wavenumber"])
        self.turn_trim = float(spine.get("turn_trim", 0.0))
        self.joints = list(spine["joints"])
        if self.freq <= 0:
            raise ValueError("gait.frequency must be positive")
        if self.amplitude < 0:
            raise ValueError("spine.amplitude must be non-negative")
        if len(self.joints) != len(set(self.joints)):
            raise ValueError("Duplicate snake joint in config")
        offsets = config.get("offset") or {}
        self.offset = {j: float(offsets.get(j, 0.0)) for j in self.joints}

        self.act_id = {}
        for joint in self.joints:
            actuator = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, joint)
            if actuator < 0:
                raise KeyError("actuator '%s' not found in model" % joint)
            self.act_id[joint] = actuator
        self.ctrl_range = {
            j: tuple(model.actuator_ctrlrange[a]) for j, a in self.act_id.items()
        }
        # Report targets that the actuator ctrlrange would silently clip.
        for joint in self.joints:
            peak = abs(self.offset[joint]) + abs(self.turn_trim) + self.amplitude
            low, high = self.ctrl_range[joint]
            if peak > min(abs(low), abs(high)):
                raise ValueError(
                    f"{joint}: peak target {peak:.3f} rad exceeds ctrlrange "
                    f"[{low:.3f}, {high:.3f}]"
                )

    def spatial_phase(self, index):
        n = len(self.joints)
        denom = (n - 1) if n > 1 else 1
        return TWO_PI * self.wavenumber * self.wave_speed / denom * index

    def target(self, index, t):
        joint = self.joints[index]
        ramp = smooth_ramp(t, self.settle_time, self.ramp_time)
        phase = TWO_PI * self.freq * t - self.spatial_phase(index)
        return self.offset[joint] + ramp * (
            self.turn_trim + self.amplitude * math.sin(phase)
        )

    def update(self, data):
        """Write position targets into data.ctrl. Call every physics step."""
        t = data.time
        for index, joint in enumerate(self.joints):
            data.ctrl[self.act_id[joint]] = self.target(index, t)
        return data.ctrl
