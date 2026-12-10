"""XR1Driver protocol for one G1 arm of a RobotAgentBench scene.

`command` turns an absolute grip-site goal (robot_base is the G1's base_link) into joint targets with damped
least-squares IK on that arm's twin, the trunk at its measured joints, and advances the scene by one control interval;
the other arm, the trunk and the base hold their state. `sync_twin_joints` keeps the facade's copy of the twin at the
measured trunk too (an opt-in hook of `XR1FacadeEnv`; every other backend leaves it unset).

The same solver as the RoboTwin and RoboDojo drivers: 20 damped least-squares steps per control tick, a margin inside
the joint limits so that tracking overshoot never reads as "exceeded limits", no exception when it does not converge
(the tracking and force guards downstream stop the motion instead).
"""
from __future__ import annotations

import math
from typing import Mapping, Sequence

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from captain_harness.adapters.hardware.facade import ARM_JOINTS, GRIP_SITE, CameraFrame, DriverState

from .twin import TRUNK_JOINTS


FRAME_SIZE = (512, 512)     # what the CaP-X LIBERO backend assumes of every camera (libero/backend.py: image_size)


def fit_frame(rgb: np.ndarray, depth: np.ndarray | None, intrinsics: np.ndarray,
              size: tuple[int, int] = FRAME_SIZE) -> tuple[np.ndarray, np.ndarray | None, np.ndarray]:
    """One camera frame at the stack's size. The benchmark's cameras have three sizes (head 1280x800, wrists 848x480);
    the stack wants one square. So each frame is cropped to the central square of its aspect and scaled, RGB and depth
    alike, and the intrinsics follow the crop and the scale exactly. The agent therefore sees the central square of
    each official camera, not its full field of view."""
    from PIL import Image

    height, width = rgb.shape[:2]
    side = min(height, width)
    x0, y0 = (width - side) // 2, (height - side) // 2
    if (height, width) == size and side == height:
        return rgb, depth, intrinsics
    target_w, target_h = int(size[0]), int(size[1])
    square = np.ascontiguousarray(rgb[y0:y0 + side, x0:x0 + side])
    fitted = np.asarray(Image.fromarray(square).resize((target_w, target_h), Image.BILINEAR), np.uint8)
    if depth is not None:
        depth = np.asarray(Image.fromarray(np.ascontiguousarray(depth[y0:y0 + side, x0:x0 + side], np.float32), "F")
                           .resize((target_w, target_h), Image.NEAREST), np.float32)
    k = np.array(intrinsics, float)
    # Pillow maps a pixel centre by p' = (p + 1/2) * s - 1/2 (the half-pixel convention), after the crop took x0, y0
    sx, sy = target_w / side, target_h / side
    fit = np.array([[sx, 0.0, 0.5 * (sx - 1.0)], [0.0, sy, 0.5 * (sy - 1.0)], [0.0, 0.0, 1.0]])
    shift = np.array([[1.0, 0.0, -x0], [0.0, 1.0, -y0], [0.0, 0.0, 1.0]])
    return fitted, depth, fit @ shift @ k


class ArmDriver:
    """XR1Driver protocol for one arm of a `RabScene`."""

    settle_on_hold = False
    reread_after_hold = False

    def __init__(self, sim, arm: str, twin_xml: str, *, camera_map: Mapping[str, str], depth_cameras: Sequence[str],
                 ik_limit_margin_rad: float = 1e-4) -> None:
        self.sim = sim
        self.arm = arm
        self.control_frequency = sim.control_frequency
        self._camera_map = dict(camera_map)        # harness camera name -> scene camera name
        self._depth = set(depth_cameras)
        self.model = mujoco.MjModel.from_xml_string(twin_xml)
        self._data = mujoco.MjData(self.model)
        m = self.model
        self._q = np.asarray([m.jnt_qposadr[m.joint(n).id] for n in ARM_JOINTS])
        self._v = np.asarray([m.jnt_dofadr[m.joint(n).id] for n in ARM_JOINTS])
        self._trunk = {n: (int(m.jnt_qposadr[m.joint(n).id]), int(m.jnt_dofadr[m.joint(n).id])) for n in TRUNK_JOINTS}
        self._limits = m.jnt_range[[m.joint(n).id for n in ARM_JOINTS]].copy()
        margin = float(ik_limit_margin_rad)
        self._ik_limits = np.c_[self._limits[:, 0] + np.minimum(margin, 0.45 * np.ptp(self._limits, axis=1)),
                                self._limits[:, 1] - np.minimum(margin, 0.45 * np.ptp(self._limits, axis=1))]
        self._site = m.site(GRIP_SITE).id
        self._open = 1.0                          # last commanded jaw opening (1 open .. 0 closed)

    # ------------------------------------------------------------------ measured state
    def _arm_state(self) -> Mapping:
        return self.sim.state["arms"][self.arm]

    def _state(self) -> DriverState:
        st = self._arm_state()
        force = st.get("wrist_force_base")
        return DriverState(joints=np.asarray(st["q"], float), joint_velocities=np.asarray(st["dq"], float),
                           gripper_open_fraction=float(np.clip(st["opening"], 0.0, 1.0)),
                           # zeros when the scene offers no force reading (the convention of the other scene drivers):
                           # guarded moves then stop on their tracking rules alone
                           wrist_force_world=np.zeros(3) if force is None else np.asarray(force, float),
                           time_s=float(self.sim.state["time_s"]))

    def sync_twin_joints(self, data: mujoco.MjData) -> None:
        """The facade's hook: trunk joints of its twin follow the measured state."""
        measured = self.sim.state["joints"]
        for name, (qadr, _) in self._trunk.items():
            data.qpos[qadr] = float(measured.get(name, 0.0))

    def _sync_trunk(self) -> None:
        self.sync_twin_joints(self._data)
        for _, (_, vadr) in self._trunk.items():
            self._data.qvel[vadr] = 0.0

    # ------------------------------------------------------------------ kinematics
    def _ik(self, goal: np.ndarray, q: np.ndarray, iterations: int = 20) -> np.ndarray:
        m, d = self.model, self._data
        q = q.copy()
        self._sync_trunk()
        for _ in range(iterations):
            d.qpos[self._q] = q
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            dp = goal[:3, 3] - d.site_xpos[self._site]
            dr = Rotation.from_matrix(goal[:3, :3] @ d.site_xmat[self._site].reshape(3, 3).T).as_rotvec()
            if np.linalg.norm(dp) < 2e-4 and np.linalg.norm(dr) < 2e-3:
                break
            jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
            mujoco.mj_jacSite(m, d, jp, jr, self._site)
            jac = np.vstack([jp[:, self._v], jr[:, self._v]])
            step = jac.T @ np.linalg.solve(jac @ jac.T + 0.002 * np.eye(6), np.r_[dp, dr])
            step *= min(1.0, 0.1 / max(np.abs(step).max(), 1e-9))
            q = np.clip(q + step, self._ik_limits[:, 0], self._ik_limits[:, 1])
        return q

    def fk(self, q) -> np.ndarray:
        """Grip-site pose in robot_base for joint values `q` (trunk at its measured joints)."""
        m, d = self.model, self._data
        self._sync_trunk()
        d.qpos[self._q] = np.asarray(q, float)
        mujoco.mj_kinematics(m, d)
        pose = np.eye(4)
        pose[:3, :3] = d.site_xmat[self._site].reshape(3, 3)
        pose[:3, 3] = d.site_xpos[self._site]
        return pose

    # ------------------------------------------------------------------ driver API
    def reset(self) -> DriverState:
        self.sim.read()
        return self._state()

    def read(self) -> DriverState:
        self.sim.read()
        return self._state()

    def command(self, grip_site_goal: np.ndarray | None, gripper_action: float) -> DriverState:
        self._open = float(np.clip((1.0 - gripper_action) / 2.0, 0.0, 1.0))
        cmd = {"open": self._open}
        if grip_site_goal is not None:
            cmd["q"] = self._ik(np.asarray(grip_site_goal, float), np.asarray(self._arm_state()["q"], float))
        self.sim.step({self.arm: cmd})
        return self._state()

    def hold(self) -> None:
        st = self._arm_state()
        self.sim.set_target(self.arm, np.asarray(st["q"], float), self._open)

    def frames(self, camera_names: Sequence[str]) -> Mapping[str, CameraFrame]:
        raw = self.sim.frames([self._camera_map[n] for n in camera_names])
        out = {}
        for name in camera_names:
            frame = raw[self._camera_map[name]]
            rgb, depth, intrinsics = fit_frame(
                np.asarray(frame["rgb"], np.uint8),
                np.asarray(frame["depth"], np.float32) if name in self._depth and frame.get("depth") is not None else None,
                np.asarray(frame["intrinsics"], float))
            out[name] = CameraFrame(rgb=rgb, depth_m=depth, intrinsics=intrinsics,
                                    optical_in_robot_base=np.asarray(frame["optical_in_robot_base"], float))
        return out

    def navigate(self, rows: Sequence[Sequence[float]]) -> int:
        """Base-velocity rows (forward m/s, yaw rate rad/s), one control interval each; arms and trunk held."""
        return self.sim.navigate(rows)

    def set_trunk(self, targets: Mapping[str, float], ticks: int) -> int:
        """Joint targets of the trunk (torso lift, waist, head) for `ticks` control intervals, this arm holding its
        measured joints; the scene refuses a target outside the robot's limits. Returns the intervals run."""
        self.hold()
        first = int(self.sim.state["control_index"])
        self.sim.step({}, None, ticks, trunk=dict(targets))
        return int(self.sim.state["control_index"]) - first

    # ------------------------------------------------------------------ host-only
    def hidden_object_audit(self):
        return RabObjectAudit(self.sim, self)

    def success(self) -> bool:
        return bool(self.sim.result().get("success"))

    def close(self) -> None:
        if self.arm == self.sim.primary:   # the primary facade owns the scene server
            self.sim.close()


class RabObjectAudit:
    """hidden-object-audit/v2 rows (robot_base): what the scene offers as object truth, the arm's grip site, the
    benchmark's own success flag. RobotAgentBench publishes no object truth: `objects` is empty unless the scene
    server's task-specific reader provides it, and the audit then carries the success flag only."""

    def __init__(self, sim, driver: ArmDriver) -> None:
        self._sim = sim
        self._driver = driver
        self._names = list(sim.objects())

    def header(self) -> dict:
        goal = ["robotagentbench_result", self._sim.episode_id]
        return {"schema_version": "hidden-object-audit/v2", "coordinate_frame": "robot_base", "goal_state": [goal],
                "goals": [{"goal_id": "goal_0", "predicate": goal[0], "arguments": goal[1:],
                           "rule": {"type": "robotagentbench_result"}}],
                "entities": self._names, "targets": [], "destinations": [], "movable": self._names, "fixtures": []}

    def sample(self) -> dict:
        objs = self._sim.objects()
        objects = {n: o["pose"][:3, 3].round(6).tolist() for n, o in objs.items()}
        yaws = {n: round(float(math.atan2(o["pose"][1, 0], o["pose"][0, 0])), 4) for n, o in objs.items()}
        try:
            satisfied = self._sim.result().get("success")
        except Exception:  # noqa: BLE001
            satisfied = None
        hand = self._driver.fk(np.asarray(self._driver._arm_state()["q"], float))[:3, 3]
        return {"schema_version": "hidden-object-audit/v2", "objects": objects, "object_yaw_rad": yaws,
                "eef": hand.round(6).tolist(), "hand_positions_by_arm": {self._driver.arm: hand.round(6).tolist()},
                "gripper_open_fraction": round(float(self._driver._state().gripper_open_fraction), 4),
                "goal_states": {"goal_0": {"satisfied": satisfied, "progress_kind": "predicate_only"}}}
