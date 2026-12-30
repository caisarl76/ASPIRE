"""SONIC MuJoCo sim for ASPIRE: the fork's G1 loop plus a case, a bottle and an RGB-D head camera.

Run with the GR00T-WholeBodyControl fork's sim venv, from the fork root (scripts/g1_sim.sh
does this):

    MUJOCO_GL=egl <fork>/.venv_sim/bin/python <aspire>/scripts/g1_sim/sim_rgbd.py

The fork is not modified: this script builds the fork's simulator, swaps the scene model
at load time and replaces its render hook. Headless (no viewer), started the way the fork's
viewer is used: the robot hangs on the elastic band (pelvis at 1 m) while SONIC starts;
SIGUSR1 is the viewer's '9' and drops it (sets the band off; '9' itself toggles);
SIGRTMIN is the viewer's backspace, ``mj_resetData``: the robot stands straight-legged
on the floor at qpos0 and SONIC, which is not told, bends it into its stance (the case and
the bottle go back to their model poses, parked ``PARK_DX`` behind it). SIGUSR2 places the
case and the bottle in front of the robot as it stands now, the bottle upright
(``kill -USR2 $(cat <pid-file>)``); they start parked, so they appear only then.

The head camera is moved to the real D435 mounting and field of view (the transform comes
from the g1-lab station profile), so the g1-sim profile shares the real camera transform.
Frames go out on tcp://*:<port> in the composed-camera schema ASPIRE's G1 camera client
reads: ``ego_view`` RGB, ``ego_view_depth`` uint16 millimetres, ``intrinsics``, plus an
image-only ``third_view`` from a fixed camera ahead and to the right of the robot, with contact
points drawn (the viewer's 'c'). Each
message also carries ``sim_truth`` for checking runs; ASPIRE ignores it: object positions
in the torso frame, and per object the robot links that touched it since the previous
message as ``[peak normal force, x, y, z]`` with the contact point in the link's frame
(contacts are collected on every physics step), ``sim_time``, and ``unstable``, how often
MuJoCo has reset the model on a bad position, velocity or acceleration. Frames are rendered in
their own thread from a snapshot, so rendering never holds physics back from real time.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import signal
import tempfile
import threading
import time
import types

import msgpack
import msgpack_numpy
import mujoco
import numpy as np
import yaml
import zmq

ASPIRE_ROOT = Path(__file__).resolve().parents[2]
PROFILE = ASPIRE_ROOT / "src/cap_harness/configs/g1_real/g1-lab/station.yaml"
# The D435's 1280x720 RGB profile keeps its full ~70 deg horizontal view (640x480 crops it
# to ~56 deg); calibrated FOV 70.238 x 43.135 deg on the .223 D435i, so fx ~ fy ~ 910 px.
WIDTH, HEIGHT = 1280, 720
REAL_FY_PX = 910.0
MAX_DEPTH_M = 4.0  # beyond this the RealSense reports no return
# Scene, relative to the torso origin at load (the robot faces +x): a 0.84 m case whose
# top is at torso height with its near face 0.30 m ahead, and a 500 ml bottle on it.
CASE_NEAR_X, CASE_DEPTH, CASE_Y = 0.30, 0.40, (-0.25, 0.20)
BOTTLE_XY = (0.36, -0.06)
# The model (and so mj_resetData) keeps the case and the bottle this far behind the robot:
# they appear only when placed, after SONIC's startup, so a swinging arm cannot hit them.
PARK_DX = -20.0
# MuJoCo resets the whole model by itself, without a word, when a position, velocity or
# acceleration turns bad; the warning that fired and its index survive the reset.
UNSTABLE = (mujoco.mjtWarning.mjWARN_BADQPOS, mujoco.mjtWarning.mjWARN_BADQVEL, mujoco.mjtWarning.mjWARN_BADQACC)
# A fixed third-person camera ahead and to the right, aimed at the bottle area
# (published as image-only `third_view`): eye and target, torso frame.
THIRD_EYE, THIRD_TARGET, THIRD_FOVY = (0.95, -0.75, 0.40), (0.40, -0.08, 0.02), 60.0


def _look_at(eye: np.ndarray, target: np.ndarray) -> np.ndarray:
    """MuJoCo camera orientation (looks down -z, +y up) from eye to target, world up +z."""
    z = eye - target
    z = z / np.linalg.norm(z)
    x = np.cross([0.0, 0.0, 1.0], z)
    x = x / np.linalg.norm(x)
    y = np.cross(z, x)
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, np.column_stack([x, y, z]).ravel())
    return quat


def _third_view_pose(ahead, torso_z: float) -> tuple[np.ndarray, np.ndarray]:
    eye = np.array([*ahead(*THIRD_EYE[:2]), torso_z + THIRD_EYE[2]])
    target = np.array([*ahead(*THIRD_TARGET[:2]), torso_z + THIRD_TARGET[2]])
    return eye, _look_at(eye, target)


def _camera_pose() -> tuple[np.ndarray, np.ndarray]:
    """The real head camera in the torso frame, as a MuJoCo camera (looks down -z, +y up)."""
    rows = yaml.safe_load(PROFILE.read_text())["camera"]["base_from_camera"]
    t = np.asarray(rows, dtype=np.float64)
    # optical frame (z forward, x right, y down) -> MuJoCo camera frame: flip y and z
    rotation = t[:3, :3] @ np.diag([1.0, -1.0, -1.0])
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, rotation.ravel())
    return t[:3, 3], quat


def build_model(path: str, *, objects: bool, yaw_deg: float = 0.0) -> mujoco.MjModel:
    """The fork's scene with the real camera (and the objects), loaded from an XML file.

    The fork's simulator calls ``mj_saveLastXML``, which needs a model loaded from XML,
    so the edited spec is written to a temporary file (asset dirs made absolute) and
    loaded from there.
    """
    spec = mujoco.MjSpec.from_file(str(Path(path).resolve()))
    camera = spec.camera("head_camera")
    camera.pos, camera.quat = _camera_pose()
    camera.fovy = math.degrees(2.0 * math.atan(HEIGHT / 2.0 / REAL_FY_PX))
    if yaw_deg:  # start facing elsewhere (the real robot's heading at init is not zero)
        half = math.radians(yaw_deg) / 2.0
        spec.body("pelvis").quat = [math.cos(half), 0.0, 0.0, math.sin(half)]
    spec.visual.global_.offwidth = max(spec.visual.global_.offwidth, WIDTH)
    spec.visual.global_.offheight = max(spec.visual.global_.offheight, HEIGHT)
    if objects:
        _add_objects(spec)
    # MuJoCo's soft friction lets a held bottle creep down the fingers (0.8-1.0 cm per 6 s
    # of still hold, which run 7's agent read as a slip); a noslip pass stops it (+-0.04 cm).
    spec.option.noslip_iterations = 3
    base = Path(path).resolve().parent
    for attr in ("meshdir", "texturedir"):
        value = getattr(spec, attr)
        if value and not os.path.isabs(value):
            setattr(spec, attr, str(base / value))
    with tempfile.NamedTemporaryFile(
        "w", suffix=".xml", prefix="aspire_g1_sim_", delete=False
    ) as out:
        out.write(spec.to_xml())
    return mujoco.MjModel.from_xml_path(out.name)


def _add_objects(spec: mujoco.MjSpec) -> None:
    probe = spec.compile()
    data = mujoco.MjData(probe)
    mujoco.mj_forward(probe, data)
    torso = probe.body("torso_link").id
    tx, ty, tz = data.xpos[torso]
    fx, fy = data.xmat[torso].reshape(3, 3)[:2, 0]
    yaw = math.atan2(fy, fx)

    def ahead(x: float, y: float) -> list[float]:
        return [
            tx + math.cos(yaw) * x - math.sin(yaw) * y,
            ty + math.sin(yaw) * x + math.cos(yaw) * y,
        ]

    upright = [math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]
    world = spec.worldbody
    # A mocap body: immovable by contact, but re-placeable at runtime (reset).
    case = world.add_body(
        name="aspire_case",
        mocap=True,
        pos=[*ahead(PARK_DX + CASE_NEAR_X + CASE_DEPTH / 2, sum(CASE_Y) / 2), tz / 2],
        quat=upright,
    )
    case.add_geom(
        name="aspire_case_box",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[CASE_DEPTH / 2, (CASE_Y[1] - CASE_Y[0]) / 2, tz / 2],
        rgba=[0.06, 0.06, 0.07, 1.0],
    )
    eye, quat = _third_view_pose(ahead, tz)
    rig = world.add_body(
        name="aspire_third_view_rig", mocap=True, pos=eye.tolist(), quat=quat.tolist()
    )
    rig.add_camera(name="aspire_third_view", fovy=THIRD_FOVY)
    bottle = world.add_body(
        name="aspire_bottle", pos=[*ahead(PARK_DX + BOTTLE_XY[0], BOTTLE_XY[1]), tz + 0.075], quat=upright
    )
    bottle.add_freejoint(name="aspire_bottle_free")
    clear = [0.78, 0.88, 0.96, 1.0]
    for name, radius, half, z, rgba, mass in (
        ("body", 0.033, 0.075, 0.0, clear, 0.5),
        ("shoulder", 0.025, 0.012, 0.087, clear, 0.01),
        ("neck", 0.014, 0.012, 0.111, clear, 0.005),
        ("cap", 0.016, 0.009, 0.132, [0.05, 0.62, 0.55, 1.0], 0.005),
    ):
        bottle.add_geom(
            name=f"aspire_bottle_{name}",
            type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            size=[radius, half, 0.0],
            pos=[0.0, 0.0, z],
            rgba=rgba,
            mass=mass,
        )


class ContactLog:
    """Robot links touching each object, collected on every physics step.

    The robot's own legs and pelvis count as one more object, ``robot_legs``, touched
    only by forearms and hands: a hand caught on a thigh pushes the stance like an object.
    """

    def __init__(self) -> None:
        self._objects: dict[int, str] | None = None
        self._arms: set[int] = set()
        self._force = np.zeros(6)
        self.touches: dict[str, dict[str, float]] = {}

    def collect(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        if self._objects is None:
            self._objects = {
                g: name
                for name in ("aspire_case", "aspire_bottle")
                if (b := mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)) >= 0
                for g in range(model.ngeom)
                if model.geom_bodyid[g] == b
            }

            def under(*roots: str) -> set[int]:
                ids = {i for r in roots if (i := mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, r)) >= 0}
                for b in range(model.nbody):  # parents precede children in MuJoCo's body order
                    if model.body_parentid[b] in ids:
                        ids.add(b)
                return ids

            legs = under("left_hip_pitch_link", "right_hip_pitch_link")
            legs.add(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "pelvis"))
            self._objects.update({g: "robot_legs" for g in range(model.ngeom) if model.geom_bodyid[g] in legs})
            self._arms = under("left_elbow_link", "right_elbow_link")
        for i in range(data.ncon):
            contact = data.contact[i]
            pair = (contact.geom1, contact.geom2)
            hit = [self._objects.get(g) for g in pair]
            real = [h not in (None, "robot_legs") for h in hit]
            if real[0] or real[1]:  # a leg on the case counts for the case
                k = 0 if real[0] else 1
                if real[1 - k]:  # the other object
                    continue
            elif "robot_legs" in hit:
                k = hit.index("robot_legs")
                if model.geom_bodyid[pair[1 - k]] not in self._arms:
                    continue
            else:
                continue
            obj, other = hit[k], pair[1 - k]
            body = model.geom_bodyid[other]
            if body == 0:  # floor
                continue
            mujoco.mj_contactForce(model, data, i, self._force)
            link = model.body(body).name
            force = round(float(abs(self._force[0])), 2)
            peak = self.touches.setdefault(obj, {})
            if force >= peak.get(link, (0.0,))[0]:
                # where on the link: the contact point in the link's own frame
                local = data.xmat[body].reshape(3, 3).T @ (contact.pos - data.xpos[body])
                peak[link] = (force, *np.round(local, 3).tolist())

    def drain(self) -> dict[str, dict[str, float]]:
        touches, self.touches = self.touches, {}
        return touches


def merge_touches(older: dict, newer: dict) -> dict:
    """Both drains' touches in one, each link keeping its peak force (and where it was)."""
    merged = {obj: dict(links) for obj, links in older.items()}
    for obj, links in newer.items():
        peak = merged.setdefault(obj, {})
        for link, touch in links.items():
            if touch[0] >= peak.get(link, (0.0,))[0]:
                peak[link] = touch
    return merged


class RgbdPublisher:
    """Renders the head camera (RGB and depth) and publishes ASPIRE's camera schema."""

    def __init__(self, port: int, contacts: ContactLog, layout_file: Path | None) -> None:
        self._contacts = contacts
        self._layout_file = layout_file
        self._unstable = 0
        self._sock = zmq.Context.instance().socket(zmq.PUB)
        self._sock.setsockopt(zmq.SNDHWM, 3)
        self._sock.bind(f"tcp://*:{port}")
        self._rgb = self._depth = None
        # Rendering three 1280x720 views inline held physics to ~0.65x real time, and SONIC,
        # on the wall clock, lost its balance; the physics thread now only snapshots.
        self._latest: tuple | None = None
        self._ready = threading.Condition()
        self._snapshot: mujoco.MjData | None = None
        focal = REAL_FY_PX  # the field of view above is derived from it
        self._intrinsics = {
            "fx": focal, "fy": focal, "ppx": WIDTH / 2.0, "ppy": HEIGHT / 2.0,
            "width": WIDTH, "height": HEIGHT, "depth_scale": 0.001,
        }  # fmt: skip
        third_focal = HEIGHT / 2.0 / math.tan(math.radians(THIRD_FOVY) / 2.0)
        self._third_intrinsics = {**self._intrinsics, "fx": third_focal, "fy": third_focal}

    reset_requested = False
    robot_reset_requested = False
    band_on = staticmethod(lambda: None)  # set once the simulator exists

    def note_resets(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        """After every physics step: a reset between two published frames is still counted."""
        # The reset clears every counter and sets the one that fired to 1, so a second reset
        # reads 1 again: count the counters found set and clear them once read.
        if fired := [w for w in UNSTABLE if data.warning[w].number]:
            info = int(data.warning[fired[0]].lastinfo)
            if fired[0] == mujoco.mjtWarning.mjWARN_BADQPOS:  # a qpos address, not a DOF
                jnt = int(np.searchsorted(model.jnt_qposadr, info, side="right")) - 1
            else:
                jnt = int(model.dof_jntid[info])
            joint = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, jnt)
            print(f"[g1-sim] MuJoCo reset the model: {mujoco.mjtWarning(fired[0]).name} at index "
                  f"{info} ({joint}), sim time {data.time:.2f} s", flush=True)
            self._unstable += 1
            for w in fired:
                data.warning[w].number = 0

    def publish(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        if self.robot_reset_requested:  # the viewer's backspace, in the simulation thread
            self.robot_reset_requested = False
            mujoco.mj_resetData(model, data)
            mujoco.mj_forward(model, data)
            print("[g1-sim] robot reset to qpos0 (straight, on the floor)", flush=True)
        if self.reset_requested:  # applied here, in the simulation thread
            self.reset_requested = False
            bottle_xy = BOTTLE_XY
            if self._layout_file is not None and self._layout_file.exists():
                bottle_xy = tuple(
                    json.loads(self._layout_file.read_text()).get("bottle_xy", BOTTLE_XY)
                )
            _place_objects(model, data, bottle_xy)
        truth = {
            **_truth(model, data),
            "unstable": self._unstable,
            "contacts": self._contacts.drain(),
            "band": self.band_on(),
            "sim_time": round(float(data.time), 4),
        }
        with self._ready:  # the render thread takes the newest; an unrendered one is dropped
            if self._latest is not None:  # but its contacts ride on to the next published frame
                truth["contacts"] = merge_touches(self._latest[3]["contacts"], truth["contacts"])
            self._latest = (data.qpos.copy(), data.mocap_pos.copy(), data.mocap_quat.copy(), truth, time.time())
            self._ready.notify()
        if self._snapshot is None:
            self._snapshot = mujoco.MjData(model)
            threading.Thread(target=self._render_loop, args=(model,), daemon=True).start()

    def _render_loop(self, model: mujoco.MjModel) -> None:
        data = self._snapshot
        while True:
            with self._ready:
                self._ready.wait_for(lambda: self._latest is not None)
                (data.qpos[:], data.mocap_pos[:], data.mocap_quat[:], truth, stamp), self._latest = (
                    self._latest,
                    None,
                )
            mujoco.mj_kinematics(model, data)
            mujoco.mj_collision(model, data)  # the contacts the third view draws
            mujoco.mj_camlight(model, data)
            self._render(model, data, truth, stamp)

    def _render(self, model: mujoco.MjModel, data: mujoco.MjData, truth: dict, stamp: float) -> None:
        if self._rgb is None:  # GL contexts belong to the rendering thread
            # The third view shows contact points, the viewer's 'c', about 2 cm across so a hand
            # resting on the case shows at video size; the head camera stays clean for SAM3.
            model.vis.scale.contactwidth = 0.02 / model.stat.meansize
            model.vis.scale.contactheight = 0.005 / model.stat.meansize
            self._contacts_shown = mujoco.MjvOption()
            self._contacts_shown.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT] = True
            self._rgb = mujoco.Renderer(model, HEIGHT, WIDTH)
            self._depth = mujoco.Renderer(model, HEIGHT, WIDTH)
            self._depth.enable_depth_rendering()
        self._rgb.update_scene(data, camera="head_camera")
        self._depth.update_scene(data, camera="head_camera")
        rgb = self._rgb.render()
        depth = self._depth.render()
        third = None
        if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "aspire_third_view") >= 0:
            self._rgb.update_scene(data, camera="aspire_third_view", scene_option=self._contacts_shown)
            third = self._rgb.render()
        depth_mm = np.where(depth < MAX_DEPTH_M, np.round(depth * 1000.0), 0).astype(np.uint16)
        message = {
            "timestamps": {"ego_view": stamp},
            "images": {
                "ego_view": rgb,
                "ego_view_depth": depth_mm,
                **({"third_view": third} if third is not None else {}),
            },
            "intrinsics": {"ego_view": self._intrinsics, "third_view": self._third_intrinsics},
            "sim_truth": truth,
        }
        self._sock.send(msgpack.packb(message, default=msgpack_numpy.encode, use_bin_type=True))


def _place_objects(
    model: mujoco.MjModel, data: mujoco.MjData, bottle_xy: tuple[float, float] = BOTTLE_XY
) -> None:
    """The case and the upright bottle at their layout relative to the torso's current pose."""
    case = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "aspire_case")
    joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "aspire_bottle_free")
    if case < 0 or joint < 0:
        return
    torso = model.body("torso_link").id
    heading = data.xmat[torso].reshape(3, 3)[:, 0]
    yaw = math.atan2(heading[1], heading[0])
    c, s = math.cos(yaw), math.sin(yaw)
    origin = data.xpos[torso]

    def ahead(x: float, y: float) -> np.ndarray:
        return origin[:2] + np.array([c * x - s * y, s * x + c * y])

    upright = np.array([math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)])
    mocap = model.body_mocapid[case]
    half_height = float(model.geom_size[model.body_geomadr[case]][2])
    data.mocap_pos[mocap] = [*ahead(CASE_NEAR_X + CASE_DEPTH / 2, sum(CASE_Y) / 2), half_height]
    data.mocap_quat[mocap] = upright
    rig = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "aspire_third_view_rig")
    if rig >= 0:
        eye, quat = _third_view_pose(ahead, float(origin[2]))
        data.mocap_pos[model.body_mocapid[rig]] = eye
        data.mocap_quat[model.body_mocapid[rig]] = quat
    qpos, dof = model.jnt_qposadr[joint], model.jnt_dofadr[joint]
    data.qpos[qpos : qpos + 3] = [*ahead(*bottle_xy), 2 * half_height + 0.076]
    data.qpos[qpos + 3 : qpos + 7] = upright
    data.qvel[dof : dof + 6] = 0.0
    print(
        f"[g1-sim] case and bottle placed in front of the robot (yaw {math.degrees(yaw):+.1f} deg, "
        f"bottle at {bottle_xy})",
        flush=True,
    )


def _truth(model: mujoco.MjModel, data: mujoco.MjData) -> dict[str, list[float]]:
    """Object positions in the torso frame (what ASPIRE's localization should find)."""
    torso = model.body("torso_link").id
    rotation, origin = data.xmat[torso].reshape(3, 3), data.xpos[torso]
    truth = {}
    for name in ("aspire_bottle", "aspire_case"):
        body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
        if body >= 0:
            truth[name] = (rotation.T @ (data.xpos[body] - origin)).round(4).tolist()
            if name == "aspire_bottle":  # 1.0 upright, 0.0 lying on its side
                truth["aspire_bottle_upright"] = round(float(data.xmat[body][8]), 3)
                truth["aspire_bottle_world"] = data.xpos[body].round(4).tolist()
    # the torso in the world: how far SONIC moves the frame everything is expressed in
    pitch = math.degrees(math.asin(-float(np.clip(rotation[2, 0], -1, 1))))
    roll = math.degrees(math.atan2(rotation[2, 1], rotation[2, 2]))
    yaw = math.degrees(math.atan2(rotation[1, 0], rotation[0, 0]))
    truth["torso_world"] = [*origin.round(4).tolist(), round(pitch, 2), round(roll, 2), round(yaw, 2)]
    # settled = upright pelvis at its standing height with both soles on the floor
    pelvis = model.body("pelvis").id
    truth["pelvis_z"] = round(float(data.xpos[pelvis][2]), 4)
    truth["pelvis_tilt_deg"] = round(math.degrees(math.acos(float(np.clip(data.xmat[pelvis][8], -1, 1)))), 2)
    feet = [model.body(f"{side}_ankle_roll_link").id for side in ("left", "right")]
    on_floor = [False, False]
    for contact in data.contact[: data.ncon]:
        bodies = {int(model.geom_bodyid[contact.geom1]), int(model.geom_bodyid[contact.geom2])}
        for i, foot in enumerate(feet):
            on_floor[i] |= bodies == {0, foot}
    truth["feet_on_floor"] = on_floor
    return truth


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--port", type=int, default=5555)
    parser.add_argument("--fps", type=float, default=15.0)
    parser.add_argument("--no-objects", action="store_true", help="robot only, no case or bottle")
    parser.add_argument("--pid-file", type=Path)
    parser.add_argument("--yaw-deg", type=float, default=0.0, help="initial heading of the robot")
    parser.add_argument(
        "--layout-file", type=Path, help='JSON {"bottle_xy": [x, y]} (torso frame) read on reset'
    )
    args = parser.parse_args()

    from gear_sonic.utils.mujoco_sim import base_sim
    from gear_sonic.utils.mujoco_sim.configs import SimLoopConfig
    from gear_sonic.utils.mujoco_sim.simulator_factory import SimulatorFactory, init_channel

    # Swap the scene: base_sim loads it with mujoco.MjModel.from_xml_path.
    loader = types.SimpleNamespace(
        from_xml_path=lambda path: build_model(
            path, objects=not args.no_objects, yaw_deg=args.yaw_deg
        )
    )
    proxy = types.ModuleType("mujoco")
    proxy.__dict__.update(mujoco.__dict__)
    proxy.MjModel = loader
    base_sim.mujoco = proxy

    if args.yaw_deg:
        # The elastic band springs the torso's orientation toward identity, which would
        # turn the hanging robot back to yaw 0 before engage; aim it at the start heading.
        from gear_sonic.utils.mujoco_sim import unitree_sdk2py_bridge as bridge
        from scipy.spatial.transform import Rotation

        to_start = Rotation.from_euler("z", args.yaw_deg, degrees=True).inv()
        advance = bridge.ElasticBand.Advance

        def advance_toward_start(band: object, pose: np.ndarray) -> np.ndarray:
            pose = np.array(pose, dtype=float)
            w, x, y, z = pose[3:7]
            # error in the world frame (the band's torque is a world-frame torque)
            qx, qy, qz, qw = (Rotation.from_quat([x, y, z, w]) * to_start).as_quat()
            pose[3:7] = [qw, qx, qy, qz]
            return advance(band, pose)

        bridge.ElasticBand.Advance = advance_toward_start

    contacts = ContactLog()
    step = base_sim.DefaultEnv.sim_step

    def sim_step(env: object) -> None:
        step(env)  # one mj_step
        contacts.collect(env.mj_model, env.mj_data)
        publisher.note_resets(env.mj_model, env.mj_data)

    base_sim.DefaultEnv.sim_step = sim_step
    publisher = RgbdPublisher(args.port, contacts, args.layout_file)
    base_sim.DefaultEnv.update_render_caches = lambda env: publisher.publish(
        env.mj_model, env.mj_data
    )

    config = SimLoopConfig().load_wbc_yaml()
    config.update(ENV_NAME="default", IMAGE_DT=1.0 / args.fps)
    init_channel(config=config)
    sim = SimulatorFactory.create_simulator(
        config=config,
        env_name="default",
        onscreen=False,
        offscreen=False,
        enable_image_publish=False,
    )

    publisher.band_on = lambda: bool(
        getattr(getattr(sim.sim_env, "elastic_band", None), "enable", False)
    )

    def drop(*_: object) -> None:
        band = getattr(sim.sim_env, "elastic_band", None)
        if band is not None:
            band.enable = False
            print("[g1-sim] elastic band off", flush=True)

    def reset_robot(*_: object) -> None:
        publisher.robot_reset_requested = True

    def reset_bottle(*_: object) -> None:
        publisher.reset_requested = True

    signal.signal(signal.SIGUSR1, drop)
    signal.signal(signal.SIGUSR2, reset_bottle)
    signal.signal(signal.SIGRTMIN, reset_robot)
    if args.pid_file:
        args.pid_file.write_text(str(os.getpid()))
    print(
        f"[g1-sim] running; RGB-D on tcp://*:{args.port}; SIGUSR1 drops the robot, "
        "SIGRTMIN resets it standing, SIGUSR2 places the case and the bottle",
        flush=True,
    )
    SimulatorFactory.start_simulator(sim, as_thread=False, enable_image_publish=False)


if __name__ == "__main__":
    main()
