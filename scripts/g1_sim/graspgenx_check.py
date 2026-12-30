"""GraspGenX grasps on the sim bottle, executed and judged by sim truth.

Needs the sim with a CAP server that has a GraspGenX provider:
``GRASPGENX_URL=tcp://127.0.0.1:5586 scripts/g1_sim.sh smoke --keep``. Each trial resets the
layout, homes, asks ``cap_plan_grasps`` for candidates, prints how the best ones compare
with the bottle skill's site (level side grasp), then runs the first candidate the arm
reaches, raised to the skill's site if it is lower, the way the bottle skill does: off the
case corner Home leaves the hand at, up beside the case in the grasp's orientation, via a point
at the pre-grasp height nearer the body, to 4 cm above a point 8 cm back along its approach
(the skill rises 12 cm, out of reach for these higher grasps),
re-localize the bottle there and shift the grasp by how far it moved in the torso frame (SONIC
turns the torso as the arm reaches), then down, in by 4/2/0 cm, close, lift 5 cm, put back,
open, back away.

    .venv-system2/bin/python scripts/g1_sim/graspgenx_check.py --trials 3
"""

from __future__ import annotations

import argparse
import asyncio
import math
from pathlib import Path
import subprocess
import time

from mcp import ClientSession
from mcp.client.streamable_http import streamablehttp_client
import numpy as np
from scipy.spatial.transform import Rotation

import experiments as ex
import smoke

ROOT = Path(__file__).resolve().parents[2]
STRATEGY = {"ik_solver": "mink", "trajectory_planner": "interpolation"}
FALLEN_M = 0.6  # pelvis height; the robot stands at about 0.78 m
# ponytail: one threshold between the H100 sim's 0.91x and the 0.73x at which the workstation's
# SONIC fell; work-42's Isaac harness voids on step-lag p99 instead.
SLOWEST_RTF = 0.8
# The first reach rises close to the body before it goes out over the case: interpolating
# the joints straight from Home swings the fingertips into the case's near edge, which at
# 65 N made MuJoCo reset the whole model (11-09). The hand first goes to the pre-grasp height
# pulled back toward the body by the first of these the IK reaches with the grasp's
# orientation, then in level. (Above the pre-grasp is out of reach: 4-7 cm short at 8 cm up.)
HOVER_BACK_M = (0.12, 0.08, 0.04)
# Home leaves the right fingertips at the case's near right corner, below its top (in it by
# 0.8 cm in the full-body model): rising from there they scraped it (11-24 N, every trial 11-09).
# The hand first leaves by the first of these offsets the planner accepts; offline none
# brings it nearer the legs than Home (going back alone takes the thumb to the hip, refused).
HOME_CLEAR_M = ((-0.03, -0.04, 0.08), (0.0, -0.04, 0.04), (-0.02, -0.04, 0.06))


class Fell(Exception):
    """The robot fell. The sim's own fall reset then puts it back without telling SONIC, which
    falls again in a loop, so nothing after the first fall means anything.
    """


def approach_axis(quat_wxyz) -> np.ndarray:
    """The palm normal (site +y), the direction the hand moves in to grasp."""
    w, x, y, z = quat_wxyz
    return Rotation.from_quat([x, y, z, w]).apply([0.0, 1.0, 0.0])


async def call(s, name, args=None) -> dict:
    return smoke._terminal(await smoke._call(s, name, args or {}))


async def move(s, position, quat) -> tuple[bool, float, float]:
    """Executed (controller_failed included), and the final position (m) and orientation
    (rad) errors; NaN when not reported. Success means the orientation is within 10 deg.
    """
    r = await call(s, "cap_move_to_pose", {
        "arm": "right", "max_steps": 300, "strategy": STRATEGY,
        "target_pose": {"position": [float(v) for v in position],
                        "quaternion_wxyz": [float(v) for v in quat], "frame": "torso"},
    })
    error = r.get("error") or {}
    code = error.get("code")
    err = (r.get("final_errors") or {}).get("right")
    rot = 0.0 if code is None else (error.get("details") or {}).get("orientation_error_rad")
    if code not in (None, "controller_failed"):
        print(f"    move refused: {code}: {error.get('message', '')[:160]}", flush=True)
    nan = float("nan")
    return (
        code in (None, "controller_failed"),
        nan if err is None else float(err),
        nan if rot is None else float(rot),
    )


def skill_site(c) -> np.ndarray:
    d = np.hypot(c[0], c[1])
    a = np.asarray(c[:2]) + 0.03 * np.asarray(c[:2]) / d
    return np.array([a[0] + 0.06, a[1] - 0.053, c[2] - 0.03])


async def bottle_center(s) -> np.ndarray | None:
    """SAM3's bottle center, one retry; None when both fail (scores run 0.03-0.05 in the sim)."""
    for _ in range(2):
        loc = await call(s, "cap_localize_object", {
            "query": "water bottle", "camera_name": "ego_view", "target_frame": "torso"})
        loc = loc.get("result", loc)
        seg = loc.get("segmentation") or {}
        print(f"    localize: score {seg.get('score')}, box {np.round(seg.get('box_xyxy') or [], 0)}, "
              f"error {(loc.get('error') or {}).get('code')}", flush=True)
        if loc.get("geometry"):
            return np.asarray(loc["geometry"]["pose"]["position"])
    return None


async def trial(s, truth: ex.SimTruth, index: int, max_tries: int) -> dict:
    """One trial with the sim's health since its start: ``fell`` ends it at the first fall, and
    ``void`` marks a sim that ran too slowly for SONIC to be judged.
    """
    since = time.monotonic()
    case: list = []  # [move number, {robot link: peak force N}] for each move that touched the case
    try:
        result = await _attempt(s, truth, index, max_tries, since, case)
    except Fell:
        result = {"trial": index, "case_touches": case}
    # Judged on the whole trial, not only around each move: a fall during the last wait
    # raises nothing. A fall is an observed pelvis height; a trial whose sim truth did not
    # cover it (none, or a gap past 1 s) or whose sim ran slow is void, with the reason.
    health = truth.health(since)
    lowest, rtf, gap = health["lowest_pelvis_m"], health["slowest_rtf"], health["max_gap_s"]
    # A MuJoCo reset (bad qpos/qvel/qacc) puts the robot back at its start pose: the trial's
    # physics are lost, a failure of its own (often a hand driven into the case), not a slow sim.
    if math.isnan(lowest):  # not one sample
        reason = "no sim truth"
    elif gap > 1.0:
        reason = f"sim truth missing for {gap:.1f} s"
    elif not rtf >= SLOWEST_RTF:
        reason = f"sim at {rtf:.2f}x real time"
    else:
        reason = None
    return {
        **result, "fell": lowest < FALLEN_M, "lowest_pelvis_m": round(lowest, 3),
        "slowest_rtf": round(rtf, 2), "sim_resets": health["sim_resets"],
        "void": reason is not None, "void_reason": reason,
    }


def reached(result: tuple[bool, float, float]) -> bool:
    """Executed and at the pose: within 3 cm and 10 deg (controller_failed still returns)."""
    return result[0] and result[1] < 0.03 and result[2] <= math.radians(10.0)


async def _attempt(
    s, truth: ex.SimTruth, index: int, max_tries: int, since: float, case: list
) -> dict:
    moves = [0]

    def standing() -> None:
        """Checked before every command and after it: nothing is sent to a fallen robot."""
        if truth.health(since)["lowest_pelvis_m"] < FALLEN_M:
            raise Fell

    async def act(name, args=None) -> dict:
        standing()
        result = await call(s, name, args)
        standing()
        return result

    async def go(position, quat):
        standing()
        start, moves[0] = time.monotonic(), moves[0] + 1
        result = await move(s, position, quat)
        if hit := truth.touches("aspire_case", start):
            case.append([moves[0], {link: round(v[0], 1) for link, v in hit.items()}])
        standing()
        return result

    async def first_reached(points, quat):
        for point in points:
            if reached(await go(point, quat)):
                return np.asarray(point)
        return None

    # Home first: a reset with the arm still out over the case places the case into it.
    home = await act("cap_program_go_home")
    subprocess.run(["scripts/g1_sim.sh", "reset"], cwd=ROOT, check=True, capture_output=True)
    time.sleep(3.0)
    # Torso height and pitch/roll at plan time: the reset re-places only the case and the
    # bottle, so a crouch or lunge left by an earlier trial carries over.
    base = {"trial": index, "stance": [round(v, 3) for v in truth.latest["torso_world"][2:5]]}
    plan = await call(s, "cap_plan_grasps", {"query": "water bottle", "max_candidates": 12})
    grasps = plan.get("grasps") or (plan.get("result") or {}).get("grasps") or []
    print(f"  plan: {len(grasps)} candidates, {plan.get('diagnostics')}", flush=True)
    if not plan.get("ok") or not grasps:
        error = plan.get("error")  # a dict from the tool, a bare string from the transport
        return {**base, "perception_failure": error.get("message") if isinstance(error, dict) else error}
    # The reference for re-localizing is where the plan's own mask put the bottle: a second
    # SAM3 call at Home sometimes picks another region (scores 0.01-0.04).
    reference = (plan.get("diagnostics") or {}).get("object_position")
    c0 = np.asarray(reference) if reference else await bottle_center(s)
    if c0 is None:
        return {**base, "perception_failure": "localize_object failed twice at Home"}
    site = skill_site(c0)
    for rank, g in enumerate(grasps[:5]):
        p, q = np.asarray(g["pose"]["position"]), g["pose"]["quaternion_wxyz"]
        a = approach_axis(q)
        print(f"  #{rank} score {g['score']:.2f} pos {np.round(p, 3)} approach {np.round(a, 2)} "
              f"(elev {np.degrees(np.arcsin(-a[2])):+.0f} deg) | skill site {np.round(site, 3)}, "
              f"off {np.linalg.norm(p - site) * 100:.1f} cm", flush=True)
    start = np.asarray(truth.latest["aspire_bottle_world"])
    feet = np.asarray(truth.latest["torso_world"][:2])  # a step shows here; the trial is then void
    for rank, g in enumerate(grasps[:max_tries]):
        p, q = np.asarray(g["pose"]["position"]), g["pose"]["quaternion_wxyz"]
        a = approach_axis(q)
        # No lower than the bottle skill's site: a grasp low on the bottle puts the bottom of
        # the hand on the case, where friction holds it short of the bottle (trial 6, 11-09).
        if p[2] < site[2]:
            print(f"  #{rank} raised {(site[2] - p[2]) * 100:.1f} cm to the skill's height", flush=True)
            p = np.array([p[0], p[1], site[2]])
        pre = p - 0.08 * a + [0, 0, 0.04]
        r = ((home.get("terminal_state") or {}).get("end_effector_poses") or {}).get("right")
        if r is None:  # a Home that failed has no pose to start the detours from
            return {**base, "home_failure": home.get("error")}
        h, home_q = np.asarray(r["position"]), r["quaternion_wxyz"]
        # Each detour is what keeps the hand off the case: with none reached, the next reach
        # would take the path that scraped it, so the candidate is skipped instead.
        h = await first_reached([h + clear for clear in HOME_CLEAR_M], home_q)
        # Up beside the case to the pre-grasp height in the grasp's orientation: the hand's turn
        # from hanging to level then happens before it is over the case, not across its corner.
        if (
            h is None
            or not reached(await go([h[0], h[1], pre[2]], q))
            or await first_reached([pre - [back, 0, 0] for back in HOVER_BACK_M], q) is None
        ):
            print(f"  #{rank} no detour off the case reached; next", flush=True)
            home = await act("cap_program_go_home")
            continue
        ok, err, _ = await go(pre, q)
        c1 = await bottle_center(s) if ok else None
        shift = np.zeros(3) if c1 is None else c1 - c0
        # ponytail: a localization jump past 10 cm is taken as a SAM3 miss, not body motion.
        if np.linalg.norm(shift) > 0.10:
            print(f"  #{rank} re-localized {np.round(shift, 3)} m away; keeping the plan", flush=True)
            shift = np.zeros(3)
        p = p + shift
        if ok:
            ok, err, _ = await go(p - 0.08 * a + [0, 0, 0.04], q)
        if ok:
            ok, err, _ = await go(p - 0.08 * a, q)
        if not ok or not err < 0.03:
            print(f"  #{rank} pre-grasp not reached (error {err:.3f} m); next", flush=True)
            home = await act("cap_program_go_home")
            continue
        for back in (0.04, 0.02, 0.0):
            await go(p - back * a, q)
        close = await act("cap_close_gripper", {"arm": "right"})
        dg = close.get("diagnostics", {})
        h = close["terminal_state"]["end_effector_poses"]["right"]
        await go(np.asarray(h["position"]) + [0, 0, 0.05], h["quaternion_wxyz"])
        top = np.asarray(truth.latest["aspire_bottle_world"])
        await go(h["position"], h["quaternion_wxyz"])
        await act("cap_open_gripper", {"arm": "right"})
        await go(np.asarray(h["position"]) - 0.08 * a, h["quaternion_wxyz"])
        time.sleep(1.0)
        end = np.asarray(truth.latest["aspire_bottle_world"])
        return {
            **base, "rank": rank, "score": round(g["score"], 3),
            "shift_cm": np.round(shift * 100, 1).tolist(),
            "approach": np.round(a, 2).tolist(), "contact": dg.get("contact"),
            "rise_cm": round((top[2] - start[2]) * 100, 1),
            "upright": round(float(truth.latest.get("aspire_bottle_upright", 1.0)), 3),
            "placement_cm": round(float(np.hypot(*(end[:2] - start[:2]))) * 100, 1),
            "torso_moved_cm": round(float(np.hypot(*(truth.latest["torso_world"][:2] - feet))) * 100, 1),
            "case_touches": case,
        }
    return {**base, "error": f"none of the first {max_tries} candidates reached"}


async def main_async(args) -> None:
    truth = ex.SimTruth(5575)
    time.sleep(1.0)
    async with streamablehttp_client("http://127.0.0.1:8223/mcp/") as (r, w, _):
        async with ClientSession(r, w) as s:
            await s.initialize()
            for index in range(1, args.trials + 1):
                print(await trial(s, truth, index, args.max_tries), flush=True)
            await call(s, "cap_program_go_home")
    truth.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--max-tries", type=int, default=4, help="candidates to try per trial")
    asyncio.run(main_async(parser.parse_args()))


if __name__ == "__main__":
    main()
