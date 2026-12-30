# Real G1 operator runbook

A Unitree G1 is balanced by NVIDIA GEAR-SONIC while ASPIRE streams the two 7-joint
arms and the Dex3 hands over SONIC's ZMQ planner topic. This runbook covers the G1
station; the YAM equivalent is [System 2 operator runbook](system2.md). The agent
side is [CAP tool usage](../.agents/skills/cap-tool-usage/SKILL.md) (section "G1
station") and [the bottle task](../examples/g1_real/bottle_pick/TASK_CONTEXT.md).

Steps marked **Pending operator run** need the robot or the SONIC MuJoCo loop and
have not been run; fill in the result placeholders when you do.

## 1. Topology

| Service | Host | Port | Direction |
| --- | --- | --- | --- |
| ASPIRE SONIC command PUB (`command`, `planner`) | workstation `192.168.0.62` | 5556 | PC2 `deploy.sh` connects |
| SONIC feedback PUB `g1_debug` | PC2 `unitree@192.168.0.223` | 5557 | ASPIRE SUB |
| Composed camera PUB (RGB + aligned depth) | PC2 | 5555 | ASPIRE SUB |
| SAM3 | `192.168.75.174` (`h100_174`), GPU 3, Docker container `jihun-aspire-sam3-174-gpu3-261020` | 8114 | ASPIRE HTTP |
| cuRobo | `192.168.75.174` (`h100_174`), GPU 4, Docker container `jihun-aspire-curobo-174-gpu4-261106` | 8118 | ASPIRE HTTP |
| CAP MCP / Viser | `.62` | 8222 / 8080 | agent / operator |

SAM3 runs from `docker/sam3.Dockerfile` (image `jihun-aspire-sam3:<commit>`, built
on the host from a clone under `~/aspire-sam3/ASPIRE`). The gated weights are a
read-only Hugging Face cache at `~/aspire-sam3/hf`, streamed from the workstation, so
the shared `kube` account holds no token; the container runs offline with
`--restart unless-stopped`. Check it with
`curl --noproxy '*' http://192.168.75.174:8114/healthz`. Verified 2026-10-20 on a
live frame: "water bottle" 0.96 and "black box" 0.91, and the floor back-projects
level at 0.84 m below the torso origin, so the model's camera transform holds.

Depth cleanup in the workstation's camera client (2026-10-20): pixels on depth jumps
(RealSense flying pixels) are dropped, and with `camera.floor_below_z_m` set the floor
is fitted as a plane in every frame and dropped too, so localization and planning
never see it. The System 2 viewer shows the main camera's depth next to its RGB view
(near red, far blue over 0.3 to 1.5 m, black where there is no depth or it was
dropped). The depth view is for the operator; the agent still receives RGB only.

**Main robot (PC2 `192.168.0.222`, `ssh pc2_222`, Dex3), set up 2026-10-20.** Use
`--station g1-222` (same profile as `g1-lab` with the .222 hosts). Its checkout is
NVlabs `087f9ac` with local edits; the camera package now carries the fork's depth
patch (`6a1741c`), and the local camera edits it replaced (device selection, frame
rate, depth switch, all included in the patch except a 30 fps default) are backed up
in `~/aspire-backup-20261020` on .222. Another stack's `g1_head_camera_server.py`
(`/dev/video4`, "egocentric") also serves port 5555 there and holds the RealSense;
stop it before starting ASPIRE's camera server (section 2). The deploy there
publishes `init_base_quat`, which the heading fix uses.

**Choosing the robot.** Both launchers take `--robot 222` (main robot, Dex3) or
`--robot 223` (rubber hands). The server maps it to `--benchmark g1_real --station
g1-222` or `g1-lab`; the agent launcher tells the agent which hands it has and which
recipe applies, and on 223 does not pre-approve the gripper and hand tools:

```bash
scripts/start_system2.sh --robot 222 --allow-motion --viser-port 8081 \
  --sam3-url http://192.168.75.174:8114 --curobo-url http://192.168.75.174:8118
scripts/start_system2_agent.sh --robot 222 --allow-motion
```

**Home retreat (2026-10-20).** Home from a raised hand (more than 5 cm above its
home height) first lifts it 8 cm (4 cm or none if out of reach), brings it back over
its home position at that height, and lowers it straight down, in 2 cm IK waypoints
at 0.10 m/s, before the usual joint move; the result reports `retreat_waypoints`.
A Home from over a work surface therefore takes about 8 s. The straight joint-space
Home it replaces swept the hand down into the box after a bottle placement.

Only one process can bind 5556 on the workstation. **Stop the PICO manager / XR
bridge on `.62` before starting ASPIRE.** If SAM3/cuRobo run on another GPU host,
point `sam3_url` / `curobo_url` there (profile fields, or `--sam3-url` /
`--curobo-url`).

## 2. Start order

1. Stop any PICO manager / XR bridge on `.62`.
2. PC2, camera. PC2's checkout (`~/GR00T-WholeBodyControl`, NVlabs `main` plus
   uncommitted deploy edits that the built binary depends on) carries the fork's
   RealSense depth patch as an overlay of `gear_sonic/camera/` from fork commit
   `6a1741c` (deployed 2026-10-19; `git status` shows the three files modified,
   `git checkout -- gear_sonic/camera` reverts). RealSense init takes about 20 s
   before the port binds:

   ```bash
   tmux new-session -d -s gr00t_camera_5555 "cd ~/GR00T-WholeBodyControl && ~/GR00T-WholeBodyControl/.venv_camera/bin/python -u -m gear_sonic.camera.composed_camera --ego-view-camera realsense --realsense-enable-depth --realsense-color-width 1280 --realsense-color-height 720 --realsense-fps 15 --fps 15 --port 5555 > /tmp/gr00t_camera_5555.log 2>&1"
   tail -f /tmp/gr00t_camera_5555.log   # until "Sensor server running at tcp://*:5555"
   ```

   Verified 2026-10-19 from the workstation: 640x480 RGB, aligned depth (all
   pixels valid, 1.2 to 3.0 m in the lab), fx 606.6 / fy 607.1, about 15 Hz.

   **RGB at 1280x720 (2026-10-22, not yet run on the robot):** 640x480 crops the D435's
   color view to 55.6 deg horizontally; 1280x720 keeps 70.2 deg (calibrated on the .223
   D435i, camera review in the fork's `docs/artifacts/camera-review-20261019/`). The
   agent works at a few seconds per step, so frame rate does not limit accuracy;
   resolution and field of view do (SAM3 masks, localization, what the agent sees).
   The resolution options need fork commit `8ead375` (`--realsense-color-width/height`,
   `--realsense-depth-width/height`; defaults unchanged) overlaid on PC2. Both cameras
   currently link at USB 2 (480 Mb/s), where 1280x720 RGB runs at up to 15 fps, so set
   `--realsense-fps 15` and the publisher `--fps 15`; on USB 3 it can run at 30. Depth
   stays 640x480 (78.7 deg wide, so it covers the whole color view) and is aligned to
   the 1280x720 color image. Check the intrinsics in the first messages (fx and fy
   about 910) and the delivered rate. Agent images are now sent at up to 1280 px (was
   960), and the sim renders 1280x720 with the same intrinsics.

3. PC2, deploy; wait for `Init done`:

   ```bash
   cd gear_sonic_deploy && ./deploy.sh --input-type zmq_manager --output-type zmq --zmq-host 192.168.0.62 real
   ```

   (The fork's interactive `scripts/preflight.sh` safety checklist is not in PC2's
   checkout; run through its items by hand: harness, 3 m clear zone, spotter,
   keyboard `O` drilled.)

4. Workstation, providers (skip if running on the other GPU host):

   ```bash
   scripts/supervise_services.sh --providers sam3,curobo --profile "$ASPIRE_PROFILE"
   ```

5. Workstation, CAP MCP. This binds 5556, and with `--engage` runs the engage
   sequence (below) at server startup: it waits for fresh feedback, holds the
   measured pose, and sends `start` once.

   ```bash
   scripts/start_system2.sh --benchmark g1_real --station g1-lab \
     --station-config-root <root> --allow-motion --engage \
     --sam3-url http://127.0.0.1:8114 --curobo-url http://127.0.0.1:8118
   ```

   `--engage` requires `--allow-motion`; the server exits non-zero when the
   feedback is stale. On `.62` port 8080 belongs to a Docker container, so add
   `--viser-port 8081` (or `--no-viser`). Without `--engage` nothing is sent until the operator
   presses the **Engage SONIC** button on the Viser page (http://127.0.0.1:8080,
   camera-only for G1). The same button re-engages after a feedback outage.
6. Operator confirms the robot stands in PLANNER idle with fresh feedback. The
   keep-alive is now live.
7. Attach the agent; it homes once and reports READY:

   ```bash
   scripts/start_system2_agent.sh --allow-motion
   ```

## 3. Engage

**Heading (fixed 2026-10-19).** The first real engage turned the robot 90 deg
left. SONIC's planner reads `facing` in a frame whose yaw zero is the heading
the policy initialised with, and ASPIRE was sending the raw IMU yaw. The body
client now sends the IMU yaw relative to `reference_heading_quat` (fork deploy
builds, while `planner_reference_active`) or `init_base_quat` + `delta_heading`
(older builds such as PC2's), and zero when neither is published, which holds the
planner's own heading. Sim cannot catch this (the sim robot starts at yaw zero),
so the first engage after any change here is done with the robot **hanging,
feet off the floor**: the legs must stay still, not step or turn.

**First engage on a fresh deploy (fixed 2026-10-19).** SONIC publishes no
feedback before `start`, so ASPIRE cannot know where the arms are. It used to
stream the profile home blind before `start`, and SONIC's first control tick
drove the arms straight there from wherever they hung: an abrupt jump, and the
arms were still moving when the first plan ran (`stale_plan`). Now the first
engage sends `start` alone, lets SONIC bring the arms up through its own idle
motion, waits for feedback and for the arms to be still (below 0.1 rad/s for
0.3 s, at most 5 s), then seeds the stream from the measured pose. Expect
SONIC's normal start motion, then nothing from ASPIRE until a command.

**After a PC2 reboot** the camera server is gone (its tmux session and
`/tmp` log do not survive); restart it as in section 2 before any run that
reads images, including the acceptance segments, which build observations.

In `zmq_manager` mode SONIC has no `]` start key. ASPIRE's operator-only engage path
waits for fresh feedback, streams a hold at the measured pose for 0.2 s, sends
`command{start=1, planner=1}` once, then starts the 50 Hz keep-alive. SONIC drops
the arms to its idle pose after 1 s of silence, which is why the keep-alive exists.
Engage runs from `--engage` at startup or the Viser button; the batch runner
(`cap-harness run`) engages on `--allow-motion`. A second engage on a healthy stream
sends nothing (`already_engaged`). After a feedback outage the keep-alive resumes by
holding the measured pose (SONIC idled the arms meanwhile, so the pre-outage target
is not re-sent), and the Viser button runs the full hold plus `start` again. The
agent cannot engage. ASPIRE never sends `stop`.

## 4. Preflight gates

All must hold before an agent task:

- feedback age < 100 ms
- both hands at the open pose
- home residual <= 0.03 rad
- camera age < 500 ms with depth present
- SAM3 and cuRobo `/healthz` ok
- `planner_reference_active == 1`

```bash
curl --noproxy '*' --fail --silent --show-error http://127.0.0.1:8114/healthz
curl --noproxy '*' --fail --silent --show-error http://127.0.0.1:8118/healthz
curl --noproxy '*' --fail --silent --show-error http://127.0.0.1:8222/health
```

## 5. Stop

Place or release held objects first, then press `O` on PC2 (or PICO A+B+X+Y), then
stop MCP. Keyboard `O` and PICO A+B+X+Y remain the e-stops; stopping ASPIRE is not
one, and the arms drop to SONIC's idle pose within 1 s of it exiting.

## 6. Off-robot checks

### cuRobo model

```bash
scripts/supervise_services.sh --providers curobo --profile "$ASPIRE_PROFILE"
```

From `.venv-system2`, build a `RobotPlanningContext` as
`G1RealAdapter.get_planning_context()` does (model `g1_real`, per-arm `joint_names`,
identity bases, `end_effector_links {side: f"{side}_grasp"}`), then call
`CuRoboProvider(base_url="http://127.0.0.1:8118", control_period_s=0.02).solve_ik(...)`
for the right arm's own home pose (from `G1Kinematics.forward_kinematics`). Expect
`ok=True`. Then `plan_to_pose` to the home pose + `[0.05, 0, 0.05]`: expect
`ok=True` and `len(trajectory.joint_positions) <= 120`.

Result (2026-10-20, service in Docker on `h100_174` GPU 2, image built from
`docker/curobo.Dockerfile`): IK for the right arm's home pose `ok` (about 60 s on the
first call while cuRobo compiles its kernels, then 0.02 s); `plan_to_pose` to home +
`[0.05, 0, 0.05]` `ok` with 127 waypoints, more than the default `max_steps` of 120,
so pass `max_steps: 300` with cuRobo. The smoke found that the G1 model had no
`collision_link_names`, so cuRobo loaded no spheres and every plan was unchecked;
fixed in `47a746c` (plus a palm sphere per hand). After the fix, a return from 8 cm
above a closed box to home keeps the fingertip and palm spheres 0.3 to 1.7 cm clear
of it (it went 4 cm inside before); with only the top and near face (what the head
camera sees) the planner refuses rather than cutting through.

### Fake station

```bash
cap-harness run --benchmark g1_real --station g1-lab --station-config-root <root> \
  --suite joint_motion --task-id 0 --program examples/g1_real/joint_motion.py \
  --allow-motion --station-backend fake
scripts/start_system2.sh --benchmark g1_real --station g1-lab \
  --station-config-root <root> --allow-motion --fake
```

### Fake-plant checks (run on the workstation)

Run 2026-10-17 from the worktree root with `PYTHONPATH= VIRTUAL_ENV=` cleared. The
fake plant is an engaged first-order-lag body with a synthetic camera; this exercises
the real CLI and the real MCP server, not SONIC.

Batch runner (exit 0):

```bash
.venv-system2/bin/cap-harness run --benchmark g1_real --station g1-lab --station-backend fake \
  --suite joint_motion --task-id 0 --program examples/g1_real/joint_motion.py \
  --allow-motion --output-root <scratch>/g1-fake-run
```

Observed: `program_ok=True task_success=False termination_reason=program_completed`;
`episode/raw/right-joint_pos.npy` has shape `(29, 7)`.

System 2 server on port 8223, driven by `scripts/g1_fake_mcp_smoke.py`:

```bash
scripts/start_system2.sh --benchmark g1_real --station g1-lab --fake --allow-motion \
  --engage --no-viser --port 8223
.venv-system2/bin/python scripts/g1_fake_mcp_smoke.py --port 8223   # --port defaults to 8222
```

Observed: `/health` returned `{"ok":true,"job":null}`; the tool list holds
`cap_g1_real__get_controller_metadata`, `cap_g1_real__get_hand_state` and
`cap_g1_real__set_hand_joints` beside the `cap_*` motion tools. `cap_program_go_home`:
`home_verified: true`, `joint_residual_rad` left 0.0 / right 1.35e-07. Right
`cap_move_to_pose` to the measured position + 5 cm x (frame `torso`, `mink` +
`interpolation`): `ok: true`, `position_error_m` 4.4e-05, `orientation_error_rad`
1.3e-03, `joint_target_converged: true`. `cap_g1_real__get_hand_state`: all zeros.
`cap_g1_real__set_hand_joints` left with the profile `closed` values: `ok: true`; the
final left `gripper_positions` is 0.0175 (1.0 is open). The script exits 0 and prints `OK`.

Note: on g1_real `move_to_pose` reports task-space errors, not `joint_residual_rad`;
only `cap_program_go_home` does. The sim2sim step therefore gates the move on
`position_error_m` < 0.01, `orientation_error_rad` < 0.10 and `joint_target_converged`
(the smoke script requires the same). The smoke script moves whatever server it is
pointed at: re-run it against the real server only with the operator ready.

### Sim with camera and objects (`scripts/g1_sim.sh`)

One command runs the SONIC MuJoCo sim headless with a black case (0.84 m, top at torso
height) and a 500 ml bottle on it, publishes the head camera's RGB, depth and
intrinsics in the PC2 camera format, starts the SONIC deploy, and with `smoke` also a
sim CAP server and a check list:

```bash
scripts/g1_sim.sh smoke          # the whole startup below, checks, down (--keep leaves it running)
scripts/g1_sim.sh up             # or by hand: sim (robot hanging on the band) + deploy only
scripts/start_system2.sh --robot sim --allow-motion --engage --sam3-url http://192.168.75.174:8114
scripts/g1_sim.sh drop           # the viewer's '9': the band off, once SONIC is in CONTROL
scripts/g1_sim.sh stand          # the viewer's backspace, repeated until the robot settles
scripts/g1_sim.sh reset          # lay the case and bottle out in front of it (after stand)
scripts/start_system2_agent.sh --robot sim --allow-motion
scripts/g1_sim.sh down
```

Startup follows the fork's viewer (2026-11-06; it replaces the earlier feet-down start).
The robot hangs on the elastic band while SONIC starts. 4 s after the deploy reaches
CONTROL, `drop` turns the band off. Once both soles are down and the pelvis is still,
`stand` runs `mj_resetData`: the robot is back at qpos0, straight on the floor, and SONIC
(which is not told) bends it into its stance. `scripts/g1_sim/settled.py` then requires
both soles down, pelvis tilt under 3 deg and pelvis height within 1.5 cm of 0.786 m, held
for 2 s. A stance that misses gets another backspace, up to 3. The case and the bottle are
parked 20 m behind the robot in the model (so `mj_resetData` parks them too) and appear
only on `reset`, after the robot has settled. A swinging arm can no longer hit them: the
empty-hand close in `smoke` reports `closed_empty` 1.0 (it was `contact` 0.42-0.52, on
the case). In 20 fresh startups, 16 settled on the first stand. The other 4 stood at the
right height but still tilted 3.4-5.5 deg after all 3 stands.

**The sim must keep up with real time.** SONIC's deploy runs on the wall clock at 50 Hz,
and the sim only as fast as the CPU allows. Below about 0.8x real time the robot loses
balance, even standing still. Measured 2026-11-08 on a standing robot (no planning, no
arm motion):

| Extra CPU load (busy processes) | Sim speed (x real time) | Falls in 20 s |
|---|---|---|
| none | 0.87 | 0 |
| 4 | 0.73 | 8 |
| 8 | 0.57 | 12 |
| 12-16 | 0.50-0.52 | 12-16 |
| load removed | 0.83 | 23 |

After a fall, the fork's own fall check (pelvis below 0.2 m) runs `mj_resetData` without
telling SONIC, so the robot falls again within half a second, 10-20 times in a row, and the
case and the bottle are parked 20 m away. In a trial this shows up as SAM3 finding no
bottle and the bottle ending about 2000 cm from where it stood. Rendering three 1280x720
views inside the physics loop held the sim to 0.57-0.70x. `sim_rgbd.py` now renders in
its own thread from a snapshot (0.87-0.99x when unloaded). GraspGenX planning still adds
about 4 cores, and with a busy browser on the 16-core workstation the sim fell to 0.45x
and the robot fell in all 3 recorded trials. Every camera message carries `sim_time` in
`sim_truth`; check that it advances at about 1.0x real time before trusting a batch.

Pinning the sim to cores with `taskset` does not help on the workstation. Without root it
confines only the sim, not the other load, which then moved onto the sim's cores: pinned
to physical cores 4-7, with 8 busy processes kept on the others, the sim fell to 0.55x. A
GPU server with spare cores does help. `scripts/g1_sim_remote.sh` mirrors the
workstation's built trees to h100_174 at the same paths and runs the sim, SONIC, the CAP
server and GraspGenX in one container (`docker/g1-sim.Dockerfile`):

- **Hardware:** GPU 1 and `--cpuset-cpus 80-91,176-187`, twelve physical cores and their
  sibling threads. This keeps the container on those cores but does not keep other users'
  processes off them; at a load average of 33 the sim dropped to 0.20-0.79x. GraspGenX is held to four of them (88-91,184-187); planning on all of
  them slowed the sim to 0.70x. On the i7-11700, CPU n and n+8 are two threads of one core.
- **Network:** Docker's default network gives SONIC's DDS a private loopback. No port is
  published: the CAP server binds the container's 127.0.0.1, so MCP (8223) is driven from
  inside the container, through `scripts/g1_sim_remote.sh run`.
- **Paths:** the container mounts the server's copy of `$HOME` (plus the GraspGenX data
  directory), so `GR00T_WBC_ROOT`, `TensorRT_ROOT` and `GRASPGENX_ROOT` must lie under `$HOME`.
  `sync` leaves local secret files (`.env*`, `.aws`, `.ssh`, `.netrc`, `*.pem`, `*.key`, SSH keys,
  `.git-credentials`, `.claude/`) behind, and keeps the server copy private to its account (mode 700).
- **First start:** SONIC rebuilds its TensorRT engines for the H100 itself, in a few minutes.
  MuJoCo renders through NVIDIA's EGL. The H100 has no NVENC, so videos are encoded with
  libx264.

Measured 2026-11-09 on a standing robot:

| Where | Extra load | Sim speed (x real time) | Falls |
|---|---|---|---|
| workstation | none | 0.88-0.92 | 0 |
| workstation | 4 busy processes | 0.73 | 8 in 20 s |
| h100_174 container | none | 0.91-0.94 | 0 |
| h100_174 container | 4 busy processes on its own cores | 0.91-0.93 | 0 |

The smoke checks pass there too (hand 6 mm, SAM3 3.6 cm). The ceiling of about 0.92x is the
single physics thread, about the same speed on both machines; what keeps SONIC up is that
the speed holds steady.

`graspgenx_check.py` records each trial's `lowest_pelvis_m` and `slowest_rtf` (the
slowest second of sim time per wall second, from `sim_time`). It ends a trial at the first
fall (pelvis below 0.6 m), since the fall reset makes everything after it meaningless. A
trial whose `slowest_rtf` is under 0.8 is marked `void`.

The sim lives in `scripts/g1_sim/sim_rgbd.py`, which runs the fork's simulator with its
own Python and leaves the fork unchanged: it swaps the scene at load (case, bottle, and
`head_camera` moved to the real D435 pose and field of view, so the `g1-sim` profile
shares the real camera transform), renders on the GPU through EGL, and toggles the
elastic band on a signal instead of the viewer's `9`. It uses its own ports (camera
5575, command 5566, feedback 5567, MCP 8223, viewer 8083) and can run next to a
real-robot server or lerobot's `sonic_policy_server.py` (5565). Each camera message
also carries `sim_truth`, the objects' torso-frame positions, which
`scripts/g1_sim/smoke.py` checks localization against.

Result (2026-10-21): all seven checks pass (camera RGB-D and intrinsics, station, Home,
right hand 5 cm up at 8 mm, Dex3 close on nothing and open, SAM3 localizes the bottle
3.6 cm from its true center). Building it surfaced a lost `start` when engage runs
right at server startup (ZMQ slow joiner); the body client now waits 1 s after binding
and the first engage resends `start` every 2 s until feedback arrives.

### Sim experiments (`scripts/g1_sim/experiments.py`)

Run against `scripts/g1_sim.sh up` (no CAP server on the sim's port). Verdicts come
from the sim's truth (object poses, robot-object contacts on every physics step).
Results, 2026-10-21:

| Experiment | Result |
| --- | --- |
| `engage` (fresh deploy, then drop) | standing hold still (0.10 rad/s peak) and within SONIC's offset (0.135 rad). While hanging on the band SONIC swings the arms up to 9 rad/s, so the first engage's wait for still arms runs its full 5 s: on the harness keep the feet on the ground or drop promptly. |
| `heading` (`G1_SIM_YAW_DEG=60`) | heading holds (+4 deg) through engage and drop; with the pre-fix facing (`--legacy-heading`) the sim turns the robot 60 deg back, reproducing the robot's turn-on-engage |
| `retreat` | from 10 cm over the case the old straight Home hits it (fingers and wrist, 16-19 N); the retreating Home does not (10.7 s instead of 3.3 s) |
| `grip` | palm contact at the palm center, contact-aware close, lift: with 0.08 squeeze the 0.5 kg bottle slipped; with 0.15 3 of 3 lifted it 3.7-5.1 cm and set it down upright. Re-measured after agent runs 5 and 6 slipped on the first lift (bottle at x 0.36, y -0.06, index finger base first, contact at closure ~0.6), 4 runs each: 0.15 lifted 0/4 (0.5-2.3 cm), 0.25 4/4 (4.0-4.7 cm), 0.35 4/4 (4.4-5.0 cm), all set down upright. 0.35 is now the default |
| `outage` (feedback cut 2 s while SONIC runs) | motion refused as stale; the arms move 0.08 rad when feedback returns; re-engage moves them 0.035 rad; motion works again |
| `curobo` (live depth scene) | from Home cuRobo refuses (the hand starts below the case top beside its face); after an interpolation lift every leg plans and runs with no case contact. Plans right after a long move were refused as stale under the 0.02 rad start check; `move_to_pose` now re-plans |
| `lean` | reaching 0.25-0.48 m out tilts the torso 1-2 deg, but SONIC shifts the stance sideways: a fixed object moves up to 4.5 cm in the torso frame |
| `grip --bottle-xy` sweep | bottle placed over x 0.34-0.52, y -0.18-0.06 (torso frame, case top), 3 runs per reachable point. x >= 0.46 is out of reach for the handshake palm site (`mink` misses by 2-9 cm); x 0.40, y -0.18 misses by 1.2-1.4 cm. Over the 8 reachable points: touch 19/24, close on contact 19/24, lift >= 3 cm 8/24, lift and set down upright 6/24. Best band y -0.10 (4/6). The first contact is almost always the index finger base, the hand ends 1-4 cm short of its target toward the body, and the close then holds the bottle by the fingers, which slips on lift. The placement also drifts up to 10 cm in the torso frame between engages (stance and yaw). With `--past-contact 0.03` (3 cm more after first contact): lift >= 3 cm 11/24, lift and set down upright 10/24, but 4/24 runs pushed the bottle off the case (none before). It helps on the right (y -0.18 to -0.10 at x 0.34: 5/6 full) and topples the bottle near y -0.02. |
| acceptance (`--station g1-sim`) | hold 0.11 rad; segments 5 of 10 within 15 mm, the returns to the start pose plateau near 32 mm (SONIC tracking; real robot: 0.11 rad, 38 mm) |

Agent runs in sim (same task: touch, grasp, lift 5 cm, put back, release, Home):
1. The hand hid the bottle from `ego_view`, the first contact was a finger base at
   1-2 N the agent could not see, and its approach steps pushed the bottle 3 cm and off
   the case. The sim deploy publishes no hand torques, so a third-person camera
   (`camera.aux_roles`, `third_view` in sim) was added and the recipes say to judge
   contact from it and stop when no view shows it.
2. With `third_view`: the fingertips struck the case top (18-21 N) and the middle
   finger tipped the bottle. Posture tool and leg guard added afterwards.
3. With the posture tool and leg guard: the bottle stayed upright on the case, the
   only contacts were 3 N (a right finger base on the bottle, fingertips on the case)
   and an 11 N left index fingertip on the case. The agent reported the touch as
   unverified and stopped: cuRobo refused two approach goals as `scene_collision` (the
   bottle and case are one depth obstacle, so a palm goal against the bottle collides),
   and `mink` missed a 1 cm tolerance by 1.9 cm. The leg guard never fired. The torso
   pitched about 9 deg during startup Home and then held, which alone moves an object
   0.35 m ahead by 5-6 cm in the torso frame: localize after Home, not before.
   `watch --summary` now also prints the bottle's world drift and the torso's yaw.
4. With the reach map in the recipes (pick, lift 5 cm, put back, release, Home; bottle at
   torso x 0.36, y -0.06): the agent never reached the bottle. Its staging move (right
   site at 0.24, -0.244, 0.20, handshake) first exceeded `max_steps` (171 > 120). With
   `max_steps` 300, the first pass ended 3 cm off while SONIC yawed the torso 14 deg.
   The correction round then ended 45.5 cm off: the torso lurched 5 cm, turned to -22 deg
   yaw, the uncommanded left hand struck the case (up to 58 N), and the right hand
   finished over the head (z 0.48). Home was then refused, because the retreat IK put the
   right wrist pitch at the model limit (-1.61443), just past the profile's -1.6144.
   Retreat rows are now clipped to the profile limits. The correction round diverged
   because the staging target sits at the right elbow's limit (-1.047), where mink's
   solution is very sensitive: the round's 2.6 cm and 9 deg re-command moved the
   solution 1.6 rad (shoulder pitch 1.0 to 2.6), whatever the seed. `move_to_pose` now
   refuses a correction round whose IK solution is more than 0.5 rad from the previous
   command and returns the earlier round's result with `correction_joint_jump_rad`.
   Replayed in the sim: run 4's staging (jump 1.54 rad) and the grip staging pose
   (0.59 rad) stop after the first round at 2-3 cm; ordinary rounds (5 cm up, 3 cm
   forward, hand turned -30 and -45 deg) moved joints 0.06-0.2 rad and still ran. The
   bottle stayed upright but slid 5 cm. SAM3 returned a 0.22 m box (score 0.04) that the
   recipe says to reject; the agent never used it.
5. With the correction guard (same task, bottle at torso x 0.36, y -0.04): **done**. Sim
   truth: the bottle rose 5.1 cm, ended upright 0.7 cm from its start in the world, and
   tilted at most 0.96 upright. The first close (site at 0.372, -0.062, 0.086) slipped on
   the lift; the agent opened, went 2 cm lower (0.36, -0.05, 0.065), closed again, and
   the lift held. 31 tool calls, 87k tokens, about 4 min. Open points:
   - Staging move (0.229, -0.248, 0.16): its second correction round went 1.1 to 7.6 cm
     while SONIC yawed the torso 13 deg; the stall check stopped it, without a swing. The
     guard did not fire, since the joints jumped less than 0.5 rad.
   - The torso-frame bottle position drifted from y -0.09 to 0.00 over five localizations
     (the torso yawed 33 to 22 to 29 deg) while the bottle stayed put in the world; the
     agent re-localized before each approach, which kept it on target.
   - The uncommanded left hand rested on the case (1-5 N) from the fourth move on and
     pressed it at 33 N during the final Home (left index finger base).
   - Startup Home ended unverified (residuals 0.059 / 0.057 rad against 0.03).
6. With `sonic.hold_heading` (bottle at torso x 0.36, y -0.06): **done**, and the left hand
   never touched the case. The body client used to send SONIC the current heading as
   `facing` on every tick, so nothing turned the robot back and each turn an arm reach
   caused became the new command (yaw spans 40 deg in run 4, 20 deg in run 5). The left
   hand, whose home pose is about 6 cm from the case's near-left corner, swings about
   5 cm per 10 deg of yaw; in run 5 Home pressed it into the case at 33 N. With
   `hold_heading: true` the client latches the heading at engage (again on each engage,
   dropped while the heading is unknown, and re-latched rather than commanding a turn
   back of more than 0.5 rad). Run 5's reach sequence twice plus Home: yaw span 23 deg
   and 4.3 deg net drift without, 11.5 deg and 0.3 deg with. Run 6 itself: yaw span
   9.3 deg, no left-hand contact, bottle up 5.8 cm, back upright 1.5 cm from its start;
   the first close slid again and the second held. `hold_heading` is on in `g1-sim`
   only; enable it on a real profile after a check with the robot hanging.
   A reach rehearsal then turned the sim robot 30-45 deg and walked it 30 cm when a new
   process engaged an already-running deploy: the hold kept the heading in the planner
   frame, which the deploy resets on every start. It now keeps the IMU yaw and sends it
   relative to the current reference. Replay, three processes engaging one running
   deploy: heading span 0.3-0.7 deg, travel at most 0.2 cm, no warnings.
7. With grip squeeze 0.35 (bottle at torso x 0.37, y -0.06): the first close and lift
   held (bottle up 5.6 cm; runs 5 and 6 slipped here). The task then failed. Reading a
   7.3 cm measured hand rise, the agent "corrected" the height 0.8 cm down, the bottle
   came back down onto the case and out of the grip, a second close near the neck and a
   diagonal move (6 cm forward, 5 cm up) tipped it off the case to the floor beside the
   left foot. The agent rejected a localization that found the hand, reported the task
   incomplete and went Home. Why the 0.8 cm move lost the grip: the bottle crept down
   the fingers while held still, 0.8-1.0 cm per 6 s (3 runs of grip, lift, 0.8 cm down,
   6 s hold), so it was already back on the case after the agent's pauses. That creep is
   MuJoCo's soft friction (pyramidal cone, impratio 1, no noslip), not the grip: with
   `noslip_iterations = 3`, now set in `sim_rgbd.py`, the same hold slipped -0.04 to
   0.01 cm (elliptic cone with impratio 10: 0.04-0.15 cm, but it lost the bottle in the
   move). Squeeze re-measured with noslip: 0.15 lifted 2/4, 0.25 4/4, 0.35 2/2; 0.35 stays.
   The bottle pick recipe now says to accept a lift within about 2 cm instead of
   correcting it while holding, to grasp the body (never shoulder, neck or cap), to move
   up, across and down in separate segments, and to regrasp a slipping bottle from a
   fresh approach instead of re-closing higher up.
8. Everything above in place (feet-down start, held heading, correction guard, squeeze
   0.35, noslip, updated recipe; bottle at torso x 0.36, y -0.06): failed. The agent
   put the grasp site at x 0.375, about the bottle's own x, so the palm sat about 5 cm
   behind the bottle's center (site = palm contact + 0.06 f). The close tipped the
   bottle to upright 0.78 and pulled it 4-5 cm toward the robot, the "lift" dragged it
   further (bottle up at most 1.0 cm), and the agent read the side view as "lifted clear,
   about 4-5 cm". It set the bottle down 13 cm toward the robot, at the case's near
   edge, and it fell to the floor when the hand opened. The agent stopped and reported
   the task incomplete. The pick recipe gives no site position for the grasp; the
   agent's site was 3-4 cm ahead of the bottle in runs 6 and 7 and 1 cm in run 8.
9. With the grasp site in the recipe (`S = (Ax + 0.06, Ay - 0.053, z)`, staged approach
   along +y, check after the close, lift judged by the gap): **done**. Sim truth: the
   bottle rose 5.6 cm, never tilted past upright 0.96 and ended upright 2.9 cm from its
   start in the world. The first two closes (site x 0.393 and 0.401, short of the
   recipe's 0.42) pulled the bottle about 2 cm toward the robot; the agent saw that,
   opened, backed away and re-approached each time. The third close, at x 0.42, held
   through a 5.5 cm lift. It then put the bottle down, lifted it 3.5 cm again to move it
   back toward its spot, set it down upright and released it. 39 tool calls, 106k
   tokens, about 6 min; heading span 9 deg; Home unverified (0.097 / 0.075 rad).
10. With "command `S` exactly" in the recipe: failed, and the cause is the localization.
    The agent did compute `S` exactly from the returned center, but all six bottle
    localizations were biased by the same amount against sim truth: x -3.1 to -3.2 cm
    (toward the robot), y +0.3 to +0.4 cm, z +1.7 to +1.8 cm. So every site landed about
    3 cm short (x 0.388-0.393 instead of 0.42), and the first two closes pulled the
    bottle 2-3 cm toward the robot again. A third attempt with the hand turned -30 deg
    (the agent's own choice) knocked the bottle off the case. The center is the middle
    of the PCA box around the bottle's visible points (`estimate_oriented_bounding_box`).
    The camera sees only the front of the opaque sim bottle, so the box sits on that
    front shell, toward the camera from the axis. Run 9's third close landed at 0.42 by
    chance. The touch recipe's "within about 1 cm on the robot" has no recorded
    measurement; the real bottle is clear plastic, which the D435 sees differently.
11. With the recipes pushing the localized center 0.03 m farther from the robot to the
    axis: **done on the first close**. The agent computed axis = c + 0.03 u and the site
    from it exactly (site x about 0.42); one close held through a 5.2 cm lift (bottle
    leaned to upright 0.98 at worst), and it set the bottle down upright and released
    it. 23 tool calls, 102k tokens, 196 s (run 9: 39 calls, 345 s). The bottle ended
    3.1 cm toward the robot from its start in the world; the agent put it back where the
    hand had lifted it, not where the bottle had stood. Heading span 9 deg; Home
    unverified (0.079 / 0.101 rad). A closer look: the hand stayed on target (measured
    x 0.420-0.429 in the torso frame) and the torso moved under 1 cm, so the bottle
    shifted inside the grip, 0.9 cm in the close and 2.6 cm in the lift.
12. With a placement check after release (localize, then regrasp once if more than 2 cm
    off): done, but the correction made it worse. Sim truth: 2.2 cm off after the first
    put-back; the agent's estimate was 3.7 cm. After the one correction (re-grasp, 1.8 cm
    lift, shift, set down) it was 4.7 cm off, while the agent estimated 3.3 cm. SAM3's
    center varies 2-3 cm between calls, as much as the error being corrected, and the
    re-grasp shifted the bottle in the hand again. 42 tool calls, 135k tokens, 460 s.
13. With the correction step removed: done, two grasp cycles (the first close was
    opened after the bottle moved 2.9 cm), bottle up 5.6 cm, upright at worst 0.95, ended
    upright 4.3 cm from its start (x -2.7, y +3.3; the y shift came during the lift and
    put-back). 39 tool calls, 113k tokens, 328 s. Put-back error over runs 11-13: 3.1,
    2.2 and 4.3 cm.
14. Sim camera at 1280x720 (fx 910, the D435's full 70 deg RGB view) before an agent run:
    SAM3 on the bottle, six calls: center minus truth (-3.1 to -3.2, +0.2, +1.7) cm
    every time, as at 640x480 (the bias is the visible-surface geometry, not the
    resolution); 43.6k points per mask instead of 18.9k; score 0.07-0.08. Camera
    messages 11.8 Hz at 7.4 MB; the sim process uses 83% of a core (was 64%).
    Agent run 14 at 1280x720: done on one close (bottle up 5.7 cm, upright 0.98 at
    worst), 26 tool calls, 116k tokens, 230 s, but it ended 6.5 cm from its start
    (x -3.6, y +5.4). As the recipe said, the agent kept the grasp site `S0` from its
    first localization, re-localized during the approach, and grasped at a site about
    5 cm away in y: the bottle had not moved, so the torso frame had (the torso
    shifted and turned as the arm reached; heading span 8.7 deg, torso moved 3.3 /
    2.7 cm). Carrying the lifted bottle back to the stale `S0` moved it 5 cm sideways.
    Run 11, which lowered the bottle straight down where it was lifted, ended 3.1 cm
    off.
15. Recipe: lift from and lower back to the hand pose measured at the close. The agent
    did that (one close, bottle up 4.9 cm, 31 tool calls, 118k tokens, 303 s), but the
    bottle ended 8.1 cm off: 4.9 cm after lowering (it slid 3.9 cm toward the robot and
    1.8 cm sideways in the grip during the lift), then 3.9 cm more when the hand backed
    away. `cap_open_gripper` had returned after 0.84 s with the hand 66% open
    (`gripper_positions.right` 0.658): `set_gripper` streamed the hand command and
    returned at the end of the command window, before the fingers caught up, and the
    thumb, still closing around the bottle, dragged it on the retreat. `set_gripper`
    now waits until the measured hand is still (window means moving under 0.01 rad, up
    to 1.5 s) and reports `hand_settled`.
16. With the open fix: **done, best placement so far**. One close, bottle up 5.1 cm
    (upright 0.98 at worst), lowered back to the close's hand pose, released and left
    upright 2.6 cm from its start (x -2.5, y -0.7). `cap_open_gripper` returned with the
    hand 0.975 open (run 15: 0.658), and the retreat moved the bottle 0.0 cm (run 15:
    3.9 cm). The remaining error is the in-hand slip during the lift (x -3.3, y -2.8 at
    the top, partly undone on the way down). 19 tool calls, 109k tokens, 202 s. Frames
    of run 15's slip and drag: side view crops around the hand at approach, lift, lower,
    open and retreat, with the bottle's start marked, were made from the agent's tool
    images.

Grasp height (grip experiment, `--grasp-dz`, held with `--hold-tolerance 0.01` like the
agent, bottle at x 0.36, y -0.06, 3 runs each; the new "bottle steady in the hand" and
"bottle back at its spot" rows): grasping 2 cm below the body center tilted the bottle
7.3-9.6 deg while held, swung it 2.5-3.4 cm and put it back 1.5-2.1 cm off; at the center
8.5-12.6 deg, 2.8-3.5 cm, 1.5-1.7 cm; 2 cm above 12.0-12.3 deg, 3.9-4.7 cm, 2.2-5.5 cm;
4 cm above 10.6-12.6 deg, 3.3-3.5 cm, 1.6-2.9 cm. At 2 cm above with a 4 cm tolerance (no
correction rounds while holding) the tilt was the same (12.0-12.8 deg), so the rounds do
not cause it. The agent grasped at the returned center, which sits 1.7 cm above the body
center: the worst band. The pick recipe now takes z = cz - 0.03. `scripts/g1_sim/
agent_batch.py` runs the agent N times on fresh sims and scores each run by sim truth.

Home verification: every sim agent run ended Home 0.04-0.10 rad off (the robot held 0.11
in its acceptance), against the YAM's 0.03, so `home_verified` was always false. Joint
correction rounds after Home (re-command home plus the measured residual, capped at 0.15
rad), 3 trials: one round took the worst joint from 0.07-0.09 to 0.03-0.06 rad, a second
did not improve it (0.03-0.075; the wrists keep moving under SONIC). So the G1 profiles
now set `controller.home_tolerance_rad: 0.12` (default 0.03; the YAM keeps 0.03), which
still catches a failed Home (1.6 rad in run 4).

Batch 1 (`agent_batch.py --runs 5`, all of the above in place: feet-down start, held
heading, correction guard, squeeze 0.35, noslip, 1280x720, open settle, recipe with the
3 cm center correction, site S, grasp at cz - 0.03, put-back to the close's hand pose,
Home tolerance 0.12): **5/5 succeeded**, no infrastructure failures. Placement 1.5,
2.2, 2.4, 2.6, 2.8 cm; rise 5.1-6.6 cm; one close in 4 runs, two in one; 22-29 tool
calls, 93k-138k tokens, 227-290 s per run; Home verified in all five (residuals up to
0.08 rad). Worst moment: in run 4 the bottle, still leaning about 30 deg in the hand,
touched the case base-first at set-down (upright 0.84) and righted itself within 2 s.
That lean was already there at the top of the lift (upright 0.88 at +4.9 cm), so it
came from the grasp and lift, not the set-down. Grip experiment at the recipe's grasp
height (`--grasp-dz -0.013`), 4 runs each: a one-move set-down tilted the bottle 6.3-9.6
deg; stopping 1.5 cm above the case for 1.5 s first (`--set-down-pause 1.5`) 7.7-14.1
deg, so the recipe keeps the one-move set-down.

Batch 2 (10 runs, same spot): **8/10**. Successes: placement 1.0-3.0 cm, 189-237 s, 18-23
tool calls, 77k-109k tokens. Batch 3 (5 runs, bottle at x 0.38, y -0.12): **4/5**,
placement 2.1-3.9 cm, 219-281 s. Over batches 1-3: 17/20. All three failures are the
same: the grasp holds the bottle with the index and middle fingertips and the thumb tip;
while held (3.6 cm into the lift in two runs, after 16 s at the top in the third) the
index finger loses contact, and within about 0.3 s the bottle rotates out between the
middle finger and the thumb and falls off the case. The agent saw it each time, kept the
arm still and reported the fall.

Small model with the scripted skill (`.agents/skills/g1-bottle-pick-place`,
`agent_batch.py --model gpt-5.6-luna --effort low`). First batch, 5 runs: every bottle was
lifted and left standing, 83-139 s, 30k-70k tokens, but two runs retried after the slip
check read 0.18 and 0.29 rad: the index finger had lost contact while the bottle stayed
held (lifted 5.4 and 4.8 cm, put back 3.2-3.6 cm off), and the retries moved it to 5.1 and
7.1 cm. The skill now reports 0.15-0.45 rad as a partial slip (ok, with a warning). That
needed a settled close: `close_gripper` now returns once the fingers stop pressing in (they
moved 0.1-0.3 rad for about a second); a held lift then moves them 0.03 rad. Second batch,
10 runs: **9/10**, 83-110 s per run (the 10-run baseline batch took 189-237 s), 31k-63k
tokens (baseline 77k-109k), one close each, placement 0.6-2.7 cm in the successes (baseline
1.0-3.0). The failure was silent: in run 9 the script and the model reported success, but
the bottle rose only 1.6 cm and ended 6.4 cm off. It slid down the fingers without the
fingers closing further, so the finger check (0.09 rad) missed it.

That run's bottle had been re-placed 3.4 cm by an unexplained layout reset during the
approach (no contact, with the torso shift of a second reset; no other session touched the
sim), so the grasp was off center and dragged the bottle. Off-center grasps (site 3 cm
short) against good ones, 3 each, through the CAP server: SAM3 with the hand in view saw the
bottle rise 4.6-5.8 cm for good 5 cm lifts and 0.4-1.3 cm for the dragged ones. The skill
now fails a lift whose SAM3 bottle rise is below 0.6 x the requested height. Small-model
batch with that check, 5 runs: **5/5**, 88-97 s, SAM3 bottle rise 3.9-6.5 cm on every lift
(no false failures), placement 0.8-2.8 cm.

Index-finger loss (the three falls in batches 1-3). In those runs the index fingertip
pressed about 1 N for seconds before the lift (batch 2 run 2, which held: 2.5-2.8 N), and
the grasps were fingertip pinches (index_1, middle_1, thumb_2) with no palm contact, at
sites the big model chose itself. The grip experiment did not reproduce the drop: 20 s
holds (`--hold-s 20`) with its contact-stopped approach, with the skill's fixed approach
(`--fixed-approach`), and stopping 2.5 cm short of the palm (`--site-dy -0.025`), 4-6
runs each, all held (index 1.5-3.3 N falling to 1.6-2.4 over the hold); every one but the
short approach also pressed the palm. A per-finger close (each finger group closed until
blocked, then squeezed past its own contact) was tried and not kept: same index forces,
one drop in 4 short-approach runs against none for the shared close. With the scripted
skill's grasp geometry the small model had 0 falls in 20 runs; the slip check flagged a
finger losing contact in 4 of them, each time with the bottle still held and put back.

Big model with the scripted skill (default gpt-6-astra, xhigh; 10 valid runs, 3 more
refused at startup with "Selected model is at capacity", which `agent_batch.py` now counts
as infrastructure failures): **10/10**, no falls, 104-169 s (median 134), 37k-115k tokens,
every run the skill's 24 tool calls. Bottle rise 3.8-6.7 cm, upright through every run
(min 0.974), placement 1.1-2.6 cm. So the skill's grasp geometry, not the model, removes the
index-finger falls; with the skill the small model is about 40 s faster for the same result.

### Reach check on the robot (`scripts/g1_reach_check.py`)

A scripted grasp at fixed cells on g1-222, without the agent. It builds the station itself,
so no CAP server may hold the command port.

1. SAM3 locates the object. The operator moves it onto the cell until it is within 2 cm.
2. The right hand goes to a waypoint beside the case, where the wrist turns to the grasp
   orientation, and then to a pre-contact pose 8 cm short of the grasp site.
3. The hand approaches in 1.5 cm steps with an 8 mm tolerance, so the correction rounds
   remove SONIC's tracking offset. It stops once the measured hand reaches the site.
4. Contact-aware Dex3 close (0.35 squeeze past contact), a 5 cm lift with a SAM3 rise
   check, then it puts the object down, releases and retreats.
5. When the hand hides the object, the operator answers y/n. Each attempt appends one
   line to a local JSONL log.

A browser viewer (`--viz-port`, default 8082) shows the live camera, the SAM3 mask, the
grasp site, the target and the measured hand, and the log. After a crash or Ctrl-C the
keep-alive holds the last commanded pose. Enter then goes Home and glides to SONIC's idle
arms, so SONIC's own drop after the stream stops has nothing left to move. Home's retreat
gives every waypoint at least the time its largest joint change needs at
`plan_max_joint_velocity_rad_s`.

```bash
PYTHONPATH= VIRTUAL_ENV= .venv-system2/bin/python scripts/g1_reach_check.py --object apple --attempts 1
# --site-dx-cm / --site-dy-cm shift the grasp site; --sim rehearses on g1-sim
```

Results on g1-222 (2026-11-05/06, squeeze 0.35):

| Object and grasp | Attempts | Reach | Close at contact | Lifted | Back in place |
|---|---|---|---|---|---|
| Bottle, level side grasp, 4 cm approach tolerance | 6 | 4/6 | 4/6 | 4/6 | 5/6 |
| Bottle, level side grasp, 8 mm approach tolerance | 10 | 10/10 | 10/10 | 8/10 | 10/10 |
| Apple, top grasp from teleop `pnp_table` #52 (site 1.6 cm left, down-and-right approach) | 2 | 2/2 | 0/2 | 0/2 | 1/2 |
| Apple, same orientation, site 1.5 cm right of center, straight-down approach | 4 | 4/4 | 1/4 | 0/4 | 3/4 |

The apple grasps miss by a few cm: the fingers close on nothing or slip off. SONIC turns the
torso, and with it the head camera and the torso frame, as the right arm reaches. A 10 deg
turn moves an object at x 0.45 by about 7.6 cm in the torso frame.

**Not yet run (2026-11-08):** the reach check now carries each localized object through
posture changes. It tracks the torso pose as the pelvis IMU orientation times the waist
FK, and holds the pelvis position fixed. It localizes the object again at the hover.
`--measure` grasps nothing: it reports the SAM3 spread, the torso turn from Home to the
hover, SAM3 at the hover against the carried estimate, the hand's tracking error, and the
operator's hand correction, and it prints suggested `--site-dx-cm` / `--site-dy-cm`. A sim
rehearsal on 11-08 gave nothing usable: under heavy CPU load the sim ran below real time
and the robot fell before the reach.

### Speed-up experiment on the robot (prepared, not yet run)

Goal: compare the agent's wall time and success on g1-222 between the current setup and the
small model with the scripted skill (sim: 189-237 s against 83-110 s per pick, lift and put
back). Prerequisites, all on the robot side:

1. The head camera at 1280x720 (fork `8ead375` overlaid on PC2, launch command above),
   intrinsics checked.
2. SAM3's offsets on the real (clear) bottle measured: returned center minus the bottle's
   axis, in x and z. The skill's routine pushes the center `AXIS_PUSH_M` = 0.03 m away and
   grasps `GRASP_DZ_M` = 0.03 m below it (sim values, constants at the top of the routine in
   `.agents/skills/g1-bottle-pick-place/SKILL.md`); set the robot's if they differ by more
   than 1 cm.
3. Grip squeeze 0.35 checked on the Dex3 (0.25 if it squeezes too hard), and the
   reach-map spot for the bottle: about x 0.36, y -0.06 to -0.12 in the torso frame.
4. Operator at the e-stop; the bottle on a marked spot so placement can be read off.

Protocol: start the robot's server (`scripts/start_system2.sh --robot 222 --allow-motion
--engage`), then alternate setups in blocks of 5 trials with
`scripts/g1_real_agent_trials.py` (the operator places the bottle, presses Enter, and scores
each trial: lifted at least 3 cm, upright, distance from the mark):

```bash
.venv-system2/bin/python scripts/g1_real_agent_trials.py --label fast \
    --model gpt-5.6-luna --effort low --trials 5 --out <dir>
.venv-system2/bin/python scripts/g1_real_agent_trials.py --label baseline --trials 5 --out <dir>
```

`baseline` uses `~/.codex/config.toml` (gpt-6-astra, xhigh effort); both use the bottle
skill, which the G1 tool guide now points to, so the difference is the model. Each trial
records wall time, tool calls, tokens, the skill's `REPORT` lines (finger change, SAM3
bottle rise, placement estimate) and the operator's scores in `<dir>/<label>/`. Run one
supervised `fast` trial first and stop on any surprise (a refusal, the hand near the case
edge, a tipped bottle).

### Grasp generation: the bottle recipe against GraspGenX

How the G1 picks its grasp today (bottle skill and recipe):

1. `localize_object`: SAM3 text mask on the ego RGB image, projected with depth into a
   torso-frame cloud; `estimate_geometry` gives a box center and extents.
2. Hand-written geometry: push the center 3 cm away from the robot (SAM3 sees only the
   front surface), grasp 3 cm below it, site S = axis + (0.06, -0.053), with the hand level
   (quaternion 1 0 0 0 in torso: palm facing +y, thumb behind, fingers ahead), approached
   along +y in 2 cm steps.
3. Contact-stepped close plus a 0.35 squeeze.

It assumes an upright cylinder reached from the right, and its offsets are per robot
(`AXIS_PUSH_M`, `GRASP_DZ_M`). Results: 10/10 (big model) and 14/15 (small model) in sim,
reach 10/10 and lift 8/10 on g1-222.

[GraspGenX](https://github.com/NVlabs/GraspGenX) (NVlabs, CVPR 2026) is one diffusion model
for any gripper. It is conditioned per request on the gripper's swept volume: two boxes in
the gripper frame G (+Z approach, +X closing), open and half-open. Given a segmented object
cloud it returns K SE(3) gripper poses with discriminator scores. Its default GraspMoE
planner merges diffusion samples with oriented-box grasps. It ships a `unitree_g1`
description, which is the right Dex3-1 hand (`revolute_3f`), and its own ZMQ server and
MCP bridge. Code is Apache-2.0; the weights are under the NVIDIA Open Model License.

| | Bottle recipe | GraspGenX |
|---|---|---|
| Grasp pose | one site from hand-tuned offsets | K scored 6-DoF poses |
| Orientation | fixed level side grasp | chosen per object (side, top, oblique) |
| Objects | upright cylinders | any segmented object |
| Partial view | 3 cm push corrects the front-surface bias | trained on partial clouds |
| Fingers | contact-stepped close | open/close only (same close afterwards) |
| Reach, waist turn, approach | built in (+y staging, put back to H) | not modelled: filter by IK, add a pre-grasp |
| Support collisions | none needed (side grasp) | not filtered in params mode |

Integration:

- `GraspGenXProvider` (`cap_harness.providers.graspgenx`) speaks the server's `infer_object`
  wire format.
- `DEX3_RIGHT` holds the Dex3's swept volume, measured from `g1_full_body.xml` against
  `right_grasp_site`, so a candidate is a `move_to_pose` target as is:
  - open: 10 x 6 x 6 cm at 5 cm from the palm;
  - half-open: 4 x 6 x 5 cm;
  - Z = site +y and X = site x.

  These agree with the shipped `unitree_g1` boxes to about 1 cm. Where G sits relative to
  the site was measured, not taken from the boxes. Over 60 candidates checked against the
  sim's true bottle, G came a median 8.3 cm (p10-p90 6.6-9.7) behind the bottle's axis
  along the approach and 3.7 cm short of it along the closing axis. The site is therefore
  3.0 cm ahead of G and 9.7 cm along its closing axis, which puts the palm 5.3 cm from the
  axis, as in the bottle skill.
- The swept volume is symmetric under a half turn about G +Z; the Dex3 is not (the thumb
  is on one side). About half the candidates came back with the thumb outward, the
  cluster about 9 cm off. `Hand.closing_dir` turns each candidate's +X toward the
  fingers-forward side.
- The level side grasp G (Z = torso +y, X = torso x) maps to the skill's quaternion
  1 0 0 0 (`tests/test_graspgenx_client.py`).
- `plan_grasps(query)` segments the query, then runs the grasp provider. It is a read-only
  MCP tool, exposed only when a segmenter and a grasp provider are configured.
- To enable it, start the server, then point the CAP server at it:

  ```bash
  # Workstation layout: code in ~/work/GraspGenX; venv, weights and gripper descriptions
  # on /mnt/data/jihun/GraspGenX (the system SSD is short of space). ~/work/GraspGenX/.venv
  # links to /mnt/data/jihun/GraspGenX/.venv, built with
  # UV_CACHE_DIR=/mnt/data/jihun/uv-cache UV_PROJECT_ENVIRONMENT=/mnt/data/jihun/GraspGenX/.venv \
  #   uv sync --python 3.11 --extra serve
  # Python 3.11 because spconv has no newer wheels. A clone without git-lfs gets 135-byte
  # pointer files instead of weights, so point the env vars at the real ones.
  cd ~/work/GraspGenX
  W=/mnt/data/jihun/GraspGenX
  GRASPGENX_CHECKPOINT_DIR=$W/graspgenx_checkpoints GRASPGENX_GRIPPER_CFG_DIR=$W/gripper_descriptions \
  CUDA_VISIBLE_DEVICES=1 .venv/bin/python client-server/graspgenx_server.py \
      --config $W/graspgenx_checkpoints/release --assets_dir assets --port 5586  # not 5556: the G1 command port
  GRASPGENX_URL=tcp://127.0.0.1:5586 scripts/g1_sim.sh smoke --keep   # or, for a robot:
  scripts/start_system2.sh --robot 222 --allow-motion --graspgenx-url tcp://127.0.0.1:5586
  ```

First sim trials (`scripts/g1_sim/graspgenx_check.py`), with the top reachable candidate
executed (pre-grasp 8 cm back, then in by 4/2/0 cm, the skill's close):

- **No lift in 4 trials:**
  - 3 closed on nothing.
  - 1 knocked the bottle off the case (params mode filters no scene collisions).
  - 1 touched the bottle but did not lift it.
- **Speed:** a request takes 0.4 s with the diffusion planner and 5 s with GraspMoE.
- **Standoff:** the model puts the palm 9-11 cm from the bottle's axis, whatever box depth it
  is given. The Dex3 needs about 5 cm, hence the 5 cm calibration in `DEX3_RIGHT`.
- **Approach directions:**
  - The best-scored candidates come diagonally from the front right (approach about
    (0.7, 0.7, 0)) or from the left.
  - In one trial the right arm reached only the sixth candidate.
- **With the approach filter:** `DEX3_RIGHT` now keeps only candidates whose approach is
  within 30 degrees of +y (19-24 of 416 per request). 1 lift in 5 trials:
  - 1 lifted the bottle 4.4 cm and put it back upright, 4.7 cm from where it stood.
  - 3 knocked it over (one off the case), 2 of them after the fingers touched it.
  - 1 closed on nothing.
  - The kept candidates still come in up to 27 degrees forward of +y, and their sites sit
    about 5 cm nearer the robot than the skill's.
- **With re-localization:** those trials ran the grasp planned at Home, but SONIC turns the
  torso as the arm reaches, so torso-frame targets drift. The check now re-localizes the
  bottle at the pre-grasp (4 cm above a point 8 cm back; the skill's 12 cm rise is out of reach
  for these higher grasps) and shifts the grasp by how far the bottle moved (0.4 to 3.1 cm).
  In 5 trials, 2 lifts and none knocked over:
  - 2 lifted the bottle (6.1 and 4.6 cm of the 5 cm lift) and put it back upright, 3.8 and
    5.1 cm from where it stood.
  - 1 lifted it 3.0 cm (it slipped), 1 touched it and dragged it (0.5 cm rise).
  - 1 got no grasps: SAM3's mask covered about 345k points, and GraspGenX's outlier removal
    builds an N by N distance matrix (477 GB).
  - The first 1 to 3 candidates were often unreachable (IK or the wrist's joint limit).
- **Open:**
  - Filter by IK before ranking.
  - Approach until contact, not to a fixed site.
  - Fine-tune on Dex3 grasps from the sim; the paper reports GraspGenX works as an
    initialization for that.
- **Explained later:** `localize_object` disagreed with `plan_grasps` by up to 23 cm in
  some trials. `plan_grasps` projected the SAM3 mask onto a newer depth frame than the one
  it was segmented from, and the G1's body moves in between. It now projects onto the same
  frame (`tests/test_api.py`).
- **After the half-turn fix and the depth calibration** (2026-11-06/08), most failures
  were the robot falling, not the grasp. In a 9-trial batch with a fresh gated startup per
  trial, 2 trials lifted the bottle (4.7 and 5.2 cm; the second tipped it on the
  put-back). 6 of the other 7 involved a fall, which the sim's real-time problem above
  explains. Rerun once the sim keeps up with real time.
- **SAM3 re-localization:** the separate `localize_object` at Home that served as the
  re-localization reference sometimes picked the wrong region (scores 0.01-0.04, boxes on
  the image edge) while the plan's own mask was good. `plan_grasps` now returns
  `diagnostics.object_position`: where its own mask puts the object, estimated as
  `localize_object` does. The check uses it as the reference.
- **On the H100 container** (2026-11-09): 8 of 9 trials lifted the bottle (3.9-6.2 cm) and
  put it back upright 2.4-3.7 cm from where it stood, with no falls and no void trial. The
  failure grasped 3.5 cm below the skill's site; the hand closed on the bottle's base and
  the bottle tipped out on the lift.
- **The hand and the case:** the third view now draws contact points (the viewer's `c`),
  and each trial reports `case_touches`, the robot links that touched the case on each move.
  Interpolating the joints straight from Home to the pre-grasp swings the index finger
  into the case's near edge (20-65 N). At 65 N MuJoCo reset the whole model: the sim log
  showed `unstable at DOF 0 (floating_base_joint)`, which explains the silent resets with
  parked objects in an earlier batch. A low grasp also rests the bottom of the hand on the
  case top, where friction holds it short of the bottle. The check now:
  - raises a candidate below the skill's site to the site's height;
  - goes first to the pre-grasp height pulled back toward the body (12 cm, else 8 or 4 cm,
    whichever the IK reaches), then in level. Above the pre-grasp is out of reach with the
    grasp's orientation (4-7 cm short at 8 cm up).

  In the next 9 trials all 9 lifted the bottle (3.2-6.7 cm) and put it back upright 1.4-5.2 cm
  from where it stood, and no trial touched the case on the reach to the pre-grasp. Three were
  void: the shared server slowed the sim to 0.20-0.79x. Contacts left:
  - **Leaving Home, every trial (11-24 N):** at Home the right hand hangs at the case's near
    corner (near face 0.30 m ahead, top at torso height), so the index and middle fingers
    press on it and scrape it as the hand rises.
  - **Moving in, 2 trials (2.5 and 7.3 N):** the middle finger brushed the case top.

  **Leaving Home (11-10):** in the full-body model with the case added, the right hand at
  Home is 0.8 cm inside the case, so it touches before any move. Two more moves now come
  before the hover:
  1. The hand clears the corner: back 3 cm, out 4 cm and up 8 cm in Home's orientation, with
     two smaller offsets as fallbacks.
  2. It rises beside the case to the pre-grasp height in the grasp's orientation. The turn
     from hanging to level therefore happens beside the case, not across its corner.

  Backing straight off is refused by the leg guard: the thumb comes within 2.8 cm of the hip.
  Moving out sideways alone is refused too in some stances. The rise was added because,
  without it, the hover move scraped the corner even after the clearance (10-28 N).
  Offline, none of the clearance offsets brings the arm nearer the legs than Home, even with
  the knees bent. In 6 trials:
  - the clearance was accepted in all 6, and all 6 lifted the bottle and put it back
    upright, with none void;
  - leaving Home still touched at 6-10 N (the fingers leaving the overlap), against 11-24 N
    before;
  - the rise, hover and pre-grasp touched nothing, except the left index finger at 1.5 N
    once (SONIC's torso turn);
  - trial 6 touched on the grasp and put-back (wrist 8.9 N).

  A touch-free start needs a Home or a case layout that do not overlap.

Other open-source grasp generators, for dexterous and humanoid hands:

| Method | Output | Hands | Dex3 fit | License |
|---|---|---|---|---|
| [GraspGenX](https://github.com/NVlabs/GraspGenX) | wrist pose, open/close | any, zero-shot from a swept volume | ships `unitree_g1` | Apache-2.0 code, NVIDIA model license |
| [Dexonomy](https://github.com/JYChen18/Dexonomy) + [DexLearn](https://github.com/JYChen18/DexLearn) (RSS 2025) | wrist pose + finger joints, all grasp types | Shadow, Allegro, Leap, MANO, Unitree G1 | G1 hand supported for synthesis; learned checkpoints are Shadow | CC BY-NC 4.0 |
| [D(R,O) Grasp](https://github.com/zhenyuwei2003/DRO-Grasp) (ICRA 2025) | wrist pose + finger joints | Barrett, Allegro, Shadow; new hands via URDF | needs Dex3 grasp data to train | MIT |
| [BODex](https://pku-epic.github.io/BODex) (ICRA 2025) | grasp synthesis, GPU optimisation | Shadow, Allegro, Leap | dataset generator only | see project page |
| [DexGraspNet 2.0](https://arxiv.org/abs/2410.23004) (CoRL 2024) | dexterous grasps in clutter from one depth view | LEAP (90.7 % real) | retrain per hand | see repo |
| [AnyDexGrasp](https://github.com/graspnet/AnyDexGrasp) (2025) | learned from real trials | Allegro, DH3, Inspire | per-hand data collection | CC BY-NC 4.0 |
| [MachaGrasp](https://arxiv.org/abs/2510.06068) (2025) | finger joints given object cloud and wrist pose | cross-embodiment | could add fingers on top of a GraspGenX wrist pose | see project page |
| [CrossDex](https://github.com/PKU-RL/CrossDex) (ICLR 2025) | RL grasp policy | cross-embodiment | policy, not a generator; RL code unreleased | see repo |
| Contact-GraspNet (already a provider here) | wrist pose | parallel jaw | no | see submodule |

GraspGenX is the only one that runs zero-shot on the Dex3, with a permissive code licence
and its own server. Dexonomy is the closest for full finger postures on the G1 hand, but
its licence is non-commercial and its learned models need Dex3 training.

### Sim2sim (SONIC MuJoCo loop)

Run on the workstation on 2026-10-18 (headless: the MuJoCo viewer on an Xvfb
display, `9` injected with pynput; fork at `6a1741c`, ASPIRE at the commit that
records this). Steps 1 to 5 done; step 6 still pending.

Two things the gate corrected in ASPIRE, both now committed:

- SONIC publishes feedback only in its CONTROL state, so the first `engage()`
  cannot wait for feedback before `start`. It now holds the profile home on the
  stream, sends `start`, waits for feedback (5 s), then seeds the chain from
  the measured pose. A later `engage()` with feedback present keeps the old
  order. Both orders were exercised against the real deploy binary.
- Missing depth is encoded as zero (no return), not NaN: `CameraObservation`
  rejects NaN and every observation, including `go_home`'s, failed to build.

Camera note: the fork's `.mp4` replay driver publishes an empty image dict
through the composed server (it returns `color_image`, which the server does
not merge); the gate used a 20-line synthetic publisher in the composed
schema instead. Not needed on PC2, where the RealSense driver runs.

1. Fork terminal 1: `source .venv_sim/bin/activate && python gear_sonic/scripts/run_sim_loop.py`
   (headless: `DISPLAY=:99 ... --enable-onscreen` under `Xvfb :99`; `9` is a
   GLFW key callback only, so the viewer must exist to drop the robot).
2. Fork terminal 2, from `gear_sonic_deploy/`:
   `./deploy.sh --input-type zmq_manager --output-type zmq --zmq-host 127.0.0.1 sim`;
   wait for `Init done`, then press `9` in the MuJoCo window **after** the
   policy is started (ASPIRE's engage sends `start`; dropping first lets the
   robot fall). Results below were taken with the robot dropped; on the band
   the home residuals were roughly twice as large.
3. Copy the `g1-lab` profile and set `station: g1-sim`, `feedback_host: 127.0.0.1`,
   `camera.host: 127.0.0.1`; keep the same `command_bind`.
4. Run the `cap-harness run` command above (without `--station-backend fake`; the
   batch runner engages on `--allow-motion`, so no separate engage step) and
   `scripts/start_system2.sh --benchmark g1_real --station g1-sim --station-config-root <copy-root> --allow-motion --engage`
   against that profile.
5. Expect `home_verified: true` and a right-arm `move_to_pose` with
   `position_error_m < 0.01`, `orientation_error_rad < 0.10` and
   `joint_target_converged: true`.
6. Kill feedback for 2 s (pause `deploy.sh` output or unplug), restore, press
   Engage SONIC in Viser; expected: arms ramp back from where they are, no jump
   (this also checks that a second `command{start=1, planner=1}` to the running
   `zmq_manager` is accepted); record the result.

Result (steps 1 to 5, 2026-10-18): the whole chain works end to end; the
tracking gate does **not** pass. Engage switched SONIC to CONTROL and enabled
its planner; `cap_program_go_home` streamed and returned `ok: true` with
`home_verified: false`; the Dex3 hands tracked `cap_g1_real__set_hand_joints`
to within about 0.05 rad (closed pose measured `[0.01, 0.01, 1.71, -1.52, -1.71, -1.52, -1.71]`).
Arm tracking, robot dropped, per-joint `measured - home` in rad:

| Checkpoint | left (sh_p, sh_r, sh_y, elbow, wr_r, wr_p, wr_y) | right | max |
| --- | --- | --- | --- |
| `release` | 0.001, -0.005, 0.046, -0.032, 0.033, -0.091, -0.035 | -0.036, 0.007, -0.033, 0.018, 0.050, -0.111, 0.016 | 0.11 (wrist pitch) |
| `sonic_v1_1` | 0.027, 0.015, 0.021, -0.090, 0.028, 0.005, 0.007 | -0.004, -0.047, 0.058, -0.025, 0.091, -0.034, -0.021 | 0.09 |

Right-arm `move_to_pose` (mink + interpolation), end-effector error against
the goal, `sonic_v1_1`: +3 cm forward settles at about 1.0 cm (0.7 to 1.7 cm,
oscillating), -3 cm retract at 2.0 cm, +5 cm up at 2.6 cm; the error is flat
from 1 s to 5 s after the command, so it is a steady bias of the learned
controller, not slow convergence. With `release`, +3 cm forward passed
(0.7 cm) and the retract failed (3.0 cm). Verdict: the spec section 9
criteria (<= 0.05 rad hold, <= 1.5 cm) are not met in sim with either
checkpoint; remedies are the arm kp/kd tuning on PC2 or the decoupled-WBC
fallback (section 7), or a bounded correction of the command in ASPIRE.

Correction rounds (same rig, `sonic_v1_1`, robot dropped, 2026-10-18): the
`controller.pose_correction_rounds` profile knob (3 on `g1-lab`) makes
`move_to_pose` re-plan to the previous command plus the measured residual, up
to that many rounds, verifying each against the original goal; it stops on
success, on a stall (a round that does not beat 75% of the previous error) or
at a 5 cm per-axis offset cap, and reports `correction_rounds` and
`correction_offset_m`. With it, every move passed the 1 cm tolerance:

| Right-arm move (torso frame) | rounds | final EE error | offset from goal (x, y, z) | wall time |
| --- | --- | --- | --- | --- |
| +3 cm forward | 1 | 0.6 cm | -0.3, +1.3, -0.7 cm | 2.2 s |
| -3 cm retract | 0 | 0.6 cm | none | 1.2 s |
| +5 cm up | 2 | 0.9 cm | -2.2, -1.5, -1.1 cm | 3.8 s |
| +10 cm forward | 0 | 0.7 cm | none | 1.4 s |

The error stayed under 1 cm for the 5 s after each return (0.3 to 0.9 cm,
oscillating). The bias is not along the move axis alone (the "up" move needed
a sideways and downward offset), so the task-space loop is the right place
for it rather than a per-axis gain. The raw single-shot bias varies between
runs by about 1 cm, which is why the retract needed no round here and 2.0 cm
earlier. Cost: about 1.1 s per round.

Result (step 6): ______ (pending; the re-engage order after an outage was
exercised once by a server restart with SONIC already in CONTROL, and the
second `command{start=1, planner=1}` was accepted without a jump).

## 7. Acceptance test

Pending operator run. `scripts/g1_tracking_acceptance.py` (Task 15) automates it.

| Test | Pass criterion | Result |
| --- | --- | --- |
| Hold the upper-body target 5 s | max per-joint error <= 0.05 rad, both arms | FAIL 2026-10-19: max 0.11 rad (shoulder yaw, wrist roll), steady after ~2.5 s |
| Ten 0.15 m vertical segments, up from the start pose then back (default `--segment-m 0.15`; the earlier torso-X retract put the hand beside the thigh and it hit the leg); speed is logged per segment, not enforced, because the interpolation planner ignores `time_dilation_factor` | final EE error <= 1.5 cm and <= 5 deg; no 0.10 rad residual failure | FAIL 2026-10-20 (torso-X version, hand touching the leg): worst 37.9 mm, 3 of 10 within 1.5 cm after 1-2 correction rounds |
| Hold a 300 g object | repeat the 5 s hold, error <= 0.05 rad | ______ |

**Operator decision 2026-10-20:** an end-effector error of about 4 cm is accepted
for now. It comes from SONIC's arm tracking, not from ASPIRE, and the session goal
is the ASPIRE-SONIC integration; tracking (kp/kd on PC2) is revisited later.

`move_to_pose` already runs up to `controller.pose_correction_rounds` corrective
rounds (section 6, sim2sim); the segment test reports the rounds each segment
used. If tracking still fails, tune by editing the arm kp/kd constants in the
fork's `policy_parameters.hpp` and rebuilding on PC2 (no runtime gain flag
exists); higher gains make each round count for more. If that
round fails, the fallback is the decoupled-WBC body client, which is not built.
