#!/usr/bin/env bash
# The G1 sim (scripts/g1_sim.sh) and GraspGenX in a container on a GPU server, where the sim
# gets cores of its own: on the workstation, other load slows the sim below real time and
# SONIC, on the wall clock, falls (docs/g1-real.md, "The sim must keep up with real time").
#
#   scripts/g1_sim_remote.sh sync     mirror the built trees to the server (same absolute paths)
#   scripts/g1_sim_remote.sh build    build docker/g1-sim.Dockerfile there
#   scripts/g1_sim_remote.sh start    (re)start the container, then GraspGenX in it (port 5586)
#   scripts/g1_sim_remote.sh run CMD  run CMD in the container, from ASPIRE's root, e.g.
#                                     run scripts/g1_sim.sh smoke --keep
#
# Overrides: G1_SIM_HOST (ssh alias, h100_174), G1_SIM_GPU (1), G1_SIM_CPUS (80-91,176-187:
# twelve physical cores and their sibling threads), G1_SIM_GGX_CPUS (88-91,184-187, the four of
# them GraspGenX is held to: planning on all of them slowed the sim to 0.7x), GRASPGENX_ROOT,
# GRASPGENX_DATA, GR00T_WBC_ROOT, TensorRT_ROOT (the roots must lie under $HOME, which is
# what the container mounts; GRASPGENX_DATA is mounted on its own).
# The container keeps Docker's default network, a private loopback, so SONIC's DDS never
# meets another container's. It publishes no port: the CAP server binds the container's
# 127.0.0.1, so its MCP (8223) is driven from inside, through run.
set -euo pipefail
HOST="${G1_SIM_HOST:-h100_174}" GPU="${G1_SIM_GPU:-1}" CPUS="${G1_SIM_CPUS:-80-91,176-187}"
GGX_CPUS="${G1_SIM_GGX_CPUS:-88-91,184-187}"
ASPIRE_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
WBC="${GR00T_WBC_ROOT:-$HOME/work/GR00T-WholeBodyControl}"
TRT="${TensorRT_ROOT:-$HOME/TensorRT/TensorRT-10.13.0.35}"
GGX="${GRASPGENX_ROOT:-$HOME/work/GraspGenX}" GGX_DATA="${GRASPGENX_DATA:-/mnt/data/jihun/GraspGenX}"
NAME="jihun-aspire-g1sim-gpu$GPU" IMAGE=jihun-aspire-g1sim REMOTE=aspire-g1sim  # REMOTE: under the server account's home
UV="$HOME/.local/share/uv/python"
for root in "$ASPIRE_ROOT" "$WBC" "$TRT" "$GGX"; do
  [[ "$root" == "$HOME"/* ]] || { printf '%s is not under %s, which the container mounts\n' "$root" "$HOME" >&2; exit 2; }
done

sync() {
  local root; root="$(ssh "$HOST" "mkdir -p $REMOTE/root$WBC $REMOTE/root$ASPIRE_ROOT && chmod 700 $REMOTE && echo \$HOME/$REMOTE/root")"
  # whole trees go over, .gitignore'd venvs included, so local secrets are left out by name
  local rs=(rsync -aR --delete -z --info=stats1 --exclude=__pycache__ --exclude='.env' --exclude='.env.*'
    --exclude=.aws --exclude=.ssh --exclude=.netrc --exclude='*.pem' --exclude='*.key' --exclude='id_rsa*'
    --exclude='id_ed25519*' --exclude='id_ecdsa*' --exclude=.git-credentials --exclude=.claude)
  # uv's minor-version links are what the venvs' pythons point at
  "${rs[@]}" /usr/local/cuda-13.0/lib64/libcudart.so.13* /opt/onnxruntime \
    "$TRT"/lib/libnvinfer.so.10* "$TRT"/lib/libnvonnxparser.so.10* "$TRT"/lib/libnvinfer_builder_resource.so.10* \
    "$UV"/cpython-3.1{0,1,2}-linux-x86_64-gnu "$(readlink -f "$UV/cpython-3.10-linux-x86_64-gnu")" \
    "$(readlink -f "$UV/cpython-3.11-linux-x86_64-gnu")" "$(readlink -f "$UV/cpython-3.12-linux-x86_64-gnu")" \
    "$HOST:$root/"
  # SONIC's engines are rebuilt for the server's GPU
  "${rs[@]}" --exclude='*.trt' --exclude=/gear_sonic_deploy/build "$WBC"/./gear_sonic "$WBC"/./gear_sonic_deploy \
    "$WBC"/./.venv_sim "$WBC"/./pyproject.toml "$WBC"/./external_dependencies/unitree_sdk2_python "$HOST:$root$WBC/"
  "${rs[@]}" --exclude=.git --exclude=.codegraph --exclude='*.log' "$ASPIRE_ROOT" "$GGX" \
    "$GGX_DATA"/.venv "$GGX_DATA"/graspgenx_checkpoints "$GGX_DATA"/gripper_descriptions "$HOST:$root/"
}

build() {
  ssh "$HOST" "mkdir -p $REMOTE/build" && scp -q "$ASPIRE_ROOT/docker/g1-sim.Dockerfile" "$HOST:$REMOTE/build/Dockerfile"
  ssh "$HOST" "docker build -q --build-arg UID=\$(id -u) -t $IMAGE $REMOTE/build"
}

start() {
  ssh "$HOST" "R=\$HOME/$REMOTE/root; docker rm -f $NAME >/dev/null 2>&1; docker run -d --name $NAME \
--gpus '\"device=$GPU\"' --cpuset-cpus $CPUS --shm-size 8g \
-v \$R$HOME:$HOME -v \$R/opt/onnxruntime:/opt/onnxruntime:ro -v \$R/usr/local/cuda-13.0:/usr/local/cuda-13.0:ro \
-v \$R$GGX_DATA:$GGX_DATA $IMAGE >/dev/null && docker exec -w $GGX $NAME tmux new-session -d -s aspire-graspgenx \
'GRASPGENX_CHECKPOINT_DIR=$GGX_DATA/graspgenx_checkpoints GRASPGENX_GRIPPER_CFG_DIR=$GGX_DATA/gripper_descriptions \
taskset -c $GGX_CPUS .venv/bin/python client-server/graspgenx_server.py --config $GGX_DATA/graspgenx_checkpoints/release \
--assets_dir assets --port 5586 > /tmp/graspgenx.log 2>&1'"
  printf '%s on %s: GPU %s, CPUs %s; GraspGenX loading (about 1 min)\n' "$NAME" "$HOST" "$GPU" "$CPUS"
}

case "${1:-}" in
  sync) sync ;;
  build) build ;;
  start) start ;;
  run) shift; ssh "$HOST" "docker exec -w $ASPIRE_ROOT -e GR00T_WBC_ROOT=$WBC -e TensorRT_ROOT=$TRT \
$NAME $(printf '%q ' "$@")" ;;
  *) sed -n '2,16p' "$0" | sed 's/^# \{0,1\}//'; exit 2 ;;
esac
