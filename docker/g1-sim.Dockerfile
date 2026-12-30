# The G1 SONIC MuJoCo sim, its CAP server and GraspGenX, on a GPU server
# (scripts/g1_sim_remote.sh syncs, builds and starts it).
#
# Only system libraries live in the image. The workstation's built trees (the sim and SONIC
# venvs and binary, TensorRT, onnxruntime, cudart, uv's pythons, ASPIRE, GraspGenX) are synced
# to the server and mounted at the same absolute paths, so nothing is rebuilt except SONIC's
# TensorRT engines, which it regenerates itself for a new GPU type.
#
# The user takes the uid of the server account that owns the synced files (kube, 1001):
# SONIC aborts on a uid without a passwd entry. No WORKDIR: Docker would create it, as root,
# inside the mount before the files arrive.
FROM ubuntu:22.04
ARG UID=1001
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
      tmux iproute2 curl procps ca-certificates libzmq5 libsodium23 libbsd0 libgssapi-krb5-2 \
      libegl1 libgl1 libglvnd0 libgomp1 libglib2.0-0 ffmpeg \
    && rm -rf /var/lib/apt/lists/* \
    && useradd -u "$UID" -M -d /home/jihun -s /bin/bash jihun && ln -s /usr/local/cuda-13.0 /usr/local/cuda
# graphics: MuJoCo renders the cameras through NVIDIA's EGL
ENV NVIDIA_DRIVER_CAPABILITIES=all LANG=C.UTF-8 USER=jihun
USER jihun
CMD ["sleep", "infinity"]
