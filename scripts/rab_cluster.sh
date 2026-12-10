#!/usr/bin/env bash
# RobotAgentBench where jobs are containers: the settings of one installation and the steps of its runbook, in one file.
#
#   source <this checkout>/scripts/rab_cluster.sh     # once per shell (bash): loads the settings and defines `rab`
#   rab <step> [arguments]                            # on the development machine, or in a job of one of the images
#   bash scripts/rab_cluster.sh <step> [arguments]    # the same from any shell; what a job is started with
#
# The settings are in ../env.sh on the shared volume (outside both checkouts), created from scripts/rab_cluster.env the
# first time this file is sourced: three values are the installation's own (its storage volume, its GPU quota group, and
# where its images are pushed), the rest are the cluster's and are in already; everything else is derived from them.
# The steps, in the order of docs/robotagentbench-cluster-runbook.md:
#
#   development machine   devpython, proxy, dockerd, pull, login, setup, models, images, restore [episodes],
#                        predict [image], submit-services, submit-episodes [episodes] [jobs], get <job>, logs [job],
#                        stop <job>|all
#   in a job (rab shell)  check, config, smoke, config --from-smoke, calibrate, power -- <command>,
#                        episode [task.json], native -- <command>
#   what a job is given   job-services, job-episodes
#   anywhere              settings, summarize
#
# RAB_DRY_RUN=1 prints the commands a step would give to git, pip, docker, rlaunch and rjob, and runs nothing.
# No key or token is needed by the steps before the jobs: OMNI_KIT_ACCEPT_EULA is read from the environment, SAM 3 comes
# from ModelScope and the other models are open on the Hugging Face Hub. Two steps are root's by what they are: dockerd
# sets the machine's Docker (once; nothing where it is set), and restore runs as the user a job runs as, root (the
# benchmark serves only the deployment its own user prepared). The others run as the user: where Docker answers only to
# root, CAPTAIN_DOCKER_SUDO=1 in env.sh puts a `docker` first on PATH that is sudo's, so that that command alone is root's.
# Optional, beside the settings: CAPTAIN_SERVICE_WAIT (seconds an episode waits for the services [1800]), CAPTAIN_PULL_WAIT
# (how long rlaunch waits in the queue for quota and a node before it gives up [30m0s]: where the quota group's is spent,
# a job waits there and starts when some is free), CAPTAIN_JOB_CPU, CAPTAIN_JOB_MEMORY, CAPTAIN_SERVICES_MEMORY (which
# the public GPU pools' quota groups replace by their GPU tiers: on the one used first, 1 GPU came with 20 CPUs and
# 220 GiB), CAPTAIN_DOCKER_MIRROR (what dockerd gives the daemon for Docker Hub [https://docker.1ms.run, the guide's
# example]).
# CAPTAIN_POLICY_API=1 in env.sh: the coding model is an OpenAI-compatible API elsewhere (POLICY_URL and POLICY_MODEL name
# it there), so CaPtain-4B is neither fetched nor served, and the services job serves the two perception services only.
# The API's key is written nowhere. It is CAPTAIN_API_KEY in the environment of the shell that submits, and `rab shell` and
# `rab submit-episodes` give it, with the launcher's own -e (rlaunch's, rjob's), to the jobs that ask the model alone
# (so it is in their description).
CAPTAIN_HARNESS=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)
export CAPTAIN_HARNESS
CAPTAIN_WORK=${CAPTAIN_WORK:-$(dirname "$CAPTAIN_HARNESS")}
export CAPTAIN_WORK

if [ ! -f "$CAPTAIN_WORK/env.sh" ]; then
  cp "$CAPTAIN_HARNESS/scripts/rab_cluster.env" "$CAPTAIN_WORK/env.sh"
  echo "rab: settings created at $CAPTAIN_WORK/env.sh, with placeholders: fill them in, then source this file again" >&2
  return 1 2>/dev/null || exit 1
fi
. "$CAPTAIN_WORK/env.sh"

for name in CAPTAIN_STORAGE CAPTAIN_GPU_GROUP CAPTAIN_IMAGE_PROJECT CAPTAIN_IMAGE_REGISTRY CAPTAIN_IMAGE_TAG CAPTAIN_PROXY_SCRIPT; do
  case "${!name:-}" in ''|*'<'*|*'>'*)
    echo "rab: fill $name in $CAPTAIN_WORK/env.sh" >&2; return 1 2>/dev/null || exit 1 ;; esac
done
export CAPTAIN_MOUNT=${CAPTAIN_MOUNT:-/mnt/shared-storage-user/$CAPTAIN_STORAGE}
export RAB_ROOT=${RAB_ROOT:-$CAPTAIN_WORK/RobotAgentBench} RAB_HOME=$CAPTAIN_WORK/rab
export RAB_PY=$RAB_ROOT/.venv/bin/python
export RAB_REPOSITORY=${RAB_REPOSITORY:-https://github.com/AetherLabsAI/RobotAgentBench.git}
export RAB_ASSETS=${RAB_ASSETS:-assets-0.1.7.json} RAB_INSTANCES=${RAB_INSTANCES:-saved-instances-0.2.17.json}
export RAB_IMAGE=${RAB_IMAGE:-robotagentbench:native} RAB_TEMPLATE=robotagentbench_g1_capx_job.json
export CAPTAIN_IMAGE=$CAPTAIN_IMAGE_REGISTRY/$CAPTAIN_IMAGE_PROJECT/captain-rab:$CAPTAIN_IMAGE_TAG
export CAPTAIN_SERVICES_IMAGE=$CAPTAIN_IMAGE_REGISTRY/$CAPTAIN_IMAGE_PROJECT/captain-rab-sam3:$CAPTAIN_IMAGE_TAG
export CAPTAIN_MODELS_DIR=$CAPTAIN_WORK/models CAPTAIN_RUNS=$CAPTAIN_WORK/runs
export CAPTAIN_TRANSFER_PYTHON=${CAPTAIN_TRANSFER_PYTHON:-/opt/captain/transfer/bin/python}
export STUDENT_PYTHON=${STUDENT_PYTHON:-/opt/captain/student/bin/python}
export ROBOTAGENTBENCH_ROOT=$RAB_ROOT ROBOTAGENTBENCH_RUNTIME=$RAB_HOME/Runtime
export ROBOTAGENTBENCH_SDK_SITE=${ROBOTAGENTBENCH_SDK_SITE:-/opt/robotagentbench/native}
export ROBOTAGENTBENCH_PYTHON=${ROBOTAGENTBENCH_PYTHON:-/usr/local/bin/python3.11}
export ROBOTAGENTBENCH_LOCK_ROOT=$RAB_HOME/locks ROBOTAGENTBENCH_LAUNCH_DIR=$RAB_HOME/launches
export ROBOTAGENTBENCH_RELEASE=$RAB_HOME/SavedConfigurations/release.json
# numpy's BLAS kernel, in every process a step or a job starts: the one the benchmark's registered geometry was computed
# with, OpenBLAS's SkylakeX kernels (the job images set them too, for the containers the benchmark starts itself). On a
# newer Xeon OpenBLAS chooses another, whose products differ in the last bit, and the benchmark's own checks then refuse
# its surfaces and its stains. Where a CPU has no AVX-512 for them, Haswell's kernels run (they reproduced the surfaces
# where this was met, not wipe_table).
OPENBLAS_CORETYPE=${OPENBLAS_CORETYPE:-SkylakeX}
[ "$OPENBLAS_CORETYPE" != SkylakeX ] || grep -q -w avx512f /proc/cpuinfo 2> /dev/null || OPENBLAS_CORETYPE=Haswell
export OPENBLAS_CORETYPE
export RAB_CONFIG=$RAB_HOME/config.json RAB_FIRST_TASK=$RAB_HOME/first.json RAB_JOBS=$RAB_HOME/jobs.txt
export CAPTAIN_JOB_PREFIX=${CAPTAIN_JOB_PREFIX:-captain-rab-}
RAB_ETC=${RAB_ETC:-/etc}              # where the machine's Docker is configured (a test's stand-in for /etc)
CAPTAIN_PYTHON=$CAPTAIN_TRANSFER_PYTHON
[ -x "$CAPTAIN_PYTHON" ] || CAPTAIN_PYTHON=python3          # outside the images: the development machine's own

rab_real_docker() {     # the installed docker, not the wrapper that a shell which sourced this file before has on PATH
  local entry
  local IFS=:
  for entry in $PATH; do
    case "$entry" in /*) ;; *) continue ;; esac             # as it is written into the wrapper: it has to hold from anywhere
    [ "$entry" != "$1" ] && [ -x "$entry/docker" ] && { echo "$entry/docker"; return 0; }
  done
  return 1
}
if [ "${CAPTAIN_DOCKER_SUDO:-}" = 1 ]; then       # only that command is root's: nothing a step writes on the volume is (the
  rab_docker_dir=$CAPTAIN_WORK/tools/bin          # benchmark's restore starts its containers as the user it runs as, through PATH)
  rab_docker_real=$(rab_real_docker "$rab_docker_dir") || rab_docker_real=
  if [ -n "$rab_docker_real" ]; then
    rab_docker_wrapper=$(printf '#!/bin/sh\nexec sudo %q "$@"\n' "$rab_docker_real")
    mkdir -p "$rab_docker_dir"
    if [ "$(cat "$rab_docker_dir/docker" 2> /dev/null)" != "$rab_docker_wrapper" ]; then
      printf '%s\n' "$rab_docker_wrapper" > "$rab_docker_dir/.docker.$$"
      chmod 700 "$rab_docker_dir/.docker.$$" && mv -f "$rab_docker_dir/.docker.$$" "$rab_docker_dir/docker"
    fi
    case ":$PATH:" in *":$rab_docker_dir:"*) ;; *) PATH="$rab_docker_dir:$PATH" ;; esac
    export PATH DOCKER=$rab_docker_dir/docker      # what scripts/rab_job_image.sh runs
  fi
  unset rab_docker_dir rab_docker_real rab_docker_wrapper
fi

rab_die() { echo "rab: $*" >&2; return 1; }
rab_docker() {         # the steps that build or start containers: Docker, for the user that runs them, without sudo
  local info
  info=$(docker info 2>&1) || {
    case "$info" in
      *permission\ denied*) info="Docker answers only to root here. Put CAPTAIN_DOCKER_SUDO=1 in $CAPTAIN_WORK/env.sh and source this file again: the docker command alone runs as sudo then, and nothing on the volume is root's" ;;
      *) info="Docker does not answer: ${info##*$'\n'}" ;;
    esac
    rab_die "$info"
  }
}
rab_docker_room() {    # the room Docker has where it keeps its images, said before the builds fill it: the three want about 80 GB
  local root free want=80
  root=$(docker info --format '{{.DockerRootDir}}' 2> /dev/null) || return 0
  free=$(df -Pk "$root" 2> /dev/null | awk 'NR == 2 { printf "%d", $4 / 1048576 }') || true     # no such directory yet: nothing to say
  [ -n "$free" ] || return 0
  echo "rab: Docker keeps its images at $root, with $free GB free there"
  [ "$free" -ge "$want" ] || echo "rab: the three images want about $want GB: a bigger data disk (its size is set when the development machine is created), or Docker's data moved (the guide, 011 镜像仓库问题: data-root)" >&2
}
rab_dockerfile_bases() {     # the images the benchmark's Dockerfile pins by digest, read from its checkout
  local line
  while IFS= read -r line; do
    case "$line" in
      [Ff][Rr][Oo][Mm]\ *@sha256:*) set -- $line; echo "$2" ;;
    esac
  done < "$RAB_ROOT/docker/Dockerfile"
}
rab_bases() {          # those, pulled before the benchmark's build: what fails here is the machine's Docker (its way out
  local ref line      # of the machine, its way to Docker Hub), never the build's, and hardly ever this user's
  [ -f "$RAB_ROOT/docker/Dockerfile" ] || { rab_die "no $RAB_ROOT/docker/Dockerfile: rab setup brings the benchmark's checkout"; return 1; }
  while IFS= read -r ref; do
    echo "rab: pulling $ref"
    if line=$(timeout 7200 docker pull --platform linux/amd64 --quiet "public.ecr.aws/docker/library/$ref" 2>&1); then
      echo "rab: its layers came from the public mirror of Docker Hub on ECR; the pinned name itself goes by the daemon's own route"
      line=$(timeout 900 docker pull --platform linux/amd64 --quiet "$ref" 2>&1) || { printf '%s\n' "$line" >&2; rab_die "$ref: the daemon's own route does not know it (as root, rab dockerd sets that route)"; return 1; }
      continue
    fi
    printf '%s\n' "$line" >&2
    echo "rab: not from ECR's public mirror of Docker Hub: the daemon's own route, then"
    line=$(timeout "${CAPTAIN_BASE_PULL_SECONDS:-900}" docker pull --platform linux/amd64 --quiet "$ref" 2>&1) || {
      printf '%s\n' "$line" >&2
      rab_die "the daemon gets $ref neither from ECR's mirror of Docker Hub nor by its own route: what it lacks is the machine's (as root, rab dockerd sets it: the daemon's way out of the machine, and a registry mirror where Docker Hub's anonymous pull limit is spent for the laboratory's shared address: the guide, 011 镜像仓库问题, 如何在开发机上配置 Docker Daemon 使用 http/https 代理)"
      return 1
    }
  done < <(rab_dockerfile_bases)
}
rab_remember_job() {   # what `rab logs` and `rab stop all` work on
  mkdir -p "$RAB_HOME"
  echo "$1" >> "$RAB_JOBS"
  echo "rab: $1 submitted   (rab logs $1)"
}
rab_last_job() { tail -n 1 "$RAB_JOBS" 2> /dev/null || true; }
rab_run() { if [ -n "${RAB_DRY_RUN:-}" ]; then printf '%q ' "$@"; printf '\n'; else "$@"; fi; }
rab_run_in() { local directory=$1; shift; if [ -n "${RAB_DRY_RUN:-}" ]; then echo "in $directory:"; rab_run "$@"; else (cd "$directory" && "$@"); fi; }
rab_eula() {
  [ "${OMNI_KIT_ACCEPT_EULA:-}" = YES ] || { rab_die "export OMNI_KIT_ACCEPT_EULA=YES first (env.sh), once NVIDIA's Omniverse license is accepted"; return 1; }
  printf '%s\n' -e OMNI_KIT_ACCEPT_EULA=YES
}
rab_job_flags() {     # what every job of this installation shares, one flag per line
  printf '%s\n' "--charged-group=$CAPTAIN_GPU_GROUP" --private-machine=group "--mount=gpfs://gpfs1/$CAPTAIN_STORAGE:$CAPTAIN_MOUNT" \
    --image-pull-policy=IfNotPresent --enable-sshd
  [ -z "${CAPTAIN_JOB_PRIVILEGED:-}" ] || printf '%s\n' --privileged=true
  [ -z "${CAPTAIN_POSITIVE_TAGS:-}" ] || printf '%s\n' "--positive-tags=$CAPTAIN_POSITIVE_TAGS"
}
rab_submit_flags() { rab_job_flags; rab_eula; }
rab_key_flag() {         # the coding model's key, to the jobs that ask the model and to no other: this shell's CAPTAIN_API_KEY
  rab_policy_api || return 0
  [ -n "${CAPTAIN_API_KEY:-}" ] || {
    rab_die "CAPTAIN_POLICY_API is set and this shell has no CAPTAIN_API_KEY: export it here, and rab shell and rab submit-episodes give it to the jobs (in their description, as rjob's -e does)"
    return 1; }
  if [ -n "${RAB_DRY_RUN:-}" ]; then printf '%s\n' -e "CAPTAIN_API_KEY=<the key of this shell>"; else printf '%s\n' -e "CAPTAIN_API_KEY=$CAPTAIN_API_KEY"; fi
}
rab_ask_flags() { rab_submit_flags || return $?; rab_key_flag; }     # of a job that asks the model
RAB_FLAGS=()
rab_flags() { local lines line; lines=$("$@") || return $?; RAB_FLAGS=()     # a helper's lines, one flag each
  while IFS= read -r line; do [ -z "$line" ] || RAB_FLAGS+=("$line"); done <<< "$lines"; return 0; }
rab_proxy_args() {    # the shell's proxy, as the build arguments Docker gives its containers
  local name
  for name in HTTP_PROXY HTTPS_PROXY NO_PROXY FTP_PROXY http_proxy https_proxy no_proxy ftp_proxy; do
    [ -z "${!name:-}" ] || printf '%s\n' --build-arg "$name=${!name}"
  done
  return 0
}
rab_in_job() {       # the nvidia-smi index of this job's GPU, as the benchmark's --gpu takes it (run_episode.sh passes it on)
  local index
  [ -n "${ROBOTAGENTBENCH_GPU:-}" ] || index=$(SIM_GPU= "$CAPTAIN_PYTHON" "$CAPTAIN_HARNESS/scripts/rab_job_check.py" gpu-index) || return $?
  export ROBOTAGENTBENCH_GPU=${ROBOTAGENTBENCH_GPU:-$index}
  export SIM_GPU=${SIM_GPU:-$ROBOTAGENTBENCH_GPU}
}
rab_policy_api() { [ -n "${CAPTAIN_POLICY_API:-}" ]; }    # the coding model is asked at an OpenAI-compatible API, not served by the services job
rab_services_env() {  # how episodes reach the services job, and the coding model
  case "${CAPTAIN_SERVICE_HOST:-}" in ''|*'<'*) rab_die "set CAPTAIN_SERVICE_HOST in $CAPTAIN_WORK/env.sh: the node the services job runs on" ;; esac
  export SAM3_URL="http://$CAPTAIN_SERVICE_HOST:${CAPTAIN_SAM3_PORT:-8114}"
  export MOLMO_URL="http://$CAPTAIN_SERVICE_HOST:${CAPTAIN_MOLMO_PORT:-8122}/v1"
  if ! rab_policy_api; then
    export POLICY_URL="http://$CAPTAIN_SERVICE_HOST:${CAPTAIN_POLICY_PORT:-8600}/v1"
    return 0
  fi
  case "${POLICY_URL:-}${POLICY_MODEL:-}" in ''|*'<'*)
    rab_die "CAPTAIN_POLICY_API is set in env.sh: POLICY_URL and POLICY_MODEL have to name the API there"; return 1 ;; esac
  export POLICY_AUTH=bearer                               # the key is CAPTAIN_API_KEY, in the environment only
  [ -n "${CAPTAIN_API_KEY:-}" ] || [ -z "${OPENAI_API_KEY:-}" ] || export CAPTAIN_API_KEY="$OPENAI_API_KEY"     # as the driver's own fallback
  [ -n "${https_proxy:-}${HTTPS_PROXY:-}" ] || rab_step_proxy      # an API off the cluster is reached as the machine reaches the internet
  export no_proxy="${no_proxy:+$no_proxy,}$CAPTAIN_SERVICE_HOST" NO_PROXY="${NO_PROXY:+$NO_PROXY,}$CAPTAIN_SERVICE_HOST"     # the services are not
}
rab_api_answers() {     # the policy API, once, by the way the driver's own requests go (proxy included): any HTTP answer
  local url=${POLICY_URL%/}   # means the job reaches it; its key is sent, never said
  [ -n "${CAPTAIN_API_KEY:-}" ] || {
    rab_die "the API's key is not in this job's environment: export CAPTAIN_API_KEY in the shell that submits (rab shell, rab submit-episodes give it to the job)"
    return 1; }
  "$CAPTAIN_PYTHON" -I - "$url" <<'API' || rab_die "the policy API at $url does not answer from this job: is it reached through the proxy (${https_proxy:-none}), or is its host in no_proxy?"
import os, sys
sys.path.insert(0, os.path.join(os.environ["CAPTAIN_HARNESS"], "src"))
from urllib.parse import urlsplit
from captain_harness.react.llm import open_connection
try:
    connection = open_connection(sys.argv[1], connect_timeout_s=30)
    connection.request("GET", urlsplit(sys.argv[1]).path + "/models", headers={"Authorization": "Bearer " + os.environ["CAPTAIN_API_KEY"]})
    connection.getresponse().read()
except Exception:                                         # 401 or 404 says as much as 200 about the way there
    raise SystemExit(1)
API
}
rab_wait_services() {  # the ports of the services job, until they answer (CAPTAIN_SERVICE_WAIT seconds [1800]); then, where the
  local wait=${CAPTAIN_SERVICE_WAIT:-1800} port open left        # coding model is an API, whether it answers once
  local deadline=$((SECONDS + wait))            # after `wait`: one local statement expands its words before it assigns
  local ports=("${CAPTAIN_SAM3_PORT:-8114}" "${CAPTAIN_MOLMO_PORT:-8122}")
  rab_policy_api || ports+=("${CAPTAIN_POLICY_PORT:-8600}")
  while :; do
    open=1
    for port in "${ports[@]}"; do
      (exec 3<>"/dev/tcp/$CAPTAIN_SERVICE_HOST/$port") 2> /dev/null || { open=; break; }
    done
    if [ -n "$open" ]; then                             # every port answered
      if rab_policy_api; then rab_api_answers || return $?; fi
      return 0
    fi
    left=$((deadline - SECONDS))
    [ "$left" -gt 0 ] || { rab_die "the services at $CAPTAIN_SERVICE_HOST do not answer on their ports after $wait s"; return 1; }
    sleep $((left < 20 ? left : 20))
  done
}
rab_dev_python() {    # a Python 3.11 or newer on the development machine
  local python=${CAPTAIN_DEV_PYTHON:-python3.11}
  [ -n "${RAB_DRY_RUN:-}" ] || command -v "$python" > /dev/null || { rab_die "no $python here: rab devpython puts a 3.11 beside env.sh, or name one in $CAPTAIN_WORK/env.sh as CAPTAIN_DEV_PYTHON"; return 1; }
  echo "$python"
}

rab_step_proxy() {
  case "${CAPTAIN_PROXY_SCRIPT:-}" in
    none) return 0 ;;
    ''|*'<'*) rab_die "set CAPTAIN_PROXY_SCRIPT in $CAPTAIN_WORK/env.sh"; return 1 ;;
  esac
  if [ -n "${RAB_DRY_RUN:-}" ]; then echo "source <(curl -sSL --fail $CAPTAIN_PROXY_SCRIPT)"; return 0; fi
  local script                                  # sourced here: the proxy is this shell's from now on
  script=$(curl -sSL --fail "$CAPTAIN_PROXY_SCRIPT") || { rab_die "the proxy setup script was not fetched from $CAPTAIN_PROXY_SCRIPT"; return 1; }
  [ -n "$script" ] || { rab_die "the proxy setup script at $CAPTAIN_PROXY_SCRIPT is empty"; return 1; }
  source <(printf '%s\n' "$script")
}
rab_step_pull() {
  (rab_step_proxy && rab_run git -C "$CAPTAIN_HARNESS" pull --ff-only) || return $?
  [ -n "${RAB_DRY_RUN:-}" ] || . "$CAPTAIN_HARNESS/scripts/rab_cluster.sh"     # the steps as they are now
}
rab_step_login() {     # the registry asks for a user and a password: the Access Key, and its Secret Key
  [ -n "${RAB_DRY_RUN:-}" ] || rab_docker || return $?
  echo "rab: user is the Access Key of the platform (密钥管理), one made with the scope 镜像操作 as its manual asks; password its Secret Key"
  rab_run docker login "$CAPTAIN_IMAGE_REGISTRY"
}
rab_step_devpython() {     # a Python 3.11 beside env.sh, for a development machine that has none of its own (the H cluster's
  local dir="$CAPTAIN_WORK/devpython" found line    # image has 3.10): uv's standalone builds, uv beside them, neither in a shell's rc
  if [ -x "$dir/python3.11" ]; then echo "rab: $dir/python3.11 is there ($("$dir/python3.11" -V 2>&1))"; return 0; fi
  if [ -z "${CAPTAIN_DEV_PYTHON:-}" ] && found=$(command -v python3.11) && "$found" -V > /dev/null 2>&1; then
    echo "rab: this machine has $found ($("$found" -V 2>&1)): nothing to put beside env.sh"
    return 0
  fi
  rab_step_proxy
  export UV_INSTALL_DIR="$dir/bin" UV_NO_MODIFY_PATH=1 UV_PYTHON_INSTALL_DIR="$dir/python"
  rab_run mkdir -p "$dir"
  rab_run sh -c 'curl -LsSf https://astral.sh/uv/install.sh | sh'
  rab_run "$dir/bin/uv" python install 3.11
  set -- "$dir/python/"cpython-3.11*/bin/python3.11     # the build uv put there (the pattern itself in a dry run)
  rab_run ln -sfn "$1" "$dir/python3.11"
  line="export CAPTAIN_DEV_PYTHON=$dir/python3.11   # put here by rab devpython: uv's standalone Python 3.11, beside this file"
  if [ -n "${RAB_DRY_RUN:-}" ]; then echo "$line   # into $CAPTAIN_WORK/env.sh, in the place of its commented line"
  elif grep -q -E '^#? *export CAPTAIN_DEV_PYTHON=' "$CAPTAIN_WORK/env.sh"; then
    sed -i.bak -E "s|^#? *export CAPTAIN_DEV_PYTHON=.*|$line|" "$CAPTAIN_WORK/env.sh" && rm -f "$CAPTAIN_WORK/env.sh.bak"
    echo "rab: env.sh names it now ($line); source this file again for the steps to see it"
  else
    printf '%s\n' "$line" >> "$CAPTAIN_WORK/env.sh"
    echo "rab: added to env.sh: $line; source this file again for the steps to see it"
  fi
}
rab_dockerd_pulls() {     # whether the daemon gets a tiny image of Docker Hub, by whatever route it was given
  local out
  out=$(timeout "${CAPTAIN_BASE_PULL_SECONDS:-120}" docker pull -q hello-world 2>&1) || { printf '%s\n' "${out##*$'\n'}"; return 1; }
  docker rmi -f hello-world > /dev/null 2>&1 || true
}
rab_dockerd_restart() {
  [ -n "${RAB_DRY_RUN:-}" ] || [ -z "$(docker ps -q)" ] || { rab_die "containers are running (docker ps): stop them, then rab dockerd again"; return 1; }
  rab_run systemctl daemon-reload
  rab_run systemctl restart docker
}
rab_step_dockerd() {     # the machine's Docker, as root, once: the shell's proxy for its way out of the machine (the guide, 011
  local http https no config dropin mirror   # 镜像仓库问题, 如何在开发机上配置 Docker Daemon 使用 http/https 代理), and a registry
  [ -n "${RAB_DRY_RUN:-}" ] || [ "$(id -u)" -eq 0 ] || { rab_die "the machine's Docker is root's to set: sudo bash '$CAPTAIN_HARNESS/scripts/rab_cluster.sh' dockerd"; return 1; }   # mirror of Docker Hub where the laboratory's shared address has spent its anonymous pull limit
  rab_step_proxy
  http=${http_proxy:-${HTTP_PROXY:-}}
  https=${https_proxy:-${HTTPS_PROXY:-}}
  no=${no_proxy:-${NO_PROXY:-}}
  config=$RAB_ETC/docker/daemon.json
  dropin=$RAB_ETC/systemd/system/docker.service.d/http-proxy.conf
  mirror=${CAPTAIN_DOCKER_MIRROR:-https://docker.1ms.run}
  [ -n "${RAB_DRY_RUN:-}" ] || { [ -n "$http" ] && [ -n "$https" ]; } || { rab_die "this shell has no proxy to give the daemon (http_proxy, https_proxy): rab proxy first, or CAPTAIN_PROXY_SCRIPT where no proxy is needed"; return 1; }
  no=${no:-localhost,127.0.0.1,10.0.0.0/8,100.96.0.0/12,.pjlab.org.cn}
  http=${http:-'<the proxy rab proxy gives this shell>'}
  https=${https:-$http}
  if [ -z "${RAB_DRY_RUN:-}" ]; then
    rab_docker || return $?
    if rab_dockerd_pulls; then echo "rab: the daemon gets images from Docker Hub: nothing to set"; return 0; fi
  fi
  if [ -f "$dropin" ]; then
    echo "rab: $dropin is there already"
  else
    echo "rab: the daemon's proxy is written to $dropin"
    if [ -n "${RAB_DRY_RUN:-}" ]; then
      printf 'mkdir -p %q; write [Service] Environment HTTP_PROXY=%s HTTPS_PROXY=%s NO_PROXY=%s to %q\n' "${dropin%/*}" "$http" "$https" "$no" "$dropin"
      rab_dockerd_restart
      return 0
    fi
    mkdir -p "${dropin%/*}"
    printf '[Service]\nEnvironment="HTTP_PROXY=%s"\nEnvironment="HTTPS_PROXY=%s"\nEnvironment="NO_PROXY=%s"\n' "$http" "$https" "$no" > "$dropin"
    rab_dockerd_restart || return $?
    if rab_dockerd_pulls; then echo "rab: the daemon gets images from Docker Hub now"; return 0; fi
  fi
  echo "rab: still not: $mirror goes into $config (registry-mirrors, as the guide's daemon.json has it); the file as it was is kept in $RAB_HOME/docker"
  if [ -n "${RAB_DRY_RUN:-}" ]; then echo "python3 -I - $config $mirror   # adds registry-mirrors to what is there"; rab_dockerd_restart; return 0; fi
  mkdir -p "$RAB_HOME/docker" "${config%/*}"
  [ ! -f "$config" ] || cp -p "$config" "$RAB_HOME/docker/daemon.json.$(date +%Y%m%dT%H%M%S)"
  "$CAPTAIN_PYTHON" -I - "$config" "$mirror" <<'JSON' || return $?
import json
import sys

path, mirror = sys.argv[1], sys.argv[2]
try:
    with open(path) as source:
        config = json.load(source)
except FileNotFoundError:
    config = {}
mirrors = config.get("registry-mirrors") or []
if mirror not in mirrors:
    mirrors.insert(0, mirror)
config["registry-mirrors"] = mirrors
with open(path, "w") as out:
    json.dump(config, out, indent=4)
    out.write("\n")
JSON
  rab_dockerd_restart || return $?
  rab_dockerd_pulls && { echo "rab: the daemon gets images from Docker Hub now"; return 0; }
  rab_die "not yet: what docker pull hello-world says is what the daemon still lacks (the guide, 011 镜像仓库问题); rab images takes the base images it pins from the public mirror of Docker Hub on ECR either way"
}
rab_step_setup() { (
  set -euo pipefail
  rab_step_proxy
  mkdir -p "$RAB_HOME" "$CAPTAIN_RUNS" "$ROBOTAGENTBENCH_LOCK_ROOT" "$ROBOTAGENTBENCH_LAUNCH_DIR"
  [ -d "$RAB_ROOT/.git" ] || rab_run git clone --branch main "$RAB_REPOSITORY" "$RAB_ROOT"
  local python
  python=$(rab_dev_python) || exit $?             # the benchmark's own tools need Python 3.11
  [ -x "$RAB_PY" ] || rab_run "$python" -m venv "$RAB_ROOT/.venv"
  "$RAB_PY" -m robotagentbench --version > /dev/null 2>&1 || rab_run "$RAB_PY" -m pip install "$RAB_ROOT"
  if [ ! -d "$RAB_HOME/Assets" ]; then     # the benchmark's fetch takes one connection per archive and gives up when one stands
    rab_run "$python" -I "$CAPTAIN_HARNESS/scripts/rab_assets.py" "$RAB_ROOT/resources/$RAB_ASSETS" "$RAB_HOME/downloads"   # still: they are fetched so that it only verifies them
    rab_run_in "$RAB_ROOT" "$RAB_PY" -m robotagentbench assets fetch "resources/$RAB_ASSETS" --cache "$RAB_HOME/downloads"
    rab_run_in "$RAB_ROOT" "$RAB_PY" -m robotagentbench assets install "resources/$RAB_ASSETS" --cache "$RAB_HOME/downloads" --destination "$RAB_HOME/Assets"
  fi
  [ -f "$ROBOTAGENTBENCH_RUNTIME/runtime.json" ] || rab_run_in "$RAB_ROOT" "$RAB_PY" -m robotagentbench assets configure "resources/$RAB_ASSETS" \
    --destination "$RAB_HOME/Assets" --runtime "$ROBOTAGENTBENCH_RUNTIME" --profile room
  [ -f "$ROBOTAGENTBENCH_RELEASE" ] || rab_run_in "$RAB_ROOT" "$RAB_PY" -m robotagentbench.simulation.saved_instance_release.download \
    --manifest "resources/$RAB_INSTANCES" --cache "$RAB_HOME/downloads/configurations" --destination "$RAB_HOME/SavedConfigurations"
) }
rab_step_models() { (
  set -euo pipefail
  rab_step_proxy
  export HF_HUB_DISABLE_XET=1                     # the Hub's xet route stands still behind the laboratory's proxy; its HTTP route moves
  local tools="$CAPTAIN_WORK/tools" package created= python assets="policy sam3 molmo2"
  if rab_policy_api; then assets="sam3 molmo2"; fi         # CaPtain-4B is not served there: nothing to fetch of it
  python=$(rab_dev_python) || exit $?
  for package in "huggingface_hub:$tools/bin/hf" "modelscope:$tools/bin/modelscope"; do    # the Hugging Face Hub (the policy, Molmo2-8B), ModelScope (SAM 3)
    [ -x "${package#*:}" ] && continue
    if [ -z "$created" ]; then [ -x "$tools/bin/pip" ] || rab_run "$python" -m venv "$tools"; created=1; fi
    rab_run "$tools/bin/pip" install "${package%%:*}"
  done
  rab_run env HF_CLI="$tools/bin/hf" MODELSCOPE_CLI="$tools/bin/modelscope" CAPTAIN_MODELS_DIR="$CAPTAIN_MODELS_DIR" \
    CAPTAIN_HUB_FETCH="$python -I $CAPTAIN_HARNESS/scripts/rab_hub.py" \
    "$CAPTAIN_HARNESS/scripts/download_models.sh" $assets
) }
rab_step_images() { (
  set -euo pipefail
  rab_step_proxy
  [ -n "${RAB_DRY_RUN:-}" ] || rab_docker
  if [ -n "${RAB_DRY_RUN:-}" ] || ! docker image inspect "$RAB_IMAGE" > /dev/null 2>&1; then
    [ -n "${RAB_DRY_RUN:-}" ] || { rab_docker_room; rab_bases; }
    rab_flags rab_proxy_args || return $?
    rab_run_in "$RAB_ROOT" docker build ${RAB_FLAGS[@]+"${RAB_FLAGS[@]}"} --platform linux/amd64 -f docker/Dockerfile -t "$RAB_IMAGE" .
  fi
  [ -d "$CAPTAIN_HARNESS/third_party/cap-x/capx/third_party/sam3" ] || rab_run "$CAPTAIN_HARNESS/scripts/setup_third_party.sh" --capx
  pushed() { rab_run env DOCKER_PLATFORM=${DOCKER_PLATFORM:-linux/amd64} "$CAPTAIN_HARNESS/scripts/rab_job_image.sh" "$@" --push || {
    echo "rab: a push that is refused: the repositories captain-rab and captain-rab-sam3 have to exist on 存储 -> 镜像仓库 first, under $CAPTAIN_IMAGE_PROJECT, and the push runs as the user of rab login" >&2
    exit 1; }; }
  pushed --tag "$CAPTAIN_IMAGE"
  pushed --target sam3 --tag "$CAPTAIN_SERVICES_IMAGE"
  [ -n "${RAB_DRY_RUN:-}" ] || echo "rab: $CAPTAIN_IMAGE and $CAPTAIN_SERVICES_IMAGE are in the registry"
) }
rab_step_restore() { local episodes=${1:-1}; (
  set -euo pipefail
  local gen="$CAPTAIN_HARNESS/eval/transfer/robotagentbench/gen_tasks.py"
  local list="$RAB_HOME/release-e$episodes.jsonl" tasks="$RAB_HOME/tasks-e$episodes.jsonl"
  [ -n "${RAB_DRY_RUN:-}" ] || rab_docker       # the restore runs the benchmark's containers
  [ -n "${RAB_DRY_RUN:-}" ] || [ "$(id -u)" -eq 0 ] || {      # as the user a job runs as: the benchmark serves only the deployment its own user prepared
    echo "rab: the restore runs as root, the user a job runs as (what another user restores here, no job can use): sudo bash '$CAPTAIN_HARNESS/scripts/rab_cluster.sh' restore $episodes" >&2
    exit 1
  }
  [ -n "${RAB_DRY_RUN:-}" ] || grep -q -w avx512f /proc/cpuinfo 2> /dev/null || {     # the containers take the image's BLAS kernel
    echo "rab: the restore's containers run numpy's SkylakeX kernels, which need AVX-512, and this CPU has none: restore on a machine whose CPU has it" >&2
    exit 1
  }
  if [ -n "${RAB_DRY_RUN:-}" ]; then
    rab_run python3 -I "$gen" --release "$ROBOTAGENTBENCH_RELEASE"                  # every saved instance served natively
  else
    python3 -I "$gen" --release "$ROBOTAGENTBENCH_RELEASE" > "$RAB_HOME/release.jsonl"
    python3 -I -c 'import json, sys; [print(line, end="") for line in open(sys.argv[1]) if json.loads(line)["rab_episode"] <= int(sys.argv[2])]' \
      "$RAB_HOME/release.jsonl" "$episodes" > "$list"                                # the first N episodes of every task
  fi
  if [ -n "${RAB_DRY_RUN:-}" ]; then
    rab_run "$RAB_PY" "$CAPTAIN_HARNESS/scripts/rab_scene_launch.py" restore --runtime "$ROBOTAGENTBENCH_RUNTIME" \
      --release "$ROBOTAGENTBENCH_RELEASE" --tasks "$list" --output-root "$ROBOTAGENTBENCH_LAUNCH_DIR" --image "$CAPTAIN_IMAGE"
    rab_run env ROBOTAGENTBENCH_LAUNCH_DIR="$ROBOTAGENTBENCH_LAUNCH_DIR" ROBOTAGENTBENCH_RUNTIME="$ROBOTAGENTBENCH_RUNTIME" \
      python3 -I "$gen" --release "$ROBOTAGENTBENCH_RELEASE" --launch-of-selection
    return 0
  fi
  # the episode jobs' image: it carries the BLAS kernel the benchmark's registered geometry was computed with (the export at the top of this file)
  "$RAB_PY" "$CAPTAIN_HARNESS/scripts/rab_scene_launch.py" restore --runtime "$ROBOTAGENTBENCH_RUNTIME" \
    --release "$ROBOTAGENTBENCH_RELEASE" --tasks "$list" --output-root "$ROBOTAGENTBENCH_LAUNCH_DIR" --image "$CAPTAIN_IMAGE" \
    || echo "rab: an instance the restore refused is named in the last line" >&2
  ROBOTAGENTBENCH_LAUNCH_DIR="$ROBOTAGENTBENCH_LAUNCH_DIR" ROBOTAGENTBENCH_RUNTIME="$ROBOTAGENTBENCH_RUNTIME" \
    python3 -I "$gen" --release "$ROBOTAGENTBENCH_RELEASE" --launch-of-selection > "$tasks"
  [ -s "$tasks" ] || { echo "rab: no task of the list has a launch file: the restore above says which failed" >&2; exit 1; }
  python3 -I -c 'import json, sys                                                  # the smoke run takes a short task, the lightest
rows = [line for line in open(sys.argv[1]) if line.strip()]
sys.stdout.write(next((line for line in rows if json.loads(line).get("rab_owner") == "ordinary"), rows[0]))' "$tasks" > "$RAB_FIRST_TASK"
  rab_restore_count "$list" "$ROBOTAGENTBENCH_LAUNCH_DIR" "$tasks"
) }
rab_restore_count() {    # <list> <launch dir> <tasks>: one line of what is restored of a list; false where one is not
  local name restored=() failed=()
  while IFS= read -r name; do
    if [ -f "$2/$name/selection.json" ]; then restored+=("$name"); else failed+=("$name"); fi
  done < <(python3 -I -c 'import json, sys
[print(json.loads(line)["name"]) for line in open(sys.argv[1]) if line.strip()]' "$1")
  echo "rab: ${#restored[@]} of $((${#restored[@]} + ${#failed[@]})) instances restored into $2; $3 has $(grep -c . "$3") with a launch file in this runtime${failed[@]+; not restored: ${failed[*]}}"
  [ ${#failed[@]} -eq 0 ]
}
rab_launch_flags() {     # what else rlaunch is given for a job of one GPU: of the image named, else of the episode jobs'
  printf '%s\n' --gpu=1 --cpu="${CAPTAIN_JOB_CPU:-8}" --memory="${CAPTAIN_JOB_MEMORY:-64000}" "--image=${1:-$CAPTAIN_IMAGE}"
  [ -z "${CAPTAIN_POSITIVE_TAGS:-}" ] || printf '%s\n' "--positive-tags=$CAPTAIN_POSITIVE_TAGS"
}
rab_step_shell() {
  local plain=
  case "${1:-}" in --plain) plain=1; shift ;; esac             # the launcher as it is, with every line of its waiting
  rab_flags rab_ask_flags || return $?
  local flags=("${RAB_FLAGS[@]}")
  rab_flags rab_launch_flags "$@" || return $?
  local launch=(rlaunch "${flags[@]}" --max-wait-duration="${CAPTAIN_PULL_WAIT:-30m0s}" "${RAB_FLAGS[@]}" \
    -- bash -c "source '$CAPTAIN_HARNESS/scripts/rab_cluster.sh'; exec bash")
  if [ -n "$plain" ]; then rab_run "${launch[@]}"; return $?; fi
  [ -n "${RAB_DRY_RUN:-}" ] || echo "rab: a job of one GPU is asked for. It starts once the quota group and a node have one to spare, and this terminal is joined to it then. Until then the launcher's lines are printed once each, with what they mean, and one line says how long the job has been waited for and where it is (at most ${CAPTAIN_PULL_WAIT:-30m0s}; Ctrl-C gives it up; rab predict says what the quota group has; rab shell --plain is the launcher's own output, as it is)."
  rab_run python3 "$CAPTAIN_HARNESS/scripts/rab_launch_status.py" --wait "${CAPTAIN_PULL_WAIT:-30m0s}" -- "${launch[@]}"
}
rab_step_predict() {     # what the platform says of a job like rab shell's, asked without starting one: whether quota and a node are there
  rab_flags rab_submit_flags || return $?                           # nothing is started: no key is asked for
  local flags=("${RAB_FLAGS[@]}") extra=()
  if [ -z "${RAB_DRY_RUN:-}" ] && rlaunch --help 2>&1 | grep -q -e '--precise'; then
    extra=(--precise --withhold)                                     # by the quota group's real remainder, less what the tasks waiting hold; and that total, the tasks unlisted
  fi
  rab_flags rab_launch_flags "$@" || return $?
  rab_run rlaunch "${flags[@]}" "${RAB_FLAGS[@]}" --predict-only ${extra[@]+"${extra[@]}"}
}
rab_step_submit_services() {
  local name="${CAPTAIN_JOB_PREFIX}services"
  rab_flags rab_submit_flags || return $?
  local flags=("${RAB_FLAGS[@]}")
  [ -n "${RAB_DRY_RUN:-}" ] || rjob delete "$name" > /dev/null 2>&1 || true
  rab_run rjob submit "${flags[@]}" --name="$name" --gpu=1 --cpu="${CAPTAIN_JOB_CPU:-8}" --memory="${CAPTAIN_SERVICES_MEMORY:-200000}" \
    "--image=$CAPTAIN_SERVICES_IMAGE" -- bash -exc "bash '$CAPTAIN_HARNESS/scripts/rab_cluster.sh' job-services"
  [ -n "${RAB_DRY_RUN:-}" ] || rab_remember_job "$name"
}
rab_step_submit_episodes() {
  local episodes=${1:-1} jobs=${2:-1} list="$RAB_HOME/tasks-e${1:-1}.jsonl" shards="$RAB_HOME/shards-e${1:-1}-x${2:-1}" i name
  [ -s "$list" ] || { echo "rab: no $list: rab restore $episodes first" >&2; return 1; }
  rab_flags rab_ask_flags || return $?
  local flags=("${RAB_FLAGS[@]}")
  [ -n "${RAB_DRY_RUN:-}" ] || mkdir -p "$shards"
  for ((i = 0; i < jobs; i++)); do
    [ -n "${RAB_DRY_RUN:-}" ] || awk -v n="$jobs" -v i="$i" 'NR % n == i % n' "$list" > "$shards/shard_$i.jsonl"     # interleaved: every job covers every task
    name="${CAPTAIN_JOB_PREFIX}e$episodes-$i-$(date +%m%d%H%M)"
    rab_run rjob submit "${flags[@]}" --name="$name" --gpu=1 --cpu="${CAPTAIN_JOB_CPU:-8}" --memory="${CAPTAIN_JOB_MEMORY:-64000}" \
      "--image=$CAPTAIN_IMAGE" -e "RAB_TASKS=$shards/shard_$i.jsonl" -- bash -exc "bash '$CAPTAIN_HARNESS/scripts/rab_cluster.sh' job-episodes"
    [ -n "${RAB_DRY_RUN:-}" ] || rab_remember_job "$name"
  done
}
rab_step_get() { [ $# -gt 0 ] || { rab_die "which job? (rab submit-* prints their names; rjob list names them)"; return 1; }; rab_run rjob get "$@"; }
rab_step_logs() {     # the last job submitted from here, unless one is named
  local job
  job=${1:-$(rab_last_job)}
  [ -n "$job" ] || { rab_die "which job? rab submit-* prints their names; rjob list names them"; return 1; }
  rab_run rjob logs job "$job"
}
rab_step_stop() {     # the jobs named, or all that were submitted from here
  local jobs=("$@") job
  if [ "${1:-}" = all ]; then
    [ -s "$RAB_JOBS" ] || { rab_die "no job was submitted from here"; return 1; }
    jobs=()
    while IFS= read -r job; do [ -n "$job" ] && jobs+=("$job"); done < <(awk '!seen[$0]++' "$RAB_JOBS")
  fi
  [ ${#jobs[@]} -gt 0 ] || { rab_die "which job? a name, or all"; return 1; }
  rab_run rjob stop "${jobs[@]}"
}

rab_step_check() { rab_in_job; rab_run "$CAPTAIN_PYTHON" "$CAPTAIN_HARNESS/scripts/rab_job_check.py" --out "$CAPTAIN_RUNS/node-check" --with-driver-check "$@"; }
rab_step_power() {     # nvidia-smi's log around a command (a step, or any command); alone, until Ctrl-C
  [ "${1:-}" != -- ] || shift
  local out="$CAPTAIN_RUNS/power"
  if [ $# -eq 0 ] || [ -n "${RAB_DRY_RUN:-}" ]; then
    rab_run "$CAPTAIN_PYTHON" "$CAPTAIN_HARNESS/scripts/rab_job_check.py" power --out "$out"
    [ $# -eq 0 ] || echo "  around: $*"
    return 0
  fi
  (
    "$CAPTAIN_PYTHON" "$CAPTAIN_HARNESS/scripts/rab_job_check.py" power --out "$out" &
    local logger=$!
    trap 'kill -TERM "$logger" 2> /dev/null; wait "$logger"' EXIT
    "$@"
  )
}
rab_step_config() {
  local from= force= map=
  while [ $# -gt 0 ]; do
    case "$1" in
      --from-smoke)
        if [ $# -ge 2 ] && [ "${2#--}" = "$2" ]; then from=$2; shift; else from=$CAPTAIN_RUNS/smoke/report.json; fi ;;
      --force-file) force=$2; shift ;;
      --navigation-map) map=1 ;;
      *) break ;;
    esac
    shift
  done
  local edit=()
  [ -z "$from" ] || edit+=(--from-smoke "$from")
  [ -z "$force" ] || edit+=(--force-file "$force")
  [ -z "$map" ] || edit+=(--navigation-map)
  rab_run "$CAPTAIN_PYTHON" "$CAPTAIN_HARNESS/scripts/rab_config.py" --template "$CAPTAIN_HARNESS/configs/benchmarks/$RAB_TEMPLATE" \
    --config "$RAB_CONFIG" "${edit[@]+"${edit[@]}"}"
}
rab_step_smoke() { rab_in_job; rab_run "$CAPTAIN_PYTHON" "$CAPTAIN_HARNESS/scripts/rab_scene_smoke.py" --config "$RAB_CONFIG" --task "$RAB_FIRST_TASK" --out "$CAPTAIN_RUNS/smoke" "$@"; }
rab_step_calibrate() {
  rab_in_job
  rab_run "$CAPTAIN_PYTHON" "$CAPTAIN_HARNESS/scripts/rab_scene_smoke.py" --config "$RAB_CONFIG" --task "$RAB_FIRST_TASK" \
    --out "$CAPTAIN_RUNS/calibrate" --calibrate --force-file "$RAB_HOME/force_calibration.json" && rab_step_config --force-file "$RAB_HOME/force_calibration.json"
}
rab_step_episode() { local task=${1:-$RAB_FIRST_TASK}; (     # the first task of the list, unless one is named
  set -euo pipefail
  rab_in_job
  rab_services_env
  [ -n "${RAB_DRY_RUN:-}" ] || rab_wait_services
  rab_run_in "$CAPTAIN_HARNESS" bash eval/transfer/run_episode.sh robotagentbench "$task" "$CAPTAIN_RUNS/episodes"
) }
rab_step_native() { rab_run "$CAPTAIN_PYTHON" "$CAPTAIN_HARNESS/scripts/rab_job_namespace.py" "$@"; }
rab_step_job_services() {
  local pids=() pid molmo_util=0.50
  if [ -n "${RAB_DRY_RUN:-}" ]; then
    rab_policy_api || rab_run "$CAPTAIN_HARNESS/services/serve_policy.sh" "$CAPTAIN_MODELS_DIR/CaPtain-4B" 8600
    rab_run "$CAPTAIN_HARNESS/services/start_perception.sh" all
    return
  fi
  local wanted=3
  if rab_policy_api; then wanted=2; molmo_util=0.9; fi      # Molmo2-8B alone on the card
  (
    set -euo pipefail
    export HOST=0.0.0.0 LOG_DIR="$CAPTAIN_RUNS/services" VLLM_BIN=/opt/captain/services/bin/vllm TOOLS_PYTHON="${CAPTAIN_CAPX_PYTHON:-/opt/captain/capx/.venv/bin/python}"
    export POLICY_GPU_UTIL=${CAPTAIN_POLICY_GPU_UTIL:-0.40} MOLMO_GPU_UTIL=${CAPTAIN_MOLMO_GPU_UTIL:-$molmo_util}     # both vLLMs on one card, or Molmo2 alone
    export SAM3_CHECKPOINT="$CAPTAIN_MODELS_DIR/sam3/sam3.pt" MOLMO_MODEL="${CAPTAIN_MOLMO_MODEL:-$CAPTAIN_MODELS_DIR/Molmo2-8B}"
    if [ "${MOLMO_MODEL#s3://}" != "$MOLMO_MODEL" ]; then
      # An s3:// Molmo streams its safetensors; only the metadata is cached. The services image does not carry the
      # streamer, so install it here without its dependency closure (it would otherwise replace the image's
      # python-dateutil); the internal mirror is the one the image was built from.
      services_python=${CAPTAIN_SERVICES_PYTHON:-/opt/captain/services/bin/python}
      if ! "$services_python" -c 'import runai_model_streamer' 2> /dev/null; then
        "$services_python" -m pip install --no-cache-dir --no-deps \
          --index-url "${CAPTAIN_SERVICES_PIP_INDEX_URL:-http://mirrors.i.h.pjlab.org.cn/repository/pypi-proxy/simple/}" \
          --trusted-host mirrors.i.h.pjlab.org.cn \
          runai-model-streamer==0.18.0 runai-model-streamer-s3==0.18.0 \
          boto3==1.44.19 botocore==1.44.19 s3transfer==0.19.3 six==1.17.0 humanize==4.17.0 \
          || rab_die "could not install runai-model-streamer for $MOLMO_MODEL"
      fi
    fi
    mkdir -p "$LOG_DIR"
    cd "$CAPTAIN_HARNESS"
    echo "rab: the services job runs on $(hostname); its logs are in $LOG_DIR"
    rab_policy_api && echo "rab: the coding model is asked at $POLICY_URL: it is not served here"
    while IFS= read -r pid; do pids+=("$pid"); done < <({ rab_policy_api || services/serve_policy.sh "$CAPTAIN_MODELS_DIR/CaPtain-4B" 8600; \
      services/start_perception.sh all; } 2>&1 | tee /dev/stderr | sed -n 's/.*pid=\([0-9]*\).*/\1/p')
    [ "${#pids[@]}" -eq "$wanted" ] || rab_die "$wanted services were to start, ${#pids[@]} did: see $LOG_DIR"
    if rab_policy_api; then
      echo "rab: the two perception services are up; they stay up as long as this job does"
    else
      "${CAPTAIN_SERVICES_PYTHON:-/opt/captain/services/bin/python}" - <<'POLICY_READY' || rab_die "the policy server did not answer within 30 minutes: see $LOG_DIR"
import time, urllib.request
for _ in range(180):
    try:
        urllib.request.urlopen("http://127.0.0.1:8600/v1/models", timeout=5)
        raise SystemExit(0)
    except OSError:
        time.sleep(10)
raise SystemExit(1)
POLICY_READY
      echo "rab: the policy server answers; the services stay up as long as this job does"
    fi
    while :; do
      for pid in "${pids[@]}"; do kill -0 "$pid" 2> /dev/null || rab_die "service $pid ended: see $LOG_DIR"; done
      sleep 30
    done
  ) || rab_die "the services job ends: rab stop ${CAPTAIN_JOB_PREFIX}services, then submit it again to retry"
}
rab_step_job_episodes() { (
  set -euo pipefail
  [ -n "${RAB_TASKS:-}" ] || rab_die "RAB_TASKS is not set: a job is given it by rab submit-episodes"
  [ -s "$RAB_CONFIG" ] || rab_die "no backend config at $RAB_CONFIG: in a job, rab config once, after rab smoke and rab calibrate"
  rab_in_job
  rab_services_env
  [ -n "${RAB_DRY_RUN:-}" ] || rab_wait_services
  rab_run_in "$CAPTAIN_HARNESS" "$CAPTAIN_TRANSFER_PYTHON" eval/transfer/run_jobs.py robotagentbench "$RAB_TASKS" --out "$CAPTAIN_RUNS/episodes"
) }
rab_step_summarize() { rab_run "$CAPTAIN_PYTHON" "$CAPTAIN_HARNESS/eval/transfer/summarize.py" robotagentbench "$CAPTAIN_RUNS/episodes" "$@"; }
rab_step_settings() {
  local name
  for name in CAPTAIN_MOUNT CAPTAIN_WORK RAB_ROOT ROBOTAGENTBENCH_RUNTIME RAB_IMAGE CAPTAIN_IMAGE CAPTAIN_SERVICES_IMAGE CAPTAIN_MODELS_DIR \
      CAPTAIN_RUNS RAB_CONFIG RAB_FIRST_TASK RAB_PY CAPTAIN_TRANSFER_PYTHON STUDENT_PYTHON CAPTAIN_SERVICE_HOST \
      POLICY_URL POLICY_MODEL POLICY_AUTH; do
    printf '%-26s %s\n' "$name" "${!name:-}"
  done
  if rab_policy_api; then      # said, never shown
    printf '%-26s %s\n' CAPTAIN_API_KEY "$([ -n "${CAPTAIN_API_KEY:-}" ] && echo 'in this shell' || echo 'NOT in this shell: the jobs that ask the model need it')"
  fi
}

rab() {
  case "${1:-}" in
    proxy) rab_step_proxy ;;
    devpython) rab_step_devpython ;;
    dockerd) rab_step_dockerd ;;
    pull) rab_step_pull ;;
    login) rab_step_login ;;
    setup) rab_step_setup ;;
    models) rab_step_models ;;
    images) rab_step_images ;;
    restore) shift; rab_step_restore "$@" ;;
    shell) shift; rab_step_shell "$@" ;;
    predict) shift; rab_step_predict "$@" ;;
    submit-services) rab_step_submit_services ;;
    submit-episodes) shift; rab_step_submit_episodes "$@" ;;
    get) shift; rab_step_get "$@" ;;
    logs) shift; rab_step_logs "$@" ;;
    stop) shift; rab_step_stop "$@" ;;
    check) shift; rab_step_check "$@" ;;
    power) shift; rab_step_power "$@" ;;
    config) shift; rab_step_config "$@" ;;
    smoke) shift; rab_step_smoke "$@" ;;
    calibrate) rab_step_calibrate ;;
    episode) shift; rab_step_episode "$@" ;;
    native) shift; rab_step_native "$@" ;;
    job-services) rab_step_job_services ;;
    job-episodes) rab_step_job_episodes ;;
    summarize) shift; rab_step_summarize "$@" ;;
    settings) rab_step_settings ;;
    *) sed -n '2,/^[^#]/p' "$CAPTAIN_HARNESS/scripts/rab_cluster.sh" | sed '$d' | sed 's/^# \{0,1\}//'; [ $# -eq 0 ] ;;
  esac
}

if [ "${BASH_SOURCE[0]}" = "$0" ]; then
  rab "$@"
  exit $?
fi
