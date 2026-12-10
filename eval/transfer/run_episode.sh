#!/usr/bin/env bash
# One zero-shot transfer episode of a CaPtain model with the paper protocol.
#
#   eval/transfer/run_episode.sh <robotwin2|simplerenv|robodojo|capbench|robotagentbench> <task.json> <out_root> [extra react_episode.py args ...]
#
# The model-side protocol is the LIBERO one (eval/run_episode.sh): T=1, top_p 1, thinking on, 64k-token window with
# compaction at 60k, python-runtime/v1 tool contract, 150 physical actions, 600 tool calls. Budgets per benchmark:
#   robotwin2, simplerenv, capbench: 60 model requests, 1080 s wall;   robodojo: 120 model requests, 3600 s wall.
#   robotagentbench: the benchmark's own bounds for a coding-agent trial are 200 model responses (its Codex client's
#   max_model_responses) and 600 control steps in one tool call (the suite caps each motion there). It sets no wall
#   time and no budget of actions or perception calls, so RAB_WALL_TIME [3600], RAB_MAX_ACTIONS [2000] and
#   RAB_MAX_TOOL_CALLS [2000] are the harness's own, sized not to bind before the 200 responses.
#
# Environment (defaults in brackets):
#   CAPTAIN_TRANSFER_PYTHON harness interpreter for robotwin2/simplerenv/robodojo/robotagentbench (Python 3.11, requirements-transfer.txt) [.venv-transfer]
#   CAPTAIN_HARNESS / CAPTAIN_PYTHON (capbench) / STUDENT_PYTHON / POLICY_URL / POLICY_MODEL / POLICY_AUTH / SAM3_URL / MOLMO_URL / TEMP:
#   as eval/run_episode.sh
#   CAPTAIN_POLICY_API  the coding model is an OpenAI-compatible API elsewhere, not a CaPtain model on a vLLM server: what
#                       its chat API takes instead of vLLM's (the model itself); CAPTAIN_API_KEY in the environment is sent
#                       as the bearer token [unset]; CAPTAIN_POLICY_OUTPUT_TOKENS [16384] bounds one completion
#   SIM_GPU          GPU index for the simulator process (SAPIEN / Isaac Sim / MuJoCo EGL)            [0]
#   robotwin2:  ROBOTWIN_ROOT (RoboTwin checkout, patched), ROBOTWIN_PYTHON (its interpreter)
#   simplerenv: SIMPLERENV_ROOT (SimplerEnv checkout), SIMPLERENV_PYTHON, [SIMPLERENV_EGL_VENDOR_FILE]
#   robodojo:   ROBODOJO_ROOT (RoboDojo checkout), ROBODOJO_ENV_SH (script that activates RoboDojo's Isaac Sim env)
#   robotagentbench: the suite's backend config (rendered once per out_root) names its own environment variables:
#               ROBOTAGENTBENCH_PYTHON (the benchmark's Isaac Sim Python), ROBOTAGENTBENCH_RUNTIME, ROBOTAGENTBENCH_SDK_SITE,
#               ROBOTAGENTBENCH_LOCK_ROOT, ROBOTAGENTBENCH_NATIVE_OUT, [ROBOTAGENTBENCH_GPU]. One episode is one prepared
#               launch (one of the benchmark's saved initial configurations): the task JSON's rab_launch, e.g.
#               "${ROBOTAGENTBENCH_LAUNCH_DIR}/prepare_coffee_e01.json", takes the place of the config's
#               $ROBOTAGENTBENCH_LAUNCH for that episode, and --seed selects nothing on this backend. The benchmark's own
#               directories (its checkout, its runtime, lock, output and launch directories) are hidden from the sandbox
#               like the run directory: a launch holds the saved initial state, the output the benchmark's private result.
#               [RAB_CONFIG]: the backend config, rendered and completed by hand (the calibration numbers and the force
#               calibration file that scripts/rab_scene_smoke.py helps measure); without it the template is rendered once
#               per out_root, and the builder refuses an episode on a config without the measurements.
#               [RAB_TEMPLATE]: robotagentbench_g1_capx.json (the default: scene_server.py under Isaac Sim Python), or
#               robotagentbench_g1_capx_job.json: the same server behind scripts/rab_job_namespace.py, which makes the
#               benchmark's own paths inside a job that is a container (no Docker in it), for the launch files of
#               gen_tasks.py --release --launch-of-selection; or robotagentbench_g1_capx_docker.json: the benchmark's own
#               container, started per episode by scripts/rab_scene_launch.py from the selection.json of a restored
#               instance of its release (what eval/transfer/robotagentbench/gen_tasks.py --release lists), with the
#               harness's scene server in it; or robotagentbench_g1_capx_worker.json: the same container with the
#               benchmark's own worker, unmodified, driven by the harness from outside over its lines (the connection of
#               its Codex agent; the official observation only: monocular depth from services/depth_server.py at
#               [CAPTAIN_DEPTH_URL], the camera calibration file ROBOTAGENTBENCH_CAMERA_CALIBRATION from
#               scripts/rab_scene_smoke.py --camera-file, no wrist force).
#               For the last two ROBOTAGENTBENCH_PYTHON is the benchmark's host Python, and [ROBOTAGENTBENCH_IMAGE],
#               [ROBOTAGENTBENCH_DOCKER_HOST] name its image and Docker socket. The environment server runs in this
#               backend's interpreter too (CAPTAIN_SERVER_PYTHON, set here for this backend only): its builder and the
#               G1's MuJoCo twins are imported in the server process, which the driver would otherwise start in the LIBERO venv.
#               The other transfer backends get no such variable from this script: export it yourself to start their
#               environment server in another interpreter than the LIBERO venv.
# The episode is written to <out_root>/<task name>/ (episode_result.json, driver/ transcript, server logs, host-only files).
set -uo pipefail
BENCH=${1:?benchmark: robotwin2|simplerenv|robodojo|capbench|robotagentbench}; TASK=$(readlink -f "${2:?task.json}"); ROOT=${3:?out_root}; shift 3
H=${CAPTAIN_HARNESS:-$(cd "$(dirname "$0")/../.." && pwd)}
# harness interpreter: CaP-Bench runs in the LIBERO venv (robosuite 1.4); the other transfer benchmarks need MuJoCo 3 for the kinematic twins
if [ "$BENCH" = capbench ]; then PY=${CAPTAIN_PYTHON:-$H/.venv-libero/bin/python}; else PY=${CAPTAIN_TRANSFER_PYTHON:-$H/.venv-transfer/bin/python}; fi
: "${STUDENT_PYTHON:?set STUDENT_PYTHON to the sandboxed Python 3.11 interpreter (see INSTALL.md)}"
NAME=$(basename "$TASK" .json)
mkdir -p "$ROOT"
GPU=${SIM_GPU:-0}
CAP=60; WALL=1080; SUITE=; TASK_ID=0; SEED=0; EGL=(--egl-device 0); SERVER=(); ACTIONS=150; CALLS=600
HIDE=(--sandbox-hide "$ROOT")
SANDBOX=()
[ "${CAPTAIN_SANDBOX:-}" = user ] && SANDBOX=(--sandbox-user)
render() {  # render() <template> <name>: benchmark config with this machine's paths, once per out_root
  local dst="$ROOT/_config/$2.json"
  [ -s "$dst" ] || python3 "$H/eval/transfer/render_config.py" "$H/configs/benchmarks/$1" "$dst" >/dev/null || exit 2
  echo "$dst"
}
case "$BENCH" in
  robotwin2)
    SUITE=robotwin2_sim; CFG=$(render robotwin2_franka_dual.json robotwin2) || exit 2
    export CUDA_VISIBLE_DEVICES=$GPU   # SAPIEN renders on this GPU
    SERVER=(--server-arg=--robotwin-config "--server-arg=$CFG" --server-arg=--robotwin-task "--server-arg=$TASK") ;;
  simplerenv)
    SUITE=simplerenv_sim; CFG=$(render simplerenv.json simplerenv) || exit 2
    export CUDA_VISIBLE_DEVICES=$GPU
    SERVER=(--server-arg=--simplerenv-config "--server-arg=$CFG" --server-arg=--simplerenv-task "--server-arg=$TASK") ;;
  robodojo)
    SUITE=robodojo_sim; CAP=120; WALL=3600; EGL=(); CFG=$(render robodojo_x5.json robodojo) || exit 2
    # official layouts; episodes continue up to 20x the native action budget, the official verdict is taken at the budget
    export RD_GPU=$GPU RD_LAYOUT_VARIANT=official RD_STEP_LIMIT_FACTOR=${RD_STEP_LIMIT_FACTOR:-20}
    SERVER=(--server-arg=--robodojo-config "--server-arg=$CFG" --server-arg=--robodojo-task "--server-arg=$TASK" --server-arg=--idle-exit-s=600) ;;
  capbench)
    SUITE=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["suite"])' "$TASK")
    SEED=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["seed"])' "$TASK")
    EGL=(--egl-device "$GPU")
    export LIBERO_CONFIG_PATH=${LIBERO_CONFIG_PATH:-$H/.libero-config} ;;
  robotagentbench)
    SUITE=robotagentbench_capx
    # RAB_CONFIG: the config the operator rendered and completed (calibration numbers, force calibration file); else the
    # template, rendered once per out_root, which has no measurements in it. RAB_TEMPLATE picks the template: the
    # default runs scene_server.py under Isaac Sim Python; robotagentbench_g1_capx_job.json runs it behind
    # scripts/rab_job_namespace.py inside a job that is a container; robotagentbench_g1_capx_docker.json runs it in the
    # benchmark's own container (scripts/rab_scene_launch.py) on restored instances of its release;
    # robotagentbench_g1_capx_worker.json runs the benchmark's own worker there instead, driven by the harness from outside.
    if [ -n "${RAB_CONFIG:-}" ]; then CFG=$(readlink -f "${RAB_CONFIG:?}") || exit 2
    else CFG=$(render "${RAB_TEMPLATE:-robotagentbench_g1_capx.json}" robotagentbench_capx) || exit 2; fi
    CAP=200; WALL=${RAB_WALL_TIME:-3600}; ACTIONS=${RAB_MAX_ACTIONS:-2000}; CALLS=${RAB_MAX_TOOL_CALLS:-2000}; EGL=()
    export ROBOTAGENTBENCH_GPU=$GPU      # CAP is the benchmark's bound; WALL, ACTIONS and CALLS are the harness's own
    export CAPTAIN_HARNESS=$H            # the template launches the harness's scene_server.py from this checkout
    export CAPTAIN_SERVER_PYTHON="$PY"    # the env server builds this backend's twins: the transfer interpreter, not the LIBERO venv
    for name in ROBOTAGENTBENCH_ROOT ROBOTAGENTBENCH_RUNTIME ROBOTAGENTBENCH_LOCK_ROOT ROBOTAGENTBENCH_NATIVE_OUT \
                ROBOTAGENTBENCH_LAUNCH_DIR; do
      [ -d "${!name:-}" ] && HIDE+=(--sandbox-hide "${!name}")    # the benchmark's tree, as the run directory
    done
    # The Safety Suite names the implicit hazard: the model must not read it while it acts.
    [ -d "$H/eval/transfer/robotagentbench" ] && HIDE+=(--sandbox-hide "$H/eval/transfer/robotagentbench")
    SERVER=(--server-arg=--rab-config "--server-arg=$CFG" --server-arg=--rab-task "--server-arg=$TASK") ;;
  *) echo "unknown benchmark $BENCH" >&2; exit 2 ;;
esac
OUT=$ROOT/$NAME
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTHONPATH=$H/src
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1} MKL_NUM_THREADS=${MKL_NUM_THREADS:-1} OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1} NUMEXPR_NUM_THREADS=${NUMEXPR_NUM_THREADS:-1}
# The coding model. A CaPtain model on a vLLM server gets the protocol of eval/run_episode.sh: thinking on through the
# server's chat template, 4096 output tokens, the images a tool returns inside the tool message, where the Qwen3.5 chat
# template renders them. An API elsewhere (CAPTAIN_POLICY_API) gets what a hosted model's chat API takes: its key as a
# bearer token; those images in a user message after the tool messages (dropped from a tool message without a word, a
# model asked at one could not see them and read the image files instead); no chat-template keyword; a completion budget
# that holds the reasoning tokens it counts as output too. The window, the limits and all the model reads are the same.
KEY=none; [ "${POLICY_AUTH:-none}" != bearer ] || KEY=CAPTAIN_API_KEY     # the key of an endpoint elsewhere, as eval/run_episode.sh names it
POLICY=(--enable-thinking on --max-output-tokens 4096 --api-key-env "$KEY")
if [ -n "${CAPTAIN_POLICY_API:-}" ]; then
  POLICY=(--enable-thinking server --hoist-tool-images --max-output-tokens "${CAPTAIN_POLICY_OUTPUT_TOKENS:-16384}" --api-key-env CAPTAIN_API_KEY)
fi
exec "$PY" "$H/scripts/react_episode.py" --suite "$SUITE" --task-id "$TASK_ID" --seed "$SEED" \
  --model "${POLICY_MODEL:-captain-4b}" --api chat --auth "${POLICY_AUTH:-none}" --endpoint "${POLICY_URL:-http://127.0.0.1:8600/v1}" --profile captain \
  --output-dir "$OUT" --root "$H" --mujoco-gl egl ${EGL[@]+"${EGL[@]}"} \
  --small-context-window 65536 --max-images 12 --wall-time "$WALL" --grace-s 60 --max-actions "$ACTIONS" \
  --max-tool-calls "$CALLS" --max-requests "$CAP" --sam3-url "${SAM3_URL:-http://127.0.0.1:8114}" --molmo-url "${MOLMO_URL:-http://127.0.0.1:8122/v1}" \
  --runtime-tool-contract python-runtime/v1 --inline-task --context-strategy window --context-limit 60000 \
  --keep-recent-tokens 16000 --tool-output-tokens 4000 --spill-tool-output --context-hard-limit 65536 \
  --student-python "$STUDENT_PYTHON" "${HIDE[@]}" "${SANDBOX[@]}" --temperature "${TEMP:-1.0}" --top-p 1.0 "${POLICY[@]}" \
  "${SERVER[@]}" --server-arg=--contact-detector --server-arg=residual --server-arg=--contact-calibration "$@"
