#!/usr/bin/env bash
# Build the job image of scripts/rab_job_image.Dockerfile: the benchmark's own image plus the harness's interpreters, for
# clusters whose jobs are containers, where the benchmark's Docker launch is not available. Run it where Docker is (on
# the development machine); the jobs then name the result with --image.
#   scripts/rab_job_image.sh                         # episode jobs' image, tagged captain-rab:<revision>
#   scripts/rab_job_image.sh --target services       # the service job's: + vLLM (policy, Molmo2-8B) and depth
#   scripts/rab_job_image.sh --target sam3           # + CaP-X's SAM3 (needs third_party/cap-x: scripts/setup_third_party.sh --capx)
#   scripts/rab_job_image.sh --tag registry.h.pjlab.org.cn/<project>/captain-rab:<tag> --push
# Options: --base <image> (the benchmark's [robotagentbench:native], built from its checkout as its README says),
#          --target base|services|sam3 [base], --tag <image[:tag]>, --push, --dry-run (context and commands only)
# Environment: DOCKER [docker], DOCKER_PLATFORM [] (linux/amd64 when building on another architecture), DOCKER_NETWORK []
#          (e.g. host, to reach an internal mirror), PIP_INDEX_URL [], PIP_TRUSTED_HOST [], UV_INDEX_URL [],
#          UV_INSECURE_HOST [], UV_PYTHON_INSTALL_MIRROR [] (the sam3 stage), JOB_IMAGE [] (the tag), RAB_IMAGE_BASE [].
#          HTTP(S)_PROXY / NO_PROXY are passed to the build (Docker keeps them out of the image's history).
# The benchmark's image comes first, in its checkout:  docker build --platform linux/amd64 -f docker/Dockerfile -t robotagentbench:native .
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/.." && pwd)
BASE=${RAB_IMAGE_BASE:-robotagentbench:native}; TAG=${JOB_IMAGE:-}; TARGET=base; PUSH=; DRY=
DOCKER=${DOCKER:-docker}
while [ $# -gt 0 ]; do
  case "$1" in
    --base) BASE=$2; shift 2 ;;
    --tag) TAG=$2; shift 2 ;;
    --target) TARGET=$2; shift 2 ;;
    --push) PUSH=1; shift ;;
    --dry-run) DRY=1; shift ;;
    -h|--help) sed -n '2,/^set -euo/p' "$0" | sed '$d' | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "unknown argument: $1 (see --help)" >&2; exit 2 ;;
  esac
done
case "$TARGET" in base|services|sam3) ;; *) echo "--target must be base, services or sam3" >&2; exit 2 ;; esac
[ -n "$TAG" ] || TAG="captain-rab:$(git -C "$ROOT" describe --always --dirty 2>/dev/null || echo dev)"

CONTEXT=$(mktemp -d "${TMPDIR:-/tmp}/captain-rab-image.XXXXXX")
[ -n "$DRY" ] || trap 'rm -rf "$CONTEXT"' EXIT
cp "$ROOT/requirements-transfer.txt" "$ROOT/requirements-student.txt" "$CONTEXT/"
if [ "$TARGET" = sam3 ]; then
  CAPX=$ROOT/third_party/cap-x
  if [ ! -f "$CAPX/pyproject.toml" ] || [ ! -d "$CAPX/capx/third_party/sam3" ]; then
    echo "third_party/cap-x is not here with its sam3 submodule: scripts/setup_third_party.sh --capx fetches both (needs GitHub)" >&2
    exit 1
  fi
  mkdir "$CONTEXT/capx" && (cd "$CAPX" && tar --exclude=.git -cf - .) | (cd "$CONTEXT/capx" && tar -xf -)
fi

BUILD=("$DOCKER" build --target "$TARGET" --build-arg "BASE=$BASE" -f "$HERE/rab_job_image.Dockerfile" -t "$TAG")
[ -n "${DOCKER_PLATFORM:-}" ] && BUILD+=(--platform "$DOCKER_PLATFORM")
[ -n "${DOCKER_NETWORK:-}" ] && BUILD+=(--network "$DOCKER_NETWORK")
for name in PIP_INDEX_URL PIP_TRUSTED_HOST UV_INDEX_URL UV_INSECURE_HOST UV_PYTHON_INSTALL_MIRROR; do
  [ -n "${!name:-}" ] && BUILD+=(--build-arg "$name=${!name}")
done
for name in HTTP_PROXY HTTPS_PROXY NO_PROXY http_proxy https_proxy no_proxy; do
  [ -n "${!name:-}" ] && BUILD+=(--build-arg "$name=${!name}")
done
BUILD+=("$CONTEXT")

if [ -n "$DRY" ]; then
  echo "context: $CONTEXT"; (cd "$CONTEXT" && find . -maxdepth 3 | sort)
  echo "  ${BUILD[*]}"; [ -z "$PUSH" ] || echo "  $DOCKER push $TAG"
  exit 0
fi
if ! "$DOCKER" image inspect "$BASE" > /dev/null 2>&1; then
  echo "$BASE is not a local image. Build the benchmark's own first, in its checkout, as its README says:" >&2
  echo "  docker build --platform linux/amd64 -f docker/Dockerfile -t $BASE ." >&2
  exit 1
fi
"${BUILD[@]}"
[ -z "$PUSH" ] || "$DOCKER" push "$TAG"
echo "image: $TAG$([ -n "$PUSH" ] && echo " (pushed)")"
echo "in a job of it: /opt/captain/transfer/bin/python scripts/rab_job_check.py --out <dir on shared storage>$([ "$TARGET" = base ] || echo "; services: VLLM_BIN=/opt/captain/services/bin/vllm$([ "$TARGET" = sam3 ] && echo ", TOOLS_PYTHON=/opt/captain/capx/.venv/bin/python")")"
