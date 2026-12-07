#!/usr/bin/env bash
# SAM 3 (facebook/sam3) for the segmentation service (services/start_perception.sh, port 8114).
#
# Taken from ModelScope (modelscope.cn/facebook/sam3), which serves it without an account: on the Hugging Face Hub the
# repository is gated (an account that accepted the SAM License, and its HF_TOKEN). The sam3.pt there is the file used
# for the paper (its sha256 is checked below). The weights are under Meta's SAM License wherever they are taken from
# (the LICENSE of the model repository), and this repository does not redistribute them. Only sam3.pt (the checkpoint,
# ~3.5 GB) and config.json are downloaded.
#
# Usage: scripts/models/download_sam3.sh [--dry-run]
#   MODELSCOPE_CLI   ModelScope's CLI [modelscope]: pip install modelscope
#   SAM3_MODEL_ID    the model's id on ModelScope [facebook/sam3]
# Result: $CAPTAIN_MODELS_DIR/sam3/sam3.pt  ->  export SAM3_CHECKPOINT=$CAPTAIN_MODELS_DIR/sam3/sam3.pt
source "$(dirname "$0")/_common.sh"
DEST=$MODELS_DIR/sam3
MODEL_ID=${SAM3_MODEL_ID:-facebook/sam3}
SHA256=9999e2341ceef5e136daa386eecb55cb414446a00ac2b55eb2dfd2f7c3cf8c9e   # sam3.pt used for the paper, and what ModelScope serves
if is_done "$DEST"; then log "already present: $DEST/sam3.pt (FORCE=1 to re-download)"; else
  CLI=$(modelscope_cli)          # resolved first: without the CLI the script stops here, with its message alone
  log "downloading $MODEL_ID from ModelScope -> $DEST"
  run mkdir -p "$DEST"
  # `--model` and `--local_dir` are the spellings every version of the CLI takes (the current one also takes the model
  # id in the command's place and `--local-dir`); the files to fetch follow them
  run "$CLI" download --model "$MODEL_ID" sam3.pt config.json --local_dir "$DEST"
  verify_sha256 "$DEST/sam3.pt" "$SHA256"
  mark_done "$DEST"
fi
echo "export SAM3_CHECKPOINT=$DEST/sam3.pt"
