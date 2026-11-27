#!/usr/bin/env bash
set -euo pipefail

PACKAGE_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
if [[ -z "$(printenv EHW_DATAEVENT_ROOT || true)" ]]; then
  echo "Set EHW_DATAEVENT_ROOT to the external EHWGesture DataEvent directory." >&2
  exit 2
fi
if [[ -z "$(printenv BENCHMARK_ARTIFACT_ROOT || true)" ]]; then
  echo "Set BENCHMARK_ARTIFACT_ROOT to an external output directory." >&2
  exit 2
fi

EHW_DATAEVENT_ROOT="$(realpath -e "$EHW_DATAEVENT_ROOT")"
BENCHMARK_ARTIFACT_ROOT="$(realpath -m "$BENCHMARK_ARTIFACT_ROOT")"
case "$BENCHMARK_ARTIFACT_ROOT/" in
  "$PACKAGE_ROOT/"*)
    echo "BENCHMARK_ARTIFACT_ROOT must be outside the source package." >&2
    exit 2
    ;;
esac
if [[ ! -d "$EHW_DATAEVENT_ROOT" ]]; then
  echo "EHW_DATAEVENT_ROOT is not a directory: $EHW_DATAEVENT_ROOT" >&2
  exit 2
fi

RUN_ROOT="$BENCHMARK_ARTIFACT_ROOT/evtplus_scratch_6s_seed0"
RAW_ROOT="$RUN_ROOT/raw"
EVT_OG_ROOT="$RUN_ROOT/evt_og_pickle"
FRAME_ROOT="$RUN_ROOT/dataset_frames"
MODEL_ROOT="$RUN_ROOT/training"
for path in "$RAW_ROOT" "$EVT_OG_ROOT" "$FRAME_ROOT" "$MODEL_ROOT"; do
  if [[ -e "$path" ]]; then
    echo "Output path already exists; choose a new BENCHMARK_ARTIFACT_ROOT: $path" >&2
    exit 2
  fi
done
mkdir -p "$RUN_ROOT"

python "$PACKAGE_ROOT/code/ehwgesture/build_ehwgesture_6s.py" \
  --dataevent-root "$EHW_DATAEVENT_ROOT" \
  --aedat-output-root "$RAW_ROOT" \
  --pckl-output-root "$EVT_OG_ROOT" \
  --split all

python "$PACKAGE_ROOT/code/evt_plus/dataset_scripts/ehwgesture_to_frames.py" \
  --raw-root "$RAW_ROOT" \
  --output-root "$FRAME_ROOT" \
  --chunk-len-ms 24 \
  --k 3 \
  --max-time-us 256000 \
  --min-time-us 8000 \
  --min-free-gb 0

python "$PACKAGE_ROOT/code/evt_plus/classification/train_ehwgesture.py" \
  --dataset-frames "$FRAME_ROOT" \
  --results "$MODEL_ROOT" \
  --folder-name evtplus_scratch_6s_seed0 \
  --from-scratch \
  --seed 0 \
  --batch-size 16 \
  --workers 0 \
  --epochs 320 \
  --patience 30 \
  --gpus 1 \
  --precision 32 \
  --accumulate-grad-batches 1 \
  --clip-length-ms 1298 \
  --learning-rate 0.0003 \
  --pct-start 0.1 \
  --disable-ols
