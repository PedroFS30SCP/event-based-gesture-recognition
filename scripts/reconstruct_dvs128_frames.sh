#!/usr/bin/env bash
set -euo pipefail

PACKAGE_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
: "${DVS128_RAW_ROOT:?Set DVS128_RAW_ROOT to the external IBM DVS Gesture root.}"
DVS128_SPLIT_ROOT="${DVS128_SPLIT_ROOT:-$PACKAGE_ROOT/configs/dvs128_recording_split}"
: "${DVS128_TIMESFORMER_ROOT:?Set DVS128_TIMESFORMER_ROOT to an external frame output root.}"
: "${E2VID_CHECKPOINT:?Set E2VID_CHECKPOINT to the external E2VID lightweight checkpoint.}"

DVS128_RAW_ROOT="$(realpath -e "$DVS128_RAW_ROOT")"
DVS128_SPLIT_ROOT="$(realpath -e "$DVS128_SPLIT_ROOT")"
DVS128_TIMESFORMER_ROOT="$(realpath -m "$DVS128_TIMESFORMER_ROOT")"
E2VID_CHECKPOINT="$(realpath -e "$E2VID_CHECKPOINT")"

case "$DVS128_TIMESFORMER_ROOT/" in
  "$PACKAGE_ROOT/"*)
    echo "DVS128_TIMESFORMER_ROOT must be outside the source package." >&2
    exit 2
    ;;
esac

for split in train val test; do
  if [[ ! -f "$DVS128_SPLIT_ROOT/trials_to_$split.txt" ]]; then
    echo "Split list not found: $DVS128_SPLIT_ROOT/trials_to_$split.txt" >&2
    exit 2
  fi
done

mkdir -p "$DVS128_TIMESFORMER_ROOT/dvs2vid"
TEMP_ROOT="$(mktemp -d "${TMPDIR:-/tmp}/dvs128_e2vid.XXXXXX")"
trap 'rm -rf "$TEMP_ROOT"' EXIT

while IFS= read -r recording; do
  [[ -z "$recording" ]] && continue
  if [[ "$recording" != *.aedat ]]; then
    echo "Expected an AEDAT recording path, got: $recording" >&2
    exit 2
  fi

  source_file="$DVS128_RAW_ROOT/$recording"
  label_file="$DVS128_RAW_ROOT/${recording%.aedat}_labels.csv"
  if [[ ! -f "$source_file" || ! -f "$label_file" ]]; then
    echo "Recording or label CSV not found for: $recording" >&2
    exit 2
  fi

  sample_rel="${recording%.aedat}"
  sample_name="$(basename "$sample_rel")"
  output_dir="$DVS128_TIMESFORMER_ROOT/dvs2vid/$sample_rel"
  if [[ -f "$output_dir/timestamps.txt" ]] && compgen -G "$output_dir/frame_*.png" >/dev/null; then
    continue
  fi
  if [[ -e "$output_dir" ]]; then
    rm -rf "$output_dir"
  fi

  event_text="$TEMP_ROOT/$sample_name.txt"
  reconstruction_root="$TEMP_ROOT/reconstruction"
  rm -rf "$reconstruction_root"
  mkdir -p "$reconstruction_root"

  python "$PACKAGE_ROOT/code/e2vid/scripts/aedat_to_e2vid.py" \
    --input "$source_file" \
    --output "$event_text" \
    --sensor-width 128 --sensor-height 128 \
    --time_unit auto
  python "$PACKAGE_ROOT/code/e2vid/run_reconstruction.py" \
    -c "$E2VID_CHECKPOINT" \
    -i "$event_text" \
    --output_folder "$reconstruction_root" \
    --dataset_name "$sample_name" \
    --fixed_duration -T 33.33 --auto_hdr

  reconstructed="$reconstruction_root/$sample_name"
  if [[ ! -f "$reconstructed/timestamps.txt" ]] || ! compgen -G "$reconstructed/frame_*.png" >/dev/null; then
    echo "E2VID did not produce timestamped frames for: $recording" >&2
    exit 1
  fi
  mkdir -p "$(dirname "$output_dir")"
  mv "$reconstructed" "$output_dir"
  cp "$label_file" "$output_dir/${sample_name}_labels.csv"
done < <(cat "$DVS128_SPLIT_ROOT/trials_to_train.txt" "$DVS128_SPLIT_ROOT/trials_to_val.txt" "$DVS128_SPLIT_ROOT/trials_to_test.txt" | sort -u)

printf 'DVS128 E2VID frames written under: %s\n' "$DVS128_TIMESFORMER_ROOT/dvs2vid"
