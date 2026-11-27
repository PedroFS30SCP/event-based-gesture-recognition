#!/usr/bin/env python3
"""Build normal-speed EHWGesture 5–8 second clips from external local recordings."""

import argparse
import csv
import sys
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parents[2]
EHW_SCRIPT_DIR = PACKAGE_ROOT / "code" / "evt_og" / "dataset_scripts" / "ehw"
sys.path.insert(0, str(EHW_SCRIPT_DIR))
from ehwgesture_get_dataset_5s_remote import (  # noqa: E402
    NORMAL_CODES,
    _canonical_sample_id,
    process_one_recording,
)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ehw-root", type=Path, required=True,
                        help="External EHWGesture root containing DataEvent.")
    parser.add_argument("--split-root", type=Path, required=True,
                        help="Generated train/val/test recording lists.")
    parser.add_argument("--output-root", type=Path, required=True,
                        help="External root for split-organized segmented AEDAT4 clips.")
    parser.add_argument("--splits", nargs="+", choices=("train", "val", "test", "all"),
                        default=("all",))
    parser.add_argument("--limit-per-split", type=int, default=0,
                        help="Optional small pilot limit. Zero processes all normal-speed recordings.")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    data_root = args.ehw_root / "DataEvent"
    if not data_root.is_dir():
        raise FileNotFoundError("DataEvent directory not found: {}".format(data_root))
    if args.limit_per_split < 0:
        raise ValueError("--limit-per-split must be zero or positive")

    recordings = {}
    for path in sorted(data_root.rglob("*.aedat4")):
        sample_id = _canonical_sample_id(path)
        if sample_id in recordings:
            raise RuntimeError("Duplicate EHWGesture recording ID: {}".format(sample_id))
        recordings[sample_id] = path

    selected_splits = ("train", "val", "test") if "all" in args.splits else args.splits
    args.output_root.mkdir(parents=True, exist_ok=True)
    manifest_rows = []
    failures = []
    for split in selected_splits:
        list_path = args.split_root / "trials_to_{}.txt".format(split)
        sample_ids = [line.strip() for line in list_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        sample_ids = [sample_id for sample_id in sample_ids if sample_id.rsplit("_", 1)[-1] in NORMAL_CODES]
        if args.limit_per_split:
            sample_ids = sample_ids[:args.limit_per_split]
        split_root = args.output_root / split
        print("{}: {} normal-speed recordings".format(split, len(sample_ids)), flush=True)
        for index, sample_id in enumerate(sample_ids, start=1):
            source_path = recordings.get(sample_id)
            if source_path is None:
                raise FileNotFoundError("Recording {} was not found below {}".format(sample_id, data_root))
            try:
                rows = process_one_recording(
                    source_path=source_path,
                    sample_id=sample_id,
                    raw_split_root=split_root,
                    overwrite=args.overwrite,
                )
            except Exception as exc:
                failures.append((sample_id, str(exc)))
                print("[warn] {}: {}".format(sample_id, exc), flush=True)
                continue
            manifest_rows.extend(rows)
            print("[{}/{}] {} -> {} clips".format(index, len(sample_ids), sample_id, len(rows)), flush=True)

    manifest = args.output_root / "segments_manifest.csv"
    with manifest.open("w", newline="", encoding="utf-8") as handle:
        columns = ["source_sample_id", "segment_id", "segment_index", "source_path", "clip_aedat4", "num_events", "duration_us"]
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(manifest_rows)
    print("Wrote {} clips to {}".format(len(manifest_rows), args.output_root))
    print("Wrote manifest: {}".format(manifest))
    if failures:
        raise SystemExit("{} EHWGesture source recordings failed to segment".format(len(failures)))


if __name__ == "__main__":
    main()
