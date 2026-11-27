import argparse
import os
import pickle
from pathlib import Path

import aermanager
import numpy as np
import pandas as pd
from aermanager.aerparser import load_events_from_file
from tqdm import tqdm


PACKAGE_ROOT = Path(__file__).resolve().parents[4]
DEFAULT_SPLIT_ROOT = PACKAGE_ROOT / "configs" / "dvs128_recording_split"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Build EvT-OG DVS128 clean_dataset splits from raw .aedat recordings."
    )
    parser.add_argument(
        "--raw-root",
        type=Path,
        default=Path(os.environ.get("DVS128_RAW_ROOT", "/tmp/benchmark_data/DVS128")),
        help="External folder containing raw DVS128 .aedat files and label CSVs.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path(os.environ.get("EVTOG_DVS128_ROOT", "/tmp/benchmark_data/evt_og/DVS128")) / "clean_dataset",
        help="External output folder that will receive train/val/test .pckl samples.",
    )
    parser.add_argument(
        "--train-list",
        type=Path,
        default=DEFAULT_SPLIT_ROOT / "trials_to_train.txt",
        help="Train recording list; defaults to the packaged benchmark protocol.",
    )
    parser.add_argument(
        "--val-list",
        type=Path,
        default=DEFAULT_SPLIT_ROOT / "trials_to_val.txt",
        help="Validation recording list; defaults to the packaged benchmark protocol.",
    )
    parser.add_argument(
        "--test-list",
        type=Path,
        default=DEFAULT_SPLIT_ROOT / "trials_to_test.txt",
        help="Test recording list; defaults to the packaged benchmark protocol.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing .pckl files.",
    )
    return parser.parse_args()


_SCRIPT_DIR = Path(__file__).resolve().parent
_DEV_ROOT = _SCRIPT_DIR.parents[1]


def default_raw_root() -> Path:
    return Path(os.environ.get("DVS128_RAW_ROOT", "/tmp/benchmark_data/DVS128"))


def default_output_root() -> Path:
    return Path(os.environ.get("EVTOG_DVS128_ROOT", "/tmp/benchmark_data/evt_og/DVS128")) / "clean_dataset"


def read_split_list(path: Path):
    with path.open("r") as f:
        return [line.strip() for line in f if line.strip()]


def build_samples(events_files, mode, raw_root: Path, output_root: Path, overwrite=False):
    dst_dir = output_root / mode
    dst_dir.mkdir(parents=True, exist_ok=True)

    for events_file in tqdm(events_files, desc=f"split:{mode}"):
        events_path = raw_root / events_file
        labels_path = raw_root / events_file.replace(".aedat", "_labels.csv")

        if not events_path.is_file():
            print(f"[warn] Missing raw file: {events_path}")
            continue
        if not labels_path.is_file():
            print(f"[warn] Missing labels file: {labels_path}")
            continue

        labels = pd.read_csv(labels_path)
        _, events = load_events_from_file(
            str(events_path), parser=aermanager.parsers.parse_dvs_ibm
        )

        time_segment_class = []
        prev_event = 0
        for _, row in labels.iterrows():
            if (row.startTime_usec - 1 - prev_event) > 0:
                time_segment_class.append(
                    (prev_event, row.startTime_usec - 1, 0, (row.startTime_usec - 1 - prev_event) / 1000)
                )
            if (row.endTime_usec - row.startTime_usec) > 0:
                time_segment_class.append(
                    (
                        row.startTime_usec,
                        row.endTime_usec,
                        row["class"],
                        (row.endTime_usec - row.startTime_usec) / 1000,
                    )
                )
            prev_event = row.endTime_usec + 1
        time_segment_class.append((prev_event, np.inf, 0))

        total_events = []
        curr_event = []
        for i, e in enumerate(events):
            if e[2] >= time_segment_class[0][1]:
                if len(curr_event) > 1:
                    total_events.append((time_segment_class[0], len(curr_event), np.array(curr_event)))
                else:
                    print(
                        " ** EVENT ERROR:",
                        events_file.replace(".aedat", "") + "_num{:02d}_label{:02d}.pckl".format(i, time_segment_class[0][2]),
                        time_segment_class[0],
                        len(curr_event),
                    )
                time_segment_class = time_segment_class[1:]
                curr_event = []
            curr_event.append(list(e))

        if len(curr_event) > 1:
            total_events.append((time_segment_class[0], len(curr_event), np.array(curr_event)))

        for i, (meta, _, sample_events) in enumerate(total_events):
            dst_path = dst_dir / (
                events_file.replace(".aedat", "") + "_num{:02d}_label{:02d}.pckl".format(i, meta[2])
            )
            if dst_path.exists() and not overwrite:
                continue
            with dst_path.open("wb") as f:
                pickle.dump((sample_events, meta[2]), f)


def main():
    args = parse_args()
    raw_root = args.raw_root or default_raw_root()
    output_root = args.output_root or default_output_root()

    output_root.mkdir(parents=True, exist_ok=True)

    train_files = read_split_list(args.train_list)
    val_files = read_split_list(args.val_list)
    test_files = read_split_list(args.test_list)

    build_samples(train_files, "train", raw_root, output_root, overwrite=args.overwrite)
    build_samples(val_files, "val", raw_root, output_root, overwrite=args.overwrite)
    build_samples(test_files, "test", raw_root, output_root, overwrite=args.overwrite)


if __name__ == "__main__":
    main()
