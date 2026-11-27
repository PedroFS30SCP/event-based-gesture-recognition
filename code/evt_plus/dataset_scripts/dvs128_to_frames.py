#!/usr/bin/env python3
"""Convert IBM DVS Gesture AEDAT recordings to EvT+ FIFO frame folders."""

import argparse
import pickle
from pathlib import Path

import aermanager
import numpy as np
import pandas as pd
from aermanager.aerparser import load_events_from_file
from tqdm import tqdm

import events_to_frames


PACKAGE_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_SPLIT_ROOT = PACKAGE_ROOT / "configs" / "dvs128_recording_split"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, required=True,
                        help="External DVS128 root containing train/test trial lists and AEDAT files.")
    parser.add_argument("--output-root", type=Path, required=True,
                        help="External destination for split/sample/frame pickle folders.")
    parser.add_argument("--train-list", type=Path,
                        default=DEFAULT_SPLIT_ROOT / "trials_to_train.txt")
    parser.add_argument("--val-list", type=Path,
                        default=DEFAULT_SPLIT_ROOT / "trials_to_val.txt")
    parser.add_argument("--test-list", type=Path,
                        default=DEFAULT_SPLIT_ROOT / "trials_to_test.txt")
    parser.add_argument("--chunk-len-ms", type=int, default=24)
    parser.add_argument("--height", type=int, default=128)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--min-time-us", type=int, default=None)
    parser.add_argument("--max-time-us", type=int, default=256_000)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def read_split(path):
    with path.open("r", encoding="utf-8") as handle:
        return [line.strip() for line in handle if line.strip()]


def process_trial(raw_root, output_root, relative_path, split, args, sample_index):
    event_path = raw_root / relative_path
    label_path = raw_root / relative_path.replace(".aedat", "_labels.csv")
    labels = pd.read_csv(label_path)
    _, raw_events = load_events_from_file(
        str(event_path), parser=aermanager.parsers.parse_dvs_ibm
    )
    total_events = np.column_stack(
        [raw_events["x"], raw_events["y"], raw_events["t"], raw_events["p"]]
    )

    segments = []
    previous_event = 0
    for _, row in labels.iterrows():
        start = int(row.startTime_usec)
        end = int(row.endTime_usec)
        if start - 1 > previous_event:
            segments.append((previous_event, start - 1, 0))
        if end > start:
            segments.append((start, end, int(row["class"])))
        previous_event = end + 1

    chunk_len_us = args.chunk_len_ms * 1000
    min_time_us = args.min_time_us
    if min_time_us is None:
        min_time_us = chunk_len_us // args.k

    sample_index_for_trial = sample_index
    for start, end, label in segments:
        if label == 0:
            continue
        sample_events = total_events[
            (total_events[:, 2] >= start) & (total_events[:, 2] <= end)
        ]
        if sample_events.size == 0:
            continue
        label -= 1
        sample_dir = output_root / split / f"{sample_index_for_trial:06d}_{label}"
        if sample_dir.exists() and not args.overwrite:
            sample_index_for_trial += 1
            continue
        if sample_dir.exists():
            import shutil
            shutil.rmtree(sample_dir)
        sample_dir.mkdir(parents=True, exist_ok=True)

        frames, min_max_values = events_to_frames.process_event_stream(
            sample_events,
            height=args.height,
            width=args.width,
            chunk_len_us=chunk_len_us,
            k=args.k,
            minTime=min_time_us,
            maxTime=args.max_time_us,
        )
        frames = frames.astype(np.float16)
        for frame_index in range(frames.shape[0]):
            with (sample_dir / f"{frame_index:04d}.pckl").open("wb") as handle:
                pickle.dump((frames[frame_index], min_max_values[frame_index]), handle)
        sample_index_for_trial += 1
    return sample_index_for_trial


def main():
    args = parse_args()
    split_files = {
        "train": read_split(args.train_list),
        "val": read_split(args.val_list),
        "test": read_split(args.test_list),
    }
    args.output_root.mkdir(parents=True, exist_ok=True)
    for split in split_files:
        (args.output_root / split).mkdir(parents=True, exist_ok=True)

    sample_index = 0
    for split, files in split_files.items():
        print(f"Processing {len(files)} DVS128 source recordings for {split}.")
        for relative_path in tqdm(files, desc=split):
            sample_index = process_trial(
                args.raw_root, args.output_root, relative_path, split, args, sample_index
            )
    print(f"EvT+ DVS128 frames written under: {args.output_root}")


if __name__ == "__main__":
    main()
