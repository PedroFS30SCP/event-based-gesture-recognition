#!/usr/bin/env python3
import argparse
import pickle
import shutil
import sys
from pathlib import Path

import dv_processing as dv
import numpy as np
from tqdm import tqdm

sys.path.append(str(Path(__file__).resolve().parent))
import events_to_frames


LABELS = {
    "FT": 0,
    "OC": 1,
    "PS": 2,
    "NOSE": 3,
    "TR": 4,
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Convert segmented EHWGesture .aedat4 clips to EventTransformer+ FIFO frame folders."
    )
    parser.add_argument(
        "--raw-root",
        type=Path,
        default=Path("/tmp/benchmark_outputs/EHWGesture/6s_normal/320x240/raw"),
        help="Root with split/subject/side/class/*.aedat4 files.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("/tmp/benchmark_outputs/EHWGesture/6s_normal/dataset_frames"),
        help="Destination root in EvT+ format: split/sample_label/0000.pckl.",
    )
    parser.add_argument("--chunk-len-ms", type=int, default=24)
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--max-time-us", type=int, default=256_000)
    parser.add_argument(
        "--min-time-us",
        type=int,
        default=None,
        help="Minimum temporal separation per pixel/polarity. Defaults to chunk_len_us/k.",
    )
    parser.add_argument("--height", type=int, default=240)
    parser.add_argument("--width", type=int, default=320)
    parser.add_argument("--limit", type=int, default=None, help="Convert only the first N clips.")
    parser.add_argument("--train-limit", type=int, default=None, help="Convert only the first N train clips.")
    parser.add_argument("--val-limit", type=int, default=None, help="Convert only the first N val clips.")
    parser.add_argument("--test-limit", type=int, default=None, help="Convert only the first N test clips.")
    parser.add_argument("--balanced", action="store_true", help="Apply split limits evenly across EHWGesture classes.")
    parser.add_argument("--dry-run", action="store_true", help="Print selected clips without converting them.")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--repair-incomplete",
        action="store_true",
        help="Reprocess only samples whose output .pckl indices are incomplete or have gaps.",
    )
    parser.add_argument(
        "--min-output-frames",
        type=int,
        default=2,
        help="When repairing, also reprocess samples with fewer than this many .pckl files.",
    )
    parser.add_argument(
        "--min-free-gb",
        type=float,
        default=20.0,
        help="Stop before converting a new clip if the output filesystem has less than this many GiB free. Use 0 to disable.",
    )
    return parser.parse_args()


def class_from_path(path):
    class_name = path.parent.name
    if class_name not in LABELS:
        raise ValueError(f"Unknown EHWGesture class [{class_name}] in {path}")
    return class_name, LABELS[class_name]


def read_aedat4_events(path):
    recording = dv.io.MonoCameraRecording(str(path))
    events = []
    while recording.isRunning():
        batch = recording.getNextEventBatch()
        if batch is None or batch.isEmpty():
            continue
        arr = batch.numpy()
        events.append(
            np.column_stack(
                [
                    arr["x"].astype(np.int32, copy=False),
                    arr["y"].astype(np.int32, copy=False),
                    arr["timestamp"].astype(np.int64, copy=False),
                    arr["polarity"].astype(np.int8, copy=False),
                ]
            )
        )
    if not events:
        return np.empty((0, 4), dtype=np.int64)
    events = np.concatenate(events, axis=0)
    events[:, 2] -= events[:, 2].min()
    return events


def free_space_gib(path):
    return shutil.disk_usage(path).free / (1024 ** 3)


def convert_clip(path, args):
    split = path.relative_to(args.raw_root).parts[0]
    class_name, label = class_from_path(path)
    sample_name = f"{path.stem}_{label}"
    sample_dir = args.output_root / split / sample_name
    if sample_dir.exists():
        if not args.overwrite and not args.repair_incomplete:
            return "skipped"
        shutil.rmtree(sample_dir)

    if args.min_free_gb > 0:
        free_gib = free_space_gib(args.output_root)
        if free_gib < args.min_free_gb:
            print(
                f"Stopping before [{path}]: only {free_gib:.2f} GiB free in "
                f"[{args.output_root}] (< {args.min_free_gb:.2f} GiB)."
            )
            return "low_space"

    sample_dir.mkdir(parents=True, exist_ok=True)

    events = read_aedat4_events(path)
    if len(events) == 0:
        shutil.rmtree(sample_dir)
        return "empty"
    # The official EvT+ converter keeps DVS timestamps in the original trial
    # timeline. Our segmented EHW clips start at zero, which would make empty
    # FIFO slots look recent during the first MT window. Offset the timeline so
    # the original normalization keeps no-event pixels at zero.
    events[:, 2] += args.max_time_us

    frames, min_max_values = events_to_frames.process_event_stream(
        events,
        height=args.height,
        width=args.width,
        chunk_len_us=args.chunk_len_ms * 1000,
        k=args.k,
        minTime=args.min_time_us,
        maxTime=args.max_time_us,
    )
    frames = frames.astype(np.float16)
    for t in range(frames.shape[0]):
        with open(sample_dir / f"{t:04}.pckl", "wb") as f:
            pickle.dump((frames[t], min_max_values[t]), f)
    return "ok"


def select_paths(args):
    # Ignore hidden/incomplete temporary files left by interrupted transfers.
    # Valid clips keep the normal *.aedat4 suffix and are processed unchanged.
    all_paths = sorted(
        path
        for path in args.raw_root.rglob("*.aedat4")
        if not path.name.startswith(".") and ".tmp." not in path.name
    )

    if args.repair_incomplete:
        incomplete = []
        for path in all_paths:
            split = path.relative_to(args.raw_root).parts[0]
            class_name, label = class_from_path(path)
            sample_dir = args.output_root / split / f"{path.stem}_{label}"
            pckl_indices = []
            invalid_output = False
            if sample_dir.is_dir():
                for output_path in sample_dir.glob("*.pckl"):
                    if output_path.stat().st_size <= 0:
                        invalid_output = True
                    try:
                        pckl_indices.append(int(output_path.stem))
                    except ValueError:
                        pass
            if (
                not pckl_indices
                or len(pckl_indices) < args.min_output_frames
                or invalid_output
                or set(pckl_indices) != set(range(max(pckl_indices) + 1))
            ):
                incomplete.append(path)
        return incomplete

    split_limits = {
        "train": args.train_limit,
        "val": args.val_limit,
        "test": args.test_limit,
    }
    if any(limit is not None for limit in split_limits.values()):
        paths = []
        for split in ("train", "val", "test"):
            split_paths = [p for p in all_paths if p.relative_to(args.raw_root).parts[0] == split]
            limit = split_limits[split]
            if limit is not None:
                if args.balanced:
                    per_class = limit // len(LABELS)
                    remainder = limit % len(LABELS)
                    selected = []
                    for class_idx, class_name in enumerate(sorted(LABELS)):
                        class_paths = [p for p in split_paths if p.parent.name == class_name]
                        class_limit = per_class + (1 if class_idx < remainder else 0)
                        selected.extend(class_paths[:class_limit])
                    split_paths = sorted(selected)
                else:
                    split_paths = split_paths[:limit]
            paths.extend(split_paths)
        return paths
    if args.limit is not None:
        return all_paths[: args.limit]
    return all_paths


def print_selection(paths, args):
    print(f"Selected {len(paths)} clips from: {args.raw_root}")
    by_split = {}
    by_class = {}
    for path in paths:
        split = path.relative_to(args.raw_root).parts[0]
        class_name, _ = class_from_path(path)
        by_split[split] = by_split.get(split, 0) + 1
        by_class[class_name] = by_class.get(class_name, 0) + 1
    print("By split:", dict(sorted(by_split.items())))
    print("By class:", dict(sorted(by_class.items())))


def main():
    args = parse_args()
    if args.min_time_us is None:
        args.min_time_us = (args.chunk_len_ms * 1000) // args.k

    paths = select_paths(args)
    print_selection(paths, args)
    if args.dry_run:
        return

    args.output_root.mkdir(parents=True, exist_ok=True)

    counts = {"ok": 0, "skipped": 0, "empty": 0, "low_space": 0}
    for path in tqdm(paths):
        status = convert_clip(path, args)
        counts[status] = counts.get(status, 0) + 1
        if status == "low_space":
            break

    print(f"Stored EvT+ frames in: {args.output_root}")
    print(counts)


if __name__ == "__main__":
    main()
