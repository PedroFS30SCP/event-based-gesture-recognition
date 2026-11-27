import argparse
import builtins
import gc
import os
import pickle
import subprocess
import sys

import numpy as np
import sparse
from tqdm import tqdm

try:
    import sparse._sparse_array as _sparse_array_mod
    _sparse_array_mod.int = builtins.int
except Exception:
    pass


def parse_args():
    parser = argparse.ArgumentParser(
        description="Convert EvT EHWGesture split samples into sparse frame tensors."
    )
    parser.add_argument(
        "--mode",
        choices=["train", "val", "test", "all"],
        default="all",
        help="Which split to build. Default builds train, val, and test in one run.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional maximum number of samples to preprocess per split.",
    )
    parser.add_argument(
        "--single-file",
        default=None,
        help="Internal use: preprocess one specific .pckl file inside a split.",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=320,
        help="Output event-frame width. Default preserves native EHWGesture resolution.",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=240,
        help="Output event-frame height. Default preserves native EHWGesture resolution.",
    )
    parser.add_argument(
        "--output-name",
        default=None,
        help=(
            "Output dataset folder under EHWGesture. Defaults to "
            "clean_dataset_frames_12000_320x240 at native resolution, otherwise "
            "clean_dataset_frames_12000_<width>x<height>."
        ),
    )
    parser.add_argument(
        "--ehw-root",
        default=os.environ.get("EHW_EVT_ROOT", "/tmp/benchmark_data/evt_og/EHWGesture"),
        help="External EHWGesture EvT-OG root containing clean_dataset and generated frame folders.",
    )
    parser.add_argument(
        "--input-name",
        default="clean_dataset",
        help="Input split folder under EHWGesture containing train/val/test .pckl files.",
    )
    return parser.parse_args()


_EHW_EVT_ROOT = os.environ.get("EHW_EVT_ROOT", "/tmp/benchmark_data/evt_og/EHWGesture")


chunk_len_ms = 12
chunk_len_us = chunk_len_ms * 1000
raw_height = 240
raw_width = 320

def _output_name(width, height, explicit_name=None):
    if explicit_name is not None:
        return explicit_name
    if width == 320 and height == 240:
        return f"clean_dataset_frames_{chunk_len_us}_320x240"
    return f"clean_dataset_frames_{chunk_len_us}_{width}x{height}"


def _build_single_file(mode, ef, width=320, height=240, output_name=None, input_name="clean_dataset", ehw_root=None):
    ehw_root = ehw_root or _EHW_EVT_ROOT
    path_dataset_src = os.path.join(ehw_root, input_name, mode)
    path_dataset_dst = os.path.join(
        ehw_root, _output_name(width, height, output_name), mode
    )
    os.makedirs(path_dataset_dst, exist_ok=True)

    dst_path = os.path.join(path_dataset_dst, ef)
    if os.path.isfile(dst_path):
        return 0

    print(f"[build:{mode}] {ef}", flush=True)

    total_events, label = pickle.load(
        open(os.path.join(path_dataset_src, ef), "rb")
    )
    total_events = np.asarray(total_events, dtype=np.int64)
    if total_events.ndim != 2 or total_events.shape[1] != 4:
        print(f"[warn] Unexpected event shape for {ef}: {total_events.shape}")
        return 0

    # Ensure events are time-ordered before chunk extraction.
    if total_events.shape[0] > 1 and np.any(total_events[1:, 2] < total_events[:-1, 2]):
        order = np.argsort(total_events[:, 2], kind="stable")
        total_events = total_events[order]

    total_chunks = []
    while total_events.shape[0] > 0:
        end_t = total_events[-1][2]
        start_idx = np.searchsorted(total_events[:, 2], end_t - chunk_len_us, side="left")
        chunk = total_events[start_idx:]
        if chunk.shape[0] > 4:
            total_chunks.append(chunk)
        total_events = total_events[:start_idx]

    if len(total_chunks) == 0:
        print(f"[warn] No valid chunks extracted for {ef}")
        return 0
    total_chunks = total_chunks[::-1]

    total_frames = []
    for chunk in total_chunks:
        x = np.clip((chunk[:, 0] * width) // raw_width, 0, width - 1)
        y = np.clip((chunk[:, 1] * height) // raw_height, 0, height - 1)
        p = chunk[:, 3]
        coords = np.empty((chunk.shape[0], 3), dtype=np.int32)
        coords[:, 0] = y
        coords[:, 1] = x
        coords[:, 2] = p.astype("int32", copy=False)
        coords, counts = np.unique(coords, axis=0, return_counts=True)
        frame = sparse.COO(
            coords.T,
            counts.astype("int32", copy=False),
            (height, width, 2),
        )
        total_frames.append(frame)
    total_frames = sparse.stack(total_frames)

    total_frames = np.clip(total_frames, a_min=0, a_max=255)
    total_frames = total_frames.astype("uint8")

    pickle.dump(total_frames, open(dst_path, "wb"))
    del total_events, total_chunks, total_frames
    gc.collect()
    return 0


def build_mode(mode, limit=None, width=320, height=240, output_name=None, input_name="clean_dataset", ehw_root=None):
    ehw_root = ehw_root or _EHW_EVT_ROOT
    path_dataset_src = os.path.join(ehw_root, input_name, mode)
    path_dataset_dst = os.path.join(
        ehw_root, _output_name(width, height, output_name), mode
    )

    if not os.path.isdir(path_dataset_src):
        print(f"Skipping split '{mode}': source dir not found at {path_dataset_src}")
        return

    event_files = sorted(os.listdir(path_dataset_src))
    if limit is not None:
        event_files = event_files[:limit]
    os.makedirs(path_dataset_dst, exist_ok=True)

    print(f"Building split: {mode} ({len(event_files)} files)")
    for ef in tqdm(event_files):
        dst_path = os.path.join(path_dataset_dst, ef)
        if os.path.isfile(dst_path):
            continue

        cmd = [
            sys.executable,
            os.path.abspath(__file__),
            "--mode",
            mode,
            "--single-file",
            ef,
            "--width",
            str(width),
            "--height",
            str(height),
            "--output-name",
            _output_name(width, height, output_name),
            "--input-name",
            input_name,
            "--ehw-root",
            ehw_root,
        ]
        result = subprocess.run(cmd)
        if result.returncode != 0 or not os.path.isfile(dst_path):
            raise RuntimeError(
                f"Failed to build event frames for {mode}/{ef}; "
                f"worker exit code: {result.returncode}"
            )


if __name__ == "__main__":
    args = parse_args()
    if args.single_file is not None:
        raise SystemExit(
            _build_single_file(
                args.mode,
                args.single_file,
                width=args.width,
                height=args.height,
                output_name=args.output_name,
                input_name=args.input_name,
                ehw_root=args.ehw_root,
            )
        )
    if args.mode == "all":
        src_root = os.path.join(args.ehw_root, args.input_name)
        modes = [
            m
            for m in ["train", "val", "test"]
            if os.path.isdir(os.path.join(src_root, m))
        ]
        if not modes:
            modes = ["train", "val", "test"]
    else:
        modes = [args.mode]

    for mode in modes:
        build_mode(
            mode,
            limit=args.limit,
            width=args.width,
            height=args.height,
            output_name=args.output_name,
            input_name=args.input_name,
            ehw_root=args.ehw_root,
        )
