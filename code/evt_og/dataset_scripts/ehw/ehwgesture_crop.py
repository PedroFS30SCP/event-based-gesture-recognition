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

tqdm.monitor_interval = 0

try:
    import sparse._sparse_array as _sparse_array_mod

    _sparse_array_mod.int = builtins.int
except Exception:
    pass


def parse_crop(s):
    try:
        parts = [builtins.int(x) for x in s.split(",")]
        if len(parts) != 4:
            raise ValueError("Exactly 4 integers required.")
        return parts
    except Exception as exc:
        raise argparse.ArgumentTypeError(
            f"Invalid crop coordinate format '{s}': {exc}"
        ) from exc


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Convert raw EHWGesture event samples into sparse EvT tensors after "
            "applying the authors' fixed spatial crop."
        )
    )
    parser.add_argument(
        "--mode",
        choices=["train", "val", "test", "all"],
        default="all",
        help="Which split to build. Default builds train, val, and test.",
    )
    parser.add_argument(
        "--limit",
        type=builtins.int,
        default=None,
        help="Optional maximum number of samples to preprocess per split.",
    )
    parser.add_argument(
        "--input-root",
        default="clean_dataset",
        help=(
            "Input dataset root. Relative paths are resolved under the external "
            "EVTOG_EHW_ROOT (default: /tmp/benchmark_data/evt_og/EHWGesture)."
        ),
    )
    parser.add_argument(
        "--output-root",
        default="crop_150x150",
        help=(
            "Output dataset root. Relative paths are resolved under the external "
            "EVTOG_EHW_ROOT (default: /tmp/benchmark_data/evt_og/EHWGesture)."
        ),
    )
    parser.add_argument(
        "--crop",
        type=parse_crop,
        default="100,50,250,200",
        help=(
            "Crop coordinates as left,top,right,bottom. Defaults to the authors' "
            "event ROI."
        ),
    )
    parser.add_argument(
        "--width",
        type=builtins.int,
        default=150,
        help="Output event-frame width. Default matches the cropped ROI width.",
    )
    parser.add_argument(
        "--height",
        type=builtins.int,
        default=150,
        help="Output event-frame height. Default matches the cropped ROI height.",
    )
    parser.add_argument(
        "--chunk-len-ms",
        type=builtins.int,
        default=12,
        help="Temporal size of each sparse frame in milliseconds.",
    )
    parser.add_argument(
        "--min-events-per-chunk",
        type=builtins.int,
        default=5,
        help="Minimum number of events required to keep a chunk.",
    )
    parser.add_argument(
        "--single-src",
        default=None,
        help="Internal worker mode: build one source sample.",
    )
    parser.add_argument(
        "--single-dst",
        default=None,
        help="Internal worker mode: destination path for one sample.",
    )
    return parser.parse_args()


_EHW_EVT_ROOT = os.environ.get(
    "EVTOG_EHW_ROOT", "/tmp/benchmark_data/evt_og/EHWGesture"
)


def resolve_dataset_root(path):
    if os.path.isabs(path):
        return os.path.normpath(path)
    return os.path.normpath(os.path.join(_EHW_EVT_ROOT, path))


def crop_to_arg(crop):
    return ",".join(str(v) for v in crop)


def build_sparse_sample_isolated(
    src_path,
    dst_path,
    crop,
    width,
    height,
    chunk_len_us,
    min_events_per_chunk,
):
    cmd = [
        sys.executable,
        os.path.abspath(__file__),
        "--single-src",
        src_path,
        "--single-dst",
        dst_path,
        "--crop",
        crop_to_arg(crop),
        "--width",
        str(width),
        "--height",
        str(height),
        "--chunk-len-ms",
        str(chunk_len_us // 1000),
        "--min-events-per-chunk",
        str(min_events_per_chunk),
    ]
    result = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    if result.returncode != 0:
        output = (result.stdout or "").strip().splitlines()
        tail = output[-1] if output else "no child output"
        raise RuntimeError(f"child exit {result.returncode}: {tail}")


def iter_chunks(total_events, chunk_len_us, min_events_per_chunk):
    total_chunks = []
    while total_events.shape[0] > 0:
        end_t = total_events[-1, 2]
        start_idx = np.searchsorted(
            total_events[:, 2], end_t - chunk_len_us, side="left"
        )
        chunk = total_events[start_idx:]
        if chunk.shape[0] >= min_events_per_chunk:
            total_chunks.append(chunk.tolist())
        total_events = total_events[:start_idx]

    return total_chunks[::-1]


def build_sparse_sample(
    src_path,
    dst_path,
    crop,
    width,
    height,
    chunk_len_us,
    min_events_per_chunk,
):
    total_events, _label = pickle.load(open(src_path, "rb"))
    total_events = np.asarray(total_events, dtype=np.int64)
    if total_events.ndim != 2 or total_events.shape[1] != 4:
        raise ValueError(f"Unexpected event shape: {total_events.shape}")

    if total_events.shape[0] > 1 and np.any(total_events[1:, 2] < total_events[:-1, 2]):
        order = np.argsort(total_events[:, 2], kind="stable")
        total_events = total_events[order]

    left, top, right, bottom = crop
    crop_width = right - left
    crop_height = bottom - top
    if crop_width <= 0 or crop_height <= 0:
        raise ValueError(f"Invalid crop {crop}")

    inside_crop = (
        (total_events[:, 0] >= left)
        & (total_events[:, 0] < right)
        & (total_events[:, 1] >= top)
        & (total_events[:, 1] < bottom)
    )
    total_events = total_events[inside_crop]
    if total_events.shape[0] == 0:
        raise ValueError("No events left after applying the crop.")

    total_chunks = iter_chunks(total_events, chunk_len_us, min_events_per_chunk)
    if not total_chunks:
        raise ValueError("No valid chunks extracted after temporal slicing.")

    coords_per_frame = []
    counts_per_frame = []
    for frame_idx, chunk in enumerate(total_chunks):
        voxel_counts = {}
        for event in chunk:
            p = builtins.int(event[3])
            if p not in (0, 1):
                continue

            x = ((builtins.int(event[0]) - left) * width) // crop_width
            y = ((builtins.int(event[1]) - top) * height) // crop_height
            if x < 0:
                x = 0
            elif x >= width:
                x = width - 1
            if y < 0:
                y = 0
            elif y >= height:
                y = height - 1

            flat_idx = ((y * width + x) * 2) + p
            voxel_counts[flat_idx] = voxel_counts.get(flat_idx, 0) + 1

        if not voxel_counts:
            continue

        items = sorted(voxel_counts.items())
        frame_coords = np.empty((len(items), 4), dtype=np.int32)
        frame_counts = np.empty((len(items),), dtype=np.int32)
        for idx, (flat_idx, count) in enumerate(items):
            xy = flat_idx // 2
            frame_coords[idx, 0] = frame_idx
            frame_coords[idx, 1] = xy // width
            frame_coords[idx, 2] = xy % width
            frame_coords[idx, 3] = flat_idx % 2
            frame_counts[idx] = count

        coords_per_frame.append(frame_coords)
        counts_per_frame.append(frame_counts)

    if not coords_per_frame:
        raise ValueError("No non-empty frames remained after crop/binning.")

    total_nnz = sum(frame_coords.shape[0] for frame_coords in coords_per_frame)
    all_coords = np.empty((total_nnz, 4), dtype=np.int32)
    all_counts = np.empty((total_nnz,), dtype=np.int32)
    offset = 0
    for frame_coords, frame_counts in zip(coords_per_frame, counts_per_frame):
        next_offset = offset + frame_coords.shape[0]
        all_coords[offset:next_offset] = frame_coords
        all_counts[offset:next_offset] = frame_counts
        offset = next_offset
    total_frames = sparse.COO(
        all_coords.T,
        all_counts,
        shape=(len(total_chunks), height, width, 2),
    )
    total_frames = np.clip(total_frames, a_min=0, a_max=255).astype("uint8")

    os.makedirs(os.path.dirname(dst_path), exist_ok=True)
    pickle.dump(total_frames, open(dst_path, "wb"))
    del total_events, total_chunks, total_frames
    gc.collect()


def build_mode(
    mode,
    input_root,
    output_root,
    crop,
    width,
    height,
    chunk_len_us,
    min_events_per_chunk,
    limit=None,
):
    path_dataset_src = os.path.join(input_root, mode)
    path_dataset_dst = os.path.join(output_root, mode)

    if not os.path.isdir(path_dataset_src):
        print(f"Skipping split '{mode}': source dir not found at {path_dataset_src}")
        return

    event_files = sorted(os.listdir(path_dataset_src))
    if limit is not None:
        event_files = event_files[:limit]
    os.makedirs(path_dataset_dst, exist_ok=True)

    print(
        f"Building split: {mode} ({len(event_files)} files) "
        f"crop={tuple(crop)} output={height}x{width}",
        flush=True,
    )
    for ef in tqdm(event_files):
        src_path = os.path.join(path_dataset_src, ef)
        dst_path = os.path.join(path_dataset_dst, ef)
        if os.path.isfile(dst_path):
            continue

        try:
            build_sparse_sample_isolated(
                src_path=src_path,
                dst_path=dst_path,
                crop=crop,
                width=width,
                height=height,
                chunk_len_us=chunk_len_us,
                min_events_per_chunk=min_events_per_chunk,
            )
        except Exception as exc:
            raise RuntimeError(
                f"Failed to crop EHWGesture sample {ef} in split {mode}: {exc}"
            ) from exc


if __name__ == "__main__":
    args = parse_args()
    chunk_len_us = args.chunk_len_ms * 1000

    if args.single_src or args.single_dst:
        if not args.single_src or not args.single_dst:
            raise ValueError("Both --single-src and --single-dst are required in worker mode.")
        build_sparse_sample(
            src_path=args.single_src,
            dst_path=args.single_dst,
            crop=args.crop,
            width=args.width,
            height=args.height,
            chunk_len_us=chunk_len_us,
            min_events_per_chunk=args.min_events_per_chunk,
        )
        raise SystemExit(0)

    input_root = resolve_dataset_root(args.input_root)
    output_root = resolve_dataset_root(args.output_root)

    if args.mode == "all":
        modes = [
            mode
            for mode in ["train", "val", "test"]
            if os.path.isdir(os.path.join(input_root, mode))
        ]
        if not modes:
            modes = ["train", "val", "test"]
    else:
        modes = [args.mode]

    for mode in modes:
        build_mode(
            mode=mode,
            input_root=input_root,
            output_root=output_root,
            crop=args.crop,
            width=args.width,
            height=args.height,
            chunk_len_us=chunk_len_us,
            min_events_per_chunk=args.min_events_per_chunk,
            limit=args.limit,
        )
