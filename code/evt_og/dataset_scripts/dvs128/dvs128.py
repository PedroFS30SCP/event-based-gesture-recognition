import argparse
import os
import pickle
from pathlib import Path

import numpy as np
import sparse
from tqdm import tqdm


def parse_args():
    parser = argparse.ArgumentParser(
        description="Convert EvT DVS128 clean_dataset samples into sparse frame tensors."
    )
    parser.add_argument(
        "--mode",
        choices=["train", "val", "test", "all"],
        default="all",
        help="Which split to build. Default builds train, val, and test.",
    )
    parser.add_argument(
        "--input-root",
        type=Path,
        default=None,
        help="Input clean_dataset root containing train/val/test .pckl files.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=None,
        help="Output clean_dataset_frames_12000 root.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing frame tensors.",
    )
    return parser.parse_args()


_SCRIPT_DIR = Path(__file__).resolve().parent
_DEV_ROOT = _SCRIPT_DIR.parents[1]

chunk_len_ms = 12
chunk_len_us = chunk_len_ms * 1000
height = width = 128


def default_input_root() -> Path:
    return Path(os.environ.get("EVTOG_DVS128_ROOT", "/tmp/benchmark_data/evt_og/DVS128")) / "clean_dataset"


def default_output_root() -> Path:
    return Path(os.environ.get("EVTOG_DVS128_ROOT", "/tmp/benchmark_data/evt_og/DVS128")) / f"clean_dataset_frames_{chunk_len_us}"


def build_mode(mode, input_root: Path, output_root: Path, overwrite=False):
    path_dataset_src = input_root / mode
    path_dataset_dst = output_root / mode

    if not path_dataset_src.is_dir():
        print(f"Skipping split '{mode}': source dir not found at {path_dataset_src}")
        return

    event_files = sorted(path_dataset_src.glob("*.pckl"))
    path_dataset_dst.mkdir(parents=True, exist_ok=True)

    print(f"Building split: {mode} ({len(event_files)} files)")
    for ef in tqdm(event_files, desc=f"frames:{mode}"):
        dst_path = path_dataset_dst / ef.name
        if dst_path.exists() and not overwrite:
            continue

        total_events, label = pickle.load(ef.open("rb"))
        total_events = total_events.astype("int32")

        total_chunks = []
        while total_events.shape[0] > 0:
            end_t = total_events[-1][2]
            chunk_inds = np.where(total_events[:, 2] >= end_t - chunk_len_us)[0]
            if len(chunk_inds) > 4:
                total_chunks.append(total_events[chunk_inds])
            total_events = total_events[: max(1, chunk_inds.min()) - 1]

        if len(total_chunks) == 0:
            print(f"[warn] No valid chunks extracted for {ef.name}")
            continue
        total_chunks = total_chunks[::-1]

        total_frames = []
        for chunk in total_chunks:
            frame = sparse.COO(
                chunk[:, [1, 0, 3]].transpose().astype("int32"),
                np.ones(chunk.shape[0]).astype("int32"),
                (height, width, 2),
            )
            total_frames.append(frame)
        total_frames = sparse.stack(total_frames)
        total_frames = np.clip(total_frames, a_min=0, a_max=255).astype("uint8")

        with dst_path.open("wb") as f:
            pickle.dump(total_frames, f)


def main():
    args = parse_args()
    input_root = args.input_root or default_input_root()
    output_root = args.output_root or default_output_root()

    if args.mode == "all":
        modes = [m for m in ["train", "val", "test"] if (input_root / m).is_dir()]
        if not modes:
            modes = ["train", "val", "test"]
    else:
        modes = [args.mode]

    for mode in modes:
        build_mode(mode, input_root, output_root, overwrite=args.overwrite)


if __name__ == "__main__":
    main()
