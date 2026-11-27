import argparse
import builtins
import gc
import os
import pickle
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import sparse
from tqdm import tqdm

try:
    import sparse._sparse_array as _sparse_array_mod

    _sparse_array_mod.int = builtins.int
except Exception:
    pass


CLASS_MAP = {
    "FT": 1,
    "OC": 2,
    "PS": 3,
    "NOSE": 4,
    "TR": 5,
}


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Build EHWGesture EvT sparse frames using the EvDownsampling "
            "adaptive LIF event-domain downsampling method."
        )
    )
    parser.add_argument(
        "--dataevent-root",
        type=Path,
        default=Path("/tmp/benchmark_data/EHWGesture/DataEvent"),
        help="Root folder containing EHWGesture .aedat4 recordings.",
    )
    parser.add_argument(
        "--split-root",
        type=Path,
        default=Path(os.environ.get("EHW_SPLIT_ROOT", "/tmp/benchmark_data/EHWGesture/splits")),
        help="Directory containing trials_to_train/val/test.txt from the packaged EHWGesture split generator.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("/tmp/benchmark_outputs/EvDownsampling/EHW"),
        help="Output root for EvDownsampling-preprocessed sparse frame tensors.",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=128,
        help="Output event-frame width.",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=128,
        help="Output event-frame height.",
    )
    parser.add_argument(
        "--raw-width",
        type=int,
        default=320,
        help="Input EHWGesture event sensor width.",
    )
    parser.add_argument(
        "--raw-height",
        type=int,
        default=240,
        help="Input EHWGesture event sensor height.",
    )
    parser.add_argument(
        "--evdown-dt-ms",
        type=float,
        default=1.0,
        help="EvDownsampling timestep in milliseconds. Paper default: 1.",
    )
    parser.add_argument(
        "--tau-theta-ms",
        type=float,
        default=420.0,
        help="Adaptive threshold time constant in milliseconds. Paper default: 420.",
    )
    parser.add_argument(
        "--tau-accumulator-ms",
        type=float,
        default=16.0,
        help="Accumulator time constant in milliseconds. Paper default: 16.",
    )
    parser.add_argument(
        "--beta",
        type=float,
        default=1.2,
        help="Adaptive threshold scale. Paper default: 1.2.",
    )
    parser.add_argument(
        "--chunk-len-ms",
        type=int,
        default=12,
        help="Sparse frame length expected by the EvT pipeline.",
    )
    parser.add_argument(
        "--min-events-per-chunk",
        type=int,
        default=5,
        help="Minimum downsampled events required to keep an EvT sparse frame.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional maximum number of recordings to preprocess in this split.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing preprocessed .pckl outputs.",
    )
    parser.add_argument(
        "--single-file",
        type=Path,
        default=None,
        help="Internal/debug mode: preprocess only this .aedat4 file.",
    )
    parser.add_argument(
        "--split",
        choices=("train", "val", "test"),
        default="test",
        help="Destination split folder under the EvDownsampling dataset root.",
    )
    parser.add_argument(
        "--no-isolate",
        action="store_true",
        help="Process all files in the current process. Default isolates each file to avoid dv-processing segfaults.",
    )
    return parser.parse_args()


def canonical_code(stem):
    code = re.sub(r"^dvSave[-_]*", "", stem)
    code = code.replace(".", "")
    if code.startswith("dvSavE_"):
        code = code.split("_", 1)[1]
    if code.startswith("dvSave_"):
        code = code.split("_", 1)[1]
    return code


def canonical_sample_id(path, dataevent_root):
    relative = path.relative_to(dataevent_root)
    if len(relative.parts) < 4:
        raise ValueError(f"Unexpected EHWGesture DataEvent path layout: {path}")
    subject = relative.parts[0]
    match = re.match(r"^X0*([0-9]+)$", subject)
    if match:
        subject = f"X{int(match.group(1)):02d}"
    hand = relative.parts[1].split("_")[-1]
    code = canonical_code(path.stem)
    return f"{subject}_{hand}_{code}"


def label_from_sample_id(sample_id):
    code = sample_id.split("_", 2)[-1]
    gesture = re.sub(r"[0-9]+$", "", code)
    if gesture.startswith("FT"):
        return CLASS_MAP["FT"]
    if gesture.startswith("OC"):
        return CLASS_MAP["OC"]
    if gesture.startswith("PS"):
        return CLASS_MAP["PS"]
    if gesture.startswith("NOSE"):
        return CLASS_MAP["NOSE"]
    if gesture.startswith("TR"):
        return CLASS_MAP["TR"]
    raise ValueError(f"Unsupported EHWGesture sample id: {sample_id}")


def load_split_ids(split_root, split):
    split_path = split_root / f"trials_to_{split}.txt"
    if not split_path.is_file():
        raise FileNotFoundError(f"EHWGesture {split} recording list not found: {split_path}")
    sample_ids = [line.strip() for line in split_path.read_text().splitlines() if line.strip()]
    if not sample_ids:
        raise RuntimeError(f"EHWGesture {split} recording list is empty: {split_path}")
    if len(sample_ids) != len(set(sample_ids)):
        raise ValueError(f"Duplicate recording IDs in {split_path}")
    return sample_ids


def scan_event_paths(dataevent_root, sample_ids):
    if not dataevent_root.is_dir():
        raise FileNotFoundError(f"EHWGesture DataEvent directory not found: {dataevent_root}")
    wanted = set(sample_ids)
    event_paths = {}
    for path in sorted(dataevent_root.rglob("*.aedat4")):
        sample_id = canonical_sample_id(path, dataevent_root)
        if sample_id in wanted:
            if sample_id in event_paths:
                raise ValueError(f"Duplicate EHWGesture recording ID: {sample_id}")
            event_paths[sample_id] = path
    missing = sorted(wanted - set(event_paths))
    if missing:
        preview = ", ".join(missing[:10])
        suffix = " ..." if len(missing) > 10 else ""
        raise FileNotFoundError(
            f"{len(missing)} recordings from the packaged split list were not found: {preview}{suffix}"
        )
    return [(sample_id, event_paths[sample_id]) for sample_id in sample_ids]

def eventstore_to_numpy(events):
    if events is None:
        return None
    if isinstance(events, np.ndarray):
        return events
    for attr in ("numpy", "to_numpy"):
        if hasattr(events, attr):
            return getattr(events, attr)()
    if all(hasattr(events, k) for k in ("x", "y", "t", "p")):
        x = np.asarray(events.x)
        y = np.asarray(events.y)
        t = np.asarray(events.t)
        p = np.asarray(events.p)
        if not (len(x) == len(y) == len(t) == len(p)):
            raise RuntimeError("Event fields have inconsistent lengths")
        return np.core.records.fromarrays([t, x, y, p], names="t,x,y,p")
    raise RuntimeError("Unsupported event container from dv-processing")


def read_all_events_aedat4(path):
    try:
        import dv_processing as dv
    except Exception as exc:
        raise RuntimeError(
            "dv-processing is required to read EHWGesture .aedat4 files."
        ) from exc

    tmp_dir = None
    read_path = str(path)
    if not str(path).endswith(".aedat4"):
        tmp_dir = tempfile.mkdtemp(prefix="ehw_evdown_aedat4_")
        tmp_path = Path(tmp_dir) / f"{path.name}.aedat4"
        shutil.copy2(path, tmp_path)
        read_path = str(tmp_path)

    events_list = []

    if hasattr(dv.io, "AedatFile"):
        reader = dv.io.AedatFile(read_path)
        for method_name in ("getEvents", "readEvents"):
            if hasattr(reader, method_name):
                ev = getattr(reader, method_name)()
                if ev is not None:
                    events_list.append(ev)
                break

        if not events_list and hasattr(reader, "__getitem__"):
            try:
                stream = reader["events"]
                for stream_method in ("read", "readEvents", "getNextEventBatch"):
                    if hasattr(stream, stream_method):
                        while True:
                            batch = getattr(stream, stream_method)()
                            if batch is None or (
                                hasattr(batch, "isEmpty") and batch.isEmpty()
                            ):
                                break
                            events_list.append(batch)
                        break
            except Exception:
                pass

        if not events_list and hasattr(reader, "__iter__"):
            for batch in reader:
                if batch is not None:
                    events_list.append(batch)

    if not events_list and hasattr(dv.io, "MonoCameraRecording"):
        reader = dv.io.MonoCameraRecording(read_path)
        if hasattr(reader, "isEventStreamAvailable") and not reader.isEventStreamAvailable():
            raise RuntimeError(f"No event stream available in {path}")
        if hasattr(reader, "getNextEventBatch"):
            while True:
                batch = reader.getNextEventBatch()
                if batch is None or (hasattr(batch, "isEmpty") and batch.isEmpty()):
                    break
                events_list.append(batch)

    arrays = []
    for ev in events_list:
        arr = eventstore_to_numpy(ev)
        if arr is not None and len(arr) > 0:
            arrays.append(arr)

    if tmp_dir:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    if not arrays:
        raise RuntimeError(f"No events could be read from {path}")

    events = np.concatenate(arrays)
    if events.dtype.names is not None:
        names = set(events.dtype.names)
        t_key = "t" if "t" in names else "timestamp"
        p_key = "p" if "p" in names else "polarity"
        x = events["x"].astype(np.int32)
        y = events["y"].astype(np.int32)
        t = events[t_key].astype(np.int64)
        p = np.asarray(events[p_key]).astype(np.int32)
    else:
        t = events[:, 0].astype(np.int64)
        x = events[:, 1].astype(np.int32)
        y = events[:, 2].astype(np.int32)
        p = events[:, 3].astype(np.int32)

    p = np.where(p > 0, 1, 0).astype(np.int32)
    normalized = np.stack([x, y, t, p], axis=1)
    if normalized.shape[0] > 1 and np.any(normalized[1:, 2] < normalized[:-1, 2]):
        normalized = normalized[np.argsort(normalized[:, 2], kind="stable")]
    return normalized


def evdownsample_events(
    events,
    sensor_size,
    target_size,
    dt_ms,
    tau_theta_ms,
    tau_accumulator_ms,
    beta,
):
    if events.shape[0] == 0:
        return events.copy()

    raw_width, raw_height = sensor_size
    width, height = target_size
    dt_us = int(round(dt_ms * 1000.0))
    tau_theta_us = float(tau_theta_ms * 1000.0)
    tau_accumulator_us = float(tau_accumulator_ms * 1000.0)
    if dt_us <= 0:
        raise ValueError("dt_ms must produce a positive microsecond timestep")

    first_t = int(events[0, 2])
    rel_t = events[:, 2] - first_t
    frame_idx = rel_t // dt_us
    num_steps = int(frame_idx[-1]) + 1

    x = np.clip((events[:, 0].astype(np.float64) * width / raw_width).astype(np.int32), 0, width - 1)
    y = np.clip((events[:, 1].astype(np.float64) * height / raw_height).astype(np.int32), 0, height - 1)
    p = events[:, 3].astype(np.int32)

    flat_size = height * width
    flat_xy = y * width + x
    linear = (frame_idx.astype(np.int64) * flat_size * 2) + (p.astype(np.int64) * flat_size) + flat_xy
    unique, counts = np.unique(linear, return_counts=True)

    unique_t = unique // (flat_size * 2)
    rem = unique % (flat_size * 2)
    unique_p = rem // flat_size
    unique_xy = rem % flat_size
    unique_y = unique_xy // width
    unique_x = unique_xy % width

    hist = np.zeros((num_steps, 2, height, width), dtype=np.float32)
    hist[unique_t, unique_p, unique_y, unique_x] = counts.astype(np.float32)

    diffs = hist[:, 1] - hist[:, 0]
    accumulator = np.zeros((height, width), dtype=np.float32)
    theta = np.zeros((height, width, 2), dtype=np.float32)

    decay_acc = np.exp(-dt_us / tau_accumulator_us)
    decay_theta = np.exp(-dt_us / tau_theta_us)
    theta_scale = 1.0 - decay_theta

    out_chunks = []
    for step, frame_diff in enumerate(diffs):
        # This follows the public implementation: the LIF state is the temporal
        # low-pass filter, and adaptive thresholds suppress repeated local bursts.
        accumulator = (1.0 - decay_acc) * accumulator + frame_diff * decay_acc

        pos_y, pos_x = np.nonzero(accumulator > theta[..., 1])
        neg_y, neg_x = np.nonzero(-accumulator > theta[..., 0])

        theta *= decay_theta
        step_t = first_t + (step * dt_us)

        if neg_y.size:
            theta[neg_y, neg_x, 0] += (
                beta * np.abs(accumulator[neg_y, neg_x]) * theta_scale
            )
            accumulator[neg_y, neg_x] = 0.0
            out_chunks.append(
                np.column_stack(
                    [
                        neg_x,
                        neg_y,
                        np.full(neg_y.size, step_t, dtype=np.int64),
                        np.zeros(neg_y.size, dtype=np.int64),
                    ]
                )
            )

        if pos_y.size:
            theta[pos_y, pos_x, 1] += (
                beta * np.abs(accumulator[pos_y, pos_x]) * theta_scale
            )
            accumulator[pos_y, pos_x] = 0.0
            out_chunks.append(
                np.column_stack(
                    [
                        pos_x,
                        pos_y,
                        np.full(pos_y.size, step_t, dtype=np.int64),
                        np.ones(pos_y.size, dtype=np.int64),
                    ]
                )
            )

    if not out_chunks:
        return np.empty((0, 4), dtype=np.int64)

    out = np.concatenate(out_chunks).astype(np.int64, copy=False)
    if out.shape[0] > 1:
        out = out[np.argsort(out[:, 2], kind="stable")]
    return out


def iter_chunks(events, chunk_len_us, min_events_per_chunk):
    total_chunks = []
    remaining = events
    while remaining.shape[0] > 0:
        end_t = remaining[-1, 2]
        start_idx = np.searchsorted(
            remaining[:, 2], end_t - chunk_len_us, side="left"
        )
        chunk = remaining[start_idx:]
        if chunk.shape[0] >= min_events_per_chunk:
            total_chunks.append(chunk)
        remaining = remaining[:start_idx]
    return total_chunks[::-1]


def build_sparse_frames(events, width, height, chunk_len_us, min_events_per_chunk):
    chunks = iter_chunks(events, chunk_len_us, min_events_per_chunk)
    if not chunks:
        raise ValueError("No valid chunks after EvDownsampling.")

    coords_per_frame = []
    counts_per_frame = []
    for frame_idx, chunk in enumerate(chunks):
        coords = np.empty((chunk.shape[0], 4), dtype=np.int32)
        coords[:, 0] = frame_idx
        coords[:, 1] = np.clip(chunk[:, 1], 0, height - 1).astype(np.int32)
        coords[:, 2] = np.clip(chunk[:, 0], 0, width - 1).astype(np.int32)
        coords[:, 3] = np.clip(chunk[:, 3], 0, 1).astype(np.int32)
        unique_coords, counts = np.unique(coords, axis=0, return_counts=True)
        coords_per_frame.append(unique_coords)
        counts_per_frame.append(counts.astype(np.int32, copy=False))

    all_coords = np.concatenate(coords_per_frame)
    all_counts = np.concatenate(counts_per_frame)
    total_frames = sparse.COO(
        all_coords.T,
        all_counts,
        shape=(len(chunks), height, width, 2),
    )
    return np.clip(total_frames, a_min=0, a_max=255).astype("uint8")


def output_dataset_root(output_root, width, height, chunk_len_ms, dt_ms, tau_acc_ms, tau_theta_ms, beta):
    return output_root / f"{width}x{height}" / f"clean_dataset_frames_{chunk_len_ms * 1000}"


def downsampling_hyperparams_line(dt_ms, tau_acc_ms, tau_theta_ms, beta):
    return (
        "Downsampling hyperparameters: "
        f"evdown_dt{dt_ms:g}_tauacc{tau_acc_ms:g}_tautheta{tau_theta_ms:g}_beta{beta:g}"
    )


def write_downsampling_metadata(dataset_root, args):
    dataset_root.mkdir(parents=True, exist_ok=True)
    metadata_path = dataset_root / "hyperparameters.txt"
    metadata_path.write_text(
        downsampling_hyperparams_line(
            args.evdown_dt_ms,
            args.tau_accumulator_ms,
            args.tau_theta_ms,
            args.beta,
        )
        + "\n"
    )
    return metadata_path


def process_one(path, dst_path, args):
    sample_id = canonical_sample_id(path)
    label = label_from_sample_id(sample_id)

    raw_events = read_all_events_aedat4(path)
    downsampled = evdownsample_events(
        raw_events,
        sensor_size=(args.raw_width, args.raw_height),
        target_size=(args.width, args.height),
        dt_ms=args.evdown_dt_ms,
        tau_theta_ms=args.tau_theta_ms,
        tau_accumulator_ms=args.tau_accumulator_ms,
        beta=args.beta,
    )
    sparse_frames = build_sparse_frames(
        downsampled,
        width=args.width,
        height=args.height,
        chunk_len_us=args.chunk_len_ms * 1000,
        min_events_per_chunk=args.min_events_per_chunk,
    )

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    pickle.dump(sparse_frames, dst_path.open("wb"))
    del raw_events, downsampled, sparse_frames
    gc.collect()
    return label


def process_one_isolated(path, args):
    cmd = [
        sys.executable,
        os.path.abspath(__file__),
        "--single-file",
        str(path),
        "--split",
        str(args.split),
        "--dataevent-root",
        str(args.dataevent_root),
        "--split-root",
        str(args.split_root),
        "--output-root",
        str(args.output_root),
        "--width",
        str(args.width),
        "--height",
        str(args.height),
        "--raw-width",
        str(args.raw_width),
        "--raw-height",
        str(args.raw_height),
        "--evdown-dt-ms",
        str(args.evdown_dt_ms),
        "--tau-theta-ms",
        str(args.tau_theta_ms),
        "--tau-accumulator-ms",
        str(args.tau_accumulator_ms),
        "--beta",
        str(args.beta),
        "--chunk-len-ms",
        str(args.chunk_len_ms),
        "--min-events-per-chunk",
        str(args.min_events_per_chunk),
    ]
    if args.overwrite:
        cmd.append("--overwrite")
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


def main():
    args = parse_args()
    dataset_root = output_dataset_root(
        args.output_root,
        args.width,
        args.height,
        args.chunk_len_ms,
        args.evdown_dt_ms,
        args.tau_accumulator_ms,
        args.tau_theta_ms,
        args.beta,
    )
    dst_split = dataset_root / args.split

    isolated_parent = args.single_file is None and not args.no_isolate

    if args.single_file is not None:
        sample_id = canonical_sample_id(args.single_file, args.dataevent_root)
        paths = [(sample_id, args.single_file)]
        selected_recordings = [sample_id]
    else:
        selected_recordings = load_split_ids(args.split_root, args.split)
        paths = scan_event_paths(args.dataevent_root, selected_recordings)

    if args.limit is not None:
        paths = paths[: args.limit]

    print(f"Selected recordings: {len(paths)}", flush=True)
    print(f"Input DataEvent root: {args.dataevent_root}", flush=True)
    print(f"Output dataset root: {dataset_root}", flush=True)
    print(f"Metadata: {write_downsampling_metadata(dataset_root, args)}", flush=True)
    print(f"Building {args.split} split: {len(paths)} .aedat4 files", flush=True)

    failed = []
    for sample_id, path in tqdm(paths):
        label = label_from_sample_id(sample_id)
        dst_path = dst_split / f"{sample_id}_label{label:02d}.pckl"
        if dst_path.exists() and not args.overwrite:
            continue
        try:
            if isolated_parent:
                process_one_isolated(path, args)
            else:
                process_one(path, dst_path, args)
        except Exception as exc:
            failed.append((str(path), str(exc)))
            print(f"[warn] failed {path}: {exc}", flush=True)

    if failed:
        print(f"[warn] Failed files: {len(failed)}", flush=True)
        for path, err in failed[:20]:
            print(f"  {path} | {err}", flush=True)
        if len(failed) > 20:
            print(f"  ... and {len(failed) - 20} more", flush=True)
    else:
        print(f"Done: EvDownsampling {args.split} split built successfully.", flush=True)


if __name__ == "__main__":
    main()
