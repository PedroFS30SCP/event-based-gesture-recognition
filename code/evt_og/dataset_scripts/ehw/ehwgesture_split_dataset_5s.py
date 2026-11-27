import argparse
import pickle
import re
import shutil
import tempfile
from pathlib import Path

import numpy as np
from tqdm import tqdm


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
            "Build EHWGesture 5s clean_dataset splits from locally segmented raw "
            ".aedat4 clips."
        )
    )
    parser.add_argument(
        "--raw-root",
        type=Path,
        default=Path(
            "/tmp/benchmark_outputs/EHWGesture/5s_normal/320x240/raw"
        ),
        help="Root folder containing train/val/test segmented .aedat4 clips.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path(
            "/tmp/benchmark_outputs/EHWGesture/5s_normal/320x240/clean_dataset"
        ),
        help="Destination folder that will receive clean_dataset/<split> .pckl files.",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        choices=["train", "val", "test", "all"],
        default=["all"],
        help="Which splits to build. Default: all.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing .pckl files.",
    )
    return parser.parse_args()


def _canonical_subject(subject: str) -> str:
    match = re.match(r"X0*([0-9]+)$", subject)
    if match is None:
        return subject
    return f"X{int(match.group(1)):02d}"


def _canonical_code(stem: str) -> str:
    code = re.sub(r"^dvSave[-_]*", "", stem)
    code = code.replace(".", "")
    if code.startswith("dvSavE_"):
        code = code.split("_", 1)[1]
    if code.startswith("dvSave_"):
        code = code.split("_", 1)[1]
    return code


def _sample_id_from_segment_path(path: Path) -> str:
    stem = _canonical_code(path.stem)
    match = re.match(
        r"^(X[0-9]+)_(LEFT|RIGHT)_(FTN[12]|OCN[12]|PSN[12]|NOSE[12]|TR[12])_seg([0-9]+)$",
        stem,
    )
    if match is None:
        raise ValueError(f"Unexpected segmented clip name: {path.name}")
    subject = _canonical_subject(match.group(1))
    hand = match.group(2)
    code = match.group(3)
    segment = int(match.group(4))
    return f"{subject}_{hand}_{code}_seg{segment:02d}"


def _label_from_segment_id(segment_id: str) -> int:
    code = segment_id.split("_", 3)[-2]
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
    raise ValueError(f"Unsupported EHWGesture code: {segment_id}")


def _eventstore_to_numpy(events):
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


def _read_all_events_aedat4(path: Path):
    try:
        import dv_processing as dv
    except Exception as exc:
        raise RuntimeError(
            "dv-processing is required to read EHWGesture .aedat4 files."
        ) from exc

    tmp_dir = None
    read_path = str(path)
    if not str(path).endswith(".aedat4"):
        tmp_dir = tempfile.mkdtemp(prefix="ehw_5s_local_aedat4_")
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
        arr = _eventstore_to_numpy(ev)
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
    packed = np.stack([x, y, t, p], axis=1)
    if packed.shape[0] > 1 and np.any(packed[1:, 2] < packed[:-1, 2]):
        order = np.argsort(packed[:, 2], kind="stable")
        packed = packed[order]
    return packed


def _scan_segment_paths(split_root: Path):
    return sorted(split_root.rglob("*.aedat4"))


def build_split(split: str, raw_root: Path, output_root: Path, overwrite: bool):
    split_root = raw_root / split
    dst_root = output_root / split
    if not split_root.exists():
        print(f"[warn] missing split root: {split_root}")
        return

    segment_paths = _scan_segment_paths(split_root)
    dst_root.mkdir(parents=True, exist_ok=True)

    print(f"Building {split}: {len(segment_paths)} segmented clips")
    failed = []

    for segment_path in tqdm(segment_paths):
        try:
            segment_id = _sample_id_from_segment_path(segment_path)
            label = _label_from_segment_id(segment_id)
            dst_path = dst_root / f"{segment_id}_label{label:02d}.pckl"
            if dst_path.exists() and not overwrite:
                continue
            events = _read_all_events_aedat4(segment_path)
            pickle.dump((events, label), dst_path.open("wb"))
        except Exception as exc:
            failed.append((str(segment_path), str(exc)))

    if failed:
        print(f"[warn] {len(failed)} clips failed in {split}:")
        for path, err in failed[:20]:
            print(f"  failed: {path} | {err}")
        if len(failed) > 20:
            print(f"  ... and {len(failed) - 20} more")


def main():
    args = parse_args()
    splits = ["train", "val", "test"] if "all" in args.splits else args.splits

    print(f"Raw root: {args.raw_root}")
    print(f"Output root: {args.output_root}")

    for split in splits:
        build_split(
            split=split,
            raw_root=args.raw_root,
            output_root=args.output_root,
            overwrite=args.overwrite,
        )


if __name__ == "__main__":
    main()
