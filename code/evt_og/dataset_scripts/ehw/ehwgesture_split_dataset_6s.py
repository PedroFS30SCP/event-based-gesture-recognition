import argparse
import csv
import os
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

SEGMENT_WINDOWS_US = (
    (1_000_000, 7_000_000),
    (7_000_000, 13_000_000),
    (13_000_000, 19_000_000),
)

ALLOWED_CODES = {
    "FTN1",
    "FTN2",
    "OCN1",
    "OCN2",
    "PSN1",
    "PSN2",
    "NOSE1",
    "NOSE2",
    "TR1",
    "TR2",
}

SENSOR_WIDTH = 320
SENSOR_HEIGHT = 240
TEST_SUBJECTS = {"X01", "X05", "X08", "X17", "X25"}
VAL_SUBJECTS = {"X02", "X03", "X04", "X06"}
TRAIN_SUBJECTS = {
    "X07",
    "X09",
    "X10",
    "X11",
    "X12",
    "X13",
    "X14",
    "X15",
    "X16",
    "X18",
    "X19",
    "X20",
    "X21",
    "X22",
    "X23",
    "X24",
}


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Build a 6-second test-only EHWGesture clean_dataset by slicing each "
            "selected raw recording into three fixed windows: 1-7s, 7-13s, 13-19s."
        )
    )
    parser.add_argument(
        "--dataevent-root",
        type=Path,
        default=Path("/tmp/benchmark_data/EHWGesture/DataEvent"),
        help="Root folder containing raw EHWGesture DataEvent .aedat4 files.",
    )
    parser.add_argument(
        "--trials-root",
        type=Path,
        default=None,
        help=(
            "Root folder containing trials_to_test.txt. "
            "Default: parent of DataEvent root."
        ),
    )
    parser.add_argument(
        "--aedat-output-root",
        type=Path,
        default=Path(
            "/tmp/benchmark_outputs/EHWGesture/320x240_6s/"
            "clean_dataset_frames_12000/raw_at_6s"
        ),
        help="Folder where the segmented 6-second .aedat4 clips will be written.",
    )
    parser.add_argument(
        "--pckl-output-root",
        type=Path,
        default=Path(
            "/tmp/benchmark_outputs/EHWGesture/320x240_6s/"
            "clean_dataset_frames_12000/test"
        ),
        help="Folder where the preprocessed .pckl files will be written.",
    )
    parser.add_argument(
        "--split",
        choices=["train", "val", "test"],
        default="test",
        help="Dataset split to build.",
    )
    parser.add_argument(
        "--subjects",
        nargs="+",
        default=None,
        help="Optional explicit subject override, e.g. --subjects X07 X09.",
    )
    parser.add_argument(
        "--single-file",
        type=Path,
        default=None,
        help="Internal/debug mode: process exactly one .aedat4 file.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing segmented .aedat4 and .pckl files.",
    )
    return parser.parse_args()


def _canonical_code(stem: str) -> str:
    code = re.sub(r"^dvSave[-_]*", "", stem)
    code = code.replace(".", "")
    if code.startswith("dvSavE_"):
        code = code.split("_", 1)[1]
    if code.startswith("dvSave_"):
        code = code.split("_", 1)[1]
    return code


def _canonical_subject(subject: str) -> str:
    match = re.match(r"X0*([0-9]+)$", subject)
    if match is None:
        return subject
    return f"X{int(match.group(1)):02d}"


def _canonical_sample_id(path: Path):
    subject = _canonical_subject(path.parts[-4])
    hand = path.parts[-3].split("_")[-1]
    code = _canonical_code(path.stem)
    return f"{subject}_{hand}_{code}"


def _label_from_code(code: str) -> int:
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
    raise ValueError(f"Unsupported EHWGesture code: {code}")


def _gesture_dir_from_code(code: str) -> str:
    if code.startswith(("FT", "OC", "PS")):
        return code[:2]
    if code.startswith("NOSE"):
        return "NOSE"
    if code.startswith("TR"):
        return "TR"
    raise ValueError(f"Unsupported EHWGesture code: {code}")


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
        tmp_dir = tempfile.mkdtemp(prefix="ehw_6s_aedat4_")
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
    return np.stack([x, y, t, p], axis=1)


def _scan_dataevent_paths(data_root: Path):
    mapping = {}
    for path in sorted(data_root.rglob("*.aedat4")):
        mapping[_canonical_sample_id(path)] = path
    return mapping


def _load_split_ids(trials_root: Path, split: str):
    path = trials_root / f"trials_to_{split}.txt"
    if not path.exists():
        return None
    with path.open("r") as f:
        return [line.strip() for line in f if line.strip()]


def _fallback_test_ids(sample_paths):
    sample_ids = []
    for sample_id in sorted(sample_paths):
        subject = sample_id.split("_", 1)[0]
        code = sample_id.split("_", 2)[-1]
        if subject in TEST_SUBJECTS and code in ALLOWED_CODES:
            sample_ids.append(sample_id)
    return sample_ids


def _default_subjects_for_split(split: str):
    if split == "train":
        return sorted(TRAIN_SUBJECTS)
    if split == "val":
        return sorted(VAL_SUBJECTS)
    if split == "test":
        return sorted(TEST_SUBJECTS)
    raise ValueError(f"Unsupported split: {split}")


def _sample_ids_for_subjects(sample_paths, subjects):
    sample_ids = []
    subject_set = set(subjects)
    for sample_id in sorted(sample_paths):
        subject = sample_id.split("_", 1)[0]
        code = sample_id.split("_", 2)[-1]
        if subject in subject_set and code in ALLOWED_CODES:
            sample_ids.append(sample_id)
    return sample_ids


def _segment_events(events: np.ndarray):
    if events.ndim != 2 or events.shape[1] != 4:
        raise ValueError(f"Unexpected event shape: {events.shape}")

    start_t = int(events[0, 2])
    segments = []
    for segment_index, (seg_start_us, seg_end_us) in enumerate(SEGMENT_WINDOWS_US, start=1):
        abs_start = start_t + seg_start_us
        abs_end = start_t + seg_end_us
        mask = (events[:, 2] >= abs_start) & (events[:, 2] < abs_end)
        segment_events = events[mask].copy()
        if segment_events.shape[0] == 0:
            raise RuntimeError(
                f"Segment {segment_index} is empty in recording starting at {start_t}"
            )
        segment_events[:, 2] -= abs_start
        segments.append((segment_index, segment_events))
    return segments


def _write_aedat4_events(path: Path, events: np.ndarray):
    import dv_processing as dv

    # Some recordings arrive with small local timestamp inversions inside the
    # sliced window. The writer expects non-decreasing timestamps, so we sort
    # defensively before pushing events into the EventStore.
    if events.shape[0] > 1:
        order = np.argsort(events[:, 2], kind="stable")
        events = events[order]

    config = dv.io.MonoCameraWriter.EventOnlyConfig("EHWGesture_6s", (SENSOR_WIDTH, SENSOR_HEIGHT))
    writer = dv.io.MonoCameraWriter(str(path), config)
    store = dv.EventStore()
    for x, y, t, p in events:
        store.push_back(int(t), int(x), int(y), bool(p))
    writer.writeEvents(store)


def process_one_recording(source_path: Path, sample_id: str, aedat_output_root: Path, pckl_output_root: Path, overwrite: bool):
    subject, hand, code = sample_id.split("_", 2)
    label = _label_from_code(code)
    gesture_dir = _gesture_dir_from_code(code)
    clips_dir = aedat_output_root / subject / f"{subject}_{hand}" / gesture_dir
    pckl_dir = pckl_output_root
    clips_dir.mkdir(parents=True, exist_ok=True)
    pckl_dir.mkdir(parents=True, exist_ok=True)

    events = _read_all_events_aedat4(source_path)
    segments = _segment_events(events)

    manifest_rows = []
    written_segments = 0
    for segment_index, segment_events in segments:
        segment_id = f"{sample_id}_seg{segment_index:02d}"
        clip_path = clips_dir / f"{segment_id}.aedat4"
        pckl_path = pckl_dir / f"{segment_id}_label{label:02d}.pckl"

        if overwrite or not clip_path.exists():
            _write_aedat4_events(clip_path, segment_events)

        if overwrite or not pckl_path.exists():
            pickle.dump((segment_events, label), pckl_path.open("wb"))

        manifest_rows.append(
            {
                "source_sample_id": sample_id,
                "segment_id": segment_id,
                "segment_index": segment_index,
                "label": label,
                "source_path": str(source_path),
                "clip_aedat4": str(clip_path),
                "clip_pckl": str(pckl_path),
                "num_events": int(segment_events.shape[0]),
                "duration_us": 6_000_000,
            }
        )
        written_segments += 1

    source_summary_row = {
        "source_sample_id": sample_id,
        "source_path": str(source_path),
        "label": label,
        "status": "ok",
        "segments_written": written_segments,
        "error": "",
    }
    return manifest_rows, source_summary_row


def _build_segmented_dataset(
    sample_paths,
    sample_ids,
    aedat_output_root: Path,
    pckl_output_root: Path,
    overwrite: bool,
    split_name: str,
):
    clips_dir = aedat_output_root
    pckl_dir = pckl_output_root
    clips_dir.mkdir(parents=True, exist_ok=True)
    pckl_dir.mkdir(parents=True, exist_ok=True)

    manifest_rows = []
    source_summary_rows = []
    failed = []

    present_ids = []
    for sample_id in sample_ids:
        code = sample_id.split("_", 2)[-1]
        if code in ALLOWED_CODES and sample_id in sample_paths:
            present_ids.append(sample_id)

    print(f"Selected source recordings: {len(present_ids)}")

    for sample_id in tqdm(present_ids):
        code = sample_id.split("_", 2)[-1]
        label = _label_from_code(code)
        source_path = sample_paths[sample_id]

        try:
            recording_manifest_rows, source_summary_row = process_one_recording(
                source_path=source_path,
                sample_id=sample_id,
                aedat_output_root=clips_dir,
                pckl_output_root=pckl_dir,
                overwrite=overwrite,
            )
        except Exception as exc:
            failed.append((sample_id, str(source_path), str(exc)))
            source_summary_rows.append(
                {
                    "source_sample_id": sample_id,
                    "source_path": str(source_path),
                    "label": _label_from_code(code),
                    "status": "failed",
                    "segments_written": 0,
                    "error": str(exc),
                }
            )
            continue

        manifest_rows.extend(recording_manifest_rows)
        source_summary_rows.append(source_summary_row)

    manifest_path = aedat_output_root.parent / f"segments_manifest_{split_name}.csv"
    with manifest_path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "source_sample_id",
                "segment_id",
                "segment_index",
                "label",
                "source_path",
                "clip_aedat4",
                "clip_pckl",
                "num_events",
                "duration_us",
            ],
        )
        writer.writeheader()
        writer.writerows(manifest_rows)

    source_manifest_path = aedat_output_root.parent / f"source_recordings_manifest_{split_name}.csv"
    with source_manifest_path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "source_sample_id",
                "source_path",
                "label",
                "status",
                "segments_written",
                "error",
            ],
        )
        writer.writeheader()
        writer.writerows(source_summary_rows)

    print(f"Wrote manifest: {manifest_path}")
    print(f"Wrote source summary: {source_manifest_path}")
    print(f"Wrote segmented .aedat4 clips under: {clips_dir}")
    print(f"Wrote preprocessed .pckl files under: {pckl_dir}")

    if failed:
        print(f"[warn] {len(failed)} recordings failed:")
        for sample_id, path, err in failed[:20]:
            print(f"  failed: {sample_id} | {path} | {err}")
        if len(failed) > 20:
            print(f"  ... and {len(failed) - 20} more")


def main():
    args = parse_args()
    dataevent_root = args.dataevent_root
    trials_root = args.trials_root or dataevent_root.parent
    aedat_output_root = args.aedat_output_root
    pckl_output_root = args.pckl_output_root

    if args.single_file is not None:
        source_path = args.single_file
        sample_id = _canonical_sample_id(source_path)
        manifest_rows, source_summary_row = process_one_recording(
            source_path=source_path,
            sample_id=sample_id,
            aedat_output_root=aedat_output_root,
            pckl_output_root=pckl_output_root,
            overwrite=args.overwrite,
        )
        print(f"Processed {sample_id}")
        print(f"segments_written={source_summary_row['segments_written']}")
        print(f"first_segment={manifest_rows[0]['segment_id']}")
        return

    if not dataevent_root.exists():
        raise RuntimeError(f"Missing DataEvent root: {dataevent_root}")

    sample_paths = _scan_dataevent_paths(dataevent_root)
    if args.subjects is not None:
        split_ids = _sample_ids_for_subjects(sample_paths, sorted(set(args.subjects)))
    else:
        split_ids = _load_split_ids(trials_root, args.split)
        if split_ids is None:
            fallback_subjects = _default_subjects_for_split(args.split)
            split_ids = _sample_ids_for_subjects(sample_paths, fallback_subjects)
            print(
                f"[info] trials_to_{args.split}.txt not found; using built-in "
                f"{args.split} subjects {', '.join(fallback_subjects)}."
            )

    print(f"DataEvent root: {dataevent_root}")
    print(f"Trials root: {trials_root}")
    print(f"AEDAT output root: {aedat_output_root}")
    print(f"PCKL output root: {pckl_output_root}")
    print(f"Indexed .aedat4 recordings: {len(sample_paths)}")
    print(f"Requested split ids: {len(split_ids)}")

    _build_segmented_dataset(
        sample_paths=sample_paths,
        sample_ids=split_ids,
        aedat_output_root=aedat_output_root,
        pckl_output_root=pckl_output_root,
        overwrite=args.overwrite,
        split_name=args.split,
    )


if __name__ == "__main__":
    main()
