import argparse
import csv
import os
import pickle
import re
import shutil
import tempfile
from pathlib import Path

import yaml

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
    f"{gesture}{speed}{take}"
    for gesture in ("FT", "OC", "PS")
    for speed in ("N", "S", "F")
    for take in (1, 2)
} | {f"{gesture}{take}" for gesture in ("NOSE", "TR") for take in (1, 2)}

SENSOR_WIDTH = 320
SENSOR_HEIGHT = 240
PACKAGE_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SPLIT_CONFIG = PACKAGE_ROOT / "configs" / "ehwgesture_subject_split.yaml"


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Build six-second EHWGesture clips for every recorded speed condition "
            "using fixed windows: 1-7 s, 7-13 s, and 13-19 s."
        )
    )
    parser.add_argument("--dataevent-root", type=Path, required=True,
                        help="External root containing raw EHWGesture DataEvent recordings.")
    parser.add_argument("--aedat-output-root", type=Path, required=True,
                        help="External root for split-organized six-second AEDAT4 clips.")
    parser.add_argument("--pckl-output-root", type=Path, required=True,
                        help="External root for EvT-OG pickle samples, organized by split.")
    parser.add_argument("--split", choices=("all", "train", "val", "test"), default="all",
                        help="Build all subject splits, or only one split.")
    parser.add_argument("--split-config", type=Path, default=DEFAULT_SPLIT_CONFIG,
                        help="Subject assignment YAML; defaults to the packaged protocol.")
    parser.add_argument("--speed-conditions", choices=("all", "normal"), default="all",
                        help="Use all recorded speeds or the normal-speed baseline subset.")
    parser.add_argument("--subjects", nargs="+", default=None,
                        help="Optional subject override. Use with a single split only.")
    parser.add_argument("--single-file", type=Path, default=None,
                        help="Process one recording for inspection; requires a single split.")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print selected recordings and expected counts without writing files.")
    parser.add_argument("--skip-count-check", action="store_true",
                        help="Allow a dataset edition with counts different from the dissertation.")
    args = parser.parse_args()
    if args.split == "all" and (args.subjects is not None or args.single_file is not None):
        parser.error("--subjects and --single-file require one split")
    if args.single_file is not None and not args.single_file.is_file():
        parser.error(f"recording does not exist: {args.single_file}")
    return args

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



def _default_subjects_for_split(split: str, split_config):
    key = "validation" if split == "val" else split
    return sorted(split_config["splits"][key])


def _sample_ids_for_subjects(sample_paths, subjects, speed_conditions="all"):
    sample_ids = []
    subject_set = set(subjects)
    for sample_id in sorted(sample_paths):
        subject = sample_id.split("_", 1)[0]
        code = sample_id.split("_", 2)[-1]
        normal_code = code.startswith(("FTN", "OCN", "PSN", "NOSE", "TR"))
        if subject in subject_set and code in ALLOWED_CODES and (
            speed_conditions == "all" or normal_code
        ):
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

    return len(manifest_rows), len(failed)


def main():
    args = parse_args()
    if not args.dataevent_root.is_dir():
        raise RuntimeError(f"DataEvent root does not exist: {args.dataevent_root}")

    with args.split_config.open("r", encoding="utf-8") as handle:
        split_config = yaml.safe_load(handle)
    sample_paths = _scan_dataevent_paths(args.dataevent_root)
    if not sample_paths:
        raise RuntimeError(f"No AEDAT4 recordings found under {args.dataevent_root}")

    if args.single_file is not None:
        sample_id = _canonical_sample_id(args.single_file)
        manifest_rows, summary = process_one_recording(
            source_path=args.single_file,
            sample_id=sample_id,
            aedat_output_root=args.aedat_output_root / args.split,
            pckl_output_root=args.pckl_output_root / args.split,
            overwrite=args.overwrite,
        )
        print(f"Processed {sample_id}: {summary['segments_written']} windows")
        return

    split_names = ("train", "val", "test") if args.split == "all" else (args.split,)
    expected_counts = {"train": 2112, "val": 507, "test": 660}
    count_errors = []
    normal_total = 0
    print(f"Indexed source recordings: {len(sample_paths)}")
    print(f"Input root: {args.dataevent_root}")

    for split_name in split_names:
        subjects = (
            sorted(set(args.subjects))
            if args.subjects is not None
            else _default_subjects_for_split(split_name, split_config)
        )
        sample_ids = _sample_ids_for_subjects(
            sample_paths, subjects, speed_conditions=args.speed_conditions
        )
        expected = expected_counts[split_name] if args.speed_conditions == "all" else None
        print(
            f"{split_name}: {len(subjects)} subjects, {len(sample_ids)} source "
            f"recordings, expected {expected if expected is not None else 'part of 1,488'} six-second samples."
        )
        if args.dry_run:
            continue

        samples_written, recordings_failed = _build_segmented_dataset(
            sample_paths=sample_paths,
            sample_ids=sample_ids,
            aedat_output_root=args.aedat_output_root / split_name,
            pckl_output_root=args.pckl_output_root / split_name,
            overwrite=args.overwrite,
            split_name=split_name,
        )
        print(
            f"{split_name}: wrote {samples_written} samples; "
            f"{recordings_failed} source recordings failed."
        )
        if args.speed_conditions == "all" and not args.skip_count_check and samples_written != expected:
            count_errors.append(
                f"{split_name}: expected {expected}, generated {samples_written}"
            )
        normal_total += samples_written
        if recordings_failed:
            count_errors.append(
                f"{split_name}: {recordings_failed} source recordings could not be processed"
            )

    if args.dry_run:
        return
    if args.split == "all" and args.speed_conditions == "normal" and not args.skip_count_check and normal_total != 1488:
        count_errors.append("normal-speed 6-second samples: expected 1488, generated {}".format(normal_total))
    if count_errors:
        raise SystemExit("Dataset count verification failed: " + "; ".join(count_errors))
    print("All split sample counts match the dissertation.")
if __name__ == "__main__":
    main()
