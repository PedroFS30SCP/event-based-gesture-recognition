# Created by me on 2026-02-20

# Goal is to convert AEDAT recordings to E2VID text format, which is a simple 
# space-separated format with a header line for resolution and then lines of 
# timestamp, x, y, polarity. The script should handle both AEDAT 3.1 and 4.0 formats, 
# and be robust to different dv-processing versions. It should also allow specifying 
# the time unit of the input timestamps or auto-detect it based on magnitude.

#!/usr/bin/env python3

import argparse
import os
import shutil
import tempfile
import sys

import numpy as np
import struct


def _auto_time_scale(max_t):
    """
    Heuristic conversion to seconds based on magnitude.
    - ns if > 1e12
    - us if > 1e6
    - else already seconds
    """
    if max_t > 1e12:
        return 1e-9
    if max_t > 1e6:
        return 1e-6
    return 1.0


def _eventstore_to_numpy(events):
    if events is None:
        return None

    if isinstance(events, np.ndarray):
        return events

    for attr in ("numpy", "to_numpy"):
        if hasattr(events, attr):
            return getattr(events, attr)()

    # Fallback for EventStore-like objects with x/y/t/p arrays
    if all(hasattr(events, k) for k in ("x", "y", "t", "p")):
        x = np.asarray(events.x)
        y = np.asarray(events.y)
        t = np.asarray(events.t)
        p = np.asarray(events.p)
        if not (len(x) == len(y) == len(t) == len(p)):
            raise RuntimeError("Event fields have inconsistent lengths")
        return np.core.records.fromarrays([t, x, y, p], names="t,x,y,p")

    raise RuntimeError("Unsupported event container from dv-processing")


def _is_aedat4(path):
    try:
        with open(path, "rb") as f:
            header = f.read(64)
        return b"AER-DAT4.0" in header
    except Exception:
        return False


def _read_all_events_dv(path):
    try:
        import dv_processing as dv
    except Exception as exc:
        raise RuntimeError("dv-processing is not installed. Run: pip install dv-processing") from exc

    # Some dv-processing builds enforce .aedat4 extension.
    original_path = path
    temp_dir = None
    if not path.endswith(".aedat4"):
        temp_dir = tempfile.mkdtemp(prefix="aedat4_")
        temp_path = os.path.join(temp_dir, os.path.basename(path) + ".aedat4")
        shutil.copy2(path, temp_path)
        path = temp_path

    # Try common access patterns across dv-processing versions.
    events_list = []

    # Newer API: AedatFile
    if hasattr(dv.io, "AedatFile"):
        reader = dv.io.AedatFile(path)

        # 1) Direct getEvents/readEvents
        for method_name in ("getEvents", "readEvents"):
            if hasattr(reader, method_name):
                ev = getattr(reader, method_name)()
                if ev is not None:
                    events_list.append(ev)
                break

        # 2) Stream access via ["events"]
        if not events_list and hasattr(reader, "__getitem__"):
            try:
                stream = reader["events"]
                # Common stream readers: read(), readEvents(), getNextEventBatch()
                for stream_method in ("read", "readEvents", "getNextEventBatch"):
                    if hasattr(stream, stream_method):
                        while True:
                            batch = getattr(stream, stream_method)()
                            if batch is None or (hasattr(batch, "isEmpty") and batch.isEmpty()):
                                break
                            events_list.append(batch)
                        break
            except Exception:
                pass

        # 3) Iterable reader yielding event batches
        if not events_list and hasattr(reader, "__iter__"):
            for batch in reader:
                if batch is None:
                    continue
                events_list.append(batch)

    # Older API: MonoCameraRecording
    if not events_list and hasattr(dv.io, "MonoCameraRecording"):
        reader = dv.io.MonoCameraRecording(path)
        if hasattr(reader, "isEventStreamAvailable") and not reader.isEventStreamAvailable():
            raise RuntimeError("No event stream available in AEDAT file")

        if hasattr(reader, "getNextEventBatch"):
            while True:
                batch = reader.getNextEventBatch()
                if batch is None or (hasattr(batch, "isEmpty") and batch.isEmpty()):
                    break
                events_list.append(batch)

    if not events_list:
        if temp_dir:
            shutil.rmtree(temp_dir, ignore_errors=True)
        raise RuntimeError("No events could be read from the AEDAT file")

    arrays = []
    for ev in events_list:
        arr = _eventstore_to_numpy(ev)
        if arr is None or len(arr) == 0:
            continue
        arrays.append(arr)

    if not arrays:
        if temp_dir:
            shutil.rmtree(temp_dir, ignore_errors=True)
        raise RuntimeError("Event stream is empty")

    events = np.concatenate(arrays)
    if temp_dir:
        shutil.rmtree(temp_dir, ignore_errors=True)
    return events


def _read_all_events_aedat31(path):
    """
    Minimal AEDAT 3.1 parser for DVS polarity events, based on dataset README.
    Format: [header][events] blocks, each header is 28 bytes:
      uint16 eventType
      uint16 eventSource
      uint32 eventSize
      uint32 eventTSOffset
      uint32 eventTSOverflow
      uint32 eventCapacity
      uint32 eventNumber
      uint32 eventValid
    Each event: uint32 data, uint32 timestamp
    """
    events_list = []
    with open(path, "rb") as f:
        # Skip ASCII header if present
        start = f.read(12)
        f.seek(0)
        if start.startswith(b"#!AER-DAT"):
            while True:
                line = f.readline()
                if not line:
                    break
                if line.strip() == b"#!END-HEADER":
                    break

        header_struct = struct.Struct("<HHIIIIII")
        while True:
            header_bytes = f.read(header_struct.size)
            if len(header_bytes) != header_struct.size:
                break
            event_type, event_source, event_size, ts_offset, ts_overflow, event_capacity, event_number, event_valid = (
                header_struct.unpack(header_bytes)
            )

            if event_number == 0 or event_size == 0:
                # Skip empty block
                continue

            data_bytes = f.read(event_size * event_number)
            if len(data_bytes) != event_size * event_number:
                break

            # Parse DVS polarity events: data uint32, timestamp uint32
            dtype = np.dtype(
                {"names": ["data", "t"], "formats": ["<u4", "<u4"], "offsets": [0, 4], "itemsize": event_size}
            )
            arr = np.frombuffer(data_bytes, dtype=dtype)
            if arr.size == 0:
                continue

            data = arr["data"]
            t = arr["t"].astype(np.float64)
            x = ((data >> 17) & 0x1FFF).astype(np.int64)
            y = ((data >> 2) & 0x1FFF).astype(np.int64)
            p = ((data >> 1) & 0x1).astype(np.uint8)

            events_list.append(np.core.records.fromarrays([t, x, y, p], names="t,x,y,p"))

    if not events_list:
        raise RuntimeError("No events could be read from the AEDAT file")

    return np.concatenate(events_list)


def _read_all_events(path):
    if _is_aedat4(path):
        return _read_all_events_dv(path)
    return _read_all_events_aedat31(path)


def _normalize_events(events, time_unit):
    # Expect structured array with fields or a plain Nx4 array
    if events.dtype.names is not None:
        t = events["t"].astype(np.float64)
        x = events["x"].astype(np.int64)
        y = events["y"].astype(np.int64)
        p = events["p"]
    else:
        if events.shape[1] < 4:
            raise RuntimeError("Event array must have at least 4 columns: t, x, y, p")
        t = events[:, 0].astype(np.float64)
        x = events[:, 1].astype(np.int64)
        y = events[:, 2].astype(np.int64)
        p = events[:, 3]

    if time_unit == "auto":
        scale = _auto_time_scale(float(np.max(t)))
    elif time_unit == "s":
        scale = 1.0
    elif time_unit == "ms":
        scale = 1e-3
    elif time_unit == "us":
        scale = 1e-6
    elif time_unit == "ns":
        scale = 1e-9
    else:
        raise RuntimeError("Unknown time unit")

    t = t * scale

    # polarity to 0/1
    p = np.asarray(p)
    if p.dtype == np.bool_:
        p01 = p.astype(np.uint8)
    else:
        # handle -1/+1 or 0/1
        p01 = (p > 0).astype(np.uint8)

    return t, x, y, p01


def main():
    parser = argparse.ArgumentParser(description="Convert AEDAT event recordings to E2VID text format")
    parser.add_argument(
        "--input", required=True,
        help="Path to the external AEDAT recording.",
    )
    parser.add_argument(
        "--output", required=True,
        help="External path for the E2VID text stream.",
    )
    parser.add_argument(
        "--sensor-width", type=int, default=128,
        help="Sensor width recorded in the E2VID text header (default: 128 for DVS128).",
    )
    parser.add_argument(
        "--sensor-height", type=int, default=128,
        help="Sensor height recorded in the E2VID text header (default: 128 for DVS128).",
    )
    parser.add_argument(
        "--time_unit",
        default="auto",
        choices=["auto", "s", "ms", "us", "ns"],
        help="Time unit of AEDAT timestamps (auto/s/ms/us/ns). Auto uses a magnitude heuristic.",
    )
    args = parser.parse_args()

    if not os.path.isfile(args.input):
        print(f"Input file not found: {args.input}", file=sys.stderr)
        return 1

    try:
        events = _read_all_events(args.input)
    except Exception as exc:
        print(f"Failed to read events: {exc}", file=sys.stderr)
        return 1

    try:
        t, x, y, p = _normalize_events(events, args.time_unit)
    except Exception as exc:
        print(f"Failed to normalize events: {exc}", file=sys.stderr)
        return 1

    if t.size == 0:
        print("Event stream is empty", file=sys.stderr)
        return 1

    # Sort by timestamp if needed
    if not np.all(t[:-1] <= t[1:]):
        order = np.argsort(t, kind="mergesort")
        t = t[order]
        x = x[order]
        y = y[order]
        p = p[order]

    if args.sensor_width <= 0 or args.sensor_height <= 0:
        print("Sensor dimensions must be positive", file=sys.stderr)
        return 2
    if np.any(x < 0) or np.any(x >= args.sensor_width) or np.any(y < 0) or np.any(y >= args.sensor_height):
        print(
            "Event coordinates exceed the declared sensor dimensions {}x{}".format(
                args.sensor_width, args.sensor_height
            ),
            file=sys.stderr,
        )
        return 2

    # Write output
    try:
        with open(args.output, "w") as f:
            f.write("{} {}\n".format(args.sensor_width, args.sensor_height))
            data = np.column_stack((t, x, y, p))
            np.savetxt(f, data, fmt=["%.12f", "%d", "%d", "%d"], delimiter=" ")
    except Exception as exc:
        print(f"Failed to write output: {exc}", file=sys.stderr)
        return 1

    print(f"Wrote {t.size} events to {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
