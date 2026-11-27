#!/usr/bin/env python3
"""Read-only B.1 timing diagnosis; does not invent an event/RGB clock anchor.
Run from the repository root using the existing ev_down_grid/.venv Python.
The source directory contains only three members extracted from local X01.zip.
"""
from pathlib import Path
import os
import hashlib
import json
import numpy as np
import pandas as pd
import cv2
import dv_processing as dv

ROOT = Path(os.environ.get("BENCHMARK_OUTPUT_ROOT", "/tmp/benchmark_outputs")) / "event_bridge" / 'synchronized_b1'
REPO = Path(os.environ.get("BENCHMARK_EXTERNAL_ROOT", "/tmp/benchmark_external"))
AEDAT = Path(os.environ.get('EHW_AEDAT_SOURCE', '/tmp/benchmark_data/EHWGesture/DataEvent/X01/X01_RIGHT/FT/dvSave_FTS1.aedat4'))
SOURCE_PNG = REPO / 'dissertacao_MCD_2025/images/ExperimentalSetup/EventBridge/PipelineA/pipeline_a_event_grid_sequence.png'
EXTRAS = REPO / 'dev/benchmark/event_bridge/extras/X01_RIGHT_FTS1'

def sha256(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()

r = dv.io.MonoCameraRecording(str(AEDAT))
triggers = []
while True:
    b = r.getNextTriggerBatch()
    if b is None:
        break
    triggers.extend((t.timestamp, int(t.type)) for t in b)
a = np.array(triggers, dtype=np.int64)
np.save(ROOT / 'trigger_packets.npy', a)
t = a[a[:, 1] == 1, 0]
s = pd.read_csv(ROOT / 'source/FTS1_sync_frames.csv')
cap = cv2.VideoCapture(str(ROOT / 'source/master_FTS1.mp4'))
frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
cap.release()
assert frame_count == len(s)

fits = []
# Demonstrate ambiguity, not choose a fit by sub-microsecond rounding noise.
for k in range(2, len(s) - len(t) + 1):
    row = {'candidate_first_rgb_frame_index_zero_based': k}
    for col in ('Master_color', 'Master_depth'):
        x = (t - t[0]).astype(float)
        y = s[col].values[k:k + len(t)].astype(float)
        A = np.column_stack([x, np.ones_like(x)])
        slope, intercept = np.linalg.lstsq(A, y, rcond=None)[0]
        error = y - A @ [slope, intercept]
        row[col] = {'slope': slope, 'intercept_at_first_event_trigger_us': intercept,
                    'rms_residual_us': float(np.sqrt(np.mean(error ** 2))),
                    'max_absolute_residual_us': float(np.max(np.abs(error)))}
    fits.append(row)

im = cv2.imread(str(SOURCE_PNG))
blocks = [im[(i // 2) * 582:(i // 2) * 582 + 570,
             (i % 2) * 1980:(i % 2) * 1980 + 1968] for i in range(10)]
source_matches = []
for path in sorted(EXTRAS.glob('triple_event_grid_*.mp4')):
    c = cv2.VideoCapture(str(path))
    fps = c.get(cv2.CAP_PROP_FPS)
    best = [(float('inf'), None, None) for _ in blocks]
    n = 0
    while True:
        ok, f = c.read()
        if not ok:
            break
        for i, b in enumerate(blocks):
            if f.shape == b.shape:
                err = float(np.mean(np.abs(f[::8, ::8].astype(float) - b[::8, ::8])))
                if err < best[i][0]:
                    best[i] = (err, n, f.copy())
        n += 1
    c.release()
    source_matches.append({'video': str(path.relative_to(REPO)), 'fps': fps,
        'frame_count': n, 'matches': [
            {'old_figure_instant': i + 1, 'source_frame_index': idx,
             'mean_absolute_rgb_error_0_255': float(np.mean(np.abs(f.astype(float) - blocks[i])))}
            for i, (_, idx, f) in enumerate(best)]})

report = {
    'status': 'metadata_clock_anchor_not_unique',
    'sample_id': 'X01_RIGHT_FTS1',
    'source_image_sha256': sha256(SOURCE_PNG),
    'source_matches': source_matches,
    'event_recording_time_range_us': list(r.getTimeRange()),
    'event_source_1_trigger_count': len(t),
    'event_first_trigger_us': int(t[0]), 'event_last_trigger_us': int(t[-1]),
    'event_trigger_interval_us_min_max': [int(np.diff(t).min()), int(np.diff(t).max())],
    'master_rgb_frame_count': frame_count,
    'sync_csv_rows': len(s),
    'master_color_gap_after_indices': np.where(np.diff(s.Master_color) > 40000)[0].tolist(),
    'candidate_clock_fits_not_validated_mappings': fits,
    'finding': 'At least 12 contiguous index associations fit the regular trigger train. '
               'A low timing residual cannot select the correct association. '
               'No frame/trigger anchor is encoded in these files.',
    'required_to_unblock': 'A verified pair (AEDAT4 source-1 trigger index or timestamp, '
                          'master RGB frame index or capture timestamp), or acquisition metadata '
                          'that uniquely establishes that pair.',
    'local_checkpoint': Path(os.environ['E2VID_CHECKPOINT']).name,
    'old_synthetic_h5_streams_available': False,
    'diagnostic_writes_document': False,
    'source_files': {str(p.relative_to(REPO)): sha256(p) for p in
                     [AEDAT, ROOT / 'source/FTS1_sync_frames.csv',
                      ROOT / 'source/master_FTS1.mp4', ROOT / 'source/X01_R_lags.csv']},
}
(ROOT / 'temporal_anchor_diagnostic.json').write_text(json.dumps(report, indent=2) + '\n')
print(json.dumps({k: report[k] for k in ['status', 'sample_id', 'event_source_1_trigger_count',
       'master_rgb_frame_count', 'required_to_unblock']}, indent=2))
