#!/usr/bin/env python3
from pathlib import Path
import os
import json
import cv2,numpy as np,h5py,pandas as pd
from PIL import Image
ROOT=Path(os.environ.get("BENCHMARK_OUTPUT_ROOT", "/tmp/benchmark_outputs")) / "event_bridge" / 'synchronized_b2_grayscale';REPO=Path(os.environ.get("BENCHMARK_EXTERNAL_ROOT", "/tmp/benchmark_external"));B1=ROOT.parent/'synchronized_b1'
prov=json.loads((ROOT/'figure_provenance.json').read_text())
original=np.load(B1/'original_events.npy');origin=int(original['timestamp'][0]);eo_times=original['timestamp']-origin
with h5py.File(ROOT/'ES-B-800x400.h5') as h:esb=h['events'][:]
frames=json.loads((B1/'ES-B_frame_mapping.json').read_text());sync=pd.read_csv(B1/'source/FTS1_sync_frames.csv')
capture=np.rint((sync.Master_color.to_numpy()-sync.Master_color.iloc[0])-960000).astype(np.int64)
assert np.all(np.diff(esb[:,0])>=0)
cap=cv2.VideoCapture(str(B1/'source/master_FTS1.mp4'))
for r in prov['rows']:
 i=r['source_frame_index'];t=int(capture[i]);assert t==r['b2_capture_us']
 cap.set(cv2.CAP_PROP_POS_FRAMES,i);ok,rgb=cap.read();assert ok
 assert np.array_equal(rgb[200:600,400:1200,::-1],np.array(Image.open(REPO/r['panel_files']['FO'])))
 for name,et in [('FR-A',eo_times),('FR-B',esb[:,0])]:
  m=r[name];lo=m['interval_start_exclusive_us'];hi=m['interval_end_inclusive_us']
  assert hi==m['output_timestamp_us']==t
  assert lo==int(capture[i-1])
  assert int(np.searchsorted(et,lo,side='right'))==m['event_index_start']
  assert int(np.searchsorted(et,hi,side='right'))==m['event_index_end_exclusive']
  assert m['event_count']>0
  native=np.array(Image.open(ROOT/m['reconstructed_frame']).convert('RGB'))
  assert np.array_equal(native,np.array(Image.open(REPO/r['panel_files'][name])))
for name in ['FR-A','FR-B']:
 ts=np.rint(np.loadtxt(ROOT/'reconstruction'/name/'timestamps.txt')*1e6).astype(np.int64)
 expected=np.array([round(m['event_relative_time_s']*1e6) for m in frames[1:]],dtype=np.int64)
 assert np.array_equal(ts,expected)
assert len(prov['rows'])==6
im=Image.open(REPO/prov['output_image']);assert im.size==(2520,3379)
old=Path('/private/tmp/b2-before-grayscale-correction.tex').read_text();new=(REPO/'dissertacao_MCD_2025/maintext.tex').read_text()
def b1block(s):
 end=s.index(r'\label{fig:appendix_pipeline_a_event_grid}');start=s.rfind(r'\begin{figure}',0,end);return s[start:s.index(r'\end{figure}',end)+12]
assert b1block(old)==b1block(new)
report={'six_rows':True,'exact_original_RGB_crop_pixels':True,'native_E2VID_panels_unmodified':True,'both_E2VID_timestamp_logs_equal_original_capture_timestamps_on_estimated_clock':True,'event_slice_indices_verified_against_original_streams':True,'B1_LaTex_figure_unchanged':True,'image_size':im.size,'maximum_capture_sampling_distance_from_B1_centre_us':prov['maximum_distance_from_B1_centres_us']}
(ROOT/'verification.json').write_text(json.dumps(report,indent=2)+'\n');print(report)
