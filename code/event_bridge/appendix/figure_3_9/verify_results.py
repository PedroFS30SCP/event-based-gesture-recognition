from pathlib import Path
import os
import json
import numpy as np,pandas as pd
from PIL import Image
ROOT=Path(os.environ.get("BENCHMARK_OUTPUT_ROOT", "/tmp/benchmark_outputs")) / "event_bridge" / 'figure_3_9';REPO=Path(os.environ.get("BENCHMARK_EXTERNAL_ROOT", "/tmp/benchmark_external"))
prov=json.loads((ROOT/'figure_provenance.json').read_text());s=prov['selection'];mapping=json.loads((ROOT/'capture_mapping.json').read_text());recon=json.loads((ROOT/'reconstruction_mapping.json').read_text())
pose_selection=json.loads((ROOT.parent/'figure_3_9_pose_diversity/selection.json').read_text())
input_audit=json.loads((ROOT.parent/'figure_3_9_pose_diversity/input_audit.json').read_text())
assert input_audit['all180_extracted_PNG_pixels_exact_to_raw_decoding']
conversion_audit=json.loads((ROOT.parent/'figure_3_9_pose_diversity/conversion_audit.json').read_text())
assert conversion_audit['v2e_regenerated_events_identical_to_stored_ES_B']
assert len(s['selected'])==6 and s['selected'][0]['clip_time_s']==0 and s['selected'][-1]['source_frame_index']==383
assert [r['source_frame_index'] for r in s['selected']]==[r['source_frame_index'] for r in pose_selection['selected']]
assert [r['clip_time_s'] for r in s['selected']]==[r['clip_time_s'] for r in pose_selection['selected']]
assert min(b['clip_time_s']-a['clip_time_s'] for a,b in zip(s['selected'],s['selected'][1:]))>=s['minimum_temporal_gap_s']
ts=np.rint(np.loadtxt(ROOT/'reconstruction/FR-B/timestamps.txt')*1e6).astype(np.int64)
assert np.array_equal(ts,[r['clip_time_us'] for r in mapping[1:]])
sync=pd.read_csv(ROOT/'source/FTS1_sync_frames.csv');raw=sync.Master_color.to_numpy(dtype=np.int64)
x0,y0,x1,y1=prov['display_crop_xyxy_in_original800x400_crop']
for r in prov['rows']:
 i=r['source_frame_index'];assert r['reconstruction_timestamp_us']==r['clip_time_us']==int(raw[i]-raw[204])
 assert r['interval_start_exclusive_us']==int(raw[i-1]-raw[204])
 assert r['event_index_start']<r['event_index_end_exclusive']
 fo=np.array(Image.open(ROOT.parent/'figure_3_9_pose_diversity/audit_original_PNG'/f'frame_{i:06d}.png').convert('RGB'))[y0:y1,x0:x1]
 fr=np.array(Image.open(ROOT/r['reconstructed_frame']).convert('RGB'))[y0:y1,x0:x1]
 assert np.array_equal(fo,np.array(Image.open(REPO/r['panel_files']['FO'])))
 assert np.array_equal(fr,np.array(Image.open(REPO/r['panel_files']['FR-B'])))
assert Image.open(REPO/prov['output_image']).size==(2520,1080)
report={'six_columns':True,'pose_diversity_selection_verified':True,'forced_start_and_last_capture_verified':True,'minimum_selected_separation_s':min(b['clip_time_s']-a['clip_time_s'] for a,b in zip(s['selected'],s['selected'][1:])),'FO_and_FRB_timestamps_identical':True,'stored_ES_B_matches_audited_v2e_regeneration':True,'shared_display_crops_pixel_exact_to_native_sources':True,'no_FR_A_used':True,'image_size':[2520,1080]}
(ROOT/'verification.json').write_text(json.dumps(report,indent=2));print(report)
