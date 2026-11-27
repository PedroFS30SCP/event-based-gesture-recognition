#!/usr/bin/env python3
"""Six timestamp-corresponding RGB / EO reconstruction / ES-B reconstruction rows."""
from pathlib import Path
import hashlib,json
import cv2,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties,findfont
from PIL import Image
import os
OUTPUT_ROOT=Path(os.environ.get('BENCHMARK_OUTPUT_ROOT', '/tmp/benchmark_outputs'))
ROOT=OUTPUT_ROOT/'event_bridge'/'synchronized_b2_grayscale'
REPO=OUTPUT_ROOT
B1=ROOT.parent/'synchronized_b1'
OUT=OUTPUT_ROOT/'figures'/'EventBridge'/'PipelineB'
ASSET=OUT/'pipeline_b_video_grid_six_grayscale_aligned.png'
OUT.mkdir(parents=True,exist_ok=True)
PANELS=ROOT/'panels';PANELS.mkdir(parents=True,exist_ok=True)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
selected=json.loads((ROOT.parent/'synchronized_b2/selected_capture_times.json').read_text())
mappings={k:{r['mapping_index']:r for r in json.loads((ROOT/(k+'_reconstruction_mapping.json')).read_text())} for k in ['FR-A','FR-B']}
cap=cv2.VideoCapture(str(B1/'source/master_FTS1.mp4'));images=[];records=[]
for row in selected:
 ma=mappings['FR-A'][row['mapping_index']];mb=mappings['FR-B'][row['mapping_index']]
 for m in [ma,mb]:
  assert m['source_rgb_frame_index']==row['source_frame_index']
  assert m['interval_start_exclusive_us']==row['interval_start_us']
  assert m['output_timestamp_us']==row['b2_capture_us']
 cap.set(cv2.CAP_PROP_POS_FRAMES,row['source_frame_index']);ok,fo=cap.read();assert ok
 fo=fo[200:600,400:1200,::-1].copy()
 fra=np.array(Image.open(ROOT/ma['reconstructed_frame']).convert('RGB'))
 frb=np.array(Image.open(ROOT/mb['reconstructed_frame']).convert('RGB'))
 assert fo.shape==frb.shape==(400,800,3) and fra.shape==(240,320,3)
 names={}
 for key,im in zip(['FO','FR-A','FR-B'],[fo,fra,frb]):
  p=PANELS/f"row_{row['row']:02d}_{key}.png";Image.fromarray(im).save(p);names[key]=str(p.relative_to(REPO))
 images.append([fo,fra,frb]);records.append({**row,'FR-A':ma,'FR-B':mb,'panel_files':names})
cap.release()
font=FontProperties(fname=findfont('cmr10'),size=11)
fig=plt.figure(figsize=(6.30,8.45),facecolor='white')
left=.070;right=.930;gap=.025;w=(right-left-2*gap)/3
h=w*(6.30/8.45)*.75;top=.946;vgap=.006
heads=['Original PNG frames\n(FO)','Reconstructed frames\n(FR-A)','Reconstructed frames\n(FR-B)']
for col,label in enumerate(heads):fig.text(left+col*(w+gap)+w/2,.991,label,ha='center',va='top',fontproperties=font,linespacing=1.2)
for row in range(6):
 for col in range(3):
  im=images[row][col];ih,iw=im.shape[:2]
  actual_h=w*(6.30/8.45)*(ih/iw)
  y=top-(row+1)*h-row*vgap+(h-actual_h)/2
  ax=fig.add_axes([left+col*(w+gap),y,w,actual_h])
  ax.imshow(im,interpolation='nearest',aspect='equal')
  ax.set_xticks([]);ax.set_yticks([])
  for sp in ax.spines.values():sp.set_color('#c5c5c5');sp.set_linewidth(.35)
fig.savefig(ASSET,dpi=400,facecolor='white');plt.close(fig)
prov={'figure':'B.2','sample_id':'X01_RIGHT_FTS1',
 'columns':{'FO':'Original RGB frame, author crop (400,200)-(1200,600),800x400.','FR-A':'E2VID reconstruction from original EO,320x240.','FR-B':'E2VID reconstruction from v2e events generated from the original RGB crop,800x400.'},
 'original_column_identification':'Original central 320x240 panels compared against re-execution of original EO->E2VID pipeline across all 178 video frames; see original_centre_identification.json. Original right reproduction and comparison recorded separately.',
 'selection_rule':'The six original RGB captures nearest the six B.1 window centres, selected solely by timestamps.',
 'maximum_distance_from_B1_centres_us':max(abs(r['difference_us']) for r in selected),
 'clock':'RGB capture timestamps shifted by -0.960s to the EO-relative timeline, reusing the previously estimated B.1 offset; no new offset fitted.',
 'limitation':'This is estimated cross-camera alignment, not hardware-confirmed simultaneity. Both recurrent E2VID outputs are evaluated at the common capture-interval endpoints and retain preceding history.',
 'event_windows':'(previous RGB capture, current RGB capture], for both EO and ES-B; recurrent processing from first warm-up capture at6.740s to13.24s.',
 'E2VID':'Local E2VID_lightweight.pth.tar, default inference settings with auto HDR,CPU; exact RGB capture intervals replace fixed-rate video sampling.',
 'v2e':'Clean preset, seed42,no SuperSloMo;800x400 RGB crop converted to grayscale without spatial resizing. Event simulation starts at first input frame time0; its explicit capture-time origin is restored afterward.',
 'resolution_note':'B.2 preserves the original right-column 800x400 reconstruction variant. B.1 ES-B remains its separate320x160 variant, unchanged.',
 'spatial_processing':'Equal displayed widths;320x240 central panel is enlarged proportionally. Both800x400 side panels preserve their2:1 ratio and are vertically centred. No additional crop, stretching, intensity editing or synthetic picture generation.',
 'rendering':'Single2520x3379 PNG at400dpi,Computer Modern headings11pt,6rows and3columns.',
 'rows':records,'output_image':str(ASSET.relative_to(REPO)),
 'hashes':{str(p.relative_to(REPO)):sha(p) for p in [ASSET,ROOT/'ES-B-800x400.h5',B1/'original_events.npy',B1/'ES-B_frame_mapping.json',B1/'source/master_FTS1.mp4',B1/'source/FTS1_sync_frames.csv']}}
(ROOT/'figure_provenance.json').write_text(json.dumps(prov,indent=2)+'\n')
print('Written',ASSET,Image.open(ASSET).size)
