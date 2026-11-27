#!/usr/bin/env python3
"""Compose B.2 at six RGB captures; ES-B and FR-B share exact source intervals."""
from pathlib import Path
import hashlib,json
import cv2
import h5py
import numpy as np
import dv_processing as dv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties,findfont
from PIL import Image
import os
OUTPUT_ROOT=Path(os.environ.get('BENCHMARK_OUTPUT_ROOT', '/tmp/benchmark_outputs'))
ROOT=OUTPUT_ROOT/'event_bridge'/'synchronized_b2'
REPO=OUTPUT_ROOT
B1=ROOT.parent/'synchronized_b1'
OUT=OUTPUT_ROOT/'figures'/'EventBridge'/'PipelineB'
ASSET=OUT/'pipeline_b_video_grid_six_timestamp_matched.png'
OUT.mkdir(parents=True,exist_ok=True)
PANELS=ROOT/'panels';PANELS.mkdir(parents=True,exist_ok=True)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
with h5py.File(B1/'ES-B.h5') as h:events=h['events'][:]
selected=json.loads((ROOT/'selected_capture_times.json').read_text())
mapping={r['mapping_index']:r for r in json.loads((ROOT/'reconstruction_mapping.json').read_text())}
frames=json.loads((B1/'ES-B_frame_mapping.json').read_text())
cap=cv2.VideoCapture(str(B1/'source/master_FTS1.mp4'))
images=[];records=[]
for row in selected:
 m=mapping[row['mapping_index']]
 assert m['source_rgb_frame_index']==row['source_frame_index']
 assert m['interval_start_exclusive_us']==row['interval_start_us']
 assert m['interval_end_inclusive_us']==row['b2_capture_us']
 a=m['event_index_start'];b=m['event_index_end_exclusive'];es=events[a:b]
 assert len(es)>0 and es[:,0].min()>row['interval_start_us'] and es[:,0].max()<=row['interval_end_us']
 cap.set(cv2.CAP_PROP_POS_FRAMES,row['source_frame_index']);ok,fo=cap.read();assert ok
 # Save the original author-cropped RGB pixels as PNG without display padding.
 fo=fo[200:600,400:1200,::-1].copy()
 store=dv.EventStore()
 for t,x,y,p in es:store.push_back(int(t),int(x),int(y),bool(p>0))
 middle=dv.visualization.EventVisualizer((320,160)).generateImage(store)[:,:,::-1].copy()
 fr=np.array(Image.open(ROOT/m['reconstructed_frame']).convert('RGB'))
 assert fo.shape==(400,800,3) and middle.shape==fr.shape==(160,320,3)
 names={}
 for key,im in zip(['FO','ES-B','FR-B'],[fo,middle,fr]):
  p=PANELS/f"row_{row['row']:02d}_{key}.png";Image.fromarray(im).save(p);names[key]=str(p.relative_to(REPO))
 images.append([fo,middle,fr]);records.append({**row,**m,'panel_files':names,
    'interval_convention':'(previous RGB capture, current RGB capture]',
    'FO_capture_and_FRB_output_timestamps_equal':True})
cap.release()
font=FontProperties(fname=findfont('cmr10'),size=11)
fig=plt.figure(figsize=(6.30,5.85),facecolor='white')
left=.070;right=.930;gap=.025;w=(right-left-2*gap)/3
h=w*(6.30/5.85)*.5;top=.926;vgap=.006
assert top-6*h-5*vgap>.005
heads=['Original PNG frames\n(FO)','Synthetic events\n(ES-B)','Reconstructed PNG frames\n(FR-B)']
for col,label in enumerate(heads):
 fig.text(left+col*(w+gap)+w/2,.991,label,ha='center',va='top',fontproperties=font,linespacing=1.2)
for row in range(6):
 for col in range(3):
  ax=fig.add_axes([left+col*(w+gap),top-(row+1)*h-row*vgap,w,h])
  # All native panels are 2:1; common display size magnifies ES-B without
  # stretching, inventing detail, cropping content or adding black padding.
  ax.imshow(images[row][col],interpolation='nearest',extent=(0,800,400,0),aspect='equal')
  ax.set_xlim(0,800);ax.set_ylim(400,0);ax.set_xticks([]);ax.set_yticks([])
  for sp in ax.spines.values():sp.set_color('#c5c5c5');sp.set_linewidth(.35)
fig.savefig(ASSET,dpi=400,facecolor='white');plt.close(fig)
prov={'figure':'B.2','sample_id':'X01_RIGHT_FTS1','selection_rule':'Nearest original RGB captures to the six B.1 window centres, selected by timestamps only.',
      'maximum_distance_from_B1_centres_us':max(abs(r['difference_us']) for r in selected),
      'internal_pipeline_B_timing':'FO capture and FR-B output share the same source timestamp; ES-B accumulation and E2VID input use the identical preceding RGB capture interval.',
      'relation_to_B1':'The common event-clock coordinates reuse the estimated offset RGB_relative = EO_relative +0.960s. No additional offset is fitted within Pipeline B.',
      'limitation':'RGB-to-original-event hardware alignment is not independently verified. A frame is a capture-time sample; synthetic events cover its preceding capture interval. E2VID retains recurrent history.',
      'spatial_processing':'FO: original 800x400 author crop; ES-B and FR-B:320x160. Equal 2:1 display cells, nearest-neighbour raster placement, no additional crop or distortion.',
      'rendering':'Computer Modern headings, same font size/column width as B.1, 400dpi single PNG; middle panel fills its cell at the same displayed size as the side panels.',
      'conversion':'Reuses B.1 ES-B.h5 unchanged; local E2VID_lightweight checkpoint, auto HDR and default reconstruction settings; event windows follow actual RGB captures rather than fixed playback FPS or first-event rebasing.',
      'rows':records,'output_image':str(ASSET.relative_to(REPO)),
      'hashes':{str(p.relative_to(REPO)):sha(p) for p in [ASSET,B1/'ES-B.h5',B1/'ES-B_frame_mapping.json',B1/'source/master_FTS1.mp4',B1/'source/FTS1_sync_frames.csv']}}
(ROOT/'figure_provenance.json').write_text(json.dumps(prov,indent=2)+'\n')
print('Written',ASSET,Image.open(ASSET).size)
print('Rows:',[(r['source_frame_index'],r['event_count']) for r in records])
