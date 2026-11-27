#!/usr/bin/env python3
"""Render six equal windows on one estimated common clock and compose B.1."""
from pathlib import Path
import json,hashlib
import numpy as np
import h5py
import dv_processing as dv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties,findfont
from PIL import Image
import os
OUTPUT_ROOT=Path(os.environ.get('BENCHMARK_OUTPUT_ROOT', '/tmp/benchmark_outputs'))
ROOT=OUTPUT_ROOT/'event_bridge'/'synchronized_b1'
REPO=OUTPUT_ROOT
OUT=OUTPUT_ROOT/'figures'/'EventBridge'/'PipelineA'
ASSET=OUT/'pipeline_a_event_grid_six_temporally_aligned.png'
OUT.mkdir(parents=True,exist_ok=True)
PANELS=ROOT/'panels';PANELS.mkdir(parents=True,exist_ok=True)

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
e=np.load(ROOT/'original_events.npy');first=int(e['timestamp'][0])
eo=np.column_stack([e['timestamp']-first,e['x'],e['y'],e['polarity']]).astype(np.int64)
streams={'EO':eo};shapes={'EO':(320,240),'ES-A':(320,240),'ES-B':(320,160)}
for key in ['ES-A','ES-B']:
 with h5py.File(ROOT/(key+'.h5')) as h:
  streams[key]=h['events'][:]
  assert h.attrs['absolute_origin_us']==first
  assert h.attrs['time_base']=='relative_to_first_original_event_us'
# Intersect the existing six-second experimental window with available streams.
start=max(7208333,max(int(v[0,0]) for v in streams.values()))
end=min(13208333,min(int(v[-1,0]) for v in streams.values()))
width=50000
# One centre per equal subdivision of the common interval, independent of image content.
centres=np.rint(start+(np.arange(6)+.5)*(end-start)/6).astype(np.int64)
records=[];images=[]
for i,c in enumerate(centres):
 lo=int(c-width//2);hi=lo+width
 record={'row':i+1,'event_relative_window_start_us':lo,'event_relative_window_end_us':hi,
         'rgb_relative_window_start_us_estimated':lo+960000,'rgb_relative_window_end_us_estimated':hi+960000,
         'event_absolute_window_start_us':first+lo,'event_absolute_window_end_us':first+hi,
         'counts':{},'panel_files':{},'event_index_ranges':{}}
 ims=[]
 for key,events in streams.items():
  assert np.all(np.diff(events[:,0])>=0)
  a=np.searchsorted(events[:,0],lo);b=np.searchsorted(events[:,0],hi)
  selected=events[a:b];assert len(selected)>0
  store=dv.EventStore()
  for t,x,y,p in selected:store.push_back(int(t),int(x),int(y),bool(p>0))
  image=dv.visualization.EventVisualizer(shapes[key]).generateImage(store)
  # dv's image is BGR; no rescaling, spatial cropping, retouching or annotations.
  image=image[:,:,::-1].copy()
  file=PANELS/f'row_{i+1:02d}_{key}.png';Image.fromarray(image).save(file)
  ims.append(image);record['counts'][key]=len(selected);record['event_index_ranges'][key]=[int(a),int(b)];record['panel_files'][key]=str(file.relative_to(REPO))
 images.append(ims);records.append(record)

# Computer Modern text and subtle cell rules, sized for a 160mm LaTeX figure.
font=FontProperties(fname=findfont('cmr10'),size=11)
fig=plt.figure(figsize=(6.30,8.45),facecolor='white')
left=.070;right=.930;gap=.025;w=(right-left-2*gap)/3
# Cell dimensions preserve a 4:3 bounding box. ES-B keeps its native 2:1 image
# centred inside the cell with white padding, rather than stretching it.
h=w*(6.30/8.45)*.75;top=.946;vgap=.006
assert top-6*h-5*vgap>=.005, 'Six rows must fit inside image canvas'
heads=['Original events\n(EO)','Synthetic events\n(ES-A)','Synthetic events\n(ES-B)']
for col,label in enumerate(heads):
 fig.text(left+col*(w+gap)+w/2,.993,label,ha='center',va='top',fontproperties=font,linespacing=1.2)
for row in range(6):
 for col in range(3):
  ax=fig.add_axes([left+col*(w+gap),top-(row+1)*h-row*vgap,w,h])
  ax.set_facecolor('white');ax.set_xlim(0,320);ax.set_ylim(240,0)
  im=images[row][col]
  extent=(0,320,240,0) if im.shape[0]==240 else (0,320,200,40)
  ax.imshow(im,extent=extent,interpolation='nearest',aspect='equal')
  ax.set_xticks([]);ax.set_yticks([])
  for spine in ax.spines.values():spine.set_color('#c5c5c5');spine.set_linewidth(.35)
fig.savefig(ASSET,dpi=400,facecolor='white')
plt.close(fig)
# Exact pixel window records and scientific inputs are kept outside the figure.
provenance={'sample_id':'X01_RIGHT_FTS1','figure':'B.1','clock_alignment_method':'estimated global offset from original event activity and original RGB frame differences',
 'rgb_relative_time_equals_event_relative_time_plus_s':.960,
 'cross_validation_offset_range_s':[.955,.965],
 'absolute_alignment_error':'Not measured against a hardware frame/trigger anchor. The 10ms sensitivity spread is not an absolute error bound; a 33ms frame period is not a demonstrated bound either.',
 'cadence_validation':'586 source-1 event triggers, 599 RGB frames/CSV rows; metadata alone do not fix the index offset.',
 'event_absolute_origin_us':first,'nominal_experimental_interval_us':[7208333,13208333],
 'available_common_interval_us':[start,end],'window_duration_us':width,'selection':'Centres of six equal subdivisions of the common interval; identical half-open bounds per row for all streams.',
 'spatial_processing':{'EO':'320x240 native','ES-A':'320x240 E2VID lightweight and v2e','ES-B':'existing author crop (400,200)-(1200,600), resized to320x160 without aspect distortion; 2:1 panel letterboxed for layout'},
 'conversion':{'E2VID':'local E2VID_lightweight.pth.tar; fixed duration33.33ms; auto HDR; 0.5s warm-up; actual reconstruction timestamps preserved',
 'v2e':'original EventEmulator, clean preset, seed42, no SuperSloMo; actual PNG capture/reconstruction timestamps used; explicit input-frame origin restored after simulation, never first-event origin'},
 'rows':records,'final_image':str(ASSET.relative_to(REPO)),
 'hashes':{str(p.relative_to(REPO)):sha(p) for p in [ASSET,ROOT/'ES-A.h5',ROOT/'ES-B.h5',ROOT/'source/FTS1_sync_frames.csv']}}
(ROOT/'figure_provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')
print(json.dumps({'image':str(ASSET),'size':Image.open(ASSET).size,'common_interval_us':[start,end],'counts':[r['counts'] for r in records]},indent=2))
