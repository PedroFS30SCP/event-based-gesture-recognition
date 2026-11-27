"""Generate Pipeline B events and choose four motion peaks independently of FR-B."""
from pathlib import Path
import os
PACKAGE_ROOT = Path(__file__).resolve().parents[4]
import sys,types,json
import cv2,h5py,numpy as np,pandas as pd,torch
ROOT=Path(os.environ.get("BENCHMARK_OUTPUT_ROOT", "/tmp/benchmark_outputs")) / "event_bridge" / 'figure_3_9';REPO=Path(os.environ.get("BENCHMARK_EXTERNAL_ROOT", "/tmp/benchmark_external"))
sys.path.insert(0,str(PACKAGE_ROOT/'code'/'v2e'))
m=types.ModuleType('v2ecore.output.aedat4_output')
class DisabledAEDat4Writer:
 def __init__(self,*a,**k):raise RuntimeError('Unused AEDAT4 writer disabled; original v2e emulator unchanged.')
m.AEDat4Output=DisabledAEDat4Writer;sys.modules[m.__name__]=m
from v2ecore.emulator import EventEmulator
torch.set_num_threads(4)
manifest=json.loads((ROOT/'original_manifest_row.json').read_text());start=round(float(manifest['video_window_start_sec'])*30);count=180;end=start+count-1;warm_start=start-15
sync=pd.read_csv(ROOT/'source/FTS1_sync_frames.csv');capture=sync.Master_color.to_numpy(dtype=np.int64);t=(capture-capture[start])/1e6
cap=cv2.VideoCapture(str(ROOT/'source/master_FTS1.mp4'));cap.set(cv2.CAP_PROP_POS_FRAMES,warm_start)
em=EventEmulator(device='cpu',seed=42,output_width=800,output_height=400);em.set_dvs_params('clean')
origin=float(t[warm_start]);batches=[];mapping=[];previous=None;prev_t=None;motion=[];roi=(430,80,650,350)
for index in range(warm_start,end+1):
 ok,frame=cap.read();assert ok
 crop=frame[200:600,400:1200].copy();gray=cv2.cvtColor(crop,cv2.COLOR_BGR2GRAY)
 ev=em.generate_events(gray,float(t[index])-origin)
 if ev is not None:
  a=np.empty(ev.shape,dtype=np.int64);a[:,0]=np.rint((ev[:,0].astype(float)+origin)*1e6);a[:,1:]=ev[:,1:];batches.append(a)
 mapping.append({'mapping_index':index-warm_start,'source_frame_index':index,'capture_time_us':int(capture[index]),'clip_time_us':int(capture[index]-capture[start])})
 blurred=cv2.GaussianBlur(gray,(5,5),1.0).astype(np.float32);x0,y0,x1,y1=roi
 score=0.0 if previous is None else float(np.abs(blurred[y0:y1,x0:x1]-previous[y0:y1,x0:x1]).mean()/(t[index]-prev_t))
 motion.append({'source_frame_index':index,'clip_time_s':float(t[index]),'motion_score_gray_levels_per_s':score})
 previous=blurred;prev_t=float(t[index])
 if (index-warm_start)%40==0:print('v2e',index,'clip time',t[index],flush=True)
cap.release();events=np.concatenate(batches);assert np.all(np.diff(events[:,0])>=0)
with h5py.File(ROOT/'ES-B.h5','w') as h:
 h.create_dataset('events',data=events,compression='gzip');h.attrs['width']=800;h.attrs['height']=400;h.attrs['time_origin_capture_us']=int(capture[start]);h.attrs['simulation_origin_clip_s']=origin;h.attrs['seed']=42;h.attrs['preset']='clean'
(ROOT/'capture_mapping.json').write_text(json.dumps(mapping,indent=2));pd.DataFrame(motion).to_csv(ROOT/'motion_scores.csv',index=False)
# Four successive quarter-clip intervals, with0.25s guard margins, ensure
# at least0.5s separation between selected internal capture endpoints.
intervals=[(k*1.5+.25,min((k+1)*1.5-.25,float(t[end])-.25)) for k in range(4)]
chosen=[]
for lo,hi in intervals:
 candidates=[r for r in motion if lo<=r['clip_time_s']<=hi]
 chosen.append(max(candidates,key=lambda r:(r['motion_score_gray_levels_per_s'],-r['source_frame_index'])))
selected=[next(r for r in motion if r['source_frame_index']==start),*chosen,next(r for r in motion if r['source_frame_index']==end)]
assert all(b['clip_time_s']-a['clip_time_s']>=.25 for a,b in zip(selected,selected[1:]))
selection={'sample_id':'X01_LEFT_FTS1','clip_start_source_index':start,'clip_end_source_index':end,'frame_count':count,'first_time_s':0.0,'last_capture_time_s':float(t[end]),'nominal_clip_duration_s':6.0,'warmup_frames':15,'roi_xyxy_in_original800x400_crop':roi,'method':'Maximum mean absolute difference of consecutive grayscale frames in fixed hand ROI, divided by actual capture interval; Gaussian5x5 sigma1 spatial filtering only. One maximum per guarded quarter-clip interval; tie resolved by earliest source index. Endpoints forced. Selection uses RGB only, independently of reconstruction quality.','internal_intervals_s':intervals,'selected':selected}
(ROOT/'selection.json').write_text(json.dumps(selection,indent=2));print('SELECTED',[(r['source_frame_index'],r['clip_time_s'],r['motion_score_gray_levels_per_s']) for r in selected],flush=True)
print('DONE',len(events),'events',flush=True)
