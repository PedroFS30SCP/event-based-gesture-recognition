from pathlib import Path
import os
PACKAGE_ROOT = Path(__file__).resolve().parents[4]
import sys,types,json,hashlib
import cv2,h5py,numpy as np,torch
ROOT=Path(os.environ.get("BENCHMARK_OUTPUT_ROOT", "/tmp/benchmark_outputs")) / "event_bridge" / 'figure_3_9_pose_diversity';PREV=ROOT.parent/'figure_3_9';REPO=Path(os.environ.get("BENCHMARK_EXTERNAL_ROOT", "/tmp/benchmark_external"))
sys.path.insert(0,str(PACKAGE_ROOT/'code'/'v2e'));m=types.ModuleType('v2ecore.output.aedat4_output')
class DisabledAEDat4Writer:
 def __init__(self,*a,**k):raise RuntimeError('Unused optional output disabled.')
m.AEDat4Output=DisabledAEDat4Writer;sys.modules[m.__name__]=m
from v2ecore.emulator import EventEmulator
torch.set_num_threads(4)
frames=json.loads((PREV/'capture_mapping.json').read_text());origin=frames[0]['clip_time_us']/1e6
em=EventEmulator(device='cpu',seed=42,output_width=800,output_height=400);em.set_dvs_params('clean')
cap=cv2.VideoCapture(str(PREV/'source/master_FTS1.mp4'));cap.set(cv2.CAP_PROP_POS_FRAMES,frames[0]['source_frame_index']);batches=[]
for i,r in enumerate(frames):
 ok,f=cap.read();assert ok;gray=cv2.cvtColor(f[200:600,400:1200],cv2.COLOR_BGR2GRAY)
 ev=em.generate_events(gray,float(r['clip_time_us']/1e6)-origin)
 if ev is not None:
  a=np.empty(ev.shape,dtype=np.int64);a[:,0]=np.rint((ev[:,0].astype(float)+origin)*1e6);a[:,1:]=ev[:,1:];batches.append(a)
 if i%60==0:print('Audit deterministic v2e',i,flush=True)
cap.release();actual=np.concatenate(batches)
with h5py.File(PREV/'ES-B.h5') as h:stored=h['events'][:]
assert np.array_equal(actual,stored)
recon=json.loads((PREV/'reconstruction_mapping.json').read_text());hashes=[]
for r in recon:
 assert r['event_index_start']==int(np.searchsorted(stored[:,0],r['interval_start_exclusive_us'],side='right'))
 assert r['event_index_end_exclusive']==int(np.searchsorted(stored[:,0],r['clip_time_us'],side='right'))
 p=PREV/r['reconstructed_frame'];im=cv2.imread(str(p),0);assert im.shape==(400,800);hashes.append(hashlib.sha256(im.tobytes()).hexdigest())
report={'v2e_regenerated_events_identical_to_stored_ES_B':True,'event_count':len(stored),'input_frames_including_warmup':len(frames),'E2VID_interval_slices_verified':len(recon),'distinct_reconstructed_pixel_hashes':len(set(hashes)),'all_FRB_dimensions':[800,400],'E2VID_not_rerun':'Existing legitimate outputs reused; all intervals, timestamps and files verified.'}
(ROOT/'conversion_audit.json').write_text(json.dumps(report,indent=2));print(report,flush=True)
