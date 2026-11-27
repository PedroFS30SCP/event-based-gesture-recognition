#!/usr/bin/env python3
"""Reproduce the old RGB input for identity checks and regenerate aligned ES-B."""
from pathlib import Path
import os
PACKAGE_ROOT = Path(__file__).resolve().parents[4]
import sys,types,csv,json
import cv2,h5py,numpy as np,torch
ROOT=Path(os.environ.get("BENCHMARK_OUTPUT_ROOT", "/tmp/benchmark_outputs")) / "event_bridge" / 'synchronized_b2_grayscale'; REPO=Path(os.environ.get("BENCHMARK_EXTERNAL_ROOT", "/tmp/benchmark_external")); B1=ROOT.parent/'synchronized_b1'
sys.path.insert(0,str(PACKAGE_ROOT/'code'/'event_bridge'/'pipeline_B'/'scripts'))
from extract_ehwgesture_pipeline_b_inputs import extract_sample
row=next(r for r in csv.DictReader(open(Path(os.environ.get('EVENT_BRIDGE_MASTER_RGB_MANIFEST', str(REPO/'dev/event_bridge/pipeline_B/manifests/ehwgesture_x01_trial1_master_rgb_samples.csv'))))) if r['sample_id']=='X01_RIGHT_FTS1')
row['input_master_rgb_mp4']=str(B1/'source/master_FTS1.mp4')
extract_sample(row,ROOT/'identification/rgb_input',False)
oldvideo=next((ROOT/'identification/rgb_input').rglob('input_video.mp4'))
sys.path.insert(0,str(PACKAGE_ROOT/'code'/'v2e'))
m=types.ModuleType('v2ecore.output.aedat4_output')
class DisabledAEDat4Writer:
 def __init__(self,*a,**k):raise RuntimeError('Unused optional AEDAT4 writer disabled to avoid conflicting OpenMP runtime.')
m.AEDat4Output=DisabledAEDat4Writer;sys.modules[m.__name__]=m
from v2ecore.emulator import EventEmulator
torch.set_num_threads(4)

def generate(name,frames):
 em=EventEmulator(device='cpu',seed=42,output_width=800,output_height=400);em.set_dvs_params('clean')
 batches=[];origin=None
 for i,(img,t) in enumerate(frames):
  if origin is None:origin=t
  ev=em.generate_events(cv2.cvtColor(img,cv2.COLOR_BGR2GRAY),float(t-origin))
  if ev is not None:
   rows=np.empty(ev.shape,dtype=np.int64);rows[:,0]=np.rint((ev[:,0].astype(float)+origin)*1e6);rows[:,1:]=ev[:,1:];batches.append(rows)
  if i%40==0:print(name,i,t,flush=True)
 ev=np.concatenate(batches)
 with h5py.File(ROOT/(name+'.h5'),'w') as h:
  h.create_dataset('events',data=ev,compression='gzip');h.attrs['width']=800;h.attrs['height']=400;h.attrs['seed']=42;h.attrs['v2e_preset']='clean';h.attrs['simulation_frame_origin_s']=origin
 print(name,len(ev),'DONE',flush=True)
 if name=='identification/ES-B-original':
  data=ev.astype(float);data[:,0]/=1e6
  np.savetxt(ROOT/'identification/ES-B-original.txt',data,fmt=['%.12f','%d','%d','%d'],header='800 400',comments='')

def oldframes():
 cap=cv2.VideoCapture(str(oldvideo));i=0
 while True:
  ok,img=cap.read()
  if not ok:break
  yield img,i/30;i+=1
 cap.release()
generate('identification/ES-B-original',oldframes())
frames=json.loads((B1/'ES-B_frame_mapping.json').read_text())
def alignedframes():
 cap=cv2.VideoCapture(str(B1/'source/master_FTS1.mp4'));cap.set(cv2.CAP_PROP_POS_FRAMES,frames[0]['source_frame_index'])
 for m in frames:
  ok,img=cap.read();assert ok
  yield img[200:600,400:1200],m['event_relative_time_s']
 cap.release()
generate('ES-B-800x400',alignedframes())
