#!/usr/bin/env python3
"""Generate B.1 synthetic events with explicit source-frame timestamps.
No independent first-event rebasing, temporal image matching or classifier use.
"""
from pathlib import Path
import os
PACKAGE_ROOT = Path(__file__).resolve().parents[4]
import sys, types, json
import cv2
import h5py
import numpy as np
import pandas as pd
import torch
ROOT=Path(os.environ.get("BENCHMARK_OUTPUT_ROOT", "/tmp/benchmark_outputs")) / "event_bridge" / 'synchronized_b1';REPO=Path(os.environ.get("BENCHMARK_EXTERNAL_ROOT", "/tmp/benchmark_external"))
sys.path.insert(0,str(PACKAGE_ROOT/'code'/'v2e'))
# The unused optional AEDAT4 writer eagerly imports dv_processing, whose bundled
# OpenMP conflicts with PyTorch's runtime on this Mac. Disable this OUTPUT ONLY
# plugin; the original v2e simulation code is imported and executed unchanged.
m=types.ModuleType('v2ecore.output.aedat4_output')
class DisabledAEDat4Writer:
 def __init__(self,*args,**kwargs):
  raise RuntimeError('AEDAT4 output is disabled in this HDF5-only runner.')
m.AEDat4Output=DisabledAEDat4Writer;sys.modules[m.__name__]=m
from v2ecore.emulator import EventEmulator

torch.set_num_threads(4)
OFFSET=.960
START=7.208333;END=13.208333;WARM_START=START-.5
first_us=int(np.load(ROOT/'motion_signals.npz')['event_first_us'])

def generate(name,frames,width,height):
 path=ROOT/(name+'.h5')
 emulator=EventEmulator(device='cpu',seed=42,output_width=width,output_height=height)
 emulator.set_dvs_params('clean')
 batches=[];mapping=[];previous=-float('inf');simulation_origin=None
 for index,(image,timestamp,source_index) in enumerate(frames):
  assert timestamp>previous
  previous=timestamp
  if simulation_origin is None:simulation_origin=float(timestamp)
  # v2e initializes its first frame at time zero. Restore this EXPLICIT frame
  # origin afterward; never infer an origin from the first generated event.
  events=emulator.generate_events(image,float(timestamp)-simulation_origin)
  mapping.append({'input_index':index,'source_frame_index':source_index,'event_relative_time_s':float(timestamp)})
  if events is not None:
   rows=np.empty(events.shape,dtype=np.int64)
   rows[:,0]=np.rint((events[:,0].astype(np.float64)+simulation_origin)*1e6).astype(np.int64)
   assert rows[:,0].min()>=round(simulation_origin*1e6)
   assert rows[:,0].max()<=round(timestamp*1e6)+1
   rows[:,1:]=events[:,1:].astype(np.int64)
   batches.append(rows)
  if index%40==0:print(name,'frame',index,'time',timestamp,flush=True)
 ev=np.concatenate(batches)
 assert np.all(np.diff(ev[:,0])>=0)
 assert ev[:,1].min()>=0 and ev[:,1].max()<width
 assert ev[:,2].min()>=0 and ev[:,2].max()<height
 with h5py.File(path,'w') as h:
  h.create_dataset('events',data=ev,compression='gzip')
  h.attrs['columns']='t_us,x,y,p; polarity -1/+1'
  h.attrs['time_base']='relative_to_first_original_event_us'
  h.attrs['absolute_origin_us']=first_us
  h.attrs['width']=width;h.attrs['height']=height
  h.attrs['v2e_preset']='clean';h.attrs['seed']=42
  h.attrs['superslomo']=False
  h.attrs['simulation_frame_origin_s']=simulation_origin
  h.attrs['rgb_to_event_offset_s']=OFFSET if name=='ES-B' else 0
 (ROOT/(name+'_frame_mapping.json')).write_text(json.dumps(mapping,indent=2))
 print(name,'DONE',len(ev),'events',ev[0,0],ev[-1,0],flush=True)

recon=ROOT/'reconstruction/FR-A';files=sorted(recon.glob('frame_*.png'));ts=np.loadtxt(recon/'timestamps.txt')
assert len(files)==len(ts)
generate('ES-A',((cv2.imread(str(p),cv2.IMREAD_GRAYSCALE),float(t)+WARM_START,i) for i,(p,t) in enumerate(zip(files,ts))),320,240)

sync=pd.read_csv(ROOT/'source/FTS1_sync_frames.csv');rgb_time=(sync.Master_color.to_numpy()-sync.Master_color.iloc[0])/1e6
event_time=rgb_time-OFFSET
selected=np.flatnonzero((event_time>=WARM_START)&(event_time<=END+.04))
cap=cv2.VideoCapture(str(ROOT/'source/master_FTS1.mp4'));cap.set(cv2.CAP_PROP_POS_FRAMES,int(selected[0]))
def rgb_frames():
 for i in selected:
  ok,image=cap.read();assert ok
  # Preserve the established 800x400 author crop and native 2:1 aspect ratio.
  image=cv2.resize(image[200:600,400:1200],(320,160),interpolation=cv2.INTER_AREA)
  image=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
  yield image,float(event_time[i]),int(i)
generate('ES-B',rgb_frames(),320,160)
cap.release()
