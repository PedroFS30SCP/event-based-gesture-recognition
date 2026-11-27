#!/usr/bin/env python3
"""Estimate one global offset from motion activity, never per-row image matching."""
from pathlib import Path
import os
import json
import cv2
import numpy as np
import pandas as pd
import dv_processing as dv
from scipy.ndimage import gaussian_filter1d
ROOT=Path(os.environ.get("BENCHMARK_OUTPUT_ROOT", "/tmp/benchmark_outputs")) / "event_bridge" / 'synchronized_b1'
REPO=Path(os.environ.get("BENCHMARK_EXTERNAL_ROOT", "/tmp/benchmark_external"))
cache=ROOT/'motion_signals.npz'
if not cache.exists():
 r=dv.io.MonoCameraRecording(str(Path(os.environ.get('EHW_AEDAT_SOURCE', '/tmp/benchmark_data/EHWGesture/DataEvent/X01/X01_RIGHT/FT/dvSave_FTS1.aedat4'))))
 batches=[]
 while True:
  b=r.getNextEventBatch()
  if b is None:break
  batches.append(b.numpy().copy())
 ev=np.concatenate(batches);np.save(ROOT/'original_events.npy',ev)
 print('Events',ev.shape,ev.dtype,flush=True)
 ts=(ev['timestamp']-ev['timestamp'][0])/1e6
 edges=np.arange(0,20.02,.01);et=(edges[:-1]+edges[1:])/2
 # Broad fixed ROIs: full sensor and upper/central image. No temporal tuning.
 rois=[np.ones(len(ev),dtype=bool),ev['y']<120,(ev['x']<200)&(ev['y']<140)]
 es=np.array([np.histogram(ts[mask],edges)[0] for mask in rois])
 cs=pd.read_csv(ROOT/'source/FTS1_sync_frames.csv').Master_color.values/1e6
 vt=(cs[1:]+cs[:-1])/2-cs[0]
 cap=cv2.VideoCapture(str(ROOT/'source/master_FTS1.mp4'));vs=[];prev=None
 while True:
  ok,f=cap.read()
  if not ok:break
  gray=cv2.cvtColor(f,cv2.COLOR_BGR2GRAY)
  # Authors' fixed Kinect crop, retaining resolution/aspect differences.
  crop=cv2.resize(gray[200:600,400:1200],(320,160),interpolation=cv2.INTER_AREA).astype(float)
  if prev is not None:
   d=np.abs(crop-prev)
   vs.append([np.mean(d),np.mean(np.maximum(d-3,0)),np.mean(d[:80]),np.mean(d[:,160:])])
  prev=crop
 cap.release()
 np.savez(cache,et=et,es=es,vt=vt,vs=np.array(vs).T,event_first_us=int(ev['timestamp'][0]))
d=np.load(cache);et=d['et'];vt=d['vt'];es=d['es'];vs=d['vs']
offsets=np.arange(-2,2.0001,.005)
results=[]
for ei,e in enumerate(es):
 e=gaussian_filter1d(np.sqrt(e.astype(float)),2)
 for vi,v in enumerate(vs):
  v=gaussian_filter1d(v,.6)
  for lo,hi in [(1,19),(1,7),(7,13),(13,19)]:
   select=(et>=lo)&(et<hi);tt=et[select];ee=e[select]
   scores=[]
   for offset in offsets:
    # video-relative time = event-relative time + offset
    vv=np.interp(tt+offset,vt,v)
    scores.append(float(np.corrcoef(ee,vv)[0,1]))
   order=np.argsort(scores)[::-1];best=int(order[0]);second=next(int(j) for j in order if abs(offsets[j]-offsets[best])>.15)
   results.append(dict(event_roi=ei,rgb_signal=vi,interval=[lo,hi],offset_sec=float(offsets[best]),correlation=scores[best],second_peak_offset_sec=float(offsets[second]),second_correlation=scores[second]))
(ROOT/'motion_alignment_estimates.json').write_text(json.dumps(results,indent=2))
for r in results:
 if r['event_roi']==0:print(r,flush=True)
