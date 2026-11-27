#!/usr/bin/env python3
"""Reconstruct ES-B on its original RGB capture intervals, preserving the clock."""
from pathlib import Path
import os
PACKAGE_ROOT = Path(__file__).resolve().parents[4]
import argparse,json,sys
import h5py
import numpy as np
import torch
ROOT=Path(os.environ.get("BENCHMARK_OUTPUT_ROOT", "/tmp/benchmark_outputs")) / "event_bridge" / 'synchronized_b2';REPO=Path(os.environ.get("BENCHMARK_EXTERNAL_ROOT", "/tmp/benchmark_external"));B1=ROOT.parent/'synchronized_b1'
sys.path.insert(0,str(PACKAGE_ROOT/'code'/'e2vid'))
from utils.loading_utils import load_model
from options.inference_options import set_inference_options
from image_reconstructor import ImageReconstructor
from utils.inference_utils import events_to_voxel_grid_pytorch

torch.set_num_threads(4)
with h5py.File(B1/'ES-B.h5') as h:
 events=h['events'][:];width=int(h.attrs['width']);height=int(h.attrs['height'])
 origin=int(h.attrs['absolute_origin_us'])
frames=json.loads((B1/'ES-B_frame_mapping.json').read_text())
times=np.array([round(f['event_relative_time_s']*1e6) for f in frames],dtype=np.int64)
assert np.all(np.diff(times)>0) and np.all(np.diff(events[:,0])>=0)
model=load_model(str(Path(os.environ['E2VID_CHECKPOINT'])));model.eval()
parser=argparse.ArgumentParser();set_inference_options(parser);options=parser.parse_args([])
options.use_gpu=False;options.auto_hdr=True
options.output_folder=str(ROOT/'reconstruction');options.dataset_name='FR-B'
out=ROOT/'reconstruction/FR-B';out.mkdir(parents=True,exist_ok=True)
# ImageWriter appends timestamps: remove only this task's previous timestamp log.
if (out/'timestamps.txt').exists():(out/'timestamps.txt').unlink()
reconstructor=ImageReconstructor(model,height,width,model.num_bins,options)
records=[]
for i in range(1,len(times)):
 lo,hi=int(times[i-1]),int(times[i])
 # v2e generates events up to and including the next capture endpoint.
 a=int(np.searchsorted(events[:,0],lo,side='right'))
 b=int(np.searchsorted(events[:,0],hi,side='right'))
 chunk=events[a:b]
 if len(chunk):
  data=chunk.astype(float);data[:,0]*=1e-6
  tensor=events_to_voxel_grid_pytorch(data,num_bins=model.num_bins,width=width,height=height,device=torch.device('cpu'))
 else:
  tensor=torch.zeros((model.num_bins,height,width),dtype=torch.float32)
 reconstructor.update_reconstruction(tensor,i,hi/1e6)
 records.append({'mapping_index':i,'source_rgb_frame_index':frames[i]['source_frame_index'],
                 'interval_start_exclusive_us':lo,'interval_end_inclusive_us':hi,
                 'event_index_start':a,'event_index_end_exclusive':b,'event_count':b-a,
                 'output_timestamp_us':hi,'absolute_origin_us':origin,
                 'reconstructed_frame':f'reconstruction/FR-B/frame_{i:010d}.png'})
 if i%40==0:print('Reconstructed capture',i,'at',hi/1e6,'s',flush=True)
(ROOT/'reconstruction_mapping.json').write_text(json.dumps(records,indent=2)+'\n')
print('DONE',len(records),'frames',width,height,flush=True)
