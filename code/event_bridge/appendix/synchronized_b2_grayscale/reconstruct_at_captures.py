#!/usr/bin/env python3
"""E2VID reconstructions of EO and ES-B on identical estimated capture intervals."""
from pathlib import Path
import os
PACKAGE_ROOT = Path(__file__).resolve().parents[4]
import argparse,json,sys
import h5py,numpy as np,torch
ROOT=Path(os.environ.get("BENCHMARK_OUTPUT_ROOT", "/tmp/benchmark_outputs")) / "event_bridge" / 'synchronized_b2_grayscale';REPO=Path(os.environ.get("BENCHMARK_EXTERNAL_ROOT", "/tmp/benchmark_external"));B1=ROOT.parent/'synchronized_b1'
sys.path.insert(0,str(PACKAGE_ROOT/'code'/'e2vid'))
from utils.loading_utils import load_model
from options.inference_options import set_inference_options
from image_reconstructor import ImageReconstructor
from utils.inference_utils import events_to_voxel_grid_pytorch

torch.set_num_threads(4)
frames=json.loads((B1/'ES-B_frame_mapping.json').read_text())
times=np.array([round(f['event_relative_time_s']*1e6) for f in frames],dtype=np.int64)
origin=int(np.load(B1/'motion_signals.npz')['event_first_us'])
model=load_model(str(Path(os.environ['E2VID_CHECKPOINT'])));model.eval()

def reconstruct(name,events,width,height):
 assert np.all(np.diff(times)>0) and np.all(np.diff(events[:,0])>=0)
 parser=argparse.ArgumentParser();set_inference_options(parser);options=parser.parse_args([])
 options.use_gpu=False;options.auto_hdr=True;options.output_folder=str(ROOT/'reconstruction');options.dataset_name=name
 out=ROOT/'reconstruction'/name;out.mkdir(parents=True,exist_ok=True)
 if (out/'timestamps.txt').exists():(out/'timestamps.txt').unlink()
 reconstructor=ImageReconstructor(model,height,width,model.num_bins,options);records=[]
 for i in range(1,len(times)):
  lo,hi=int(times[i-1]),int(times[i]);a=int(np.searchsorted(events[:,0],lo,side='right'));b=int(np.searchsorted(events[:,0],hi,side='right'))
  chunk=events[a:b]
  if len(chunk):
   data=chunk.astype(float);data[:,0]*=1e-6
   tensor=events_to_voxel_grid_pytorch(data,num_bins=model.num_bins,width=width,height=height,device=torch.device('cpu'))
  else:tensor=torch.zeros((model.num_bins,height,width),dtype=torch.float32)
  reconstructor.update_reconstruction(tensor,i,hi/1e6)
  records.append({'mapping_index':i,'source_rgb_frame_index':frames[i]['source_frame_index'],'interval_start_exclusive_us':lo,'interval_end_inclusive_us':hi,'event_index_start':a,'event_index_end_exclusive':b,'event_count':b-a,'output_timestamp_us':hi,'absolute_origin_us':origin,'reconstructed_frame':f'reconstruction/{name}/frame_{i:010d}.png'})
  if i%40==0:print(name,i,hi/1e6,flush=True)
 (ROOT/(name+'_reconstruction_mapping.json')).write_text(json.dumps(records,indent=2)+'\n')
 print(name,'DONE',len(records),width,height,flush=True)
original=np.load(B1/'original_events.npy')
eo=np.column_stack([original['timestamp']-origin,original['x'],original['y'],original['polarity']*2-1])
reconstruct('FR-A',eo,320,240)
with h5py.File(ROOT/'ES-B-800x400.h5') as h:esb=h['events'][:]
reconstruct('FR-B',esb,800,400)
