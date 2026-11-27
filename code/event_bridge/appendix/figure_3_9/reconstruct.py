"""Reconstruct ES-B at its generating RGB capture endpoints, including warm-up."""
from pathlib import Path
import os
PACKAGE_ROOT = Path(__file__).resolve().parents[4]
import argparse,json,sys
import h5py,numpy as np,torch
ROOT=Path(os.environ.get("BENCHMARK_OUTPUT_ROOT", "/tmp/benchmark_outputs")) / "event_bridge" / 'figure_3_9';REPO=Path(os.environ.get("BENCHMARK_EXTERNAL_ROOT", "/tmp/benchmark_external"))
sys.path.insert(0,str(PACKAGE_ROOT/'code'/'e2vid'))
from utils.loading_utils import load_model
from options.inference_options import set_inference_options
from image_reconstructor import ImageReconstructor
from utils.inference_utils import events_to_voxel_grid_pytorch
torch.set_num_threads(4)
frames=json.loads((ROOT/'capture_mapping.json').read_text());times=np.array([r['clip_time_us'] for r in frames],dtype=np.int64)
with h5py.File(ROOT/'ES-B.h5') as h:events=h['events'][:]
model=load_model(str(Path(os.environ['E2VID_CHECKPOINT'])));model.eval()
p=argparse.ArgumentParser();set_inference_options(p);options=p.parse_args([]);options.use_gpu=False;options.auto_hdr=True;options.output_folder=str(ROOT/'reconstruction');options.dataset_name='FR-B'
out=ROOT/'reconstruction/FR-B';out.mkdir(parents=True,exist_ok=True)
if (out/'timestamps.txt').exists():(out/'timestamps.txt').unlink()
rec=ImageReconstructor(model,400,800,model.num_bins,options);records=[]
for i in range(1,len(times)):
 lo,hi=int(times[i-1]),int(times[i]);a=int(np.searchsorted(events[:,0],lo,side='right'));b=int(np.searchsorted(events[:,0],hi,side='right'));chunk=events[a:b]
 if len(chunk):
  data=chunk.astype(float);data[:,0]*=1e-6;tensor=events_to_voxel_grid_pytorch(data,num_bins=model.num_bins,width=800,height=400,device=torch.device('cpu'))
 else:tensor=torch.zeros((model.num_bins,400,800),dtype=torch.float32)
 rec.update_reconstruction(tensor,i,hi/1e6)
 records.append({**frames[i],'interval_start_exclusive_us':lo,'interval_end_inclusive_us':hi,'event_index_start':a,'event_index_end_exclusive':b,'event_count':b-a,'reconstruction_timestamp_us':hi,'reconstructed_frame':f'reconstruction/FR-B/frame_{i:010d}.png'})
 if i%30==0:print('E2VID',i,'of',len(times)-1,'time',hi/1e6,flush=True)
(ROOT/'reconstruction_mapping.json').write_text(json.dumps(records,indent=2));print('DONE',len(records),'FR-B frames',flush=True)
