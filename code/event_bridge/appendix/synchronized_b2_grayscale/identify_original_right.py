#!/usr/bin/env python3
"""Check original grid columns against pipeline output reproductions, not gesture phase selection."""
from pathlib import Path
import os
import cv2,numpy as np,json
ROOT=Path(os.environ.get("BENCHMARK_OUTPUT_ROOT", "/tmp/benchmark_outputs")) / "event_bridge" / 'synchronized_b2_grayscale'
video=ROOT.parent/'extras/X01_RIGHT_FTS1/triple_video_grid.mp4'
input_video=next((ROOT/'identification/rgb_input').rglob('input_video.mp4'))
files=sorted((ROOT/'identification/FR-B-original').glob('frame_*.png'))
imgs=np.array([cv2.resize(cv2.imread(str(p),0),(160,80),interpolation=cv2.INTER_AREA) for p in files]).astype(float)
a=cv2.VideoCapture(str(video));b=cv2.VideoCapture(str(input_video));rows=[];i=0
while True:
 ok,f=a.read();ok2,original=b.read()
 if not ok:break
 assert ok2
 left_mae=float(np.mean(np.abs(f[:,:800].astype(float)-original)))
 right=cv2.resize(cv2.cvtColor(f[:,1120:1920],cv2.COLOR_BGR2GRAY),(160,80),interpolation=cv2.INTER_AREA).astype(float)
 err=np.mean(np.abs(imgs-right),axis=(1,2));j=int(np.argmin(err))
 corr=float(np.corrcoef(imgs[j].ravel(),right.ravel())[0,1])
 rows.append({'video_index':i,'left_input_same_index_mae':left_mae,'right_reconstruction_best_index':j,'right_reconstruction_file':files[j].name,'right_mae_160x80':float(err[j]),'right_correlation_160x80':corr});i+=1
stats={'video_frames':len(rows),'reconstructed_frames':len(files),'mean_FO_same_index_mae':float(np.mean([r['left_input_same_index_mae'] for r in rows])),'mean_FRB_best_mae':float(np.mean([r['right_mae_160x80'] for r in rows])),'mean_FRB_best_correlation':float(np.mean([r['right_correlation_160x80'] for r in rows])),'caveat':'A re-execution identifies the representation and source, not a bit-exact recovery of old intermediate files; original v2e random seed is not recorded. Best-image indices are used ONLY for provenance diagnostics, never selection of the final synchronized rows.','rows':rows}
(ROOT/'original_right_identification.json').write_text(json.dumps(stats,indent=2)+'\n')
print({k:v for k,v in stats.items() if k!='rows'})
print(rows[::30])
