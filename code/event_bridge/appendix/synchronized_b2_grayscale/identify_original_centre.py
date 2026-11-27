import os
import cv2, numpy as np, pathlib,json
root=pathlib.Path(os.environ.get('BENCHMARK_EXTERNAL_ROOT', '/tmp/benchmark_external'))
out=pathlib.Path(os.environ.get('BENCHMARK_OUTPUT_ROOT', '/tmp/benchmark_outputs'))/'event_bridge'/'synchronized_b2_grayscale'
files=sorted((out/'identification/FR-A-original').glob('frame_*.png'))
imgs=np.array([cv2.imread(str(p),0) for p in files])
cap=cv2.VideoCapture(str(root/'dev/benchmark/event_bridge/extras/X01_RIGHT_FTS1/triple_video_grid.mp4'))
rows=[]
i=0
while True:
 ok,f=cap.read()
 if not ok:break
 c=cv2.cvtColor(f[80:320,800:1120],cv2.COLOR_BGR2GRAY)
 err=np.mean(np.abs(imgs.astype(np.float32)-c),axis=(1,2))
 j=int(np.argmin(err)); corr=float(np.corrcoef(imgs[j].ravel(),c.ravel())[0,1])
 rows.append({'video_index':i,'best_reconstruction_index':j,'file':files[j].name,'mae':float(err[j]),'correlation':corr});i+=1
(out/'original_centre_identification.json').write_text(json.dumps(rows,indent=2))
print('video',len(rows),'reconstruction',len(files))
print(json.dumps(rows[::20],indent=2))
print('meanMAE',np.mean([x['mae'] for x in rows]),'meanCorr',np.mean([x['correlation'] for x in rows]))
