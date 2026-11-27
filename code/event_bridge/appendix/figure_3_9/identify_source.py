from pathlib import Path
import os
import zipfile,re,json
import cv2,numpy as np
from PIL import Image
ROOT=Path(os.environ.get("BENCHMARK_OUTPUT_ROOT", "/tmp/benchmark_outputs")) / "event_bridge" / 'figure_3_9';REPO=Path(os.environ.get("BENCHMARK_EXTERNAL_ROOT", "/tmp/benchmark_external"))
source=REPO/'dissertacao_MCD_2025/images/ExperimentalSetup/EventBridge/PipelineB/Frame_RateOvertime.png'
a=np.array(Image.open(source).convert('RGB'))
rows=np.flatnonzero(np.sum(np.any(a!=255,axis=2),axis=1)>2600);runs=np.split(rows,np.flatnonzero(np.diff(rows)>1)+1)
run=runs[0];y0,y1=int(run[0]),int(run[-1])+1
print('RGB strip bounds',6,y0,2694,y1,flush=True)
thumbs=[cv2.resize(a[y0:y1,6+i*336:6+(i+1)*336],(160,80),interpolation=cv2.INTER_AREA).astype(float) for i in range(8)]
z=zipfile.ZipFile(Path(os.environ.get('EHW_KINECT_ARCHIVE', '/tmp/benchmark_data/EHWGesture/DataKinects/X01.zip')));temp=Path('/private/tmp/figure39-identify');temp.mkdir(exist_ok=True);results=[]
for name in z.namelist():
 m=re.search(r'/(Left|Right)/rgb/Prova_(FT[FSN]1)/master_.*mp4$',name)
 if not m:continue
 key=m.group(1)+'_'+m.group(2);path=temp/(key+'.mp4')
 if not path.exists():path.write_bytes(z.read(name))
 cap=cv2.VideoCapture(str(path));errors=[]
 while True:
  ok,f=cap.read()
  if not ok:break
  crop=cv2.resize(f[200:600,400:1200,::-1],(160,80),interpolation=cv2.INTER_AREA).astype(float)
  errors.append([float(np.mean(np.abs(crop-t))) for t in thumbs])
 err=np.array(errors);indices=np.argmin(err,axis=0)
 item={'zip_member':name,'candidate':key,'matched_source_indices':indices.tolist(),'mae_per_thumbnail':err[indices,np.arange(8)].tolist(),'mean_mae':float(np.mean(err[indices,np.arange(8)]))}
 print(item,flush=True);results.append(item)
(ROOT/'source_identification.json').write_text(json.dumps(sorted(results,key=lambda x:x['mean_mae']),indent=2))
