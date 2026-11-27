from pathlib import Path
import os
import json,hashlib
import cv2,numpy as np
from PIL import Image,ImageDraw,ImageFont
ROOT=Path(os.environ.get("BENCHMARK_OUTPUT_ROOT", "/tmp/benchmark_outputs")) / "event_bridge" / 'figure_3_9_pose_diversity';PREV=ROOT.parent/'figure_3_9'
sel=json.loads((PREV/'selection.json').read_text());source=PREV/'source/master_FTS1.mp4'
cap=cv2.VideoCapture(str(source));cap.set(cv2.CAP_PROP_POS_FRAMES,204);images=[];crops=[]
for i in range(204,384):
 ok,f=cap.read();assert ok;im=f[200:600,400:1200,::-1].copy();images.append(im);crops.append(im[90:310,430:650])
cap.release();selected=[images[r['source_frame_index']-204][60:380,400:720] for r in sel['selected']]
hashes=[]
for col,(r,im) in enumerate(zip(sel['selected'],selected)):
 saved=np.array(Image.open(PREV/f'panels/column_{col+1:02d}_FO.png'));assert np.array_equal(im,saved)
 hashes.append(hashlib.sha256(im.tobytes()).hexdigest())
assert len(set(hashes))==6
dist=[[float(np.abs(a.astype(float)-b).mean()) for b in selected] for a in selected]
report={'source_frame_indices':[r['source_frame_index'] for r in sel['selected']],'original_pixels_match_saved_FO_panels':True,'six_distinct_raw_pixel_hashes':hashes,'pairwise_MAE':dist,'conclusion':'No duplicated frames or crop/mapping error. Instantaneous motion maxima selected similar phases of periodic finger tapping.'}
(ROOT/'duplication_diagnostic.json').write_text(json.dumps(report,indent=2))
font=ImageFont.truetype('/System/Library/Fonts/Menlo.ttc',13)
for sheet in range(3):
 canvas=Image.new('RGB',(10*150,6*168),'white');d=ImageDraw.Draw(canvas)
 for k in range(60):
  index=sheet*60+k;x=(k%10)*150;y=(k//10)*168
  canvas.paste(Image.fromarray(crops[index]).resize((148,148),Image.Resampling.LANCZOS),(x,y+20))
  d.text((x+3,y+2),f'{index+204} | {index/30:.2f}s',font=font,fill='black')
 canvas.save(ROOT/f'contact_sheet_{sheet+1}.png')
print('Confirmed distinct source indices and exact pixel mappings; contact sheets contain all180 frames.',flush=True)
