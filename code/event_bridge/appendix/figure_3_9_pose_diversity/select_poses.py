"""Deterministic farthest-point sampling on normalized hand appearance/HOG."""
from pathlib import Path
import os
import json
import cv2,numpy as np
from PIL import Image,ImageDraw,ImageFont
ROOT=Path(os.environ.get("BENCHMARK_OUTPUT_ROOT", "/tmp/benchmark_outputs")) / "event_bridge" / 'figure_3_9_pose_diversity';PREV=ROOT.parent/'figure_3_9'
assert json.loads((ROOT/'input_audit.json').read_text())['all180_extracted_PNG_pixels_exact_to_raw_decoding']
assert json.loads((ROOT/'conversion_audit.json').read_text())['v2e_regenerated_events_identical_to_stored_ES_B']
frames=json.loads((PREV/'capture_mapping.json').read_text());time={r['source_frame_index']:r['clip_time_us']/1e6 for r in frames}
files=sorted((ROOT/'audit_original_PNG').glob('frame_*.png'));images=[cv2.imread(str(p)) for p in files];indices=[int(p.stem.split('_')[1]) for p in files];times=np.array([time[i] for i in indices])
roi=(430,90,650,310);x0,y0,x1,y1=roi
hog=cv2.HOGDescriptor((64,64),(16,16),(8,8),(8,8),9);features=[]
for im in images:
 gray=cv2.cvtColor(im[y0:y1,x0:x1],cv2.COLOR_BGR2GRAY);small=cv2.resize(gray,(64,64),interpolation=cv2.INTER_AREA)
 appearance=small.astype(np.float64).ravel();appearance-=appearance.mean();appearance/=max(np.linalg.norm(appearance),1e-12)
 gradient=hog.compute(small).ravel().astype(np.float64);gradient/=max(np.linalg.norm(gradient),1e-12)
 features.append(np.concatenate([appearance,gradient])/np.sqrt(2))
x=np.array(features);distance=np.sqrt(np.maximum(0,np.sum((x[:,None,:]-x[None,:,:])**2,axis=2)))
selected=[0,len(indices)-1];trace=[];minimum_gap=.30
for _ in range(4):
 eligible=np.array([all(abs(times[i]-times[j])>=minimum_gap for j in selected) for i in range(len(indices))]);scores=distance[:,selected].min(axis=1);scores[~eligible]=-np.inf
 choice=int(np.argmax(scores));assert np.isfinite(scores[choice]);trace.append({'source_frame_index':indices[choice],'time_s':float(times[choice]),'nearest_selected_descriptor_distance':float(scores[choice])});selected.append(choice)
selected=sorted(selected);records=[{'source_frame_index':indices[i],'clip_time_s':float(times[i])} for i in selected]
report={'sample_id':'X01_LEFT_FTS1','clip_start_source_index':204,'clip_end_source_index':383,'frame_count':180,'first_time_s':0,'last_capture_time_s':float(times[-1]),'nominal_clip_duration_s':6,'method':'Greedy farthest-point sampling, seeded by both fixed endpoints, maximizes minimum Euclidean distance to already selected normalized hand descriptors. No temporal bins or motion-peak ranking. Ties use earliest index. Selected images displayed in chronological order.','descriptor':'Equal-weight concatenation of a zero-mean L2-normalized64x64 grayscale appearance vector and an L2-normalized HOG vector (16x16 blocks,8x8 stride/cells,9 orientation bins); fixed hand ROI for descriptors only.','descriptor_roi_xyxy_in_800x400':roi,'minimum_temporal_gap_s':minimum_gap,'selection_order':trace,'selected':records,'selected_pairwise_descriptor_distances':distance[np.ix_(selected,selected)].tolist(),'display':'Full original800x400 spatial field for ALL FO/FR-B panels. Descriptor ROI is never used as a final image crop.'}
(ROOT/'selection.json').write_text(json.dumps(report,indent=2));np.savez_compressed(ROOT/'pose_descriptors.npz',descriptors=x,distance=distance,times=times,source_indices=indices)
font=ImageFont.truetype('/System/Library/Fonts/Menlo.ttc',17)
canvas=Image.new('RGB',(6*240,260),'white');draw=ImageDraw.Draw(canvas)
for col,i in enumerate(selected):
 draw.text((col*240+4,4),f'{indices[i]} | {times[i]:.2f}s',font=font,fill='black')
 canvas.paste(Image.fromarray(images[i][y0:y1,x0:x1,::-1]).resize((238,238),Image.Resampling.LANCZOS),(col*240,22))
canvas.save(ROOT/'selected_pose_review.png')
print(json.dumps(report,indent=2))
