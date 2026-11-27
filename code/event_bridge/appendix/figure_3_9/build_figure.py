"""Compose six timestamp-paired FO/FR-B hand-region comparisons."""
from pathlib import Path
import json,hashlib
import numpy as np
from PIL import Image,ImageDraw,ImageFont
import os
OUTPUT_ROOT=Path(os.environ.get('BENCHMARK_OUTPUT_ROOT', '/tmp/benchmark_outputs'))
ROOT=OUTPUT_ROOT/'event_bridge'/'figure_3_9'
REPO=OUTPUT_ROOT
OUT=OUTPUT_ROOT/'figures'/'EventBridge'/'PipelineB'/'Frame_RateOvertime_six_motion_selected.png'
selection=json.loads((ROOT/'selection.json').read_text());mapping={r['source_frame_index']:r for r in json.loads((ROOT/'reconstruction_mapping.json').read_text())}
audited_frames=ROOT.parent/'figure_3_9_pose_diversity/audit_original_PNG'
audit=json.loads((ROOT.parent/'figure_3_9_pose_diversity/input_audit.json').read_text())
assert audit['all180_extracted_PNG_pixels_exact_to_raw_decoding']
OUT.parent.mkdir(parents=True,exist_ok=True)
images=[];records=[];panels=ROOT/'panels';panels.mkdir(parents=True,exist_ok=True)
# Same fixed spatial crop for FO and FR-B, all six columns. This is display
# framing only; motion is scored separately, on the original RGB hand ROI.
box=(400,60,720,380);x0,y0,x1,y1=box
for col,s in enumerate(selection['selected']):
 m=mapping[s['source_frame_index']];assert m['clip_time_us']==m['reconstruction_timestamp_us']==round(s['clip_time_s']*1e6)
 fo=np.array(Image.open(audited_frames/f"frame_{s['source_frame_index']:06d}.png").convert('RGB'))
 fr=np.array(Image.open(ROOT/m['reconstructed_frame']).convert('RGB'));assert fo.shape==fr.shape==(400,800,3)
 pair=[fo[y0:y1,x0:x1].copy(),fr[y0:y1,x0:x1].copy()];paths={}
 for label,img in zip(['FO','FR-B'],pair):
  path=panels/f'column_{col+1:02d}_{label}.png';Image.fromarray(img).save(path);paths[label]=str(path.relative_to(REPO))
 images.append(pair);records.append({**s,**m,'panel_files':paths})
canvas=Image.new('RGB',(2520,1080),'white');draw=ImageDraw.Draw(canvas)
font_path=os.environ.get('BENCHMARK_SERIF_FONT','/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf')
try:
 titlefont=ImageFont.truetype(font_path,61);timefont=ImageFont.truetype(font_path,54)
except OSError:
 titlefont=ImageFont.load_default();timefont=ImageFont.load_default()
left=38;gap=30;pane=382;top_y=184;bottom_y=675
draw.text((left,-8),'Original PNG frames (FO)',font=titlefont,fill='black')
draw.text((left,574),'E2VID reconstructions (FR-B)',font=titlefont,fill='black')
for col,s in enumerate(selection['selected']):
 x=left+col*(pane+gap);label=f"t = {s['clip_time_s']:.2f} s";bbox=draw.textbbox((0,0),label,font=timefont)
 draw.text((x+(pane-(bbox[2]-bbox[0]))/2,96),label,font=timefont,fill='black')
 for row,y in enumerate([top_y,bottom_y]):
  panel=Image.fromarray(images[col][row]).resize((pane,pane),Image.Resampling.LANCZOS)
  canvas.paste(panel,(x,y));draw.rectangle((x,y,x+pane-1,y+pane-1),outline='#c5c5c5',width=1)
canvas.save(OUT,dpi=(400,400))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
prov={'figure':'3.9','sample':'X01_LEFT_FTS1','original_source_identification':'Eight original RGB thumbnails matched against all six X01 left/right FT trial1 source videos; Left_FTS1 mean absolute error2.069/255, next closest7.573/255 at160x80 diagnostic resolution. Source-matching scores never used for final temporal selection.',
 'clip':'Original manifest: first source frame204;180 frames through383; nominal6 seconds; last capture5.966644s after first. t=0 is the actual first capture in this clip.',
 'selection':selection,'timing':'v2e events generated with actual Master_color capture timestamps, then E2VID evaluated on the identical (previous,current] capture intervals. Each FO/FR-B pair shares the same capture timestamp. This is internal Pipeline B correspondence, not a claim of hardware synchronization between different cameras.',
 'conversion':'Original v2e simulator,800x400,clean preset,seed42,no SuperSloMo. Original E2VID lightweight checkpoint with auto HDR,CPU.15 preceding RGB frames provide about0.5s recurrent warm-up, permitting a legitimate reconstruction at t=0. No FR-A is used.',
 'display_crop_xyxy_in_original800x400_crop':box,'display':'Same320x320 hand-region crop for every original and reconstructed panel. No per-panel reframing or intensity adjustments. Full800x400 reconstructions and original source retained. Single2520x1080 PNG,400dpi,Computer Modern external labels.',
 'rows':records,'output_image':str(OUT.relative_to(REPO)),'hashes':{str(p.relative_to(REPO)):sha(p) for p in [OUT,ROOT/'source/master_FTS1.mp4',ROOT/'source/FTS1_sync_frames.csv',ROOT/'ES-B.h5']}}
(ROOT/'figure_provenance.json').write_text(json.dumps(prov,indent=2)+'\n')
print('WROTE',OUT,Image.open(OUT).size,flush=True)
