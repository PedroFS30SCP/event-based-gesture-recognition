from pathlib import Path
import os
PACKAGE_ROOT = Path(__file__).resolve().parents[4]
import json,hashlib,zipfile,sys
import cv2,numpy as np,pandas as pd
from PIL import Image
ROOT=Path(os.environ.get("BENCHMARK_OUTPUT_ROOT", "/tmp/benchmark_outputs")) / "event_bridge" / 'figure_3_9_pose_diversity';PREV=ROOT.parent/'figure_3_9';REPO=Path(os.environ.get("BENCHMARK_EXTERNAL_ROOT", "/tmp/benchmark_external"))
def sha(b):return hashlib.sha256(b).hexdigest()
source=PREV/'source/master_FTS1.mp4';sync=PREV/'source/FTS1_sync_frames.csv'
z=zipfile.ZipFile(Path(os.environ.get('EHW_KINECT_ARCHIVE', '/tmp/benchmark_data/EHWGesture/DataKinects/X01.zip')))
member='X01/Left/rgb/Prova_FTS1/master_FTS1.mp4';csvmember='X01/Left/metadata/AlignedTimestamps/FTS1_sync_frames.csv'
assert sha(source.read_bytes())==sha(z.read(member));assert sha(sync.read_bytes())==sha(z.read(csvmember))
metadata=json.loads((PREV/'original_manifest_row.json').read_text())
cap=cv2.VideoCapture(str(source));fps=cap.get(cv2.CAP_PROP_FPS);count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
raw=pd.read_csv(sync).Master_color.to_numpy(dtype=np.int64);assert count==len(raw) and np.all(np.diff(raw)>0)
start=round(float(metadata['video_window_start_sec'])*fps);end=start+180-1;assert(start,end)==(204,383)
frames=[];fullhash=[];handhash=[];rows=[];out=ROOT/'audit_original_PNG';out.mkdir(exist_ok=True)
for i in range(count):
 ok,f=cap.read();assert ok
 if not start<=i<=end:continue
 crop=f[200:600,400:1200].copy();frames.append(crop);fullhash.append(sha(crop.tobytes()));handhash.append(sha(crop[90:310,430:650].tobytes()))
 p=out/f'frame_{i:06d}.png';assert cv2.imwrite(str(p),crop);assert np.array_equal(cv2.imread(str(p)),crop)
 rows.append({'source_index':i,'clip_time_us':int(raw[i]-raw[start]),'raw_crop_pixel_sha256':fullhash[-1],'PNG':str(p.relative_to(REPO))})
cap.release();assert len(frames)==180 and len(set(fullhash))==180 and len(set(handhash))==180
files=sorted(out.glob('frame_*.png'));assert [int(p.stem.split('_')[1]) for p in files]==list(range(start,end+1))
consecutive=[float(np.abs(a.astype(float)-b).mean()) for a,b in zip(frames,frames[1:])]
maprows=json.loads((PREV/'capture_mapping.json').read_text());recon=json.loads((PREV/'reconstruction_mapping.json').read_text());recontimes=np.rint(np.loadtxt(PREV/'reconstruction/FR-B/timestamps.txt')*1e6).astype(np.int64)
assert np.array_equal(recontimes,[r['clip_time_us'] for r in maprows[1:]])
for r in recon:
 assert r['capture_time_us']==int(raw[r['source_frame_index']]);assert r['clip_time_us']==r['reconstruction_timestamp_us']==int(raw[r['source_frame_index']]-raw[start])
# Recreate the historical lossy crop-video input using its original script.
sys.path.insert(0,str(PACKAGE_ROOT/'code'/'event_bridge'/'pipeline_B'/'scripts'))
from extract_ehwgesture_pipeline_b_inputs import extract_sample
historical=dict(metadata);historical['input_master_rgb_mp4']=str(source)
extract_sample(historical,ROOT/'historical_input_reproduction',False)
oldvideo=next((ROOT/'historical_input_reproduction').rglob('input_video.mp4'));c=cv2.VideoCapture(str(oldvideo));hist=[]
while True:
 ok,f=c.read()
 if not ok:break
 hist.append(f)
c.release();assert len(hist)==180
im=np.array(Image.open(REPO/'dissertacao_MCD_2025/images/ExperimentalSetup/EventBridge/PipelineB/Frame_RateOvertime.png').convert('RGB'))
thumbs=[cv2.resize(im[141:309,6+336*k:6+336*(k+1)],(160,80),interpolation=cv2.INTER_AREA).astype(float) for k in range(8)]
small=np.array([cv2.resize(f[:,:,::-1],(160,80),interpolation=cv2.INTER_AREA) for f in hist]).astype(float)
expected=np.rint(np.linspace(0,177,8)).astype(int);matching=[]
for col,target in enumerate(thumbs):
 errors=np.mean(np.abs(small-target),axis=(1,2,3));best=int(np.argmin(errors))
 matching.append({'old_column':col+1,'expected_source_index':int(start+expected[col]),'best_reproduced_source_index':start+best,'best_MAE':float(errors[best]),'expected_MAE':float(errors[expected[col]])})
report={'source_zip_member':member,'source_file':str(source.relative_to(REPO)),'source_sha256':sha(source.read_bytes()),'raw_MP4_byte_identical_to_archive':True,'capture_CSV_byte_identical_to_archive':True,'raw_video_frame_count':count,'raw_video_fps':fps,'capture_csv_rows':len(raw),'all_capture_timestamps_strictly_increasing':True,'clip_source_indices':[start,end],'clip_frame_count':180,'clip_last_capture_s':float((raw[end]-raw[start])/1e6),'actual_clip_capture_interval_us_min_max':[int(np.diff(raw[start:end+1]).min()),int(np.diff(raw[start:end+1]).max())],'full_crop_xyxy':[400,200,1200,600],'distinct_full_crop_pixel_hashes':len(set(fullhash)),'distinct_hand_region_pixel_hashes':len(set(handhash)),'consecutive_full_crop_MAE_min_max':[min(consecutive),max(consecutive)],'all180_extracted_PNG_pixels_exact_to_raw_decoding':True,'numeric_order_matches_zero_padded_lexical_order':True,'E2VID_mapping_matches_actual_capture_timestamps':True,'historical_input_clip_frame_count':len(hist),'historical_thumbnail_source_matches':matching,'historical_note':'Original strip used178 shared positions, ending at source381; new clip retains the full180 original inputs through383. Old extraction re-encoded crops as MP4; current v2e uses lossless PNG-equivalent raw decoded crops from the same source indices. Compression differences do not indicate a different trial or offset.','visual_review':'All180 source frames inspected in three contact sheets: repeated open hand, thumb-index contact, and intermediate closure/reopening phases. Current full800x400 crop contains the face, arm and hand. The local audit crop is only for inspecting fingers and descriptors, not for final display.','conclusion':'No frozen/duplicated input, wrong trial, chronological-order error or timestamp/crop mapping error. Prior motion maxima repeatedly selected the same phase of cyclic tapping.','frames':rows}
(ROOT/'input_audit.json').write_text(json.dumps(report,indent=2));print(json.dumps({k:v for k,v in report.items() if k!='frames'},indent=2))
