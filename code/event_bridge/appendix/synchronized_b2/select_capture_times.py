#!/usr/bin/env python3
"""Select RGB captures from timestamps only, with B.1 window centres as targets."""
from pathlib import Path
import os
import json
import numpy as np
ROOT=Path(os.environ.get("BENCHMARK_OUTPUT_ROOT", "/tmp/benchmark_outputs")) / "event_bridge" / 'synchronized_b2';B1=ROOT.parent/'synchronized_b1'
p=json.loads((B1/'figure_provenance.json').read_text())
m=json.loads((B1/'ES-B_frame_mapping.json').read_text())
t=np.array([round(x['event_relative_time_s']*1e6) for x in m],dtype=np.int64)
rows=[]
for r in p['rows']:
 center=(r['event_relative_window_start_us']+r['event_relative_window_end_us'])//2
 idx=int(np.argmin(abs(t-center)));assert idx>0
 rows.append({'row':r['row'],'b1_center_us':int(center),'b2_capture_us':int(t[idx]),
              'difference_us':int(t[idx]-center),'source_frame_index':m[idx]['source_frame_index'],
              'interval_start_us':int(t[idx-1]),'interval_end_us':int(t[idx]),'mapping_index':idx})
(ROOT/'selected_capture_times.json').write_text(json.dumps(rows,indent=2)+'\n')
print('Maximum deviation from B.1 centres (us):',max(abs(r['difference_us']) for r in rows))
