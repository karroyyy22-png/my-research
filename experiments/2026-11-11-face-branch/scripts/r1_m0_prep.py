"""R1 × 0% 余量模型：把 RetinaFace 逐脸记录复制到新目录，裁剪坐标改为 0% 余量（= 检测框本身，crop_box(margin=0)），只用 CPU。
用法: python r1_m0_prep.py OUT_DIR    （读 face_branch_data/retina/faces_retina_{val,test}.csv，不修改原文件）
"""
import os, sys
import pandas as pd
from step2_build_dataset import crop_box

SRC = '${FACE_ROOT}/retina'
out = sys.argv[1]; os.makedirs(out, exist_ok=False)
for sp in ['val', 'test']:
    d = pd.read_csv(f'{SRC}/faces_retina_{sp}.csv', keep_default_na=False, dtype={'meta_indices': str, 'fake_type': str})
    cb = [crop_box((r.x1, r.y1, r.x2, r.y2), r.W, r.H, margin=0.0) for r in d.itertuples()]
    d[['cx1', 'cy1', 'cx2', 'cy2']] = cb
    assert (d.cx1 == d.x1).all() and (d.cy1 == d.y1).all() and (d.cx2 == d.x2).all() and (d.cy2 == d.y2).all()
    d.to_csv(f'{out}/faces_retina_{sp}.csv', index=False)
    print(sp, len(d), 'faces；0% 余量裁剪框 = 检测框', flush=True)
