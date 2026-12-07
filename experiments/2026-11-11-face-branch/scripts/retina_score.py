"""用 R0 的 best.pth（30% 余量，full_20261111）给 RetinaFace 的 val / test 裁剪图打分（与 score_faces.py 相同的 predict / 预处理）。
--device cpu 时：fp32（GPU 上用 torch.cuda.amp.autocast 的 fp16，在 CPU 上不生效），torch 线程数 = --threads，DataLoader 不开子进程。
--check_r0 N：先在 R0 的 val 裁剪图上随机取 N 张脸重新打分，与 val_scores_best.csv（GPU fp16）比较，量化设备/精度差异。
输出: OUT/scores_retina_{split}.csv
用法: python retina_score.py --run RUN --out OUT --crop_dir CROP_DIR [--splits val test] [--device cpu --threads 6] [--check_r0 1000]
"""
import argparse, time, warnings
import numpy as np
import pandas as pd
import torch
from train_face import build_model, predict

warnings.filterwarnings('ignore', message='.*autocast.*')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True); ap.add_argument('--out', required=True); ap.add_argument('--crop_dir', required=True)
    ap.add_argument('--splits', nargs='+', default=['val', 'test']); ap.add_argument('--bs', type=int, default=64)
    ap.add_argument('--workers', type=int, default=8); ap.add_argument('--device', default='cuda')
    ap.add_argument('--threads', type=int, default=6); ap.add_argument('--check_r0', type=int, default=0)
    ap.add_argument('--r0_crop_dir', default='${FACE_ROOT}/crops')
    a = ap.parse_args()
    if a.device == 'cpu':
        torch.set_num_threads(a.threads); torch.set_num_interop_threads(1); a.workers = 0
    model = build_model().to(a.device)
    model.load_state_dict(torch.load(f'{a.run}/best.pth', map_location='cpu'))
    if a.check_r0:
        v = pd.read_csv(f'{a.run}/val_scores_best.csv', keep_default_na=False, dtype={'meta_indices': str, 'fake_type': str})
        v = v.sample(a.check_r0, random_state=0).reset_index(drop=True)
        t0 = time.time(); s = predict(model, v, a.r0_crop_dir, a.bs, a.workers, a.device); dt = time.time() - t0
        d = np.abs(s - v.score.values)
        print(f'[check_r0] {a.device} vs 已存 GPU 分数（{len(v)} 张 val 脸）：|Δ| max {d.max():.2e} mean {d.mean():.2e}；'
              f'0.5 判定一致率 {np.mean((s >= .5) == (v.score.values >= .5)):.4f}；速度 {len(v) / dt:.1f} 张/s', flush=True)
    for sp in a.splits:
        d = pd.read_csv(f'{a.out}/faces_retina_{sp}.csv', keep_default_na=False, dtype={'meta_indices': str, 'fake_type': str})
        t0 = time.time(); d['score'] = predict(model, d, a.crop_dir, a.bs, a.workers, a.device)
        d.to_csv(f'{a.out}/scores_retina_{sp}.csv', index=False)
        print(sp, len(d), f'{time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
