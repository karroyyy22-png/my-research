"""用全量训练的 best.pth 给 test 全部人脸、train 子集（与训练时同一批 5000 张）打分（GPU 推理，只跑一次）。
val 分数用训练时保存的 val_scores_best.csv（同一 checkpoint）。
输出: RUN/scores_test.csv, RUN/scores_trainsub.csv（键 face_key / image+框，含 meta_indices，可映射回样本行号）
"""
import argparse
import pandas as pd
import torch
from train_face import build_model, predict

COLS = ['face_key', 'image', 'x1', 'y1', 'x2', 'y2', 'meta_indices', 'label', 'fake_type', 'bin', 'size', 'size256',
        'in_orig_image', 'n_faces', 'box_rank']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--faces', required=True); ap.add_argument('--crop_dir', required=True); ap.add_argument('--run', required=True)
    ap.add_argument('--bs', type=int, default=64); ap.add_argument('--workers', type=int, default=8)
    a = ap.parse_args()
    faces = pd.read_csv(a.faces, keep_default_na=False, dtype={'fake_type': str, 'meta_indices': str})
    tr = faces[faces.split == 'train'].reset_index(drop=True)
    trsub = tr.sample(min(5000, len(tr)), random_state=0)      # 与 train_face.py full 模式的 train 子集相同
    te = faces[faces.split == 'test'].reset_index(drop=True)
    model = build_model().cuda()
    model.load_state_dict(torch.load(f'{a.run}/best.pth', map_location='cpu'))
    for name, d in [('trainsub', trsub), ('test', te)]:
        s = predict(model, d, a.crop_dir, a.bs, a.workers, 'cuda')
        o = d[COLS].copy(); o['score'] = s
        o.to_csv(f'{a.run}/scores_{name}.csv', index=False)
        print(name, len(o), flush=True)


if __name__ == '__main__':
    main()
