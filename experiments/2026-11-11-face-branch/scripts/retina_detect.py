"""RetinaFace（ResNet-50，biubug6/Pytorch_Retinaface 权重，经 facexlib 加载）对 DGM4 原图做人脸检测（GPU；asap_face 环境）。

设置事先固定（不在 val/test 上调）：
  置信度阈值 CONF = 0.8（facexlib 默认值）    NMS IoU 阈值 NMS = 0.4（RetinaFace 原实现默认值）
  原图尺寸直接检测（use_origin_size=True，不缩放）；检测框裁到图像范围内，四舍五入成整数像素
  最小人脸尺寸：框的短边 >= MIN_SIDE = 6 像素（= val 中 mtcnn 框短边的最小值，过滤本身不去掉 mtcnn 能找到的尺寸）
  每张图检测到的人脸不设数量上限
输出: OUT/dets_{split}.pkl = {image: [(x1, y1, x2, y2, det_score), ...]}（每张唯一原图一条；没检测到为空列表）
用法: python retina_detect.py --split val --out DIR [--weights PATH]
"""
import argparse, json, os, pickle, time
import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

META = '${DATA_ROOT}/DGM4/metadata'
ROOT = '${DATA_ROOT}'
WEIGHTS = '${FACE_ROOT}/weights/detection_Resnet50_Final.pth'
CONF, NMS, MIN_SIDE = 0.8, 0.4, 6


class Imgs(Dataset):
    def __init__(self, imgs):
        self.imgs = imgs

    def __len__(self):
        return len(self.imgs)

    def __getitem__(self, i):
        return self.imgs[i], cv2.imread(f'{ROOT}/{self.imgs[i]}', cv2.IMREAD_COLOR)   # BGR，与 facexlib 约定一致


def _identity(x):
    return x


def build_detector(weights, device):
    from facexlib.detection.retinaface import RetinaFace
    net = RetinaFace(network_name='resnet50', half=False, device=device)
    sd = torch.load(weights, map_location='cpu')
    sd = {k[7:] if k.startswith('module.') else k: v for k, v in sd.items()}
    net.load_state_dict(sd, strict=True)
    return net.to(device).eval()


def postprocess(det, W, H):
    out = []
    for x1, y1, x2, y2, s in np.asarray(det)[:, :5] if len(det) else []:
        b = [int(round(min(max(v, 0), lim))) for v, lim in [(x1, W), (y1, H), (x2, W), (y2, H)]]
        if min(b[2] - b[0], b[3] - b[1]) >= MIN_SIDE:
            out.append((*b, float(s)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--split', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--weights', default=WEIGHTS); ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()
    imgs = sorted({m['image'] for m in json.load(open(f'{META}/{a.split}.json'))})
    if a.limit:
        imgs = imgs[:a.limit]
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    net = build_detector(a.weights, dev)
    dl = DataLoader(Imgs(imgs), batch_size=None, shuffle=False, num_workers=6, collate_fn=_identity)   # 不把 numpy 转成 tensor
    res, t0, nfail = {}, time.time(), 0
    with torch.no_grad():
        for k, (img, bgr) in enumerate(dl):
            if bgr is None:
                nfail += 1; res[img] = None; continue
            H, W = bgr.shape[:2]
            det = net.detect_faces(bgr, conf_threshold=CONF, nms_threshold=NMS, use_origin_size=True)
            res[img] = postprocess(det, W, H)
            if k % 5000 == 0:
                print(f'[{a.split}] {k}/{len(imgs)} {time.time() - t0:.0f}s', flush=True)
    os.makedirs(a.out, exist_ok=True)
    p = f'{a.out}/dets_{a.split}{"_limit" if a.limit else ""}.pkl'
    pickle.dump(dict(settings=dict(conf=CONF, nms=NMS, min_side=MIN_SIDE, use_origin_size=True, weights=a.weights), dets=res),
                open(p, 'wb'))
    n = np.array([len(v) for v in res.values() if v is not None])
    print(f'[{a.split}] done {len(imgs)} 张图 {time.time() - t0:.0f}s；读图失败 {nfail}；无人脸 {(n == 0).sum()}；'
          f'人脸数分布 {np.bincount(n).tolist()} -> {p}', flush=True)


if __name__ == '__main__':
    main()
