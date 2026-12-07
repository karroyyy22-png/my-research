"""第 1 步：分辨率检查（只用 CPU，只读输入）。

1. 原图尺寸分布（只读图片头，不解码像素）
2. mtcnn_boxes 是否在原图范围内；带图像篡改的样本 fake_image_box 是否恰好等于某个 mtcnn 框
3. 每张候选人脸在原图与 256x256 下的尺寸（size=sqrt(w*h)，第 0 步定义）
4. 每图人脸数分布（Original / 照片被改 / 只改文字）
用法: nice -n 19 python step1_resolution.py OUT_DIR [N_PROC<=8]
输出: OUT_DIR/image_sizes.csv（每个唯一图片路径的 W,H，第 2 步复用）、step1_*.csv
"""
import json, os, sys
from multiprocessing import Pool
import numpy as np
import pandas as pd
from PIL import Image

META = '${DATA_ROOT}/DGM4/metadata'
ROOT = '${DATA_ROOT}'
SPLITS = ['train', 'val', 'test']
SIZE_EDGES = [0, 32, 64, 128, 256, np.inf]
SIZE_LABELS = ['<32', '32-64', '64-128', '128-256', '>=256']


def img_size(p):
    try:
        with Image.open(f'{ROOT}/{p}') as im:
            return p, im.size[0], im.size[1]
    except Exception as e:  # noqa
        return p, -1, -1


def cls_group(c):
    if c == 'orig':
        return 'Original'
    if c.startswith('face_'):
        return '照片被改(FS/FA)'
    return '只改文字(TS/TA)'


def main():
    out = sys.argv[1]; nproc = min(int(sys.argv[2]) if len(sys.argv) > 2 else 8, 8)
    metas = {s: json.load(open(f'{META}/{s}.json')) for s in SPLITS}
    size_csv = f'{out}/image_sizes.csv'
    if os.path.exists(size_csv):
        sz = pd.read_csv(size_csv)
    else:
        paths = sorted({m['image'] for s in SPLITS for m in metas[s]})
        print(f'reading {len(paths)} image headers with {nproc} procs', flush=True)
        with Pool(nproc) as pool:
            res = pool.map(img_size, paths, chunksize=500)
        sz = pd.DataFrame(res, columns=['image', 'W', 'H'])
        sz.to_csv(size_csv, index=False)
    print(f'[1] 读不到的图片: {(sz.W < 0).sum()}')
    wh = dict(zip(sz.image, zip(sz.W, sz.H)))

    # 1 原图尺寸分布（按唯一图片）
    q = [0, .01, .05, .1, .25, .5, .75, .9, .95, .99, 1]
    d = pd.DataFrame({'W': sz.W.quantile(q), 'H': sz.H.quantile(q), 'short': np.minimum(sz.W, sz.H).quantile(q),
                      'long': np.maximum(sz.W, sz.H).quantile(q)})
    d.index = [f'p{int(x * 100)}' for x in q]
    print('[1] 原图尺寸分位数（唯一图片）:\n', d.T.round(0).to_string())
    print(f'    短边<=256 的图片比例 {100 * (np.minimum(sz.W, sz.H) <= 256).mean():.1f}%，'
          f'恰为 256 的比例 {100 * (np.minimum(sz.W, sz.H) == 256).mean():.1f}%；最常见尺寸:\n'
          f'{sz.groupby(["W", "H"]).size().sort_values(ascending=False).head(8).to_string()}')
    d.to_csv(f'{out}/step1_image_size_quantiles.csv')

    # 2-4
    faces, imgs = [], []
    chk = dict(n_box=0, out_of_bounds=0, degenerate=0, tamper_samples=0, gt_match0=0, gt_match_gt1=0, gt_oob=0)
    for s in SPLITS:
        for i, m in enumerate(metas[s]):
            W, H = wh[m['image']]
            mt = np.asarray(m['mtcnn_boxes'], float).reshape(-1, 4)
            imgs.append(dict(split=s, meta_index=i, group=cls_group(m['fake_cls']), n_faces=len(mt), W=W, H=H))
            for k, b in enumerate(mt):
                chk['n_box'] += 1
                if b[0] < 0 or b[1] < 0 or b[2] > W or b[3] > H:
                    chk['out_of_bounds'] += 1
                if b[2] <= b[0] or b[3] <= b[1]:
                    chk['degenerate'] += 1
            if m['fake_image_box']:
                chk['tamper_samples'] += 1
                g = np.asarray(m['fake_image_box'], float)
                n = int(np.all(mt == g, axis=1).sum()) if len(mt) else 0
                chk['gt_match0'] += n == 0; chk['gt_match_gt1'] += n > 1
                chk['gt_oob'] += bool(g[0] < 0 or g[1] < 0 or g[2] > W or g[3] > H)
            # 唯一人脸（图片+框）只记一次，在下面去重
            for k, b in enumerate(mt):
                bw, bh = b[2] - b[0], b[3] - b[1]
                faces.append((s, m['image'], *b.tolist(), np.sqrt(bw * bh), np.sqrt(bw * 256 / W * bh * 256 / H),
                              W, H))
    print('[2] 框校验:', chk)
    # faces 元组: split, image, x1, y1, x2, y2, size, size256, W, H
    oob = [x for x in faces if x[2] < 0 or x[3] < 0 or x[4] > x[8] or x[5] > x[9]]
    if oob:
        f = pd.DataFrame(oob, columns=['split', 'image', 'x1', 'y1', 'x2', 'y2', 'size', 'size256', 'W', 'H'])
        f = f.drop_duplicates(['image', 'x1', 'y1', 'x2', 'y2'])
        f['over_px'] = np.maximum.reduce([-f.x1, -f.y1, f.x2 - f.W, f.y2 - f.H])
        print(f'    越界框（去重后）{len(f)} 个，越界像素数分位数 {f.over_px.quantile([.5, .9, .99, 1]).round(1).tolist()}')
        f.head(20).to_csv(f'{out}/step1_oob_examples.csv', index=False)

    fd = pd.DataFrame(faces, columns=['split', 'image', 'x1', 'y1', 'x2', 'y2', 'size', 'size256', 'W', 'H'])
    fd = fd.drop_duplicates(['image', 'x1', 'y1', 'x2', 'y2'])
    fd['scale'] = fd['size'] / fd['size256']          # 原图相对 256 的放大倍数（几何平均）
    fd['bin_orig'] = pd.cut(fd['size'], SIZE_EDGES, right=False, labels=SIZE_LABELS).astype(str)
    fd['bin256'] = pd.cut(fd['size256'], SIZE_EDGES, right=False, labels=SIZE_LABELS).astype(str)
    print(f'[3] 唯一人脸 {len(fd)} 张')
    qq = [.05, .25, .5, .75, .95]
    t = fd.groupby('bin256').agg(n=('size', 'size'), **{f'orig_p{int(x * 100)}': ('size', lambda s, x=x: s.quantile(x)) for x in qq},
                                 scale_p50=('scale', 'median'), scale_p10=('scale', lambda s: s.quantile(.1)),
                                 scale_p90=('scale', lambda s: s.quantile(.9)), frac_scale_le1=('scale', lambda s: (s <= 1.0001).mean()))
    print('    按 256 下尺寸分组，原图中的尺寸与放大倍数:\n', t.round(2).to_string())
    t.to_csv(f'{out}/step1_face_size_by_bin256.csv')
    t2 = fd.groupby('bin_orig').agg(n=('size', 'size'), size256_p50=('size256', 'median'), scale_p50=('scale', 'median'),
                                    frac_scale_le1=('scale', lambda s: (s <= 1.0001).mean()))
    print('    按原图尺寸分组（第 0 步主口径）:\n', t2.round(2).to_string())
    t2.to_csv(f'{out}/step1_face_size_by_bin_orig.csv')
    sm = fd[(fd['size'] >= 32) & (fd['size'] < 128)]
    print(f'    原图 32~128 的脸: n={len(sm)}  256 下尺寸中位数 {sm.size256.median():.1f}  放大倍数中位数 {sm.scale.median():.2f} '
          f'(p10 {sm.scale.quantile(.1):.2f}, p90 {sm.scale.quantile(.9):.2f})  放大倍数<=1 的比例 {100 * (sm.scale <= 1.0001).mean():.1f}%')
    sm2 = fd[(fd['size256'] >= 32) & (fd['size256'] < 128)]
    print(f'    256 下 32~128 的脸: n={len(sm2)}  原图尺寸中位数 {sm2["size"].median():.1f}  放大倍数中位数 {sm2.scale.median():.2f}')

    im = pd.DataFrame(imgs)
    t3 = pd.crosstab([im.split, im.group], im.n_faces.clip(upper=6).astype(str).replace('6', '6+'), margins=False)
    t3['n'] = t3.sum(axis=1)
    print('[4] 每图人脸数（按样本）:\n', t3.to_string())
    t3.to_csv(f'{out}/step1_nfaces_by_group.csv')


if __name__ == '__main__':
    main()
