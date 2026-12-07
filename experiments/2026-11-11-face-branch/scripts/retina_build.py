"""RetinaFace 检测结果 -> 逐脸记录、裁剪、候选框（只用 CPU）。

子命令:
  records SPLIT DETS_PKL OUT     生成 OUT/faces_retina_{split}.csv 和 OUT/retina_stats_{split}.json
  crop    SPLIT OUT CROP_DIR [N] 按 30% 余量裁剪（与 R0 相同的 crop_box / PNG 无损 / 文件名 = sha1(image|x1,y1,x2,y2)）
  cands   SPLIT OUT SCORES_CSV   逐脸分数 -> OUT/cands_{split}.pkl = {meta_index: [((x1,y1,x2,y2), score), ...]}
                                 （没检测到任何人脸的样本不出现，eval_unified 视为无候选框：分数 0、不输出框、融合只用 ASAP）
标签（按样本的 fake_image_box；一张图可能被多个样本引用，按样本分别判断）:
  IoU >= 0.5 -> 假脸（1）；IoU < 0.3 -> 真脸（0）；0.3 ~ 0.5 -> 不参与训练（-1）。没有 fake_image_box 的样本中所有脸为真。
  逐脸记录的 label 取引用它的各样本中的标签；不一致时记 label_conflict=True（label 取最大值）。
  val/test 的逐脸 AUC 只用 label in {0,1} 的脸；R1 的定位/系统指标只用逐样本候选框，不依赖这里的逐脸标签。
"""
import json, os, pickle, sys
from collections import defaultdict
from multiprocessing import Pool
import numpy as np
import pandas as pd
from step2_build_dataset import META, crop_box, crop_path, face_key, _crop_one

RES = '${EXP_ROOT}/results'
POS_T, NEG_T = 0.5, 0.3


def iou(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1); u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def lab_of(v):
    return 1 if v >= POS_T else (0 if v < NEG_T else -1)


def cmd_records(split, dets_pkl, out):
    D = pickle.load(open(dets_pkl, 'rb')); dets = D['dets']
    meta = json.load(open(f'{META}/{split}.json'))
    sz = pd.read_csv(f'{RES}/image_sizes.csv'); wh = dict(zip(sz.image, zip(sz.W, sz.H)))
    recs = {}
    for i, m in enumerate(meta):
        if m['image'] not in dets:          # 只在 --limit 冒烟测试时出现
            continue
        g = m['fake_image_box'] or None
        ftype = 'FS' if m['fake_cls'].startswith('face_swap') else ('FA' if m['fake_cls'].startswith('face_attribute') else '')
        for k, (x1, y1, x2, y2, s) in enumerate(dets[m['image']] or []):
            b = (x1, y1, x2, y2); v = iou(b, g) if g else 0.0; lab = lab_of(v)
            key = (m['image'], b)
            if key not in recs:
                W, H = wh[m['image']]; cb = crop_box(b, W, H)
                recs[key] = dict(face_key=face_key(m['image'], b), image=m['image'], x1=x1, y1=y1, x2=x2, y2=y2, W=W, H=H,
                                 cx1=cb[0], cy1=cb[1], cx2=cb[2], cy2=cb[3], det_score=s, det_rank=k,
                                 n_det=len(dets[m['image']]), size=float(np.sqrt((x2 - x1) * (y2 - y1))),
                                 labels={lab}, fake_type=ftype if lab == 1 else '', iou_gt_max=v, meta_indices=[i])
            else:
                r = recs[key]; r['labels'].add(lab); r['meta_indices'].append(i); r['iou_gt_max'] = max(r['iou_gt_max'], v)
                if lab == 1:
                    r['fake_type'] = ftype
    df = pd.DataFrame(recs.values())
    df['label_conflict'] = df.labels.map(len) > 1
    df['label'] = df.labels.map(max); df = df.drop(columns='labels')
    df['meta_indices'] = df.meta_indices.map(lambda l: ' '.join(map(str, l)))
    df.to_csv(f'{out}/faces_retina_{split}.csv', index=False)
    # ---- 统计（按唯一原图） ----
    meta = [m for m in meta if m['image'] in dets]
    imgs = sorted({m['image'] for m in meta}); nmt = {m['image']: len(m['mtcnn_boxes']) for m in meta}
    nd = np.array([len(dets[im] or []) for im in imgs]); nm = np.array([nmt[im] for im in imgs])
    mt_rec = [max([iou(b, d[:4]) for d in (dets[m['image']] or [])], default=0) >= .5
              for m in {m['image']: m for m in meta}.values() for b in m['mtcnn_boxes']]
    st = dict(split=split, settings=D['settings'], n_images=len(imgs), n_read_fail=int(sum(dets[im] is None for im in imgs)),
              n_images_no_face=int((nd == 0).sum()), n_det_dist=np.bincount(nd).tolist(), n_det_total=int(nd.sum()),
              n_mtcnn_total=int(nm.sum()), n_det_minus_mtcnn_dist={int(k): int(v) for k, v in zip(*np.unique(nd - nm, return_counts=True))},
              frac_det_eq_mtcnn=float((nd == nm).mean()), frac_det_gt_mtcnn=float((nd > nm).mean()), frac_det_lt_mtcnn=float((nd < nm).mean()),
              mtcnn_box_matched_iou50=float(np.mean(mt_rec)),
              n_unique_faces=len(df), face_label_counts={int(k): int(v) for k, v in df.label.value_counts().items()},
              n_label_conflict=int(df.label_conflict.sum()))
    json.dump(st, open(f'{out}/retina_stats_{split}.json', 'w'), indent=1, ensure_ascii=False)
    print(json.dumps(st, ensure_ascii=False))


def cmd_crop(split, out, crop_dir, nproc=8):
    df = pd.read_csv(f'{out}/faces_retina_{split}.csv', keep_default_na=False, dtype={'meta_indices': str})
    u = df.drop_duplicates('face_key')
    jobs = [(img, [(r.face_key, (r.cx1, r.cy1, r.cx2, r.cy2)) for r in g.itertuples()], crop_dir) for img, g in u.groupby('image')]
    bad = 0
    with Pool(int(nproc)) as p:
        for img, n, err in p.imap_unordered(_crop_one, jobs, chunksize=16):
            if n < 0:
                bad += 1; print('[crop] FAIL', img, err, flush=True)
    miss = [k for k in u.face_key if not os.path.exists(crop_path(crop_dir, k))]
    print(f'[crop] {split}: {len(jobs)} 张原图 {len(u)} 张脸；失败 {bad}；缺失 {len(miss)}', flush=True)
    assert bad == 0 and not miss


def cmd_cands(split, out, scores_csv):
    d = pd.read_csv(scores_csv, keep_default_na=False, dtype={'meta_indices': str})
    c = defaultdict(list)
    for mi, s, b in zip(d.meta_indices, d.score, zip(d.x1, d.y1, d.x2, d.y2)):
        for i in map(int, mi.split()):
            c[i].append((tuple(int(v) for v in b), float(s)))
    pickle.dump(dict(c), open(f'{out}/cands_{split}.pkl', 'wb'))
    print(f'[cands] {split}: {len(c)} 个样本有候选框', flush=True)


if __name__ == '__main__':
    cmd, args = sys.argv[1], sys.argv[2:]
    dict(records=cmd_records, crop=cmd_crop, cands=cmd_cands)[cmd](*args)
