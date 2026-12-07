"""定位对比口径核对（只用 CPU，只读已有结果；输出写到 OUT_DIR）。

(a) README 第 4 节 ASAP 选对率 84.52% 的算法（step4_eval.py 第 230–238 行）：在 metadata mtcnn_boxes 中取与 ASAP 预测框 IoU 最大的框，
    该框 == GT 且 IoU > 0 算选对 —— 不是 IoU(ASAP 框, GT) >= 0.5。这里先复现 84.52%。
(b) ASAP 空框 / 缩到角上的数量（26,904 个照片被改样本）。
    空框：ASAP 预测框面积 < 1 px²（原图像素）；
    缩到角上：非空框，且框中心落在原图左上角 5%×5% 区域内（x_c < 0.05W 且 y_c < 0.05H）；
    "无有效框" = 空框 或 缩到角上。另列面积占原图 < 1e-6 / < 0.1% 的数量作参考。
(c) ASAP 与人脸分支（R1，RetinaFace 候选框 + 逐脸分数最高者）的选对率（IoU >= 0.5，像素坐标），四种分母：
    ① 全部；② ASAP 有有效框；③ 各方法自己判假（ASAP：max(FS,FA) >= 0.5；人脸分支：融合分数 >= val 阈值）；④ 两者都判假。
用法: nice -n 19 python loc_protocol_check.py OUT_DIR
"""
import json, os, pickle, sys
import numpy as np
import pandas as pd
import poster_figs as P

CORNER = 0.05


def main():
    out = sys.argv[1]; os.makedirs(out, exist_ok=True)
    dec = json.load(open(P.DEC)); w = dec['fusion_w']
    meta = json.load(open(P.META)); a = pickle.load(open(P.PREDS, 'rb')); c = pickle.load(open(P.CANDS, 'rb'))
    n = len(meta)
    cls = np.array([m['fake_cls'] for m in meta]).astype(str); pos = np.char.startswith(cls, 'face_')
    pmc = np.stack([x['prob_mc'] for x in a]); asap = pmc[:, :2].max(1)
    face = np.array([max((v for _, v in c.get(i) or []), default=0.0) for i in range(n)])
    has = np.array([bool(c.get(i)) for i in range(n)])
    fused = np.where(has, w * P.logit(asap) + (1 - w) * P.logit(face), P.logit(asap))
    a_flag, f_flag = asap >= .5, fused >= dec['threshold_fused']
    sel = [max(c[i], key=lambda t: t[1])[0] if has[i] else None for i in range(n)]
    gt = [m['fake_image_box'] for m in meta]
    B = np.stack([x['pred_box_px_xyxy'] for x in a]).astype(float)
    W = np.array([x['W'] for x in a], float); H = np.array([x['H'] for x in a], float)
    area = np.clip(B[:, 2] - B[:, 0], 0, None) * np.clip(B[:, 3] - B[:, 1], 0, None); frac = area / (W * H)
    empty = area < 1.0
    cx, cy = (B[:, 0] + B[:, 2]) / 2 / W, (B[:, 1] + B[:, 3]) / 2 / H
    corner = ~empty & (cx < CORNER) & (cy < CORNER)
    novalid = empty | corner
    iou_a = np.array([P.iou(B[i].tolist(), gt[i]) for i in range(n)])
    iou_f = np.array([P.iou(sel[i], gt[i]) for i in range(n)])
    # step4_eval 的 84.52% 口径（逐行照搬第 231–237 行）
    old = np.zeros(n, bool)
    for i in np.where(pos)[0]:
        mt = np.asarray(meta[i]['mtcnn_boxes'], float); g = np.asarray(gt[i], float)
        gi = int(np.where(np.all(mt == g, axis=1))[0][0]); ar = (mt[:, 2] - mt[:, 0]) * (mt[:, 3] - mt[:, 1])
        pb = B[i]; lt = np.maximum(pb[:2], mt[:, :2]); rb = np.minimum(pb[2:], mt[:, 2:]); wh = np.clip(rb - lt, 0, None)
        inter = wh[:, 0] * wh[:, 1]; ious = inter / ((pb[2] - pb[0]) * (pb[3] - pb[1]) + ar - inter); s = int(np.argmax(ious))
        old[i] = ious[s] > 0 and s == gi
    assert abs(old[pos].mean() - 0.8452274754683319) < 1e-12, old[pos].mean()
    assert abs((iou_f[pos] >= .5).mean() - 0.962496) < 5e-6
    gt_corner = np.array([((g[0] + g[2]) / 2 / W[i] < CORNER) and ((g[1] + g[3]) / 2 / H[i] < CORNER) for i, g in enumerate(gt) if g])

    # (b)
    Np = int(pos.sum())
    tb = pd.DataFrame([
        dict(rule='空框：面积 < 1 px²', n=int((pos & empty).sum())),
        dict(rule='缩到角上：非空，框中心在左上角 5%×5% 内', n=int((pos & corner).sum())),
        dict(rule='无有效框 = 空框 ∪ 缩到角上（主口径）', n=int((pos & novalid).sum())),
        dict(rule='（参考）面积 < 原图 1e-6', n=int((pos & (frac < 1e-6)).sum())),
        dict(rule='（参考）面积 < 原图 0.1%', n=int((pos & (frac < 1e-3)).sum())),
        dict(rule='（参考）GT 框中心在左上角 5%×5% 内', n=int(gt_corner.sum())),
    ])
    tb['pct_of_26904'] = tb.n / Np * 100
    extra = dict(novalid_and_asap_flag=int((pos & novalid & a_flag).sum()),
                 novalid_old_correct=int((pos & novalid & old).sum()), novalid_iou_ge05=int((pos & novalid & (iou_a >= .5)).sum()))

    # (c)
    A, F, O = iou_a >= .5, iou_f >= .5, old
    subsets = [('① 全部照片被改样本', pos), ('② ASAP 有有效框（非空、非缩角）', pos & ~novalid),
               ('②\' ASAP 非空框（只去掉面积 < 1 px²）', pos & ~empty),
               ('③a ASAP 判假（max(FS,FA) ≥ 0.5）', pos & a_flag), ('③b 融合判假（≥ val 阈值 %.4f）' % dec['threshold_fused'], pos & f_flag),
               ('④ 两者都判假', pos & a_flag & f_flag), ('④\' 两者都判假且 ASAP 有有效框', pos & a_flag & f_flag & ~novalid)]
    rows = []
    for name, m in subsets:
        rows.append({'子集': name, '分母': int(m.sum()), 'ASAP IoU≥0.5': A[m].mean() * 100, '人脸分支 IoU≥0.5': F[m].mean() * 100,
                     '差 (pt)': (F[m].mean() - A[m].mean()) * 100, 'ASAP 旧口径(84.52 的算法)': O[m].mean() * 100})
    tc = pd.DataFrame(rows)
    own = pd.DataFrame([dict(方法='ASAP', 分母='ASAP 判假', n=int((pos & a_flag).sum()), 选对率=A[pos & a_flag].mean() * 100,
                             占全部=(A & a_flag)[pos].mean() * 100),
                        dict(方法='人脸分支（融合判假）', 分母='融合判假', n=int((pos & f_flag).sum()), 选对率=F[pos & f_flag].mean() * 100,
                             占全部=(F & f_flag)[pos].mean() * 100)])
    tb.to_csv(f'{out}/b_empty_boxes.csv', index=False, encoding='utf-8-sig')
    tc.to_csv(f'{out}/c_selection_by_subset.csv', index=False, encoding='utf-8-sig')
    own.to_csv(f'{out}/c3_own_flag.csv', index=False, encoding='utf-8-sig')
    json.dump(extra, open(f'{out}/b_extra.json', 'w'), indent=1)
    pd.set_option('display.width', 250)
    print('[a] 复现 84.52%:', round(old[pos].mean() * 100, 4), ' ASAP IoU>=0.5:', round(A[pos].mean() * 100, 4),
          ' 人脸分支 IoU>=0.5:', round(F[pos].mean() * 100, 4))
    print('[b]\n', tb.round(2).to_string(index=False), '\n', extra)
    print('[c]\n', tc.round(2).to_string(index=False))
    print('[c③ 各自判假]\n', own.round(2).to_string(index=False))


if __name__ == '__main__':
    main()
