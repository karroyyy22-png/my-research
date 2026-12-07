"""统一评估口径（R0 / R1 / R2 共用）。CPU；每个方法先在 val 上做完所有决定并写入 JSON，再读一次 test。

输入（每个方法）：val / test 上每个样本的候选框及逐脸分数 {meta_index: [((x1,y1,x2,y2), score), ...]}，
框为原图像素 xyxy；没有检测到人脸的样本可以缺省（视为无候选框）。

指标（"照片被改的样本" = fake_cls 以 face_ 开头，即含 FS/FA，test 26,904 条）：
  照片侧 TPR            照片被改样本中图像分 >= val 阈值的比例
  Original FPR          Original 样本中图像分 >= 同一阈值的比例（照片侧）；另列整体 = 照片侧 OR ASAP max(TS,TA) >= 0.5
                        TPR 目标 = 原 ASAP 在 val 上的照片侧检出率（max(FS,FA) >= 0.5），阈值在 val 上按该目标定
  人脸召回率            照片被改样本中，存在某个候选框与 fake_image_box 的 IoU >= 0.5 的比例
  选对率（端到端）      照片被改样本中，被选中的框（逐脸分数最高者）与 GT 的 IoU >= 0.5 的比例；无候选框算选错
  选对率（条件）        同上，只在人脸召回成功的样本上算
  端到端平均 IoU        照片被改样本中 IoU(被选框, GT) 的均值，无候选框记 0；不经过 ASAP 的判断。
                        ASAP 在同一子集上用自己的预测框算一遍（= 官方 iou_official 在该子集上的均值）
  全量 IoU（参考）      沿用 step4 [4b] 规则：全部 50,705 条 test，ASAP max(FS,FA) >= 0.5 时用被选框代替 ASAP 框
                        （无 GT 的样本记 0；无候选框时保留 ASAP 自己的框），其余样本用官方 IoU；与官方 74.43 对比
图像分：人脸分支 = 各候选框分数的 max（无候选框记 0）；融合 = wavg_logit(ASAP max(FS,FA), 人脸 max)，w 由 val 5 折 CV AUC 定。
"""
import json
import numpy as np
import step4_eval as s4

IOU_T = 0.5


def iou_xyxy(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    x1, y1 = max(a[0], b[0]), max(a[1], b[1]); x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def img_score(cands, n):
    return np.array([max((s for _, s in cands[i]), default=0.0) if i in cands else 0.0 for i in range(n)])


def pick(cands, i):
    """逐脸分数最高的框；并列取第一个；无候选框返回 None"""
    c = cands.get(i) or []
    return max(c, key=lambda t: t[1])[0] if c else None


def has_cand(cands, n):
    return np.array([bool(cands.get(i)) for i in range(n)])


def fuse(w, asap_s, f, has):
    """wavg_logit；没有检测到任何人脸的图片只用 ASAP 的分数（logit(ASAP)）"""
    za = s4.logit(asap_s)
    return np.where(has, w * za + (1 - w) * s4.logit(f), za)


def wavg_cv(asap_s, f, has, y, seed=2026):
    from sklearn.model_selection import StratifiedKFold
    skf = StratifiedKFold(5, shuffle=True, random_state=seed); res = []
    for w in np.round(np.arange(0, 1.0001, 0.05), 2):
        s = fuse(w, asap_s, f, has)
        res.append((float(w), float(np.mean([s4.auc(y[te], s[te]) for _, te in skf.split(s, y)]))))
    return res


def asap_target_tpr(va_sp):
    return float((va_sp.asap_img[va_sp.pos] >= .5).mean())


def decide_on_val(name, va_sp, val_cands, target):
    f = img_score(val_cands, va_sp.n); y = va_sp.pos.astype(int)
    thr_face = s4.thr_for_det(f[va_sp.pos], target)
    has = has_cand(val_cands, va_sp.n)
    fz = wavg_cv(va_sp.asap_img, f, has, y)
    w, cv = max(fz, key=lambda t: t[1])
    fused = fuse(w, va_sp.asap_img, f, has)
    return dict(method=name, target_tpr_from_ASAP_val=target, val_img_auc_face=s4.auc(y, f), threshold_face=thr_face,
                val_tpr_face=float((f[va_sp.pos] >= thr_face).mean()), fusion_choice=f'wavg_logit(w_asap={w})', fusion_w=w,
                fusion_cv_auc=cv, threshold_fused=s4.thr_for_det(fused[va_sp.pos], target),
                n_val_no_cand=int(sum(not val_cands.get(i) for i in range(va_sp.n))))


def localization(te_sp, cands, match='iou'):
    """照片被改样本上的逐样本定位结果。match='iou'：IoU >= 0.5 算选对；'exact'：被选框与 GT 坐标完全相同才算（旧口径）"""
    rows = []
    for i in np.where(te_sp.pos)[0]:
        g = te_sp.meta[i]['fake_image_box']; c = cands.get(i) or []
        ious = [iou_xyxy(b, g) for b, _ in c]
        sel = pick(cands, i); si = iou_xyxy(sel, g) if sel is not None else 0.0
        ok = (sel is not None and tuple(sel) == tuple(g)) if match == 'exact' else si >= IOU_T
        rows.append((i, len(c) > 0, max(ious, default=0.0) >= IOU_T, ok, si))
    a = np.array(rows, dtype=object)
    return dict(idx=a[:, 0].astype(int), has=a[:, 1].astype(bool), recall=a[:, 2].astype(bool),
                correct=a[:, 3].astype(bool), iou=a[:, 4].astype(float))


def evaluate(name, te_sp, test_cands, dec):
    """test 只读一次：返回一行指标（比例，未乘 100）"""
    f = img_score(test_cands, te_sp.n)
    has = has_cand(test_cands, te_sp.n)
    fused = fuse(dec['fusion_w'], te_sp.asap_img, f, has)
    txt = np.stack([a['prob_mc'] for a in te_sp.asap])[:, 2:].max(1) >= .5
    pos, orig = te_sp.pos, te_sp.orig
    L = localization(te_sp, test_cands)
    iou_off = np.array([a['iou_official'] for a in te_sp.asap])
    full = iou_off.copy(); full_keep = iou_off.copy()   # full：无候选框时输出空框（主口径）；full_keep：无候选框时保留 ASAP 框
    for i in np.where(te_sp.asap_img >= .5)[0]:
        sel = pick(test_cands, i); g = te_sp.meta[i]['fake_image_box']
        if sel is None:
            full[i] = 0.0 if g else 1.0                 # 官方规则：有 GT 时空框 IoU=0；无 GT 时空框 IoU=1
            continue
        full[i] = full_keep[i] = iou_xyxy(sel, g) if g else 0.0
    ff, fu = f >= dec['threshold_face'], fused >= dec['threshold_fused']
    return {'方法': name, '照片被改样本数': int(pos.sum()), 'Original 样本数': int(orig.sum()),
            '图像级AUC(人脸)': s4.auc(pos.astype(int), f), '照片侧TPR(人脸)': ff[pos].mean(), 'Original FPR 照片侧(人脸)': ff[orig].mean(),
            'Original FPR 整体(人脸)': (ff | txt)[orig].mean(),
            '图像级AUC(融合)': s4.auc(pos.astype(int), fused), '照片侧TPR(融合)': fu[pos].mean(),
            'Original FPR 照片侧(融合)': fu[orig].mean(), 'Original FPR 整体(融合)': (fu | txt)[orig].mean(),
            '人脸召回率': L['recall'].mean(), '选对率(端到端)': L['correct'].mean(),
            '选对率(条件)': L['correct'][L['recall']].mean(), '端到端平均IoU': L['iou'].mean(),
            'ASAP 同子集平均IoU(自身框,像素)': np.mean([iou_xyxy(te_sp.asap[i]['pred_box_px_xyxy'], te_sp.meta[i]['fake_image_box'])
                                                 for i in np.where(pos)[0]]),
            'ASAP 同子集平均IoU(自身框,官方)': iou_off[pos].mean(),'官方IOU_score(替换后)': full.mean(), '官方IOU_score(替换后,漏检保留ASAP框)': full_keep.mean(), 'ASAP 全量IoU(官方)': iou_off.mean(),
            '无候选框的照片被改样本': int((~L['has']).sum()), '无候选框的样本(全部test)': int((~has).sum())}


def r0_cands(run, faces, split_name, _n):
    """R0：metadata 的 mtcnn_boxes + 人脸分支（30% 余量）分数"""
    path = f'{run}/val_scores_best.csv' if split_name == 'val' else f'{run}/scores_test.csv'
    ps = s4.per_sample(s4.load_face_scores(path, faces))
    return {i: list(d.items()) for i, d in ps.items()}


def asap_row(te_sp):
    txt = np.stack([a['prob_mc'] for a in te_sp.asap])[:, 2:].max(1) >= .5
    flag = te_sp.asap_img >= .5; P = np.where(te_sp.pos)[0]
    return {'方法': '原 ASAP（参考）', '照片被改样本数': int(te_sp.pos.sum()), 'Original 样本数': int(te_sp.orig.sum()),
            '端到端平均IoU': np.mean([iou_xyxy(te_sp.asap[i]['pred_box_px_xyxy'], te_sp.meta[i]['fake_image_box']) for i in P]),
            'ASAP 全量IoU(官方)': np.mean([a['iou_official'] for a in te_sp.asap]),
            '图像级AUC(人脸)': s4.auc(te_sp.pos.astype(int), te_sp.asap_img),
            '照片侧TPR(人脸)': flag[te_sp.pos].mean(), 'Original FPR 照片侧(人脸)': flag[te_sp.orig].mean(),
            'Original FPR 整体(人脸)': (flag | txt)[te_sp.orig].mean()}


def run(name, val_cands, test_cands, out, tag):
    """完整流程：Part A 只用 val，决定写入 {tag}_val_decisions.json 后才读 test（Part B 只读一次）"""
    va_sp, te_sp = s4.Split('val'), s4.Split('test')
    dec = decide_on_val(name, va_sp, val_cands, asap_target_tpr(va_sp))
    json.dump(dec, open(f'{out}/{tag}_val_decisions.json', 'w'), indent=1, ensure_ascii=False)
    print('[A] val 决定', json.dumps(dec, ensure_ascii=False, indent=1), flush=True)
    tc = test_cands() if callable(test_cands) else test_cands
    return te_sp, tc, evaluate(name, te_sp, tc, dec)


def main():
    """用法:
      python eval_unified.py r0 FACE_RUN_DIR RESULTS_DIR OUT_DIR
      python eval_unified.py pkl NAME TAG VAL_CANDS.pkl TEST_CANDS.pkl OUT_DIR   （R1/R2：{meta_index: [((x1,y1,x2,y2), score), ...]}）
    """
    import sys, pickle
    import pandas as pd
    mode = sys.argv[1]
    if mode == 'r0':
        frun, res, out = sys.argv[2:5]
        faces = pd.read_csv(f'{res}/faces.csv', keep_default_na=False, dtype={'fake_type': str, 'meta_indices': str})
        name, tag = 'R0（metadata mtcnn_boxes）', 'R0'
        vc = r0_cands(frun, faces, 'val', None); tc = lambda: r0_cands(frun, faces, 'test', None)
    else:
        name, tag, vp, tp, out = sys.argv[2:7]
        vc = pickle.load(open(vp, 'rb')); tc = lambda: pickle.load(open(tp, 'rb'))
    te_sp, tc, row = run(name, vc, tc, out, tag)
    t = pd.DataFrame([row, asap_row(te_sp)]); t.to_csv(f'{out}/{tag}_unified.csv', index=False, encoding='utf-8-sig')
    print('\n[B] test\n', t.set_index('方法').T.to_string())
    Le, Li = localization(te_sp, tc, 'exact'), localization(te_sp, tc, 'iou')
    diff = dict(exact_correct=float(Le['correct'].mean()), iou_correct=float(Li['correct'].mean()),
                n_iou_only=int((Li['correct'] & ~Le['correct']).sum()), n_exact_only=int((Le['correct'] & ~Li['correct']).sum()),
                n=int(len(Le['correct'])))
    json.dump(diff, open(f'{out}/{tag}_exact_vs_iou.json', 'w'), indent=1)
    print(f'\n[{tag}] 选对判定：完全相同 vs IoU>=0.5', diff)
    if mode == 'r0':
        pix = np.array([iou_xyxy(te_sp.asap[i]['pred_box_px_xyxy'], te_sp.meta[i]['fake_image_box']) for i in np.where(te_sp.pos)[0]])
        off = np.array([te_sp.asap[i]['iou_official'] for i in np.where(te_sp.pos)[0]])
        bad = np.abs(pix - off) > 1e-3
        x1zero = np.array([te_sp.meta[i]['fake_image_box'][0] == 0 for i in np.where(te_sp.pos)[0]])
        print(f'[自检] ASAP 照片被改子集：像素 IoU 均值 {pix.mean():.6f} vs 官方 {off.mean():.6f}；|Δ|>1e-3 的样本 {int(bad.sum())} 个，'
              f'其中 GT x1=0 {int((bad & x1zero).sum())} 个、官方=1 像素=0 {int((bad & (off == 1) & (pix == 0)).sum())} 个；'
              f'其余样本 max|Δ| {np.abs(pix - off)[~bad].max():.2e}')
        print('       （test.py box_iou(test=True) 只看 GT 的第一列是否为 0 判"无 GT 框"：GT 贴左边缘 x1=0 且 ASAP 输出空框时官方 IoU 记 1）')


if __name__ == '__main__':
    main()
