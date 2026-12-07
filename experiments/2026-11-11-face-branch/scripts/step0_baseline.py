"""第 0 步：确认基准口径（只用 CPU，只读输入）。

复现：Original 误报率 24.1%、ASAP 定位选对率 84.52%、总选第一张 65.85%、随机 41.33%、
OmniFD 候选框选择 54.90%（IoU 均值口径）/54.81%（严格）、OmniFD AUC 66.56%；
并把 ASAP 在 Original 上的误报按原因拆开。

人脸尺寸定义（沿用 failure_analysis/analyze_failures.py 与 original_fp_analysis_v2.py）：
  size = sqrt(w*h)，w/h 取 metadata 中 mtcnn 框的坐标（原图像素），分组边界 [0,32,64,128,256,inf)，左闭右开。
  另外给出 size256 = sqrt((w*256/W)*(h*256/H))，即 ASAP 拉伸到 256x256 后的几何平均边长。
"""
import json, pickle, sys
from collections import defaultdict
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

FA = '${ASAP_PRED_ROOT}'
META = '${DATA_ROOT}/DGM4/metadata'
FC = '${FACE_FEATURE_ROOT}'
OUT = sys.argv[1] if len(sys.argv) > 1 else '.'
SIZE_EDGES = [0, 32, 64, 128, 256, np.inf]
SIZE_LABELS = ['<32', '32-64', '64-128', '128-256', '>=256']


def iou_many(b, bs):
    lt = np.maximum(b[:2], bs[:, :2]); rb = np.minimum(b[2:], bs[:, 2:])
    wh = np.clip(rb - lt, 0, None); inter = wh[:, 0] * wh[:, 1]
    a1 = (b[2] - b[0]) * (b[3] - b[1]); a2 = (bs[:, 2] - bs[:, 0]) * (bs[:, 3] - bs[:, 1])
    return inter / (a1 + a2 - inter)


def main():
    meta = json.load(open(f'{META}/test.json'))
    rows = pickle.load(open(f'{FA}/preds_test_all.pkl', 'rb'))
    assert [r['meta_index'] for r in rows] == list(range(len(meta)))
    for r in rows:
        m = meta[r['meta_index']]
        assert m['image'] == r['image'] and m['fake_cls'] == r['fake_cls']
    cls = np.array([r['fake_cls'] for r in rows])
    pf = np.array([r['prob_fake'] for r in rows])
    pmc = np.stack([r['prob_mc'] for r in rows])          # FS FA TS TA
    y = (cls != 'orig').astype(int)
    print(f'[pkl] n={len(rows)} keys={list(rows[0].keys())}')

    # 1) Original 误报率 / 占全部错误比例
    pred = pf >= 0.5
    err = pred != y.astype(bool)
    orig = cls == 'orig'
    fp = orig & pred
    print(f'[A] Original 误报率 = {fp.sum()}/{orig.sum()} = {100 * fp.mean() / orig.mean():.2f}%  '
          f'占全部错误 {100 * fp.sum() / err.sum():.2f}%  (全部错误 {err.sum()})  AUC_bin={100 * roc_auc_score(y, pf):.2f}')

    # 2) 定位选对率 / 第一张 / 随机 / 最大脸
    sel, first, rnd, larg, nfs, gts = [], [], [], [], [], []
    for r, m in zip(rows, meta):
        if not m['fake_image_box']:
            continue
        mt = np.asarray(m['mtcnn_boxes'], float).reshape(-1, 4); g = np.asarray(m['fake_image_box'], float)
        match = np.where(np.all(mt == g, axis=1))[0]
        if len(match) != 1:
            print('  [warn] gt 匹配数 != 1', r['meta_index'], len(match)); continue
        gi = match[0]
        ious = iou_many(np.asarray(r['pred_box_px_xyxy'], float), mt); s = int(np.argmax(ious))
        areas = (mt[:, 2] - mt[:, 0]) * (mt[:, 3] - mt[:, 1])
        tie = (areas == areas.max()).sum() > 1
        sel.append(ious[s] > 0 and s == gi); first.append(gi == 0); rnd.append(1 / len(mt))
        larg.append((not tie) and int(np.argmax(areas)) == gi); nfs.append(len(mt))
    print(f'[B] 带框样本 {len(sel)}：ASAP 选对 {100 * np.mean(sel):.2f}%  第一张 {100 * np.mean(first):.2f}%  '
          f'随机 {100 * np.mean(rnd):.2f}%  最大脸 {100 * np.mean(larg):.2f}%')

    # 3) 尺寸定义核对：用 maxface 复现 table_D1c_orig_by_maxface
    W = np.array([r['W'] for r in rows]); H = np.array([r['H'] for r in rows])
    mx, mx256 = [], []
    for m, w_, h_ in zip(meta, W, H):
        mt = np.asarray(m['mtcnn_boxes'], float).reshape(-1, 4)
        if len(mt) == 0:
            mx.append(np.nan); mx256.append(np.nan); continue
        bw, bh = mt[:, 2] - mt[:, 0], mt[:, 3] - mt[:, 1]
        mx.append(np.sqrt((bw * bh).max())); mx256.append(np.sqrt((bw * 256 / w_ * bh * 256 / h_).max()))
    o = pd.DataFrame(dict(maxface=mx, maxface256=mx256, fp=fp, cls=cls))[orig]
    for col in ['maxface', 'maxface256']:
        o[col + '_bin'] = pd.cut(o[col], SIZE_EDGES, right=False, labels=SIZE_LABELS).astype(str)
        t = o.groupby(col + '_bin').agg(n=('fp', 'size'), n_fp=('fp', 'sum'), fp_rate=('fp', 'mean'))
        t['share_of_fp'] = t.n_fp / o.fp.sum()
        print(f'[C] Original 误报按 {col} 分组（{"原图像素" if col == "maxface" else "256 下"}）:\n{t.round(4)}')
    t.to_csv(f'{OUT}/step0_orig_fp_by_maxface256.csv')

    # 4) OmniFD
    za = np.load(f'{FC}/allbox_eval.npz'); zb = np.load(f'{FC}/boxselect_eval.npz')
    print(f'[D] allbox keys={za.files} n={len(za["scores"])}  boxselect keys={zb.files} n={len(zb["scores"])}')
    per = defaultdict(dict)
    for (si, bi), s in zip(za['items'].tolist(), za['scores'].tolist()):
        per[si][bi] = s
    bad_idx = [si for si, d in per.items() if sorted(d) != list(range(len(meta[si]['mtcnn_boxes'])))]
    print(f'    allbox 覆盖样本 {len(per)}（test 中有脸样本 {sum(len(m["mtcnn_boxes"]) > 0 for m in meta)}），'
          f'框索引与 mtcnn_boxes 不一致的样本 {len(bad_idx)}；items[:,0] 最大值 {za["items"][:, 0].max()}')
    print(f'    boxselect 旧口径 IoU 均值: omni={100 * zb["omni"].mean():.2f}%  first={100 * zb["first"].mean():.2f}%')
    # 严格选对
    sc_strict = []
    for si, d in per.items():
        g = meta[si]['fake_image_box']
        if not g:
            continue
        mb = meta[si]['mtcnn_boxes']; sc = np.array([d[k] for k in range(len(mb))])
        sc_strict.append(mb[int(sc.argmax())] == g)
    print(f'    OmniFD 严格选对率（allbox）= {100 * np.mean(sc_strict):.2f}%  n={len(sc_strict)}')
    # AUC 口径
    s_old = np.load(f'{FC}/score.npy'); l_old = np.load(f'{FC}/labels.npy')
    print(f'    旧 score.npy/labels.npy: n={len(s_old)} 正例 {int(l_old.sum())}  AUC={100 * roc_auc_score(l_old, s_old):.2f}%')
    keep = np.isin(cls, ['orig', 'face_swap', 'face_attribute'])
    idx = [i for i in np.where(keep)[0] if i in per]
    yy = np.array([cls[i] != 'orig' for i in idx]).astype(int)
    first_s = np.array([per[i][0] for i in idx]); max_s = np.array([max(per[i].values()) for i in idx])
    print(f'    allbox 复算（orig+纯FS+纯FA，有脸样本 n={len(idx)}，正例 {yy.sum()}）: '
          f'第一张脸 AUC={100 * roc_auc_score(yy, first_s):.2f}%  每图最高分 AUC={100 * roc_auc_score(yy, max_s):.2f}%')

    # 5) Original 误报拆分
    img = (pmc[:, 0] >= 0.5) | (pmc[:, 1] >= 0.5); txt = (pmc[:, 2] >= 0.5) | (pmc[:, 3] >= 0.5)
    groups = {'只因图像侧': img & ~txt, '只因文本侧': txt & ~img, '两侧都有': img & txt, '四维都<0.5但判假': ~img & ~txt}
    rec = []
    for k, m in groups.items():
        n = int((fp & m).sum())
        rec.append(dict(group=k, n=n, share_of_orig_fp=n / fp.sum(), rate_over_orig=n / orig.sum()))
    img_fp = fp & img
    rec.append(dict(group='ASAP 图像侧误报(只因图像+两侧)', n=int(img_fp.sum()), share_of_orig_fp=img_fp.sum() / fp.sum(),
                    rate_over_orig=img_fp.sum() / orig.sum()))
    rec.append(dict(group='ASAP 整体误报', n=int(fp.sum()), share_of_orig_fp=1.0, rate_over_orig=fp.sum() / orig.sum()))
    # 未判假但多标签图像侧>=0.5 的 Original（仅参考）
    rec.append(dict(group='(参考) Original 中 FS/FA>=0.5 不论二分类', n=int((orig & img).sum()), share_of_orig_fp=np.nan,
                    rate_over_orig=(orig & img).sum() / orig.sum()))
    t = pd.DataFrame(rec); print('[E] Original 误报拆分:\n', t.round(4).to_string(index=False))
    t.to_csv(f'{OUT}/step0_orig_fp_breakdown.csv', index=False, encoding='utf-8-sig')
    img_pos = np.char.startswith(cls.astype(str), 'face_')
    print(f'[F] ASAP 图像侧检出率（含 FS/FA 样本中 FS 或 FA>=0.5）= {100 * img[img_pos].mean():.2f}%  n={img_pos.sum()}')


if __name__ == '__main__':
    main()
