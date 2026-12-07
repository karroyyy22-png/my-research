"""第 4 步：评估（只用 CPU；test 分数只读一次，所有选择都在 val 上先定好并写入 step4_val_decisions.json）。

Part A（只用 val）:
  - 聚合方式：max / top1-top2 / top1-mean(others)，按 val 图像级 AUC 选最好的
  - 阈值：使 val 上"含 FS/FA 样本的检出率" = ASAP 在 test 上的图像侧检出率（FS 或 FA >= 0.5），max 与所选聚合各一个
  - 分数级融合：候选 (i) w*logit(ASAP max(FS,FA)) + (1-w)*logit(人脸 max)，w 网格；(ii) 2 维逻辑回归 [logit(ASAP), 人脸聚合分]，
    每种聚合各一个；全部用 val 上 5 折分层交叉验证的平均 AUC 选，选定后在全部 val 上拟合，并在 val 上定同检出率阈值
Part B（test，只跑一次）: 逐脸 AUC（含尺寸分组）、图像级 AUC、同检出率 Original 误报率、逐脸误报率、选择题定位、
  按人脸数的误报率、IoU 替换模拟、OmniFD 对照；train 子集 / val 并列。
用法: python step4_eval.py RUN_DIR RESULTS_DIR [INPUT_DIR]
  INPUT_DIR：faces.csv / lr_scores_test.csv 所在目录，默认 = RESULTS_DIR（消融时输出写到子目录，输入仍读主 results/）
"""
import json, pickle, sys
from collections import defaultdict
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

META = '${DATA_ROOT}/DGM4/metadata'
FA_DIR = '${ASAP_PRED_ROOT}'
FC = '${FACE_FEATURE_ROOT}'
SIZE_LABELS = ['<32', '32-64', '64-128', '128-256', '>=256']
AGGS = ['max', 'top1_minus_top2', 'top1_minus_mean_others']
EPS = 1e-6


def logit(p):
    p = np.clip(np.asarray(p, float), EPS, 1 - EPS); return np.log(p / (1 - p))


def auc(y, s):
    return float(roc_auc_score(y, s)) if len(np.unique(y)) == 2 else np.nan


def load_face_scores(path, faces):
    d = pd.read_csv(path, keep_default_na=False, dtype={'fake_type': str, 'meta_indices': str})
    if 'in_orig_image' not in d.columns:
        d = d.merge(faces[['face_key', 'in_orig_image', 'n_faces', 'box_rank']], on='face_key', how='left')
    d['in_orig_image'] = d.in_orig_image.astype(str) == 'True'
    return d


def per_sample(d, col='score'):
    """样本行号 -> {(x1,y1,x2,y2): score}"""
    out = defaultdict(dict)
    for mi, s, b in zip(d.meta_indices.values, d[col].values, zip(d.x1, d.y1, d.x2, d.y2)):
        for i in map(int, str(mi).split()):
            out[i][tuple(int(v) for v in b)] = float(s)
    return out


def aggregate(ps, n, how):
    v = np.zeros(n)
    for i in range(n):
        s = np.sort(np.array(list(ps[i].values())))[::-1] if i in ps else np.array([0.0])
        if how == 'max':
            v[i] = s[0]
        elif how == 'top1_minus_top2':
            v[i] = s[0] - (s[1] if len(s) > 1 else 0.0)
        else:
            v[i] = s[0] - (s[1:].mean() if len(s) > 1 else 0.0)
    return v


def face_auc_row(d, name):
    y = d.label.values; s = d.score.values
    r = dict(model_split=name, n=len(d), AUC=auc(y, s))
    for t in ['FS', 'FA']:
        m = (y == 0) | (d.fake_type.values == t); r[f'AUC_{t}'] = auc(y[m], s[m])
    for b in SIZE_LABELS:
        m = d.bin.values == b; r[f'AUC_{b}'] = auc(y[m], s[m]); r[f'n_{b}'] = int(m.sum())
    return r


def thr_for_det(score_pos, det):
    """使 mean(score_pos >= thr) 尽量等于 det"""
    s = np.sort(score_pos)[::-1]; k = int(round(det * len(s)))
    k = min(max(k, 1), len(s))
    return float(s[k - 1])


class Split:
    def __init__(self, name):
        self.meta = json.load(open(f'{META}/{name}.json'))
        self.asap = pickle.load(open(f'{FA_DIR}/preds_{name}_all.pkl', 'rb'))
        assert all(a['meta_index'] == i and a['image'] == m['image'] for i, (a, m) in enumerate(zip(self.asap, self.meta)))
        self.n = len(self.meta)
        self.cls = np.array([m['fake_cls'] for m in self.meta]).astype(str)
        self.pos = np.char.startswith(self.cls, 'face_'); self.orig = self.cls == 'orig'
        pmc = np.stack([a['prob_mc'] for a in self.asap]); self.asap_img = pmc[:, :2].max(1)
        self.asap_bin = np.array([a['prob_fake'] for a in self.asap])
        self.nf = np.array([len(m['mtcnn_boxes']) for m in self.meta])


def fusion_cv(asap_s, face_feats, y, seed=2026):
    """返回 [(name, cv_auc, spec)]"""
    skf = StratifiedKFold(5, shuffle=True, random_state=seed)
    res = []
    za = logit(asap_s); zf = logit(face_feats['max'])
    for w in np.round(np.arange(0, 1.0001, 0.05), 2):
        s = w * za + (1 - w) * zf
        res.append((f'wavg_logit(w_asap={w})', np.mean([auc(y[te], s[te]) for _, te in skf.split(za, y)]),
                    dict(kind='wavg', w=float(w))))
    for agg, f in face_feats.items():
        x = np.c_[za, logit(f) if agg == 'max' else f]
        aucs = []
        for tr, te in skf.split(x, y):
            m = LogisticRegression(max_iter=1000).fit(x[tr], y[tr]); aucs.append(auc(y[te], m.decision_function(x[te])))
        res.append((f'LR2[logit(asap), {agg}]', float(np.mean(aucs)), dict(kind='lr2', agg=agg)))
    return res


def fused_score(spec, asap_s, face_feats, lr=None):
    za = logit(asap_s)
    if spec['kind'] == 'wavg':
        return spec['w'] * za + (1 - spec['w']) * logit(face_feats['max'])
    f = face_feats[spec['agg']]; x = np.c_[za, logit(f) if spec['agg'] == 'max' else f]
    return lr.decision_function(x)


def selection(sp, ps):
    rows = []
    for i in np.where(sp.pos)[0]:
        m = sp.meta[i]; g = tuple(m['fake_image_box']); boxes = [tuple(b) for b in m['mtcnn_boxes']]
        d = ps[i]; sel = max(boxes, key=lambda b: d[b])
        rows.append(dict(meta_index=i, fake_cls=sp.cls[i], n_faces=len(boxes), correct=sel == g, sel_box=sel,
                         n_tie=sum(abs(d[b] - d[sel]) < 1e-12 for b in boxes) - 1))
    return pd.DataFrame(rows)


def main():
    run, res = sys.argv[1], sys.argv[2]
    inp = sys.argv[3] if len(sys.argv) > 3 else res
    faces = pd.read_csv(f'{inp}/faces.csv', keep_default_na=False, dtype={'fake_type': str, 'meta_indices': str})
    te_sp, va_sp = Split('test'), Split('val')
    # ASAP 在 test 上的图像侧检出率（ASAP 是固定模型，这个数字只作为目标检出率，不涉及人脸分支的任何选择）
    DET = float((te_sp.asap_img[te_sp.pos] >= 0.5).mean())

    # ================= Part A: 只用 val =================
    va = load_face_scores(f'{run}/val_scores_best.csv', faces)
    va_ps = per_sample(va)
    va_feat = {a: aggregate(va_ps, va_sp.n, a) for a in AGGS}
    y_va = va_sp.pos.astype(int)
    agg_val_auc = {a: auc(y_va, va_feat[a]) for a in AGGS}
    best_agg = max(agg_val_auc, key=agg_val_auc.get)
    thr = {a: thr_for_det(va_feat[a][va_sp.pos], DET) for a in set(['max', best_agg])}
    fz = fusion_cv(va_sp.asap_img, va_feat, y_va)
    fz_best = max(fz, key=lambda t: t[1])
    lr_fit = None
    if fz_best[2]['kind'] == 'lr2':
        spec = fz_best[2]; f = va_feat[spec['agg']]
        lr_fit = LogisticRegression(max_iter=1000).fit(np.c_[logit(va_sp.asap_img), logit(f) if spec['agg'] == 'max' else f], y_va)
    fused_va = fused_score(fz_best[2], va_sp.asap_img, va_feat, lr_fit)
    thr_fused = thr_for_det(fused_va[va_sp.pos], DET)
    dec = dict(target_detection_rate_from_ASAP_test=DET, agg_val_auc=agg_val_auc, best_agg=best_agg, thresholds_val=thr,
               fusion_cv=[(n, a) for n, a, _ in sorted(fz, key=lambda t: -t[1])[:8]], fusion_choice=fz_best[0],
               fusion_spec=fz_best[2], fusion_lr_coef=(lr_fit.coef_.tolist(), lr_fit.intercept_.tolist()) if lr_fit else None,
               fusion_threshold_val=thr_fused)
    json.dump(dec, open(f'{res}/step4_val_decisions.json', 'w'), indent=1, ensure_ascii=False)
    print('[A] val 决定:', json.dumps(dec, ensure_ascii=False, indent=1))

    # ================= Part B: test（只读一次） =================
    te = load_face_scores(f'{run}/scores_test.csv', faces)
    ts = load_face_scores(f'{run}/scores_trainsub.csv', faces)
    te_ps = per_sample(te)
    te_feat = {a: aggregate(te_ps, te_sp.n, a) for a in AGGS}
    y_te = te_sp.pos.astype(int)
    n_no_face = int(sum(i not in te_ps for i in range(te_sp.n)))

    # OmniFD（allbox：test 全部候选人脸，无余量裁剪）
    za = np.load(f'{FC}/allbox_eval.npz')
    om_ps = defaultdict(dict)
    for (si, bi), s in zip(za['items'].tolist(), za['scores'].tolist()):
        om_ps[si][tuple(te_sp.meta[si]['mtcnn_boxes'][bi])] = float(s)
    om_face = {(img, b): s for si, d in om_ps.items() for b, s in d.items() for img in [te_sp.meta[si]['image']]}
    te_om = te.copy(); te_om['score'] = [om_face[(r.image, (r.x1, r.y1, r.x2, r.y2))] for r in te.itertuples()]
    lr_te = pd.read_csv(f'{inp}/lr_scores_test.csv', dtype={'meta_indices': str}).rename(columns={'lr_score': 'score'})
    lr_te = lr_te.merge(te[['face_key', 'bin']], on='face_key')

    # 1 逐脸 AUC
    t1 = pd.DataFrame([face_auc_row(ts, '人脸分支 train 子集(5000)'), face_auc_row(va, '人脸分支 val'),
                       face_auc_row(te, '人脸分支 test'), face_auc_row(te_om, 'OmniFD test'),
                       face_auc_row(lr_te, '几何LR test')])
    t1.to_csv(f'{res}/step4_1_face_auc.csv', index=False, encoding='utf-8-sig')
    print('\n[1] 逐脸 AUC(%)\n', t1.set_index('model_split').drop(columns=[c for c in t1 if c.startswith('n_')] + ['n'])
          .mul(100).round(2).to_string())

    # 2 图像级 AUC
    om_feat = {a: aggregate(om_ps, te_sp.n, a) for a in AGGS}
    rows = []
    m25 = (te_sp.nf >= 2) & (te_sp.nf <= 5); mov = ~np.isin(te_sp.cls, ['text_swap', 'text_attribute'])
    for name, s in ([(f'人脸分支 {a}', te_feat[a]) for a in AGGS] + [(f'OmniFD {a}', om_feat[a]) for a in AGGS]
                    + [('ASAP max(FS,FA)', te_sp.asap_img), (f'融合 {fz_best[0]}', fused_score(fz_best[2], te_sp.asap_img, te_feat, lr_fit))]):
        rows.append(dict(score=name, AUC_all=auc(y_te, s), AUC_2to5faces=auc(y_te[m25], s[m25]),
                         AUC_FSFA_vs_orig_only=auc(y_te[mov], s[mov])))
    t2 = pd.DataFrame(rows); t2.to_csv(f'{res}/step4_2_image_auc.csv', index=False, encoding='utf-8-sig')
    print(f'\n[2] 图像级 AUC(%)（test {te_sp.n} 样本，无脸样本 {n_no_face}，2~5 张脸样本 {int(m25.sum())}）\n',
          t2.set_index('score').mul(100).round(2).to_string())

    # 3 同检出率误报率
    asap_img_fp = te_sp.orig & (te_sp.asap_img >= .5) & (te_sp.asap_bin >= .5)
    rows = [dict(method='ASAP 整体(二分类>=0.5)', test_det_rate=np.nan, orig_FP=(te_sp.orig & (te_sp.asap_bin >= .5)).sum() / te_sp.orig.sum()),
            dict(method='ASAP 图像侧(只因图像+两侧)', test_det_rate=DET, orig_FP=asap_img_fp.sum() / te_sp.orig.sum()),
            dict(method='ASAP max(FS,FA)>=0.5（不看二分类）', test_det_rate=DET,
                 orig_FP=(te_sp.orig & (te_sp.asap_img >= .5)).sum() / te_sp.orig.sum())]
    for a, t in thr.items():
        f = te_feat[a]
        rows.append(dict(method=f'人脸分支 {a}（val 阈值 {t:.4f}）', test_det_rate=(f[te_sp.pos] >= t).mean(),
                         orig_FP=(f[te_sp.orig] >= t).mean()))
    fused_te = fused_score(fz_best[2], te_sp.asap_img, te_feat, lr_fit)
    rows.append(dict(method=f'融合 {fz_best[0]}（val 阈值 {thr_fused:.4f}）', test_det_rate=(fused_te[te_sp.pos] >= thr_fused).mean(),
                     orig_FP=(fused_te[te_sp.orig] >= thr_fused).mean()))
    t3 = pd.DataFrame(rows); t3.to_csv(f'{res}/step4_3_fp_matched.csv', index=False, encoding='utf-8-sig')
    print(f'\n[3] 同检出率下 Original 误报率（目标检出率 = ASAP test 图像侧 {100 * DET:.2f}%）\n', (t3.set_index('method') * 100).round(2).to_string())
    tm = thr['max']
    pf = []
    for name, d in [('train 子集', ts), ('val', va), ('test', te)]:
        r0 = d.label == 0
        pf.append(dict(split=name, thr_max=tm, realface_FPR_manipimg=(d.score[r0 & ~d.in_orig_image] >= tm).mean(),
                       realface_FPR_origimg=(d.score[r0 & d.in_orig_image] >= tm).mean(),
                       fakeface_TPR=(d.score[d.label == 1] >= tm).mean()))
    t3b = pd.DataFrame(pf); t3b.to_csv(f'{res}/step4_3_face_fpr.csv', index=False, encoding='utf-8-sig')
    print('    同一阈值(max)下逐脸误报率(%)\n', t3b.set_index('split').mul(100).round(2).to_string())

    # 4 选择题定位
    sel = selection(te_sp, te_ps); sel_om = selection(te_sp, om_ps)
    lr_ps = per_sample(lr_te); sel_lr = selection(te_sp, lr_ps)
    base = []
    for i in np.where(te_sp.pos)[0]:
        m = te_sp.meta[i]; mt = np.asarray(m['mtcnn_boxes'], float); g = np.asarray(m['fake_image_box'], float)
        gi = int(np.where(np.all(mt == g, axis=1))[0][0]); areas = (mt[:, 2] - mt[:, 0]) * (mt[:, 3] - mt[:, 1])
        pb = np.asarray(te_sp.asap[i]['pred_box_px_xyxy'], float)
        lt = np.maximum(pb[:2], mt[:, :2]); rb = np.minimum(pb[2:], mt[:, 2:]); wh = np.clip(rb - lt, 0, None)
        inter = wh[:, 0] * wh[:, 1]; ious = inter / ((pb[2] - pb[0]) * (pb[3] - pb[1]) + areas - inter); s = int(np.argmax(ious))
        base.append(dict(asap=ious[s] > 0 and s == gi, first=gi == 0, random=1 / len(mt),
                         largest=(areas == areas.max()).sum() == 1 and int(np.argmax(areas)) == gi))
    base = pd.DataFrame(base)
    groups = [('全部', np.ones(len(sel), bool)), ('FS(含混合)', sel.fake_cls.str.startswith('face_swap').values),
              ('FA(含混合)', sel.fake_cls.str.startswith('face_attribute').values)] + \
             [(f'{k} 张脸', (sel.n_faces == k).values) for k in [2, 3, 4, 5]]
    rows = []
    for g, m in groups:
        rows.append({'group': g, 'n': int(m.sum()), '人脸分支': sel.correct[m].mean(), 'ASAP': base.asap[m].mean(),
                     '总选第一张': base['first'][m].mean(), '随机': base.random[m].mean(), '总选最大脸': base.largest[m].mean(),
                     '几何LR': sel_lr.correct[m].mean(), 'OmniFD': sel_om.correct[m].mean()})
    t4 = pd.DataFrame(rows); t4.to_csv(f'{res}/step4_4_selection.csv', index=False, encoding='utf-8-sig')
    print('\n[4] 选择题定位选对率(%)\n', t4.set_index('group').drop(columns='n').mul(100).round(2).assign(n=t4.n.values).to_string())

    # 4b IoU 替换模拟：ASAP 判照片被改（max(FS,FA)>=0.5）时，用人脸分支选中的 mtcnn 框代替 ASAP 预测框
    iou_off = np.array([a['iou_official'] for a in te_sp.asap])
    best_box = {i: max(te_ps[i], key=te_ps[i].get) for i in range(te_sp.n)}

    def pix_iou(a, b):
        x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
        inter = max(0, x2 - x1) * max(0, y2 - y1); u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
        return inter / u if u > 0 else 0.0
    rows = []
    for name, gate in [('ASAP 原始', np.zeros(te_sp.n, bool)), ('ASAP max(FS,FA)>=0.5 时替换', te_sp.asap_img >= .5),
                       ('(上限参考) 真有被改脸时替换', te_sp.pos)]:
        new = iou_off.copy()
        for i in np.where(gate)[0]:
            g = te_sp.meta[i]['fake_image_box']
            new[i] = pix_iou(best_box[i], g) if g else 0.0      # 无 gt 时输出了人脸框 -> 官方口径 IoU=0
        rows.append(dict(variant=name, n_replaced=int(gate.sum()), IoU_mean_all=new.mean(),
                         IoU_mean_FSFA=new[te_sp.pos].mean(), IoU_ge50_FSFA=(new[te_sp.pos] >= .5).mean()))
    t4b = pd.DataFrame(rows); t4b.to_csv(f'{res}/step4_4b_iou_sim.csv', index=False, encoding='utf-8-sig')
    print('\n[4b] IoU 替换模拟（官方口径，全体 test 均值；ASAP 原始应为 74.43）\n', t4b.round(4).to_string(index=False))

    # 5 按人脸数的 Original 误报率
    rows = []
    for k in [2, 3, 4, 5]:
        m = te_sp.orig & (te_sp.nf == k)
        r = {'n_faces': k, 'n_orig': int(m.sum()), f'人脸分支 max': (te_feat['max'][m] >= thr['max']).mean()}
        if best_agg != 'max':
            r[f'人脸分支 {best_agg}'] = (te_feat[best_agg][m] >= thr[best_agg]).mean()
        r['融合'] = (fused_te[m] >= thr_fused).mean()
        r['ASAP 图像侧'] = asap_img_fp[m].mean(); r['ASAP 整体'] = (te_sp.asap_bin[m] >= .5).mean()
        rows.append(r)
    t5 = pd.DataFrame(rows); t5.to_csv(f'{res}/step4_5_fp_by_nfaces.csv', index=False, encoding='utf-8-sig')
    print('\n[5] 按人脸数的 Original 误报率(%)\n', t5.set_index('n_faces').drop(columns='n_orig').mul(100).round(2)
          .assign(n_orig=t5.n_orig.values).to_string())
    print('\n[6] OmniFD 对照见 [1][2][4]；OmniFD 没有 val 分数，无法按第 3 项在 val 上定阈值，不比误报率。')


if __name__ == '__main__':
    main()
