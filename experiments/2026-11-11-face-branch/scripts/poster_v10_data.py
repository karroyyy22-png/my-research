"""海报 v10 补数（2026-11-23，只用 CPU；输出写到新目录，不修改已有结果）。

T1  官方 mean IoU（全部 50,705 对 test）在三种门控下：
      ASAP 原始（iou_official 均值，应复现 74.43）
      ASAP 门控（ASAP max(FS,FA) >= 0.5 时换成 R1 最高分人脸框；= eval_unified.evaluate 的 full，应复现 77.24）
      融合门控（R1 融合 z >= tau 且有候选框时换成最高分人脸框；其余保持 ASAP 官方逐样本 IoU）
    以及两种门控下"选用的框不同"的样本数拆分。
T2  RetinaFace 候选框 × 0% 余量模型（poster_v8/r1_m0）的逐脸 AUC（与 R1_diagnostics 同口径：label in {0,1}），
    并复核 R1（30% 余量）的 98.42 与 0% 余量 mtcnn 行的数字。
T3  海报分尺寸 FPR 图的尺寸定义核对：边界样本、无框样本、各组样本数。
用法: python poster_v10_data.py OUT_DIR
"""
import json, os, pickle, sys
import numpy as np
import pandas as pd
import step4_eval as s4
import eval_unified as eu

R = os.environ['FB_ROOT']   # 数据根目录（服务器路径不入库），运行前 export FB_ROOT=...
EXP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RET, RET0 = f'{R}/face_branch_data/retina', f'{R}/face_branch_data/retina_m0'
SIZE_EDGES = [0, 32, 64, 128, 256, np.inf]
SIZE_LABELS = ['<32', '32-64', '64-128', '128-256', '>=256']


def main():
    out = sys.argv[1]; os.makedirs(out, exist_ok=False)
    rep = {}
    te = s4.Split('test')
    dec = json.load(open(f'{EXP}/results/unified/R1_val_decisions.json'))
    tc = pickle.load(open(f'{RET}/cands_test.pkl', 'rb'))
    f = eu.img_score(tc, te.n); has = eu.has_cand(tc, te.n)
    z = eu.fuse(dec['fusion_w'], te.asap_img, f, has)
    fuse_fake = z >= dec['threshold_fused']; asap_fake = te.asap_img >= .5
    iou_off = np.array([a['iou_official'] for a in te.asap])
    gt = [m['fake_image_box'] for m in te.meta]

    # ---------- T1 ----------
    face_iou = np.array([(eu.iou_xyxy(eu.pick(tc, i), gt[i]) if gt[i] else 0.0) if has[i] else np.nan for i in range(te.n)])
    # ASAP 门控：与 eval_unified.evaluate 完全相同（无候选框 -> 空框，官方规则 有 GT 记 0、无 GT 记 1）
    g_asap = iou_off.copy(); src_a = np.array(['asap'] * te.n, dtype=object)
    for i in np.where(asap_fake)[0]:
        if not has[i]:
            g_asap[i] = 0.0 if gt[i] else 1.0; src_a[i] = 'empty'
        else:
            g_asap[i] = face_iou[i]; src_a[i] = 'face'
    # 融合门控
    rep_f = fuse_fake & has
    g_fuse = np.where(rep_f, face_iou, iou_off); src_f = np.where(rep_f, 'face', 'asap').astype(object)
    ref = pd.read_csv(f'{EXP}/results/unified/R1_unified.csv').iloc[0]
    assert abs(iou_off.mean() - ref['ASAP 全量IoU(官方)']) < 1e-12
    assert abs(g_asap.mean() - ref['官方IOU_score(替换后)']) < 1e-12
    diff = src_a != src_f
    cat = np.array(['orig' if c == 'orig' else ('photo' if p else 'text_only') for c, p in zip(te.cls, te.pos)])
    t1 = pd.DataFrame([dict(method='ASAP', gate='— (ASAP own box)', mean_iou=iou_off.mean()),
                       dict(method='ASAP + face branch', gate='ASAP image-side: max(FS,FA) >= 0.5', mean_iou=g_asap.mean()),
                       dict(method='ASAP + face branch', gate=f'fused image-side: z >= tau={dec["threshold_fused"]:.4f}, face detected',
                            mean_iou=g_fuse.mean())])
    t1.to_csv(f'{out}/t1_mean_iou.csv', index=False, encoding='utf-8-sig')
    rows = []
    groups = {'ASAP fake & fused real': asap_fake & ~fuse_fake, 'ASAP real & fused fake': ~asap_fake & fuse_fake,
              'both fake, no face detected (ASAP gate -> empty box, fused gate -> ASAP box)': asap_fake & fuse_fake & ~has,
              'both fake, face detected (same face box)': asap_fake & fuse_fake & has,
              'both real': ~asap_fake & ~fuse_fake}
    for k, m in groups.items():
        r = dict(group=k, n=int(m.sum()), n_box_differs=int((m & diff).sum()))
        for c in ['photo', 'text_only', 'orig']:
            r[f'n_{c}'] = int((m & (cat == c)).sum()); r[f'n_box_differs_{c}'] = int((m & diff & (cat == c)).sum())
        r['sum_iou_asap_gate'] = float(g_asap[m].sum()); r['sum_iou_fused_gate'] = float(g_fuse[m].sum())
        r['delta_mean_iou_pt'] = 100 * (g_fuse[m].sum() - g_asap[m].sum()) / te.n
        rows.append(r)
    t1b = pd.DataFrame(rows); t1b.to_csv(f'{out}/t1_box_differs.csv', index=False, encoding='utf-8-sig')
    rep['T1'] = dict(mean_iou=t1.mean_iou.tolist(), n_box_differs=int(diff.sum()), n=int(te.n),
                     n_iou_value_differs=int((np.abs(g_asap - g_fuse) > 1e-12).sum()),
                     by_cat_mean_iou={c: dict(n=int((cat == c).sum()), asap=float(iou_off[cat == c].mean()),
                                              asap_gate=float(g_asap[cat == c].mean()), fused_gate=float(g_fuse[cat == c].mean()))
                                      for c in ['photo', 'text_only', 'orig']})
    print('[T1]\n', t1.to_string(), '\n', t1b.to_string(), '\n', json.dumps(rep['T1'], indent=1), flush=True)

    # ---------- T2 ----------
    t2 = []
    for tag, d in [('R1 (RetinaFace, 30% margin)', RET), ('R1_m0 (RetinaFace, no margin)', RET0)]:
        for sp in ['val', 'test']:
            s = pd.read_csv(f'{d}/scores_retina_{sp}.csv', usecols=['label', 'score'])
            s = s[s.label.isin([0, 1])]
            t2.append(dict(setting=tag, split=sp, n_faces=len(s), n_fake=int(s.label.sum()), face_auc=s4.auc(s.label.values, s.score.values)))
    t2 = pd.DataFrame(t2); t2.to_csv(f'{out}/t2_face_auc_retina.csv', index=False, encoding='utf-8-sig')
    assert abs(t2.face_auc.iloc[1] - 0.9842) < 5e-5   # R1_diagnostics: 0.9842
    # 参考（不作为结果）：0% 余量 RetinaFace 若直接沿用 R1 的 w=0.25、tau=1.0544
    tc0 = pickle.load(open(f'{RET0}/cands_test.pkl', 'rb'))
    f0 = eu.img_score(tc0, te.n); h0 = eu.has_cand(tc0, te.n)
    d0 = json.load(open(f'{EXP}/results/poster_v8/r1_m0/R1_m0_val_decisions.json'))
    rr = {}
    for name, w, tau in [('val-decided (w=0.3, tau=%.4f)' % d0['threshold_fused'], d0['fusion_w'], d0['threshold_fused']),
                         ('reuse R1 (w=0.25, tau=1.0544) [reference only]', dec['fusion_w'], dec['threshold_fused'])]:
        zz = eu.fuse(w, te.asap_img, f0, h0) >= tau
        rr[name] = dict(tpr=float(zz[te.pos].mean()), fpr_img=float(zz[te.orig].mean()))
    rep['T2'] = dict(face_auc=t2.to_dict('records'), fused_variants=rr)
    print('[T2]\n', t2.to_string(), '\n', json.dumps(rr, indent=1), flush=True)

    # ---------- T3 ----------
    W = np.array([a['W'] for a in te.asap], float); H = np.array([a['H'] for a in te.asap], float)
    sz, sz_long, n0 = [], [], 0
    for m, w_, h_ in zip(te.meta, W, H):
        mt = np.asarray(m['mtcnn_boxes'], float).reshape(-1, 4)
        if len(mt) == 0:
            sz.append(np.nan); sz_long.append(np.nan); continue
        bw, bh = (mt[:, 2] - mt[:, 0]) * 256 / w_, (mt[:, 3] - mt[:, 1]) * 256 / h_
        sz.append(np.sqrt(bw * bh).max()); sz_long.append(np.maximum(bw, bh).max())
    sz = np.array(sz); sz_long = np.array(sz_long)
    o = te.orig
    b = pd.cut(sz[o], SIZE_EDGES, right=False, labels=SIZE_LABELS).astype(str)
    fz_o = fuse_fake[o]; af_o = asap_fake[o]
    t3 = pd.DataFrame([dict(bin=l, n_orig=int((b == l).sum()), asap_img_fpr=af_o[b == l].mean() if (b == l).any() else np.nan,
                            fused_img_fpr=fz_o[b == l].mean() if (b == l).any() else np.nan) for l in SIZE_LABELS + ['nan']])
    t3.to_csv(f'{out}/t3_size_bins.csv', index=False, encoding='utf-8-sig')
    rep['T3'] = dict(n_orig=int(o.sum()), n_orig_no_mtcnn=int(np.isnan(sz[o]).sum()), n_all_no_mtcnn=int(np.isnan(sz).sum()),
                     n_orig_exactly_on_edge=int(np.isin(sz[o], [32, 64, 128, 256]).sum()),
                     n_orig_no_retina_cand=int((~has[o]).sum()),
                     bins_by_longest_side_reference=pd.Series(pd.cut(sz_long[o], SIZE_EDGES, right=False, labels=SIZE_LABELS)
                                                              .astype(str)).value_counts().to_dict())
    print('[T3]\n', t3.to_string(), '\n', json.dumps(rep['T3'], indent=1), flush=True)
    json.dump(rep, open(f'{out}/report.json', 'w'), indent=1, ensure_ascii=False, default=float)


if __name__ == '__main__':
    main()
