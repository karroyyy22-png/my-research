"""海报 v8 补算（只用 CPU，只读已有结果；输出只写到新目录 OUT_DIR）。

方法（R1 主口径，阈值 / 权重都来自已有 results/unified/R1_val_decisions.json，不重新决定）：
  ASAP       图像侧判假 = max(FS,FA) >= 0.5
  Face only  图像侧判假 = p_F >= threshold_face（p_F = RetinaFace 候选框分数 max；无候选框记 0）
  融合       图像侧判假 = z >= threshold_fused（z = w*logit(p_A) + (1-w)*logit(p_F)；无候选框时 z = logit(p_A)）
  文字侧判假 = 原 ASAP max(TS,TA) >= 0.5（三者共用）；图文对判假 = 图像侧 OR 文字侧
Q1 端到端定位（26,904 个照片被改样本）：判假且 IoU(框, GT) >= 0.5
Q2 图文对召回率：全部被改对 / 只改文字的对（TS、TA）；复核整体 FPR
Q3 Face only 图像篡改 AUC（正例 = 照片被改 26,904；负例 = 其余 23,801）
Q5 walkthrough 样本 #31881 的文字侧与图文对判定
Q7 Original 误报按 只图像 / 只文字 / 两侧 拆分
用法: nice -n 19 python poster_v8_data.py OUT_DIR
"""
import json, os, pickle, sys
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__)); EXP = os.path.dirname(HERE); sys.path.insert(0, HERE)
import step4_eval as s4
import eval_unified as eu

RET = '${FACE_ROOT}/retina'
WALK = 31881


def main():
    out = sys.argv[1]; os.makedirs(out, exist_ok=True)
    te = s4.Split('test'); n = te.n
    pmc = np.stack([a['prob_mc'] for a in te.asap]); txt = pmc[:, 2:].max(1) >= .5
    dec = json.load(open(f'{EXP}/results/unified/R1_val_decisions.json'))
    cands = pickle.load(open(f'{RET}/cands_test.pkl', 'rb'))
    pF = eu.img_score(cands, n); has = eu.has_cand(cands, n)
    z = eu.fuse(dec['fusion_w'], te.asap_img, pF, has)
    img = {'ASAP': te.asap_img >= .5, 'Face only': pF >= dec['threshold_face'], '融合': z >= dec['threshold_fused']}
    pos, orig = te.pos, te.orig; fake = ~orig
    ref = pd.read_csv(f'{EXP}/results/unified/R1_unified.csv').set_index('方法')
    R = {}

    # ---- Q1
    rows = []
    P = np.where(pos)[0]
    iou_asap = np.array([eu.iou_xyxy(te.asap[i]['pred_box_px_xyxy'], te.meta[i]['fake_image_box']) for i in P])
    iou_sel = np.array([eu.iou_xyxy(eu.pick(cands, i), te.meta[i]['fake_image_box']) if eu.pick(cands, i) is not None else 0.0 for i in P])
    for name, flag, iou in [('ASAP', img['ASAP'][P], iou_asap), ('Face only', img['Face only'][P], iou_sel), ('融合', img['融合'][P], iou_sel)]:
        ok = flag & (iou >= .5)
        rows.append(dict(method=name, n=len(P), n_flag=int(flag.sum()), n_loc_ok=int((iou >= .5).sum()), n_flag_and_loc=int(ok.sum()),
                         rate_flag_and_loc=ok.mean(), rate_flag=flag.mean(), rate_loc=(iou >= .5).mean()))
    q1 = pd.DataFrame(rows); q1.to_csv(f'{out}/q1_end_to_end_loc.csv', index=False, encoding='utf-8-sig')

    # ---- Q2
    rows = []
    subsets = {'(a) 全部被篡改对': fake, '(b) 只改文字 TS+TA': np.isin(te.cls, ['text_swap', 'text_attribute']),
               '(b1) text_swap': te.cls == 'text_swap', '(b2) text_attribute': te.cls == 'text_attribute',
               '（参考）含照片篡改 26,904': pos, 'Original（FPR）': orig}
    for name, flag in img.items():
        pair = flag | txt
        r = dict(method=name)
        for k, m in subsets.items():
            r[f'{k} n'] = int(m.sum()); r[f'{k} 判假数'] = int(pair[m].sum()); r[f'{k} 比例'] = pair[m].mean()
        rows.append(r)
    q2 = pd.DataFrame(rows); q2.to_csv(f'{out}/q2_pair_recall.csv', index=False, encoding='utf-8-sig')
    fpr = {k: (img[k] | txt)[orig].mean() for k in img}
    assert abs(fpr['ASAP'] - ref.loc['原 ASAP（参考）', 'Original FPR 整体(人脸)']) < 1e-12
    assert abs(fpr['Face only'] - ref.iloc[0]['Original FPR 整体(人脸)']) < 1e-12
    assert abs(fpr['融合'] - ref.iloc[0]['Original FPR 整体(融合)']) < 1e-12
    R['q2_overall_fpr_check'] = fpr

    # ---- Q3
    y = pos.astype(int)
    R['q3'] = dict(n_pos=int(pos.sum()), n_neg=int((~pos).sum()), auc_face_only=roc_auc_score(y, pF), auc_fused=roc_auc_score(y, z),
                   auc_asap=roc_auc_score(y, te.asap_img), no_cand_pos=int((~has & pos).sum()), no_cand_neg=int((~has & ~pos).sum()),
                   no_cand_orig=int((~has & orig).sum()), ref_auc_face=float(ref.iloc[0]['图像级AUC(人脸)']))
    assert abs(R['q3']['auc_face_only'] - R['q3']['ref_auc_face']) < 1e-12

    # ---- Q5
    i = WALK; a = te.asap[i]
    R['q5'] = dict(meta_index=i, fake_cls=te.cls[i], text=te.meta[i]['text'], FS=float(pmc[i, 0]), FA=float(pmc[i, 1]), TS=float(pmc[i, 2]),
                   TA=float(pmc[i, 3]), max_TS_TA=float(pmc[i, 2:].max()), text_flag=bool(txt[i]), p_A=float(te.asap_img[i]), p_F=float(pF[i]),
                   z=float(z[i]), tau=dec['threshold_fused'], fused_image_flag=bool(img['融合'][i]),
                   pair_fused=bool(img['融合'][i] | txt[i]), pair_asap_rule=bool(img['ASAP'][i] | txt[i]),
                   asap_pred_cls=int(a['pred_cls']), asap_prob_fake=float(a['prob_fake']))

    # ---- Q7
    rows = []
    for name, flag in img.items():
        o = orig
        g = {'只有图像侧': flag & ~txt, '只有文字侧': ~flag & txt, '两侧都有': flag & txt}
        r = dict(method=name, n_orig=int(o.sum()))
        for k, m in g.items():
            r[f'{k} n'] = int((m & o).sum()); r[f'{k} %'] = (m & o).sum() / o.sum()
        r['合计 n'] = int(((flag | txt) & o).sum()); r['合计 %'] = ((flag | txt) & o).sum() / o.sum()
        rows.append(r)
    q7 = pd.DataFrame(rows); q7.to_csv(f'{out}/q7_orig_fp_sides.csv', index=False, encoding='utf-8-sig')

    json.dump(R, open(f'{out}/report.json', 'w'), indent=1, ensure_ascii=False, default=float)
    pd.set_option('display.width', 250); pd.set_option('display.max_columns', 50)
    for k, v in [('Q1', q1), ('Q2', q2.set_index('method').T), ('Q7', q7.set_index('method').T)]:
        print(f'\n[{k}]\n', v.to_string())
    print(json.dumps(R, ensure_ascii=False, indent=1, default=float))


if __name__ == '__main__':
    main()
