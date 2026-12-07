"""只读核查：融合权重 w 的选择准则（eval_unified.decide_on_val）与各 w 下 val / test 的误报率。CPU。

eval_unified.py 中的实际准则（本脚本不改它，只复现 + 扫描）：
  - 候选网格 w ∈ {0, 0.05, ..., 1.0}（wavg_cv，第 57 行）
  - w = argmax val 5 折分层 CV 平均图像级 AUC（第 71-72 行；正类 = fake_cls 以 face_ 开头，负类 = val 其余全部样本）
  - w 选定后，τ 在全部 val 上按照片被改样本检出率 = ASAP val 检出率 89.32% 定（第 76 行），每个 w 各自的 τ 只在本表中算
本表对每个 w 都按同一规则定 τ，再列 val 召回 / val Original 误报率（照片侧、整体），test 只作参考。
用法: python w_criterion_check.py TAG VAL_CANDS.pkl TEST_CANDS.pkl DECISIONS.json OUT_DIR
输出只含汇总数字（无图片 / caption / 路径）。
"""
import json, os, pickle, sys
import numpy as np
import pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import eval_unified as eu
import step4_eval as s4

W_REPORT = [0, 0.1, 0.2, 0.25, 0.3, 0.4, 0.5, 0.75, 1.0]


def rows_for(sp, cands, target, taus=None):
    f = eu.img_score(cands, sp.n); has = eu.has_cand(cands, sp.n); y = sp.pos.astype(int)
    txt = np.stack([a['prob_mc'] for a in sp.asap])[:, 2:].max(1) >= .5
    cv = dict(eu.wavg_cv(sp.asap_img, f, has, y)) if taus is None else {}
    grid = sorted(set(np.round(np.arange(0, 1.0001, 0.05), 2).tolist()) | set(W_REPORT))
    out = []
    for w in grid:
        z = eu.fuse(w, sp.asap_img, f, has)
        tau = s4.thr_for_det(z[sp.pos], target) if taus is None else taus[w]
        fl = z >= tau
        out.append(dict(w=w, tau=tau, recall_img=fl[sp.pos].mean(), fpr_orig_img=fl[sp.orig].mean(),
                        fpr_orig_overall=(fl | txt)[sp.orig].mean(), auc_full=s4.auc(y, z),
                        cv_auc_5fold=cv.get(round(w, 2), np.nan), in_grid=round(w / 0.05, 6).is_integer()))
    return pd.DataFrame(out)


def main():
    tag, vp, tp, decp, out = sys.argv[1:6]
    os.makedirs(out, exist_ok=True)
    dec = json.load(open(decp))
    va = s4.Split('val'); target = eu.asap_target_tpr(va)
    V = rows_for(va, pickle.load(open(vp, 'rb')), target)
    best = V[V.in_grid].sort_values('cv_auc_5fold', ascending=False).iloc[0]
    chk = dict(tag=tag, target_tpr=target, json_w=dec['fusion_w'], json_cv=dec['fusion_cv_auc'], json_tau=dec['threshold_fused'],
               reproduced_w=float(best.w), reproduced_cv=float(best.cv_auc_5fold), reproduced_tau=float(best.tau),
               argmin_val_fpr_img_w=float(V[V.in_grid].sort_values('fpr_orig_img').iloc[0].w),
               argmin_val_fpr_overall_w=float(V[V.in_grid].sort_values('fpr_orig_overall').iloc[0].w))
    V.to_csv(f'{out}/{tag}_val_by_w.csv', index=False)
    te = s4.Split('test')
    T = rows_for(te, pickle.load(open(tp, 'rb')), target, taus=dict(zip(V.w, V.tau)))
    T.drop(columns=['cv_auc_5fold']).to_csv(f'{out}/{tag}_test_by_w_REFERENCE_ONLY.csv', index=False)
    json.dump(chk, open(f'{out}/{tag}_check.json', 'w'), indent=1)
    print(json.dumps(chk, indent=1))
    pd.set_option('display.width', 200)
    print(V.to_string(index=False)); print('[test, reference only]'); print(T.drop(columns=['cv_auc_5fold']).to_string(index=False))


if __name__ == '__main__':
    main()
