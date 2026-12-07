"""0% 余量模型（runs/full_m0）按 R0 统一口径评估：与 `eval_unified.py r0` 完全相同的流程（metadata mtcnn_boxes 候选框；
TPR 目标 = 原 ASAP 在 val 上的照片侧检出率 89.32%；人脸 / 融合阈值、融合权重都只在 val 上定，写入 R0_m0_val_decisions.json 后才读 test）。
只是把输入换成 full_m0、tag 换成 R0_m0、输出写到新目录，避免与 results/unified/R0_* 同名。CPU。
用法: nice -n 19 python eval_unified_m0.py OUT_DIR
"""
import os, sys
import pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import eval_unified as eu

RUN0 = '${FACE_ROOT}/runs/full_m0'


def main():
    out = sys.argv[1]; os.makedirs(out, exist_ok=False)
    faces = pd.read_csv(f'{os.path.dirname(HERE)}/results/faces.csv', keep_default_na=False, dtype={'fake_type': str, 'meta_indices': str})
    vc = eu.r0_cands(RUN0, faces, 'val', None)
    te_sp, tc, row = eu.run('R0 口径，0% 余量（full_m0）', vc, lambda: eu.r0_cands(RUN0, faces, 'test', None), out, 'R0_m0')
    t = pd.DataFrame([row, eu.asap_row(te_sp)]); t.to_csv(f'{out}/R0_m0_unified.csv', index=False, encoding='utf-8-sig')
    print('\n[B] test\n', t.set_index('方法').T.to_string())


if __name__ == '__main__':
    main()
