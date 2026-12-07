#!/bin/bash
# 海报 v8 第 9 项：RetinaFace 候选框（R1 同一批检测）+ 0% 余量模型（runs/full_m0 best.pth），CPU 打分。
# 只写新目录：face_branch_data/retina_m0/、face_branch_data/crops_retina_m0/、results/poster_v8/r1_m0/。nice 19、torch 6 线程。
set -u
P=${CONDA_ROOT}/envs/asap_face/bin/python
E=${EXP_ROOT}
OUT=${FACE_ROOT}/retina_m0
C=${FACE_ROOT}/crops_retina_m0
RUN=${FACE_ROOT}/runs/full_m0
R=$E/results/poster_v8/r1_m0
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6
cd $E/scripts
step() { echo "[r1m0] $(date '+%F %T') $*"; "$@" || { echo "[r1m0] FAIL: $*"; exit 1; }; }
step nice -n 19 $P r1_m0_prep.py $OUT
for S in val test; do step nice -n 19 $P retina_build.py crop $S $OUT $C 6; done
step nice -n 19 $P -W ignore retina_score.py --run $RUN --out $OUT --crop_dir $C --splits val test --device cpu --threads 6
for S in val test; do step nice -n 19 $P retina_build.py cands $S $OUT $OUT/scores_retina_$S.csv; done
mkdir -p $R
step nice -n 19 $P eval_unified.py pkl "R1 × 0% 余量（full_m0）" R1_m0 $OUT/cands_val.pkl $OUT/cands_test.pkl $R
echo "[r1m0] all done $(date '+%F %T')"
