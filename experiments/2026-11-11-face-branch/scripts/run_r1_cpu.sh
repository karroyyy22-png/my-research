#!/bin/bash
# R1 续跑（CPU 打分）：检测、记录、裁剪已由 run_r1.sh 完成（2026-11-13 01:27–01:55）。
# 打分 nice 19、torch 6 线程、DataLoader 不开子进程；之后候选框 + eval_unified（同样 6 线程以内）。
# 用法: setsid nohup bash run_r1_cpu.sh > LOG 2>&1 &
set -u
P=${CONDA_ROOT}/envs/asap_face/bin/python
E=${EXP_ROOT}
OUT=${FACE_ROOT}/retina
C=${FACE_ROOT}/crops_retina
RUN=${FACE_ROOT}/runs/full_20261111
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6
cd ${ASAP_FACE_ROOT}/face_branch
step() { echo "[r1cpu] $(date '+%F %T') $*"; "$@" || { echo "[r1cpu] FAIL: $*"; exit 1; }; }
step nice -n 19 $P retina_score.py --run $RUN --out $OUT --crop_dir $C --splits val test --device cpu --threads 6 --check_r0 1000
for S in val test; do step nice -n 19 $P retina_build.py cands $S $OUT $OUT/scores_retina_$S.csv; done
cp $OUT/retina_stats_*.json $E/results/unified/
cd $E/scripts && step nice -n 19 $P eval_unified.py pkl "R1（RetinaFace）" R1 $OUT/cands_val.pkl $OUT/cands_test.pkl $E/results/unified
echo "[r1cpu] all done $(date '+%F %T')"
