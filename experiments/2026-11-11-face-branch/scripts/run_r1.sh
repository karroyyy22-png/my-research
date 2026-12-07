#!/bin/bash
# R1：RetinaFace 检测 val/test -> 记录/裁剪（CPU）-> R0 的 best.pth 打分（GPU）-> 候选框 -> eval_unified（CPU；val 决定后读一次 test）
# 用法: setsid nohup bash run_r1.sh GPU > LOG 2>&1 &     环境：asap_face（绝对路径调用，不依赖 PATH）
set -u
GPU=$1
P=${CONDA_ROOT}/envs/asap_face/bin/python
E=${EXP_ROOT}
OUT=${FACE_ROOT}/retina
C=${FACE_ROOT}/crops_retina
RUN=${FACE_ROOT}/runs/full_20261111
cd ${ASAP_FACE_ROOT}/face_branch
[ "$GPU" != "1" ] || { echo "[guard] 不使用 GPU 1"; exit 1; }
check_gpu() {
  UUID=$(nvidia-smi --query-gpu=index,uuid --format=csv,noheader | awk -F', ' -v i="$GPU" '$1==i{print $2}')
  [ -n "$UUID" ] || { echo "[guard] 找不到 GPU $GPU"; exit 1; }
  APPS=$(nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_memory --format=csv,noheader | grep "$UUID" || true)
  if [ -n "$APPS" ]; then echo "[guard] GPU $GPU 上有计算进程，不启动:"; echo "$APPS"; exit 1; fi
  echo "[guard] $(date '+%F %T') $(hostname) GPU $GPU ($UUID) 无计算进程"
}
mkdir -p $OUT $C $E/results/unified
step() { echo "[r1] $(date '+%F %T') $*"; "$@" || { echo "[r1] FAIL: $*"; exit 1; }; }
check_gpu
for S in val test; do step env CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=4 $P retina_detect.py --split $S --out $OUT; done
for S in val test; do step nice -n 19 $P retina_build.py records $S $OUT/dets_$S.pkl $OUT; step nice -n 19 $P retina_build.py crop $S $OUT $C 8; done
check_gpu
step env CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=4 $P retina_score.py --run $RUN --out $OUT --crop_dir $C --splits val test
for S in val test; do step $P retina_build.py cands $S $OUT $OUT/scores_retina_$S.csv; done
cp $OUT/retina_stats_*.json $E/results/unified/
cd $E/scripts && step env OMP_NUM_THREADS=4 nice -n 19 $P eval_unified.py pkl "R1（RetinaFace）" R1 $OUT/cands_val.pkl $OUT/cands_test.pkl $E/results/unified
echo "[r1] all done $(date '+%F %T')"
