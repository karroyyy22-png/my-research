#!/bin/bash
# 等 0% 余量消融训练结束后，用其 best.pth 给 test 全部人脸和 train 子集打分（${RUN_HOST} GPU 3，只跑一次）。用法: setsid nohup bash run_score_m0.sh TRAIN_PGID > LOG 2>&1 &
set -u
GPU=3; PG=$1
E=${EXP_ROOT}
RUN=${FACE_ROOT}/runs/full_m0
C=${FACE_ROOT}/crops_m0
while kill -0 $PG 2>/dev/null; do sleep 60; done
grep -q "\[full_m0\] exit=0" $E/logs/run_full_m0.log || { echo "[score] 训练没有正常结束(exit!=0)，不打分"; exit 1; }
source ${CONDA_ROOT}/etc/profile.d/conda.sh; conda activate ASAP
cd ${ASAP_FACE_ROOT}/face_branch
[ "$(hostname)" = "${RUN_HOST}" ] || exit 1
UUID=$(nvidia-smi --query-gpu=index,uuid --format=csv,noheader | awk -F', ' -v i="$GPU" '$1==i{print $2}')
APPS=$(nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_memory --format=csv,noheader | grep "$UUID" || true)
if [ -n "$APPS" ]; then echo "[guard] GPU $GPU 上有计算进程，不启动:"; echo "$APPS"; exit 1; fi
echo "[guard] $(date '+%F %T') ${RUN_HOST} GPU $GPU 无计算进程"; echo "[score] start $(date '+%F %T')"
CUDA_VISIBLE_DEVICES=$GPU PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 python score_faces.py --faces $E/results/faces.csv --crop_dir $C --run $RUN
rc=$?; echo "[score] exit=$rc $(date '+%F %T')"; exit $rc
