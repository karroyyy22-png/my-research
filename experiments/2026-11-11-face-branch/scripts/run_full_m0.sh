#!/bin/bash
# 消融：余量 0%（只裁框内）。除裁剪目录和输出目录外与 run_full.sh 完全相同（${RUN_HOST} GPU 3）。用法: setsid nohup bash run_full_m0.sh > LOG 2>&1 &
set -u
GPU=3
E=${EXP_ROOT}
RUNS=${FACE_ROOT}/runs
C=${FACE_ROOT}/crops_m0
source ${CONDA_ROOT}/etc/profile.d/conda.sh; conda activate ASAP
cd ${ASAP_FACE_ROOT}/face_branch

check_gpu() {
  [ "$(hostname)" = "${RUN_HOST}" ] || { echo "[guard] 不在 ${RUN_HOST} 上"; exit 1; }
  UUID=$(nvidia-smi --query-gpu=index,uuid --format=csv,noheader | awk -F', ' -v i="$GPU" '$1==i{print $2}')
  APPS=$(nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_memory --format=csv,noheader | grep "$UUID" || true)
  if [ -n "$APPS" ]; then echo "[guard] GPU $GPU 上有计算进程，不启动:"; echo "$APPS"; exit 1; fi
  echo "[guard] $(date '+%F %T') ${RUN_HOST} GPU $GPU ($UUID) 无计算进程"
}

check_gpu
echo "[full_m0] start $(date '+%F %T')"
CUDA_VISIBLE_DEVICES=$GPU PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 python train_face.py --mode full \
  --faces $E/results/faces.csv --crop_dir $C --out $RUNS/full_m0 --epochs 10 --epoch_size 120000 --patience 2 --workers 8
rc=$?; echo "[full_m0] exit=$rc $(date '+%F %T')"
exit $rc
