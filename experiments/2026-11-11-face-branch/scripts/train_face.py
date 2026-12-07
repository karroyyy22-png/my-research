"""第 3 步：逐脸真/假二分类（EfficientNet-B4 NS，224x224）。

模式:
  --mode smoke : train 随机 2000 张脸（真假均衡）训练 1 epoch，val 随机 5000 张脸评估，估算完整训练时间
  --mode trial : train 随机 trial_n 张脸（真假均衡）训练 --epochs 个 epoch，val 全部人脸评估
  --mode full  : train 全部人脸，每 epoch 用 WeightedRandomSampler 均衡采样 epoch_size 张，val 全部；early stopping
每个 epoch 都在 train 子集（训练所用人脸中固定 seed 抽 5000 张）和 val 上记录逐脸 AUC、
Original 图中真脸被判假的比例（阈值 0.5），写入 history.jsonl，并画 curves.png。
停止条件（自动）：最近 200 个 iter 平均 train loss < 0.01，或 val 准确率 >= 98% -> 立即终止并写 STOPPED.txt。
权重：HuggingFace timm/tf_efficientnet_b4.ns_jft_in1k 的 pytorch_model.bin，载入 timm 0.4.12 的 tf_efficientnet_b4_ns（结构相同，strict=True）。
test 不在这里评估（第 4 步单独跑一次）。
"""
import argparse, json, os, sys, time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import timm
from PIL import Image
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms as T

SIZE_LABELS = ['<32', '32-64', '64-128', '128-256', '>=256']
WEIGHTS = '${FACE_ROOT}/weights/pytorch_model.bin'
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


class FaceDS(Dataset):
    def __init__(self, df, crop_dir, train):
        self.keys = df.face_key.values; self.y = df.label.values.astype(np.float32); self.crop_dir = crop_dir
        if train:   # 只用水平翻转 + 轻微裁剪；不加模糊/JPEG
            self.tf = T.Compose([T.RandomResizedCrop(224, scale=(0.85, 1.0), ratio=(0.9, 1.1)),
                                 T.RandomHorizontalFlip(), T.ToTensor(), T.Normalize(MEAN, STD)])
        else:
            self.tf = T.Compose([T.Resize((224, 224)), T.ToTensor(), T.Normalize(MEAN, STD)])

    def __len__(self):
        return len(self.keys)

    def __getitem__(self, i):
        k = self.keys[i]
        im = Image.open(f'{self.crop_dir}/{k[:2]}/{k}.png').convert('RGB')
        return self.tf(im), self.y[i]


def build_model():
    m = timm.create_model('tf_efficientnet_b4_ns', pretrained=False, num_classes=1000, drop_rate=0.4)
    m.load_state_dict(torch.load(WEIGHTS, map_location='cpu'), strict=True)
    m.reset_classifier(1)
    return m


@torch.no_grad()
def predict(model, df, crop_dir, bs, workers, dev):
    dl = DataLoader(FaceDS(df, crop_dir, False), batch_size=bs * 2, shuffle=False, num_workers=workers, pin_memory=True)
    model.eval(); out = []
    for x, _ in dl:
        with torch.cuda.amp.autocast():
            out.append(torch.sigmoid(model(x.to(dev, non_blocking=True)).float().squeeze(1)).cpu())
    return torch.cat(out).numpy()


def safe_auc(y, s):
    return float(roc_auc_score(y, s)) if len(np.unique(y)) == 2 else float('nan')


def face_metrics(d, s, prefix):
    y = d.label.values; r = {}
    r[f'{prefix}_AUC'] = safe_auc(y, s)
    for t in ['FS', 'FA']:
        m = (y == 0) | (d.fake_type.values == t); r[f'{prefix}_AUC_{t}'] = safe_auc(y[m], s[m])
    for b in SIZE_LABELS:
        m = d.bin.values == b; r[f'{prefix}_AUC_{b}'] = safe_auc(y[m], s[m])
    r[f'{prefix}_ACC'] = float(((s >= .5) == (y == 1)).mean())
    ro = (y == 0) & d.in_orig_image.values; rm = (y == 0) & ~d.in_orig_image.values
    r[f'{prefix}_realface_FPR_origimg'] = float((s[ro] >= .5).mean()) if ro.any() else float('nan')
    r[f'{prefix}_realface_FPR_manipimg'] = float((s[rm] >= .5).mean()) if rm.any() else float('nan')
    r[f'{prefix}_fake_TPR'] = float((s[y == 1] >= .5).mean()) if (y == 1).any() else float('nan')
    return r


def image_level(dval, s, asap_val, meta_val):
    """val 图像级：每个样本取其所有人脸的最高分；正例=含 FS/FA，负例=Original 与 TS/TA。与 ASAP max(FS,FA) 在同一批样本上比较。"""
    best = {}
    for mi_str, sc in zip(dval.meta_indices.values, s):
        for mi in map(int, str(mi_str).split()):
            best[mi] = max(best.get(mi, 0.0), sc)
    idx = np.array(sorted(best)); fs = np.array([best[i] for i in idx])
    cls = np.array([meta_val[i]['fake_cls'] for i in idx]); y = np.char.startswith(cls.astype(str), 'face_').astype(int)
    pmc = np.stack([asap_val[i]['prob_mc'] for i in idx]); asap = np.maximum(pmc[:, 0], pmc[:, 1])
    nf = np.array([len(meta_val[i]['mtcnn_boxes']) for i in idx])
    r = dict(img_n=len(idx), img_n_no_face=len(meta_val) - len(idx), img_AUC_face=safe_auc(y, fs), img_AUC_asap=safe_auc(y, asap))
    m = (nf >= 2) & (nf <= 5)
    r.update(img_n_2to5=int(m.sum()), img_AUC_face_2to5=safe_auc(y[m], fs[m]), img_AUC_asap_2to5=safe_auc(y[m], asap[m]))
    # 只看 Original vs 照片被改（去掉 TS/TA）
    m2 = cls != 'text_swap'
    m2 &= cls != 'text_attribute'
    r.update(img_AUC_face_origVSimg=safe_auc(y[m2], fs[m2]), img_AUC_asap_origVSimg=safe_auc(y[m2], asap[m2]))
    return r


def balanced_subset(df, n, seed):
    rng = np.random.RandomState(seed)
    f, r = df[df.label == 1], df[df.label == 0]
    k = n // 2
    return pd.concat([f.iloc[rng.choice(len(f), min(k, len(f)), replace=False)],
                      r.iloc[rng.choice(len(r), min(k, len(r)), replace=False)]]).sample(frac=1, random_state=seed)


def plot(hist, out):
    try:
        import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    except Exception:
        return
    h = pd.DataFrame(hist)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(h.epoch, h.trainsub_AUC, 'o-', label='train subset (5000)'); ax[0].plot(h.epoch, h.val_AUC, 's-', label='val')
    ax[0].set_xlabel('epoch'); ax[0].set_ylabel('per-face AUC'); ax[0].legend(); ax[0].grid(alpha=.3)
    ax[1].plot(h.epoch, h.trainsub_realface_FPR_origimg, 'o-', label='train subset')
    ax[1].plot(h.epoch, h.val_realface_FPR_origimg, 's-', label='val')
    ax[1].set_xlabel('epoch'); ax[1].set_ylabel('real faces in Original images judged fake (thr 0.5)'); ax[1].legend(); ax[1].grid(alpha=.3)
    fig.tight_layout(); fig.savefig(f'{out}/curves.png', dpi=130); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=['smoke', 'trial', 'full'], required=True)
    ap.add_argument('--faces', required=True); ap.add_argument('--crop_dir', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--trial_n', type=int, default=30000); ap.add_argument('--epochs', type=int, default=3)
    ap.add_argument('--epoch_size', type=int, default=120000); ap.add_argument('--patience', type=int, default=2)
    ap.add_argument('--bs', type=int, default=64); ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--wd', type=float, default=1e-5); ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--seed', type=int, default=2026)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    json.dump({**vars(a), 'host': os.uname().nodename, 'cuda_visible': os.environ.get('CUDA_VISIBLE_DEVICES')},
              open(f'{a.out}/args.json', 'w'), indent=1)
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    dev = 'cuda'

    faces = pd.read_csv(a.faces, keep_default_na=False, dtype={'fake_type': str, 'meta_indices': str})
    faces['in_orig_image'] = faces.in_orig_image.astype(str) == 'True'
    tr_all, va_all = faces[faces.split == 'train'].reset_index(drop=True), faces[faces.split == 'val'].reset_index(drop=True)
    if a.mode == 'smoke':
        tr = balanced_subset(tr_all, 2000, a.seed); va = va_all.sample(5000, random_state=a.seed); a.epochs = 1
    elif a.mode == 'trial':
        tr = balanced_subset(tr_all, a.trial_n, a.seed); va = va_all
    else:
        tr = tr_all; va = va_all
    trsub = tr.sample(min(5000, len(tr)), random_state=0)
    print(f'[data] train {len(tr)} (fake {int(tr.label.sum())}, FS {(tr.fake_type == "FS").sum()}, FA {(tr.fake_type == "FA").sum()}) '
          f'val {len(va)}  train-subset {len(trsub)}', flush=True)
    tr[['face_key']].to_csv(f'{a.out}/train_faces_used.csv', index=False)

    if a.mode == 'full':
        w = np.where(tr.label.values == 1, 0.5 / tr.label.sum(), 0.5 / (tr.label == 0).sum())
        sampler = WeightedRandomSampler(torch.as_tensor(w, dtype=torch.double), a.epoch_size, replacement=True)
        dl = DataLoader(FaceDS(tr, a.crop_dir, True), batch_size=a.bs, sampler=sampler, num_workers=a.workers,
                        pin_memory=True, drop_last=True, persistent_workers=True)
    else:
        dl = DataLoader(FaceDS(tr, a.crop_dir, True), batch_size=a.bs, shuffle=True, num_workers=a.workers,
                        pin_memory=True, drop_last=True, persistent_workers=True)

    model = build_model().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    steps = a.epochs * len(dl)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps, pct_start=0.1, anneal_strategy='cos')
    scaler = torch.cuda.amp.GradScaler(); lossf = nn.BCEWithLogitsLoss()

    import json as _j
    meta_val = _j.load(open('${DATA_ROOT}/DGM4/metadata/val.json'))
    import pickle
    asap_val = pickle.load(open('${ASAP_PRED_ROOT}/preds_val_all.pkl', 'rb'))

    hist, best, bad_epochs, it = [], -1, 0, 0
    recent = []
    t_start = time.time()
    for ep in range(a.epochs):
        model.train(); t0 = time.time(); tot, n = 0.0, 0
        for x, y in dl:
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            with torch.cuda.amp.autocast():
                loss = lossf(model(x).squeeze(1), y)
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            lv = loss.item(); tot += lv * len(y); n += len(y); it += 1; recent.append(lv); recent = recent[-200:]
            if it % 50 == 0:
                print(f'  ep{ep} it{it}/{steps} loss {lv:.4f} avg200 {np.mean(recent):.4f} lr {sched.get_last_lr()[0]:.2e} '
                      f'{n / (time.time() - t0):.0f} img/s', flush=True)
            if len(recent) == 200 and np.mean(recent) < 0.01:
                open(f'{a.out}/STOPPED.txt', 'w').write(f'train loss avg200={np.mean(recent):.5f} < 0.01 at it {it}\n')
                print('[STOP] train loss 接近 0，终止', flush=True); sys.exit(3)
        t_train = time.time() - t0
        t1 = time.time()
        s_va = predict(model, va, a.crop_dir, a.bs, a.workers, dev); s_tr = predict(model, trsub, a.crop_dir, a.bs, a.workers, dev)
        t_eval = time.time() - t1
        rec = dict(epoch=ep, train_loss=tot / n, train_time_s=t_train, eval_time_s=t_eval, train_img_per_s=n / t_train)
        rec.update(face_metrics(trsub, s_tr, 'trainsub')); rec.update(face_metrics(va, s_va, 'val'))
        if a.mode != 'smoke':
            rec.update(image_level(va, s_va, asap_val, meta_val))
        rec['gap_AUC'] = rec['trainsub_AUC'] - rec['val_AUC']
        hist.append(rec)
        with open(f'{a.out}/history.jsonl', 'a') as f:
            f.write(json.dumps(rec) + '\n')
        print('[epoch]', json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec.items()}), flush=True)
        plot(hist, a.out)
        if rec['val_ACC'] >= 0.98:
            open(f'{a.out}/STOPPED.txt', 'w').write(f'val ACC={rec["val_ACC"]:.4f} >= 0.98 at epoch {ep}\n')
            print('[STOP] val 准确率 >= 98%，终止', flush=True); sys.exit(4)
        if rec['val_AUC'] > best:
            best = rec['val_AUC']; bad_epochs = 0
            torch.save(model.state_dict(), f'{a.out}/best.pth')
            o = va[['face_key', 'image', 'x1', 'y1', 'x2', 'y2', 'meta_indices', 'label', 'fake_type', 'bin', 'size', 'size256']].copy()
            o['score'] = s_va; o['epoch'] = ep; o.to_csv(f'{a.out}/val_scores_best.csv', index=False)
        else:
            bad_epochs += 1
            gaps = [h['gap_AUC'] for h in hist]
            widening = len(gaps) >= 2 and all(gaps[-k] > gaps[-k - 1] for k in range(1, min(bad_epochs, len(gaps) - 1) + 1))
            if a.mode == 'full' and bad_epochs >= a.patience and widening:
                open(f'{a.out}/EARLY_STOP.txt', 'w').write(
                    f'epoch {ep}: val AUC 连续 {bad_epochs} 个 epoch 未超过 best={best:.4f}，且 train-val 差距持续扩大 {gaps}\n')
                print('[early stop]', flush=True); break
    total = time.time() - t_start
    per_img_train = hist[0]['train_time_s'] / max(1, len(tr) if a.mode != 'full' else a.epoch_size)
    est = dict(total_s=total, train_s_per_img=per_img_train, eval_s=hist[-1]['eval_time_s'],
               est_full_epoch_h_at_120k=(per_img_train * 120000 + hist[-1]['eval_time_s'] * len(va_all) / len(va)) / 3600)
    json.dump(est, open(f'{a.out}/timing.json', 'w'), indent=1); print('[timing]', est)


if __name__ == '__main__':
    main()
