"""第 2 步：建逐脸数据集（只用 CPU，只读 metadata 和原图）。

子命令:
  records  OUT                 生成逐脸记录 faces.csv（按 split 内"图片路径+框坐标"去重）、标签矛盾、泄漏检查、统计 CSV
  estimate OUT CROP_DIR        随机抽 1000 张脸裁剪存 PNG，估算全部裁剪图大小，打印 ${STORAGE_ROOT} 剩余空间
  crop     OUT CROP_DIR [N] [MARGIN]
                               全部裁剪写盘（N<=8 个进程）；已存在的文件跳过。
                               不给 MARGIN 时用 faces.csv 里的 cx1..cy2（30% 余量，与原实验相同）；
                               给 MARGIN（如 0）时按该余量从 x1..y2 重新算裁剪框（消融用，必须写到新的 CROP_DIR）
  sheet    OUT CROP_DIR        随机 20 张原图尺寸 32~64 的脸拼成一张图

规则:
  - 标签：框与该样本 fake_image_box 完全一致 -> 假（FS: fake_cls 以 face_swap 开头；FA: 以 face_attribute 开头），其他为真。
  - 去重：同一 split 内按 (image, x1, y1, x2, y2) 去重，meta_indices 记录所有用到这张脸的样本行号；
    同一张脸在不同样本里标签不一致 -> 记入 label_conflicts.csv。
  - 裁剪：框四周各留 30%（按框宽/高），截断到图像边界，不缩放，PNG 无损保存；文件名 = sha1(image|x1,y1,x2,y2)。
  - 尺寸：size = sqrt(w*h)（原图像素，第 0 步主口径），size256 = sqrt(w*256/W * h*256/H)。
"""
import hashlib, json, os, random, shutil, sys
from multiprocessing import Pool
import numpy as np
import pandas as pd
from PIL import Image

META = '${DATA_ROOT}/DGM4/metadata'
ROOT = '${DATA_ROOT}'
SPLITS = ['train', 'val', 'test']
MARGIN = 0.30
ORIG_CROP_DIR = '${FACE_ROOT}/crops'   # 30% 余量的原裁剪目录（消融时禁止写入）
SIZE_EDGES = [0, 32, 64, 128, 256, np.inf]
SIZE_LABELS = ['<32', '32-64', '64-128', '128-256', '>=256']


def face_key(img, b):
    return hashlib.sha1(f'{img}|{int(b[0])},{int(b[1])},{int(b[2])},{int(b[3])}'.encode()).hexdigest()


def crop_box(b, W, H, margin=MARGIN):
    x1, y1, x2, y2 = b; w, h = x2 - x1, y2 - y1
    return (max(0, int(np.floor(x1 - margin * w))), max(0, int(np.floor(y1 - margin * h))),
            min(W, int(np.ceil(x2 + margin * w))), min(H, int(np.ceil(y2 + margin * h))))


def crop_path(crop_dir, key):
    return f'{crop_dir}/{key[:2]}/{key}.png'


# ---------------------------------------------------------------- records
def cmd_records(out):
    sz = pd.read_csv(f'{out}/image_sizes.csv'); wh = dict(zip(sz.image, zip(sz.W, sz.H)))
    recs, conflicts, metas = {}, [], {}
    for s in SPLITS:
        metas[s] = meta = json.load(open(f'{META}/{s}.json'))
        for i, m in enumerate(meta):
            W, H = wh[m['image']]
            mt = [tuple(int(v) for v in b) for b in m['mtcnn_boxes']]
            g = tuple(int(v) for v in m['fake_image_box']) if m['fake_image_box'] else None
            ftype = 'FS' if m['fake_cls'].startswith('face_swap') else ('FA' if m['fake_cls'].startswith('face_attribute') else '')
            for k, b in enumerate(mt):
                lab = int(g is not None and b == g)
                key = (s, m['image'], b)
                if key not in recs:
                    bw, bh = b[2] - b[0], b[3] - b[1]
                    recs[key] = dict(split=s, face_key=face_key(m['image'], b), image=m['image'],
                                     x1=b[0], y1=b[1], x2=b[2], y2=b[3], W=W, H=H, box_rank=k, n_faces=len(mt),
                                     size=float(np.sqrt(bw * bh)), size256=float(np.sqrt(bw * 256 / W * bh * 256 / H)),
                                     label=lab, fake_type=ftype if lab else '', meta_indices=[i], classes={m['fake_cls']},
                                     ranks={k}, nfaces_set={len(mt)})
                else:
                    r = recs[key]
                    r['meta_indices'].append(i); r['classes'].add(m['fake_cls']); r['ranks'].add(k); r['nfaces_set'].add(len(mt))
                    if r['label'] != lab or (lab and r['fake_type'] != ftype):
                        conflicts.append(dict(split=s, image=m['image'], box=b, meta_index=i, fake_cls=m['fake_cls'],
                                              label_this=lab, label_first=r['label'], first_meta_index=r['meta_indices'][0]))
    df = pd.DataFrame(recs.values())
    df['n_samples'] = df.meta_indices.map(len)
    df['rank_inconsistent'] = df.ranks.map(len) > 1
    df['nfaces_inconsistent'] = df.nfaces_set.map(len) > 1
    df['in_orig_image'] = df.image.str.startswith('DGM4/origin/')
    df['classes'] = df.classes.map(lambda c: '|'.join(sorted(c)))
    df['meta_indices'] = df.meta_indices.map(lambda l: ' '.join(map(str, l)))
    df['bin'] = pd.cut(df['size'], SIZE_EDGES, right=False, labels=SIZE_LABELS).astype(str)
    df['bin256'] = pd.cut(df['size256'], SIZE_EDGES, right=False, labels=SIZE_LABELS).astype(str)
    cb = [crop_box((r.x1, r.y1, r.x2, r.y2), r.W, r.H) for r in df.itertuples()]
    df[['cx1', 'cy1', 'cx2', 'cy2']] = np.array(cb)
    df = df.drop(columns=['ranks', 'nfaces_set'])
    df.to_csv(f'{out}/faces.csv', index=False)
    n_raw = sum(len(m['mtcnn_boxes']) for s in SPLITS for m in metas[s])
    print(f'[records] 逐样本逐框 {n_raw} 条 -> split 内去重后 {len(df)} 张脸；'
          f'跨 split 唯一脸 {df.face_key.nunique()}；标签矛盾 {len(conflicts)} 条；'
          f'同一张脸在不同样本中框序号不同 {int(df.rank_inconsistent.sum())}，人脸数不同 {int(df.nfaces_inconsistent.sum())}')
    pd.DataFrame(conflicts).to_csv(f'{out}/label_conflicts.csv', index=False)
    if conflicts:
        print(pd.DataFrame(conflicts).head(10).to_string())

    # 泄漏检查
    L = []
    for a, b in [('train', 'val'), ('train', 'test'), ('val', 'test')]:
        pa, pb = {m['image'] for m in metas[a]}, {m['image'] for m in metas[b]}
        ia, ib = {m['id'] for m in metas[a]}, {m['id'] for m in metas[b]}
        fa, fb = set(df[df.split == a].face_key), set(df[df.split == b].face_key)
        ov = pa & pb
        nb_samples = sum(m['image'] in ov for m in metas[b])
        L.append(dict(pair=f'{a}-{b}', img_overlap=len(ov), img_overlap_frac_of_second=len(ov) / len(pb),
                      samples_in_second_using_overlap_img=nb_samples, id_overlap=len(ia & ib), face_overlap=len(fa & fb),
                      orig_img_overlap=sum(p.startswith('DGM4/origin/') for p in ov)))
    # 不同路径但同一原始新闻图？只能按 id 粗看：同 id 跨 split
    lk = pd.DataFrame(L); print('[leak]\n', lk.to_string(index=False)); lk.to_csv(f'{out}/step2_leakage.csv', index=False)
    # 额外：id 在 split 内是否唯一、同 id 是否同图
    for s in SPLITS:
        ids = pd.Series([m['id'] for m in metas[s]]); print(f'    {s}: 样本 {len(ids)} 唯一 id {ids.nunique()}')

    # 统计
    st = df.groupby('split').apply(lambda d: pd.Series(dict(
        n_faces=len(d), n_real=int((d.label == 0).sum()), n_FS=int((d.fake_type == 'FS').sum()),
        n_FA=int((d.fake_type == 'FA').sum()), real_per_fake=(d.label == 0).sum() / max(1, d.label.sum()),
        n_real_in_orig_img=int(((d.label == 0) & d.in_orig_image).sum()),
        n_real_in_manip_img=int(((d.label == 0) & ~d.in_orig_image).sum()),
        size_p10=d['size'].quantile(.1), size_p50=d['size'].median(), size_p90=d['size'].quantile(.9))))
    print('[stats]\n', st.round(2).to_string()); st.to_csv(f'{out}/step2_face_counts.csv')
    df['lab_type'] = np.where(df.label == 1, df.fake_type, 'real')
    sb = pd.crosstab([df.split, df.lab_type], df.bin)[SIZE_LABELS]
    print('[stats] 按原图尺寸分组:\n', sb.to_string()); sb.to_csv(f'{out}/step2_face_size_dist.csv')
    sb2 = pd.crosstab([df.split, df.lab_type], df.bin256)
    sb2.to_csv(f'{out}/step2_face_size256_dist.csv')


# ---------------------------------------------------------------- crop
def _crop_one(args):
    img, items, crop_dir = args          # items: [(key, (cx1,cy1,cx2,cy2))]
    n = 0
    try:
        im = None
        for key, cb in items:
            p = crop_path(crop_dir, key)
            if os.path.exists(p):
                continue
            if im is None:
                im = Image.open(f'{ROOT}/{img}').convert('RGB')
            os.makedirs(os.path.dirname(p), exist_ok=True)
            tmp = p + '.tmp'
            im.crop(cb).save(tmp, format='PNG'); os.replace(tmp, p); n += 1
    except Exception as e:  # noqa
        return img, -1, str(e)
    return img, n, ''


def _jobs(df, crop_dir):
    u = df.drop_duplicates('face_key')
    return [(img, [(r.face_key, (r.cx1, r.cy1, r.cx2, r.cy2)) for r in g.itertuples()], crop_dir)
            for img, g in u.groupby('image')]


def cmd_estimate(out, crop_dir):
    df = pd.read_csv(f'{out}/faces.csv')
    u = df.drop_duplicates('face_key')
    smp = u.sample(1000, random_state=2026)
    tmpdir = f'{crop_dir}_estimate'
    for _ in map(_crop_one, _jobs(smp, tmpdir)):
        pass
    sizes = [os.path.getsize(crop_path(tmpdir, k)) for k in smp.face_key]
    est = np.mean(sizes) * len(u)
    st = shutil.disk_usage('${STORAGE_ROOT}')
    print(f'[estimate] 抽样 1000 张 PNG 平均 {np.mean(sizes) / 1024:.1f} KB（p50 {np.median(sizes) / 1024:.1f}, '
          f'p99 {np.quantile(sizes, .99) / 1024:.1f}）；唯一脸 {len(u)} 张 -> 估计总大小 {est / 2**30:.2f} GiB')
    print(f'[estimate] ${STORAGE_ROOT} 剩余 {st.free / 2**40:.2f} TiB；估计大小占剩余 {100 * est / st.free:.3f}%')
    shutil.rmtree(tmpdir)


def cmd_crop(out, crop_dir, nproc, margin=None):
    df = pd.read_csv(f'{out}/faces.csv')
    if margin is not None:
        assert os.path.realpath(crop_dir) != os.path.realpath(ORIG_CROP_DIR), 'margin 消融必须写到新目录，不能写进 30% 余量的 crops/'
        cb = [crop_box((r.x1, r.y1, r.x2, r.y2), r.W, r.H, margin) for r in df.itertuples()]
        df[['cx1', 'cy1', 'cx2', 'cy2']] = np.array(cb)
    jobs = _jobs(df, crop_dir)
    print(f'[crop] {len(jobs)} 张原图，{df.face_key.nunique()} 张脸，{nproc} 进程，'
          f'余量 {"faces.csv(30%)" if margin is None else margin}', flush=True)
    bad, done = [], 0
    with Pool(nproc) as pool:
        for k, (img, n, err) in enumerate(pool.imap_unordered(_crop_one, jobs, chunksize=64)):
            if n < 0:
                bad.append((img, err))
            else:
                done += n
            if k % 20000 == 0:
                print(f'  {k}/{len(jobs)} images, {done} crops written', flush=True)
    print(f'[crop] 写入 {done} 张；失败图片 {len(bad)}', bad[:5])
    miss = [k for k in df.face_key.unique() if not os.path.exists(crop_path(crop_dir, k))]
    print(f'[crop] 缺失裁剪图 {len(miss)}')


def cmd_sheet(out, crop_dir):
    df = pd.read_csv(f'{out}/faces.csv')
    sel = df[(df['size'] >= 32) & (df['size'] < 64)].drop_duplicates('face_key').sample(20, random_state=7)
    cell = 160; sheet = Image.new('RGB', (cell * 5, (cell + 14) * 4), 'white')
    from PIL import ImageDraw
    d = ImageDraw.Draw(sheet)
    for j, r in enumerate(sel.itertuples()):
        im = Image.open(crop_path(crop_dir, r.face_key))
        w, h = im.size; s = cell / max(w, h)
        im2 = im.resize((max(1, round(w * s)), max(1, round(h * s))), Image.NEAREST)
        x, y = (j % 5) * cell, (j // 5) * (cell + 14)
        sheet.paste(im2, (x, y))
        # 原框在裁剪图中的位置
        bx1, by1 = (r.x1 - r.cx1) * s + x, (r.y1 - r.cy1) * s + y
        d.rectangle([bx1, by1, bx1 + (r.x2 - r.x1) * s, by1 + (r.y2 - r.y1) * s], outline='red')
        d.text((x + 2, y + cell), f"{'F' + r.fake_type if r.label else 'real'} s={r.size:.0f} {w}x{h}", fill='black')
    p = f'{out}/step2_contact_sheet_size32-64.png'; sheet.save(p)
    sel[['split', 'image', 'x1', 'y1', 'x2', 'y2', 'size', 'size256', 'label', 'fake_type']].to_csv(
        f'{out}/step2_contact_sheet_items.csv', index=False)
    print('[sheet]', p)


if __name__ == '__main__':
    c = sys.argv[1]
    if c == 'records':
        cmd_records(sys.argv[2])
    elif c == 'estimate':
        cmd_estimate(sys.argv[2], sys.argv[3])
    elif c == 'crop':
        cmd_crop(sys.argv[2], sys.argv[3], min(8, int(sys.argv[4]) if len(sys.argv) > 4 else 8),
                 float(sys.argv[5]) if len(sys.argv) > 5 else None)
    elif c == 'sheet':
        cmd_sheet(sys.argv[2], sys.argv[3])
