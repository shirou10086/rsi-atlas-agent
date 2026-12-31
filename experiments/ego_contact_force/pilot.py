"""Local research pilot on the index-press subset of EgoPressure (CVPR 2025).
There is no agent sandbox in this package. Never use this local scorer as a public task.
"""
import argparse
import csv
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image
import pyarrow.parquet as pq
from threadpoolctl import threadpool_limits

REPO = 'eth-siplab/EgoPressure'
FILES = ('cam-d.color.parquet', 'pressure.parquet')
SHAPE = (105, 185)
LAGS = (0, 1, 3, 7)
SEED = 1226
MODES = ('single', 'ordered', 'pooled', 'shuffled')
PRESETS = {'smoke': (1,), 'mini': (1, 2, 3, 4), 'full': tuple(range(1, 22))}


def sequences(preset):
    for i in PRESETS[preset]:
        sub = f'p_{i:03d}'
        role = ('test' if i >= 16 else 'dev' if i >= 13 else 'train') if preset == 'full' else (
            'dev' if i == 4 else 'train')
        for side in ('left', 'right'):
            for level in ('high', 'low', 'no-contact'):
                yield sub, role, side, level, Path('data') / sub / f'{sub}_index_press_{level}_x5_{side}'


def fetch(root, preset, revision):
    from huggingface_hub import HfApi, hf_hub_download
    root.mkdir(exist_ok=True, parents=True)
    marker = root / 'pilot_revision.txt'
    prior = marker.read_text().strip() if marker.exists() else None
    rev = revision or prior or 'main'
    sha = HfApi().dataset_info(REPO, revision=rev).sha
    if not sha or (prior and prior != sha):
        raise ValueError('Dataset revision mismatch. Use a fresh data directory.')
    marker.write_text(sha + '\n')
    for *_, rel in sequences(preset):
        for filename in FILES:
            hf_hub_download(REPO, (rel / filename).as_posix(), repo_type='dataset',
                            revision=sha, local_dir=str(root))


def total_force(cell):
    if not cell.is_valid:
        return np.nan
    grid = np.asarray(cell.values.to_numpy(zero_copy_only=False), dtype=np.float64)
    if grid.size != np.prod(SHAPE):
        raise ValueError(f'Expected 105 x 185 grid, got {grid.size} entries')
    if not np.isfinite(grid).all():
        return np.nan
    # Counts represent force per taxel. Do not multiply by area or sum a MANO map.
    n = grid.sum() / 1736.
    return n if n >= 0. else np.nan


def read_sequence(folder):
    forces = {}
    for batch in pq.ParquetFile(folder / FILES[1]).iter_batches(32, columns=['frame', 'force']):
        for frame, cell in zip(*batch.columns):
            idx = int(frame.as_py())
            if idx in forces:
                raise ValueError('Duplicate force frame')
            forces[idx] = total_force(cell)
    pixels = {}
    for batch in pq.ParquetFile(folder / FILES[0]).iter_batches(16, columns=['frame', 'image']):
        for frame, cell in zip(*batch.columns):
            idx = int(frame.as_py())
            if idx in pixels:
                raise ValueError('Duplicate image frame')
            data = cell.as_py()
            raw = data['bytes'] if isinstance(data, dict) else data
            with Image.open(io.BytesIO(raw)) as im:
                im.draft('RGB', (160, 90))
                thumb = im.convert('RGB').resize((16, 9), Image.Resampling.BOX)
            pixels[idx] = np.asarray(thumb, dtype=np.float32).ravel() / 255.
    ids = np.array(sorted(pixels), dtype=np.int64)
    if not len(ids):
        raise ValueError(f'Empty video shard in {folder}')
    rgb = np.stack([pixels[i] for i in ids])
    # Never replace missing pressure measurements with zero.
    force = np.array([forces.get(i, np.nan) for i in ids])
    return ids, rgb, force, len(forces)


def causal_features(ids, rgb, rng, horizon=0):
    """Only image pixels and frame indices enter this function. No labels or filenames."""
    if (np.diff(ids) <= 0).any():
        raise ValueError('Frame IDs must increase')
    if horizon < 0:
        raise ValueError('Forecast horizon cannot be negative')
    # Require a continuous timeline through the target, but stop pixels at the cutoff.
    span = max(LAGS) + horizon
    targets = np.arange(span, len(ids))
    targets = targets[ids[targets] - ids[targets - span] == span]
    last = targets - horizon
    now = rgb[last]
    diffs = np.stack([rgb[last - lag] - now for lag in LAGS[1:]], axis=1)
    # Fresh independent permutation per window; keep the current frame fixed.
    perm = rng.random(diffs.shape[:2]).argsort(axis=1)
    shuffled = np.take_along_axis(diffs, perm[:, :, None], axis=1)
    return targets, {'single': now,
                  'ordered': np.column_stack([now, diffs.reshape(len(last), 3 * rgb.shape[1])]),
                  'pooled': np.column_stack([now, np.tile(diffs.mean(axis=1), (1, 3))]),
                  'shuffled': np.column_stack([now, shuffled.reshape(len(last), 3 * rgb.shape[1])])}


def training_median(y):
    if not len(y):
        raise ValueError('No valid training frames')
    return float(np.median(y))


def score(frames, pred, threshold, margin):
    """Interior mask uses GT, solely for evaluation. No future samples are model inputs."""
    y, idx = frames['y'], frames['id']
    valid = np.isfinite(y)
    touch = valid & (y >= threshold)
    # For a sustained window require eight consecutive, labeled contact frames.
    interior = np.zeros(len(y), bool)
    if len(y) >= 8:
        interior[7:] = ((idx[7:] - idx[:-7] == 7) &
                          np.lib.stride_tricks.sliding_window_view(touch, 8).all(axis=1))
    if not np.isfinite(pred).all() or pred.shape != y.shape:
        raise ValueError('Invalid predictions')
    err = np.abs(pred-y)
    d = y[3:] - y[:-3]
    dp = pred[3:] - pred[:-3]
    dy = interior[3:] & (np.abs(d) >= margin)
    return dict(n=int(valid.sum()), n_contact=int(touch.sum()), n_interior=int(interior.sum()),
                n_change=int(dy.sum()), abs_all=float(err[valid].sum()),
                abs_contact=float(err[touch].sum()), abs_interior=float(err[interior].sum()),
                up=int((dy & (d>0)).sum()), down=int((dy & (d<0)).sum()),
                up_ok=int((dy & (d>0) & (dp>0)).sum()), down_ok=int((dy & (d<0) & (dp<0)).sum()),
                tp=int((touch & (pred>=threshold)).sum()),
                fp=int((valid & ~touch & (pred>=threshold)).sum()),
                fn=int((touch & (pred<threshold)).sum()))


def ratio(n, d):
    return float(n/d) if d else None


def summarize(stats):
    s = {key: sum(x[key] for x in stats) for key in stats[0]}
    up, down = ratio(s['up_ok'], s['up']), ratio(s['down_ok'], s['down'])
    return dict(frames=s['n'], contact=s['n_contact'], interior=s['n_interior'],
                rising=s['up'], falling=s['down'], all_mae_N=ratio(s['abs_all'],s['n']),
                contact_mae_N=ratio(s['abs_contact'],s['n_contact']),
                sustained_mae_N=ratio(s['abs_interior'],s['n_interior']),
                direction_bal_acc=(up+down)/2 if None not in (up,down) else None,
                contact_f1=ratio(2*s['tp'],2*s['tp']+s['fp']+s['fn']))


def write_csv(path, rows):
    if not rows:
        return
    with path.open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def run(root, output, preset, subset, threshold=.2, margin=.2, alpha=10., seed=SEED, horizon=0):
    if threshold<=0 or margin<=0 or alpha<=0 or not np.isfinite([threshold,margin,alpha]).all():
        raise ValueError('Thresholds and regularization must be finite and positive')
    if subset == 'test' and preset != 'full':
        raise ValueError('Only the full preset supports test')
    audit, records = [], []
    stats = {}
    ys = []
    # A fixed split and ordered iteration ensure that no test record is read for training.
    rng = np.random.default_rng(seed)
    for sub, role, side, level, rel in sequences(preset):
        if role not in ('train',subset):
            continue
        ids, rgb, force, nf = read_sequence(root / rel)
        rows, xs = causal_features(ids, rgb, rng, horizon)
        y = force[rows]
        ok = np.isfinite(y)
        audit.append(dict(subject=sub, role=role, hand=side, condition=level, rgb=len(ids),
                          force_rows=nf, valid_aligned=int(np.isfinite(force).sum()),
                          usable=int(ok.sum()), active=int((y>=threshold).sum()),
                          max_N=float(y[ok].max()) if ok.any() else None))
        if preset=='smoke':
            continue
        if not ok.any():
            raise ValueError(f'No usable data for {rel}. Check raw grid, frame IDs and license.')
        if role=='train':
            ys.append(y[ok])
            # Accumulate normal equations for ridge regression, bounding RAM consumption.
            for key, x in xs.items():
                z = np.column_stack([np.ones(ok.sum()), x[ok]])
                if key not in stats:
                    stats[key] = [z.T@z, z.T@y[ok]]
                else:
                    stats[key][0] += z.T@z
                    stats[key][1] += z.T@y[ok]
        else:
            records.append((sub, side, level, dict(id=ids[rows], y=y), xs))
    output.mkdir(parents=True)
    write_csv(output/'audit.csv', audit)
    revfile = root/'pilot_revision.txt'
    result = dict(preset=preset, subset=subset, lags=LAGS, horizon_frames=horizon, seed=seed, contact_N=threshold,
                  change_N=margin, alpha=alpha, dataset=REPO,
                  revision=revfile.read_text().strip() if revfile.exists() else 'local/unverified')
    if preset=='smoke':
        if any(x['usable']==0 for x in audit):
            raise ValueError('Check audit.csv. At least one sequence has no usable labels.')
        result.update(sequences=len(audit), usable_frames=sum(x['usable'] for x in audit))
    else:
        w = {}
        for key, (cov, cross) in stats.items():
            diag = np.arange(1, len(cross))
            cov[diag,diag] += alpha
            w[key] = np.linalg.solve(cov, cross)
        mid = training_median(np.concatenate(ys))
        people = sorted({record[0] for record in records})
        per, raw, pairs = [], [], []
        for key in ('median',)+MODES:
            out = {sub: [] for sub in people}
            group = {}
            for sub, side, level, frames, xs in records:
                y = frames['y']
                pred = np.full_like(y,mid) if key=='median' else np.maximum(0.,xs[key]@w[key][1:]+w[key][0])
                counts = score(frames, pred, threshold, margin)
                out[sub].append(counts)
                raw.append(dict(subject=sub,hand=side,condition=level,model=key,**counts))
                mask = y>=threshold
                if mask.any() and level in ('high','low'):
                    group[sub,side,level] = (float(np.median(y[mask])),float(np.median(pred[mask])))
            for sub in people:
                pair_scores=[]
                for side in ('left','right'):
                    a = group.get((sub,side,'high'))
                    b = group.get((sub,side,'low'))
                    if a and b and abs(a[0]-b[0])>=margin:
                        diff = (a[1]-b[1])*(a[0]-b[0])
                        acc = 1.0 if diff>0 else .5 if diff==0 else 0.
                        pair_scores.append(acc)
                        pairs.append(dict(subject=sub,model=key,hand=side,actual_delta_N=a[0]-b[0],
                                          predicted_delta_N=a[1]-b[1],rank_score=acc))
                per.append(dict(subject=sub,model=key,**summarize(out[sub]),
                                paired_hands=len(pair_scores),
                                rank=ratio(sum(pair_scores),len(pair_scores))))
        write_csv(output/'subjects.csv',per)
        write_csv(output/'diagnostics.csv',raw)
        write_csv(output/'pairs.csv',pairs)
        metrics = ('all_mae_N','contact_mae_N','sustained_mae_N','direction_bal_acc','contact_f1','rank')
        means, n_people = {}, {}
        for key in ('median',)+MODES:
            vals = {m:[r[m] for r in per if r['model']==key and r[m] is not None] for m in metrics}
            means[key]={m:ratio(sum(v),len(v)) for m,v in vals.items()}
            n_people[key]={m:len(v) for m,v in vals.items()}
        result.update(macro_per_subject=means, subjects_with_support=n_people)
    (output/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=('fetch','run'))
    p.add_argument('--preset', choices=PRESETS, default='smoke')
    p.add_argument('--root', type=Path, default=Path('local_data'))
    p.add_argument('--revision', help='Hugging Face dataset commit, for fetch')
    p.add_argument('--split', choices=('dev','test'), default='dev')
    p.add_argument('--out', type=Path, help='New output directory')
    p.add_argument('--contact', type=float, default=.2)
    p.add_argument('--margin', type=float, default=.2)
    p.add_argument('--alpha', type=float, default=10.)
    p.add_argument('--horizon', type=int, choices=(0, 3), default=0,
                   help='Predict normal force this many frames after the last RGB input')
    p.add_argument('--seed', type=int, default=SEED, help='History shuffle seed')
    a=p.parse_args()
    if a.action=='fetch':
        fetch(a.root, a.preset, a.revision)
        return
    suffix = f'_h{a.horizon}' if a.horizon else ''
    dest=a.out or Path('local_results')/(a.preset+'_'+a.split+suffix)
    if dest.exists():
        p.error('Output exists. Set --out to a fresh path to preserve the previous run.')
    with threadpool_limits(limits=4):
        print(json.dumps(run(a.root,dest,a.preset,a.split,a.contact,a.margin,a.alpha,a.seed,a.horizon),indent=2))


if __name__=='__main__':
    main()
