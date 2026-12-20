from __future__ import annotations
import json
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import ks_2samp, beta as beta_dist
import experiment as C
from experiments import statistical_analysis as S3
PARTS = ('RESID', 'GROWTH', 'FARCI', 'EXCL', 'DISC', 'FLOOR')
FLOORS = (0.0, 0.5, 0.6, 0.7)
POOL_BANDS = [(0, 1000), (1000, 5000), (5000, 20000), (20000, 10 ** 9)]
FARCI_MODES = (('base_set', 'np_global'), ('base_set', 'fisch_global'), ('base_summary256', 'np_global'))

def d1(name):
    p = C.stored(C.RESULTS / 'residuals' / name)
    if not p.exists():
        raise FileNotFoundError(f'D1 output missing: {p}')
    return pd.read_parquet(p)

def part_resid(out):
    CR, TR = (d1('residuals_calibration.parquet'), d1('residuals_test.parquet'))
    rows = []
    for a, ca in CR.groupby('alpha'):
        for dom, cd in ca.groupby('domain'):
            q = np.percentile(cd.residual, [5, 25, 50, 75, 95])
            rows.append(dict(alpha=a, set='calibration', domain=dom, kind='base', rows=len(cd), p05=q[0], p25=q[1], median=q[2], p75=q[3], p95=q[4], mean=float(cd.residual.mean()), share_above_lambda=np.nan, violation_rate=np.nan, ks_vs_all_calibration=np.nan, ks_vs_same_domain_calibration=np.nan))
        lam = TR[TR.alpha == a].groupby('training_seed').Lambda.first()
        for (dom, kind), g in TR[TR.alpha == a].groupby(['domain', 'kind']):
            ref_all = ca.residual.to_numpy()
            ref_dom = ca[ca.domain == dom].residual.to_numpy()
            q = np.percentile(g.residual, [5, 25, 50, 75, 95])
            rows.append(dict(alpha=a, set='test', domain=dom, kind=kind, rows=len(g), p05=q[0], p25=q[1], median=q[2], p75=q[3], p95=q[4], mean=float(g.residual.mean()), share_above_lambda=float((g.residual > g.Lambda).mean()), violation_rate=float(g.violation.mean()), ks_vs_all_calibration=float(ks_2samp(g.residual, ref_all).statistic), ks_vs_same_domain_calibration=float(ks_2samp(g.residual, ref_dom).statistic) if len(ref_dom) else np.nan))
        C.atomic_json(out / f'lambda_alpha{a}.json', {str(int(k)): float(v) for k, v in lam.items()})
    R = pd.DataFrame(rows)
    C.save_csv(R, out / 'residual_summary.csv')
    return {'rows': len(R)}

def part_growth(out):
    TR = d1('residuals_test.parquet')
    key = ['alpha', 'training_seed', 'domain', 'structure', 'M', 'seed']
    tpr = []
    for a in (0.01, 0.05):
        for s in C.SEEDS:
            A = pd.read_parquet(C.arm_path(100, round(1 - a, 2), 'base_set', s, 'np_global'))
            tpr.append(A[['domain', 'structure', 'kind', 'M', 'seed', 'TPR23', 'M_eff']].assign(alpha=a, training_seed=s))
    T = pd.concat(tpr, ignore_index=True)
    TR = TR.merge(T, on=['alpha', 'training_seed', 'domain', 'structure', 'kind', 'M', 'seed'], how='left')
    if TR.TPR23.isna().any():
        raise ValueError('TPR missing for some residual rows')
    base = TR[TR.kind == 'base'].set_index(key)
    rows = []
    for kind in ('grow_i', 'grow_ii'):
        g = TR[TR.kind == kind].set_index(key)
        j = g.join(base, rsuffix='_base', how='inner')
        for c in ('q_target', 'q_pred', 'residual', 'FAR', 'TPR23'):
            j[f'd_{c}'] = j[c] - j[f'{c}_base']
        j['d_violation'] = j.violation.astype(float) - j.violation_base.astype(float)
        j = j.reset_index()
        C.save_parquet(j, out / f'paired_{kind}.parquet')
        for (a, dom), h in j.groupby(['alpha', 'domain']):
            rows.append(dict(alpha=a, domain=dom, kind=kind, pairs=len(h), M_eff_ratio=float((h.M_eff / h.M_eff_base).median()), d_q_target_mean=float(h.d_q_target.mean()), d_q_target_median=float(h.d_q_target.median()), d_q_pred_mean=float(h.d_q_pred.mean()), d_residual_mean=float(h.d_residual.mean()), d_FAR_mean=float(h.d_FAR.mean()), V_base=float(h.violation_base.mean()), V_variant=float(h.violation.mean()), d_TPR_mean=float(h.d_TPR23.mean()), share_residual_above_lambda=float((h.residual > h.Lambda).mean())))
    R = pd.DataFrame(rows)
    C.save_csv(R, out / 'growth_inflow_paired.csv')
    return {'rows': len(R)}

def cp_interval(k, n, level=0.95):
    a = (1 - level) / 2
    lo = np.where(k > 0, beta_dist.ppf(a, k, n - k + 1), 0.0)
    hi = np.where(k < n, beta_dist.ppf(1 - a, k + 1, n - k), 1.0)
    return (lo, hi)

def classify(A, a):
    k = np.rint(A.FAR.to_numpy() * A.n_eval.to_numpy()).astype(int)
    n = A.n_eval.to_numpy().astype(int)
    if np.abs(k / n - A.FAR.to_numpy()).max() > 1e-09:
        raise ValueError('FAR is not a count ratio')
    lo, hi = cp_interval(k, n)
    cls = np.where(lo > a, 'above', np.where(hi <= a, 'below', 'undetermined'))
    return A.assign(k=k, ci_low=lo, ci_high=hi, ci_class=cls, point_violation=A.FAR.to_numpy() > a + 1e-12)

def farci_summary(g):
    return pd.Series(dict(registries=len(g), point_violation=float(g.point_violation.mean()), above=float((g.ci_class == 'above').mean()), below=float((g.ci_class == 'below').mean()), undetermined=float((g.ci_class == 'undetermined').mean()), violation_but_undetermined=float(((g.ci_class == 'undetermined') & g.point_violation).mean()), no_violation_but_undetermined=float(((g.ci_class == 'undetermined') & ~g.point_violation).mean()), min_pool=int(g.n_eval.min()), median_pool=float(g.n_eval.median())))


def part_farci(out):
    frames = []
    for n in (10, 100):
        for a in (0.01, 0.05):
            beta = round(1 - a, 2)
            for mode, cal in FARCI_MODES:
                for s in C.SEEDS:
                    frames.append(classify(pd.read_parquet(C.arm_path(n, beta, mode, s, cal)), a))
            z = C.stored(C.RESULTS / 'support_baselines' / 'rows_new_baselines.parquet')
            if z.exists():
                Z = pd.read_parquet(z)
                Z = Z[(Z.method == 'Z-norm + NP rank') & (Z.n == n) & np.isclose(Z.alpha, a)]
                if len(Z):
                    frames.append(classify(Z, a))
    A = pd.concat(frames, ignore_index=True)
    band = np.full(len(A), '', dtype=object)
    for lo, hi in POOL_BANDS:
        band[(A.n_eval >= lo) & (A.n_eval < hi)] = f"{lo}-{(hi if hi < 10 ** 9 else 'inf')}"
    A['pool_band'] = band
    cols = ['method', 'n', 'alpha']

    S1 = A.groupby(cols).apply(farci_summary).reset_index()
    S2 = A.groupby(cols + ['pool_band']).apply(farci_summary).reset_index()
    S3_ = A.groupby(cols + ['domain']).apply(farci_summary).reset_index()
    C.save_csv(S1, out / 'farci_by_method.csv')
    C.save_csv(S2, out / 'farci_by_pool_band.csv')
    C.save_csv(S3_, out / 'farci_by_domain.csv')
    small = A[np.isclose(A.alpha, 0.01)].nsmallest(1, 'n_eval').n_eval.iloc[0]
    C.save_parquet(A[['method', 'n', 'alpha', 'training_seed', 'domain', 'structure', 'kind', 'M', 'seed', 'n_eval', 'FAR', 'k', 'ci_low', 'ci_high', 'ci_class', 'point_violation']], out / 'farci_rows.parquet')
    return {'rows': len(A), 'smallest_pool': int(small)}

def part_excl(out):
    ref = C.REFERENCE
    inv = json.loads((ref / 'invalid_tasks.json').read_text(encoding='utf-8-sig'))
    E = pd.DataFrame(inv)
    E['reason_type'] = E.reason.str.split(':').str[0]
    C.save_csv(E.groupby(['role', 'domain', 'M', 'structure', 'reason_type']).size().rename('excluded').reset_index(), out / 'excluded_by_cell.csv')
    man = json.loads((ref / 'reference_manifest.json').read_text(encoding='utf-8-sig'))
    cache = Path(man['task_cache'])
    if not cache.is_dir():
        raise FileNotFoundError(cache)
    rows = []
    for f in sorted(cache.glob('*.npz.json')):
        j = json.loads(f.read_text(encoding='utf-8-sig'))
        rows.append(dict(role=j['role'], domain=j['domain'], M=j['M'], structure=j['structure'], seed=j['seed'], constructible=bool(j['kinds']), kinds='+'.join(sorted(j['kinds'])) if j['kinds'] else '', note=j.get('note', '')))
    T = pd.DataFrame(rows)
    cell = T.groupby(['role', 'domain', 'M', 'structure']).agg(designed=('seed', 'size'), constructible=('constructible', 'sum')).reset_index()
    cell['excluded'] = cell.designed - cell.constructible
    cell['excluded_share'] = cell.excluded / cell.designed
    C.save_csv(cell, out / 'design_vs_constructible.csv')
    k = T[T.constructible].groupby(['role', 'domain', 'M', 'kinds']).size().rename('bundles').reset_index()
    C.save_csv(k, out / 'kinds_built.csv')
    return {'designed': int(len(T)), 'constructible': int(T.constructible.sum()), 'excluded': int(len(E)), 'excluded_matches_manifest': bool(len(T) - int(T.constructible.sum()) == len(E))}

def part_disc(out, B):
    p = C.stored(C.RESULTS / 'disc21' / 'rows.parquet')
    R = pd.read_parquet(p)
    R = R[R.scheme == 'dbp']
    R = R.assign(sentinel=R.sentinel.astype(bool), violation=R.violation.astype(bool))
    rng = np.random.default_rng(20261016)
    per_seed, ci = ([], [])
    for (n, a), g in R.groupby(['n', 'alpha']):
        a = float(a)
        cond = g.groupby(['method', 'training_seed', 'kind', 'M']).agg(V=('violation', 'mean'), FAR=('FAR', 'mean'), TPR23=('TPR23', 'mean'), BA23=('BA23', 'mean'), base=('baseline_BA23', 'mean')).reset_index()
        cond['meets'] = (cond.V <= C.DELTA + 1e-12) & (cond.BA23 >= cond.base - 1e-12)
        ps = cond.groupby(['method', 'training_seed']).agg(V=('V', 'mean'), FAR=('FAR', 'mean'), TPR23=('TPR23', 'mean'), BA23=('BA23', 'mean'), passing=('meets', 'sum')).reset_index()
        per_seed.append(ps.assign(n=n, alpha=a))
        trained = g[g.training_seed >= 0]
        if len(trained):
            A = trained.copy()
            mats, conds, base, _ = S3.arrays(A)
            for m, x in mats.items():
                pt = S3.stats_from(x, base, conds)
                draws = {k: np.empty(B) for k in pt}
                for b0 in range(0, B, 50):
                    bb = min(50, B - b0)
                    tix = {c: rng.integers(0, len(pos), size=(bb, len(pos))) for c, pos in conds.items()}
                    six = rng.integers(0, x['violation'].shape[0], size=(bb, x['violation'].shape[0]))
                    r = S3.stats_from(x, base, conds, tix, six)
                    for k in r:
                        draws[k][b0:b0 + bb] = r[k]
                for k in pt:
                    lo, hi = np.percentile(draws[k], [2.5, 97.5])
                    ci.append(dict(n=n, alpha=a, method=m, metric=k, estimate=float(pt[k][0]), ci_low=float(lo), ci_high=float(hi), draws=B))
    P = pd.concat(per_seed, ignore_index=True)
    C.save_csv(P, out / 'disc21_per_seed.csv')
    summ = P.groupby(['n', 'alpha', 'method']).agg(seeds=('training_seed', 'nunique'), V=('V', 'mean'), V_sd=('V', 'std'), FAR=('FAR', 'mean'), TPR23=('TPR23', 'mean'), TPR_sd=('TPR23', 'std'), BA23=('BA23', 'mean'), passing=('passing', 'mean'), passing_sd=('passing', 'std')).reset_index()
    C.save_csv(summ, out / 'disc21_summary.csv')
    if ci:
        C.save_csv(pd.DataFrame(ci), out / 'disc21_bootstrap_ci.csv')
    ok = summ[summ.V <= C.DELTA + 1e-12]
    return {'max_TPR_among_V_le_delta': float(ok.TPR23.max()) if len(ok) else None}

def part_floor(out, conditions=None):
    frames = []
    for step in ('main', 'support_baselines', 'ABL', 'capacity'):
        p = C.stored(C.RESULTS / step / 'conditions.csv')
        if conditions is None and p.exists():
            frames.append(pd.read_csv(p).assign(source=step))
    D = pd.concat(frames, ignore_index=True) if conditions is None else conditions.copy()
    key = ['domain', 'structure', 'kind', 'M', 'n', 'alpha', 'method', 'training_seed']
    D = D.drop_duplicates(key)
    D['alpha'] = D.alpha.round(2)
    D = D[D.alpha.isin([0.01, 0.05])]
    rows = []
    for f in FLOORS:
        D['ok'] = D.meets.astype(bool) & (D.TPR23 >= f - 1e-12)
        ps = D.groupby(['method', 'n', 'alpha', 'training_seed']).agg(passing=('ok', 'sum'), conditions=('ok', 'size')).reset_index()
        s = ps.groupby(['method', 'n', 'alpha']).agg(seeds=('training_seed', 'nunique'), conditions=('conditions', 'first'), passing=('passing', 'mean'), passing_sd=('passing', 'std')).reset_index()
        rows.append(s.assign(tpr_floor=f))
    R = pd.concat(rows, ignore_index=True)
    C.save_csv(R, out / 'satisfied_by_tpr_floor.csv')
    W = R.pivot_table(index=['n', 'alpha', 'method'], columns='tpr_floor', values='passing').reset_index()
    W.columns = [c if isinstance(c, str) else f'floor_{c:.2f}' for c in W.columns]
    C.save_csv(W, out / 'satisfied_by_tpr_floor_wide.csv')
    return {'rows': len(R), 'sources': sorted(D.source.unique().tolist())}

def main(args, out):
    parts = PARTS if args.part in ('all', '') else tuple((x.strip().upper() for x in args.part.split(',')))
    B = 200 if args.smoke else args.bootstrap
    res = {}
    for part in parts:
        o = C.output_path(out / part)
        o.mkdir(parents=True, exist_ok=True)
        if part == 'RESID':
            res[part] = part_resid(o)
        elif part == 'GROWTH':
            res[part] = part_growth(o)
        elif part == 'FARCI':
            res[part] = part_farci(o)
        elif part == 'EXCL':
            res[part] = part_excl(o)
        elif part == 'DISC':
            res[part] = part_disc(o, B)
        elif part == 'FLOOR':
            res[part] = part_floor(o)
        else:
            raise ValueError(f'unknown part {part}')
    return res
if __name__ == '__main__':
    C.run_step('review_analysis', 'Residual, FAR interval, and detection-floor analyses', main)
