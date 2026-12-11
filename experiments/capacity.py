from __future__ import annotations
import numpy as np, pandas as pd
import experiment as C
from experiments import train_evaluate as F2
from experiments import statistical_analysis as S3
NS = (10, 20, 50, 100)
BETAS = (0.99, 0.95, 0.8)
CAL = ('fisch_global', 'np_global')
MODE = 'base_summarymatched'
VARIANT = C.VAR[MODE]
LABEL = C.METHODS[MODE]
N_PAR = 198441
SET = 'Meta set + np_global'
H256 = 'Summary H256 + np_global'
H440 = f'{LABEL} + np_global'
BOOT_ALPHAS = (0.01, 0.05)

def cap_arms(arms, n, a, seeds, cal='np_global'):
    tag = f'b{int(round((1 - a) * 100)):02d}'
    frames = []
    for s in seeds:
        p = arms / f'n{n}_{tag}_{MODE}_s{s}_{cal}.parquet'
        if not p.exists():
            raise FileNotFoundError(p)
        frames.append(pd.read_parquet(p))
    return pd.concat(frames, ignore_index=True)

def bootstrap(arms, ns, B, p, seeds):
    rng = np.random.default_rng(20261016)
    ci, diff = ([], [])
    for n in ns:
        for a in BOOT_ALPHAS:
            A = pd.concat([C.read_arms(n, a, modes=('base_set', 'base_summary256'), cals=('np_global',), seeds=seeds, baselines=False), cap_arms(arms, n, a, seeds)], ignore_index=True)
            mats, conds, base, _ = S3.arrays(A)
            point = {m: S3.stats_from(x, base, conds) for m, x in mats.items()}
            keys = ['V', 'FAR', 'TPR23', 'BA23', 'passing']
            draws = {m: {k: np.empty(B) for k in keys} for m in mats}
            for b0 in range(0, B, 50):
                bb = min(50, B - b0)
                tix = {c: rng.integers(0, len(pos), size=(bb, len(pos))) for c, pos in conds.items()}
                six = rng.integers(0, len(seeds), size=(bb, len(seeds)))
                for m, x in mats.items():
                    r = S3.stats_from(x, base, conds, tix, six)
                    for k in r:
                        draws[m][k][b0:b0 + bb] = r[k]
            for m in mats:
                for k in keys:
                    lo, hi = np.percentile(draws[m][k], [2.5, 97.5])
                    ci.append(dict(n=n, alpha=a, method=m, metric=k, estimate=float(point[m][k][0]), ci_low=float(lo), ci_high=float(hi), draws=B))
            for x, y in ((SET, H440), (SET, H256), (H440, H256)):
                for k in ('passing', 'V', 'TPR23'):
                    dd = draws[x][k] - draws[y][k]
                    lo, hi = np.percentile(dd, [2.5, 97.5])
                    diff.append(dict(n=n, alpha=a, comparison=f'{x} - {y}', metric=k, estimate=float(point[x][k][0] - point[y][k][0]), ci_low=float(lo), ci_high=float(hi), draws=B))
    return (pd.DataFrame(ci), pd.DataFrame(diff))

def main(args, out):
    S = C.runner()
    S.encode = F2.encode(S)
    ns = (100,) if args.smoke else NS
    betas = (0.95,) if args.smoke else BETAS
    seeds = C.SEEDS[:1] if args.smoke else C.SEEDS
    B = 0 if args.smoke else args.bootstrap
    arms = C.output_path(out / 'arms')
    mroot = C.OUT_ROOT / 'models_smoke' / 'capacity' if args.smoke else C.ROOT / 'models_capacity'
    fit, cal, dev, test, fixed = F2.prepare(S, None, out)
    for n in ns:
        F2.STATE['N'] = n
        S.CACHE = C.output_path(mroot / f'n{n}')
        for beta in betas:
            a = round(1 - beta, 2)
            tag = f'b{int(round(beta * 100)):02d}'
            for s in seeds:
                tok = f'n{n}_{tag}_{MODE}_s{s}'
                obj, md, path = S.model(MODE, VARIANT, a, s, fit, dev)
                if md['epochs'] != 15 or md['pool'] != 'mean' or md.get('reused') or (md['parameter_count'] != N_PAR):
                    raise ValueError(f"model protocol: {tok} (parameters {md.get('parameter_count')})")

                for c in CAL:
                    arm = f'{tok}_{c}'
                    corr = S.calibration(obj, MODE, a, cal, c)
                    lam = corr['global']['Lambda']
                    rows = []
                    for b in test:
                        for kind, d in b.reg.items():
                            q = S.predict(obj, d, a, MODE, b.domain)
                            tau = S.SIM.strict_successor(S.FC.corrected_boundary(q, lam))
                            rows.append(F2.score(S, b, kind, d, tau, n, a, f'{LABEL} + {c}', s, q, lam))
                    df = pd.DataFrame(rows)
                    if len(df) != 1016:
                        raise ValueError('expected 1016 registries')
                    F2.save_arm(df, arm, arms)
    files = sorted(arms.glob('*.conditions.csv'))
    d = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    C.save_csv(d, out / 'conditions.csv')
    summ = C.method_summary(d.assign(training_seed=d.training_seed.fillna(-1)))
    C.save_csv(summ, out / 'summary.csv')
    main_s = C.stored(C.RESULTS / 'main' / 'summary.csv')
    if main_s.exists():
        m = pd.read_csv(main_s)
        m = m[m.method.isin(['Meta set + np_global', 'Meta set + fisch_global', 'Summary H256 + np_global', 'Summary H256 + fisch_global'])]
        t = pd.concat([summ, m], ignore_index=True)
        t = t[t.alpha.round(2).isin([0.01, 0.05, 0.2])].sort_values(['alpha', 'n', 'method'])
        C.save_csv(t, out / 'capacity_table.csv')
    res = {'conditions': int(len(d)), 'parameter_count': N_PAR}
    if B:
        ci, diff = bootstrap(arms, ns, B, None, seeds)
        C.save_csv(ci, out / 'bootstrap_ci.csv')
        C.save_csv(diff, out / 'paired_differences_ci.csv')
        res['bootstrap_draws'] = B
    return res
if __name__ == '__main__':
    C.run_step('capacity', 'Capacity-matched summary predictor', main)
