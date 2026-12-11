from __future__ import annotations
import json
import numpy as np, pandas as pd
import experiment as C
NS = (10, 20, 50, 100)
ALPHAS = (0.01, 0.05)
TARGETS = tuple((round(0.01 * k, 2) for k in range(1, 11)))
PROP = 'Meta set + np_global'
ZN = 'Z-norm + NP rank'

def far_table(regs, g):
    T = np.empty((len(regs), len(g) + 1))
    for i, d in enumerate(regs):
        z = d['_sorted_normal']
        T[i, :-1] = (len(z) - np.searchsorted(z, g, side='left')) / len(z)
        T[i, -1] = 0.0
    return T

def dev_v(table, groups, g, boundary, shift, alpha):
    idx = np.searchsorted(g, boundary + shift, side='right')
    far = table[np.arange(len(boundary)), idx]
    v = (far > alpha + 1e-12).astype(float)
    return float(np.mean([v[ix].mean() for ix in groups]))

def select_shift(table, groups, g, boundary, alpha, target):
    lo, hi = (-2.0, 2.0)
    if not (dev_v(table, groups, g, boundary, lo, alpha) > target and dev_v(table, groups, g, boundary, hi, alpha) <= target):
        raise ValueError('bisection bracket')
    for _ in range(80):
        mid = (lo + hi) / 2
        if dev_v(table, groups, g, boundary, mid, alpha) <= target:
            hi = mid
        else:
            lo = mid
    return (hi, dev_v(table, groups, g, boundary, hi, alpha))

def main(args, out):
    ns = (100,) if args.smoke else NS
    targets = (0.05,) if args.smoke else TARGETS
    seeds = C.SEEDS[:1] if args.smoke else C.SEEDS
    S, m, cfg, fit, cal, dev, test = C.load_reference(None)
    names = S.CR.variant_names()
    g = C.grid()
    floor = float(np.min(np.diff(g)))
    fixed = json.loads(C.stored(C.RESULTS / 'main' / 'fixed_thresholds.json').read_text(encoding='utf-8-sig'))['thresholds']
    C.prepare_test(test, fixed['DBpHash fixed'], names)
    test_regs = [(b, kind, d) for b in test for kind, d in b.reg.items()]
    if len(test_regs) != 1016:
        raise ValueError('expected 1016 test registries')
    dev_regs = []
    for b in dev:
        d = b.reg['base']
        d['_sorted_normal'] = np.sort(np.asarray(d['Z_eval'], float))
        dev_regs.append((b, d))
    if len(dev_regs) != 568:
        raise ValueError('expected 568 development registries')
    conds = list(dict.fromkeys(((b.domain, b.structure, int(b.M)) for b, _ in dev_regs)))
    groups = [np.array([j for j, (b, _) in enumerate(dev_regs) if (b.domain, b.structure, int(b.M)) == c]) for c in conds]
    table = far_table([d for _, d in dev_regs], g)
    fitted = json.loads(C.stored(C.RESULTS / 'support_baselines' / 'fitted_values.json').read_text(encoding='utf-8-sig'))
    Zrows = pd.read_parquet(C.stored(C.RESULTS / 'support_baselines' / 'rows_new_baselines.parquet'))
    Zrows = Zrows[Zrows.method == ZN]
    key = lambda b, kind: (b.domain, b.structure, kind, int(b.M), int(b.seed))
    rows, sel, repro = ([], [], [])
    for n in ns:
        mu_d = np.array([d['Z_sup'][:n].mean() for _, d in dev_regs])
        sd_d = np.array([max(d['Z_sup'][:n].std(), floor) for _, d in dev_regs])
        mu_t = np.array([d['Z_sup'][:n].mean() for _, _, d in test_regs])
        sd_t = np.array([max(d['Z_sup'][:n].std(), floor) for _, _, d in test_regs])
        for a in ALPHAS:
            beta = round(1 - a, 2)
            c = next((x for x in fitted if x.get('method') == ZN and x.get('n') == n and (abs(x.get('alpha') - a) < 1e-09)))['c']
            z = Zrows[(Zrows.n == n) & np.isclose(Zrows.alpha, a)]
            configs = [(ZN, -1, mu_d + c * sd_d, mu_t + c * sd_t, {tuple((r[k] for k in C.TASK_KEY)): r for r in z.to_dict('records')})]
            for s in seeds:
                obj, md, path = C.load_model(S, n, 'base_set', a, s)
                P = pd.read_parquet(C.arm_path(n, beta, 'base_set', s, 'np_global'))
                look = {tuple((r[k] for k in C.TASK_KEY)): r for r in P.to_dict('records')}
                lam = float(P.Lambda.iloc[0])
                bd = np.array([C.predict(S, obj, d, a, 'base_set', n) for _, d in dev_regs]) + lam
                bt = np.array([look[key(b, kind)]['q_pred'] for b, kind, _ in test_regs]) + lam
                configs.append((PROP, s, bd, bt, look))
            for method, s, bd, bt, look in configs:
                err = 0.0
                for (b, kind, d), bb in zip(test_regs, bt):
                    tau = C.succ(float(bb), g)
                    r0 = look[key(b, kind)]
                    if not (np.isinf(tau) and np.isinf(r0['tau']) or abs(tau - r0['tau']) < 1e-12):
                        raise ValueError(f'stored threshold not reproduced: {method} n={n} a={a} s={s}')
                    ev = C.fast_eval(tau, d, a, names)
                    err = max(err, abs(ev['FAR'] - r0['FAR']), abs(ev['TPR23'] - r0['TPR23']))
                if err > 1e-12:
                    raise ValueError('stored metrics not reproduced')
                repro.append(dict(method=method, training_seed=s, n=n, alpha=a, max_error=err))
                plan = [('paper', 0.0, dev_v(table, groups, g, bd, 0.0, a))]
                for t in targets:
                    sh, dr = select_shift(table, groups, g, bd, a, t)
                    plan.append((t, sh, dr))
                for t, sh, dr in plan:
                    sel.append(dict(method=method, training_seed=s, n=n, alpha=a, target=t, shift=sh, development_V=dr, development_conditions=len(groups), selection_uses_test=False))
                    for (b, kind, d), bb in zip(test_regs, bt):
                        tau = C.succ(float(bb + sh), g)
                        r = C.fast_eval(tau, d, a, names)
                        rows.append(dict(domain=b.domain, structure=b.structure, kind=kind, M=int(b.M), seed=int(b.seed), n=n, alpha=a, method=method, training_seed=s, target=str(t), shift=sh, tau=r['tau'], sentinel=r['sentinel'], FAR=r['FAR'], violation=r['violation'], TPR23=r['TPR23'], BA23=r['BA23'], baseline_BA23=d['_baseline_BA23']))
    R = pd.DataFrame(rows)
    C.save_parquet(R, out / 'rows.parquet')
    C.save_csv(pd.DataFrame(sel), out / 'selection.csv')
    
    keys = ['n', 'alpha', 'method', 'training_seed', 'target', 'domain', 'structure', 'kind', 'M']
    G = R.groupby(keys).agg(V=('violation', 'mean'), FAR=('FAR', 'mean'), TPR23=('TPR23', 'mean'), BA23=('BA23', 'mean'), baseline_BA23=('baseline_BA23', 'mean'), sentinel_rate=('sentinel', 'mean')).reset_index()
    G['meets'] = (G.V <= C.DELTA + 1e-12) & (G.BA23 >= G.baseline_BA23 - 1e-12)
    C.save_csv(G, out / 'conditions.csv')
    PS = G.groupby(['n', 'alpha', 'method', 'training_seed', 'target']).agg(V=('V', 'mean'), FAR=('FAR', 'mean'), TPR23=('TPR23', 'mean'), BA23=('BA23', 'mean'), passing=('meets', 'sum')).reset_index()
    C.save_csv(PS, out / 'by_seed.csv')
    SM = PS.groupby(['n', 'alpha', 'method', 'target']).agg(seeds=('training_seed', 'nunique'), V=('V', 'mean'), V_sd=('V', 'std'), FAR=('FAR', 'mean'), TPR23=('TPR23', 'mean'), TPR_sd=('TPR23', 'std'), BA23=('BA23', 'mean'), passing=('passing', 'mean')).reset_index()
    C.save_csv(SM, out / 'summary.csv')
    W = SM.pivot_table(index=['n', 'alpha', 'target'], columns='method', values=['V', 'TPR23', 'passing']).reset_index()
    W.columns = ['_'.join((x for x in c if x)) if isinstance(c, tuple) else c for c in W.columns]
    if f'V_{PROP}' in W and f'V_{ZN}' in W:
        W['dV'] = W[f'V_{PROP}'] - W[f'V_{ZN}']
        W['dTPR'] = W[f'TPR23_{PROP}'] - W[f'TPR23_{ZN}']
    C.save_csv(W, out / 'proposed_vs_znorm.csv')
    return {'rows': int(len(R)), 'targets': [str(t) for t in targets]}
if __name__ == '__main__':
    C.run_step('operating_points', 'Development-selected operating points', main)
