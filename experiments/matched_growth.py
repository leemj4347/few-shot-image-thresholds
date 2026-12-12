from __future__ import annotations
import json
import numpy as np, pandas as pd
from scipy.stats import ks_2samp
import experiment as C
MODE = 'base_set'
CAL = 'np_global'
NS = (10, 100)
ALPHAS = (0.01, 0.05)
DOMAINS = ('mixed', 'solana')
SALT = 7919 + 500009
FIXED_GAMMA = 0.63075
SALT_N = 7919 + 700001
COMPARE = (('size (match - base)', 'match', 'base'), ('composition (match_inflow - match)', 'match_inflow', 'match'), ('total inflow (grow_ii - base)', 'grow_ii', 'base'), ('tenfold growth (grow_i - base)', 'grow_i', 'base'))
METRICS = ('q_target', 'q_pred', 'residual', 'exceeds_lambda', 'violation', 'FAR', 'TPR23', 'FAR_fixed', 'TPR23_fixed')

def matched_indices(base, inflow, support, evaluation, collections, excluded_collections, seed):
    inflow_added = np.setdiff1d(inflow, base)
    excluded = np.unique(np.concatenate([base, support, evaluation]))
    allowed = ~np.isin(collections, list(excluded_collections))
    allowed[excluded] = False
    candidates = np.flatnonzero(allowed)
    available = len(candidates)
    k = min(len(inflow_added), available)
    full = k == len(inflow_added)
    if k < 1:
        return None, None, available, 0, full
    extra = np.random.default_rng(seed + SALT).choice(candidates, k, replace=False)
    growth = np.sort(np.concatenate([base, extra]))
    added = inflow_added if full else np.random.default_rng(seed + SALT_N).choice(inflow_added, k, replace=False)
    new_inflow = np.sort(np.concatenate([base, added]))
    if len(growth) != len(new_inflow) or np.intersect1d(growth, np.concatenate([support, evaluation])).size:
        raise ValueError('Invalid size-matched registry')
    return growth, new_inflow, available, k, full


def rebuild(S, smoke):
    import tasks as T
    builder = S.R
    cfg = json.loads((C.REFERENCE / 'config_used.json').read_text(encoding='utf-8-sig'))
    table = T.load_role_table(C.INPUT_CACHE / 'role_table.csv')
    built = []

    def members(pool, variants, role, domain, structure, M, seed, cfg):
        b = T.Bundle(role=role, domain=domain, structure=structure, M=M, seed=seed, scheme=pool.scheme)
        if role != 'test' or domain not in DOMAINS or (smoke and sum((x.domain == domain for x in built)) >= 2):
            b.note = '__skip__'
            return b
        minr = cfg.get('holdout_min_reps', 50)
        need = cfg.get('query_holdout_need')
        hold = T.holdout_collections(pool, seed, cfg.get('query_collection_frac', 0.3), minr, need) if pool.has_coll else set()
        gf = cfg.get('growth', {}).get('factor', 10)
        nc = cfg.get('growth', {}).get('new_collections', 3)
        reserve = T.reserve_collections(pool, seed, nc, hold, minr)
        try:
            reg = T.Registry.sample(pool, M, seed, structure, exclude_coll=hold | reserve)
        except ValueError as e:
            b.note = f'registry: {e}'
            return b
        if variants is not None and len(variants):
            req = cfg.get('required_variants')
            if req:
                req = [v for v in req if v in set(variants.variant.unique())]
                cnt = variants[variants.variant.isin(req)].groupby('file').variant.nunique()
                full = set(cnt[cnt >= len(req)].index)
            else:
                full = set(variants.file.unique())
            want = min(int(cfg.get('min_variant_members', 20)), max(1, M // 2))
            if full:
                reg = reg.ensure_files(full, want, seed)
        grown = {}
        try:
            grown['grow_i'] = reg.grow(M * gf)
        except ValueError:
            pass
        if reserve:
            try:
                grown['grow_ii'] = reg.add_collections(nc, seed, per_coll=cfg.get('growth', {}).get('per_collection'), allowed=reserve)
            except ValueError:
                pass
        allidx = np.unique(np.concatenate([reg.idx] + [g.idx for g in grown.values()])) if grown else reg.idx
        tmp = T.Registry(pool, allidx, structure, seed, 0, exclude_coll=hold)
        want = pool.n if cfg.get('eval_all') else T.N_MAX + T.N_EVAL
        q = T.sample_queries(pool, tmp, want, seed, exclude_files=cfg.get('_exclude_files') or None)
        if len(q) < cfg.get('n_min_total', 120):
            b.note = f'queries {len(q)} < min'
            return b
        if 'grow_ii' not in grown:
            b.note = '__no_inflow__'
            return b
        if cfg.get('support_random'):
            q = q[np.random.default_rng(seed + 90001).permutation(len(q))]
        n_sup = min(T.N_MAX, len(q) - 1) if cfg.get('eval_all') else min(T.N_MAX, len(q) // 3)
        (sup_idx, eval_idx) = (q[:n_sup], q[n_sup:])
        files = pool.df.file.to_numpy()
        b.sup_files = files[sup_idx]
        b.eval_files = files[eval_idx]
        b.hold = set(hold)
        b.reserve = set(reserve)
        pv = T.positives_for(reg, variants, cfg.get('n_pos_originals', 200), seed) if variants is not None else None
        inflow = grown['grow_ii']
        gp_idx, np_idx, available, k_add, full_inflow = matched_indices(
            reg.idx, inflow.idx, sup_idx, eval_idx, pool.coll, reg.exclude_coll, seed)
        gp = npm = None
        gp_note = ''
        if gp_idx is not None:
            gp = T.Registry(pool, gp_idx, structure, seed, reg.M + k_add, exclude_coll=reg.exclude_coll)
            npm = inflow if full_inflow else T.Registry(pool, np_idx, structure + '+new', seed, reg.M + k_add, exclude_coll=reg.exclude_coll)
        else:
            gp_note = f'no growth image available ({available})'
        inflow_added = np.setdiff1d(inflow.idx, reg.idx)
        (qsm, qsh) = pool.subset(sup_idx)
        (qem, qeh) = pool.subset(eval_idx)
        pvm = pvh = None
        if pv is not None and len(pv):
            (pvm, pvh) = T.variant_hashes(pool, pv)
        regs = [('base', reg), ('grow_ii', inflow)] + ([('match', gp)] if gp is not None else []) + ([('match_inflow', npm)] if gp is not None and (not full_inflow) else [])
        for (kind, rg) in regs:
            d = {'M': rg.M, 'n_coll': rg.n_collections(), 'Z_sup': rg.query_max(qsm, qsh)['Z'], 'Z_eval': rg.query_max(qem, qeh)['Z']}
            if pvm is not None:
                d['Z_pos'] = rg.query_max(pvm, pvh)['Z']
                d['pos_variant'] = pv.variant.to_numpy()
                d['n_pos_orig'] = int(pv.file.nunique())
            else:
                d['Z_pos'] = np.zeros(0)
                d['pos_variant'] = np.zeros(0, dtype=object)
                d['n_pos_orig'] = 0
            b.reg[kind] = d
        if gp is not None and full_inflow:
            b.reg['match_inflow'] = b.reg['grow_ii']
        added = np.setdiff1d(gp.idx, reg.idx) if gp is not None else np.zeros(0, dtype=np.int64)
        b._info = dict(domain=domain, structure=structure, M=int(M), seed=int(seed), M_base=int(reg.M), M_inflow=int(inflow.M), M_grow_i=int(grown['grow_i'].M) if 'grow_i' in grown else np.nan, M_match=int(gp.M) if gp is not None else np.nan, constructible=gp is not None, note=gp_note, growth_available=available, k_added=k_add if gp is not None else 0, match_inflow_is_N=bool(full_inflow) if gp is not None else np.nan, n_coll_base=reg.n_collections(), n_coll_inflow=inflow.n_collections(), n_coll_match=gp.n_collections() if gp is not None else np.nan, match_added_without_collection=int((pool.coll[added] == '').sum()), inflow_added_without_collection=int((pool.coll[inflow_added] == '').sum()), n_eval=int(len(eval_idx)), n_sup=int(len(sup_idx)))
        built.append(b)
        return b
    original = T.build_bundle
    T.build_bundle = members
    try:
        builder.build_bundles(cfg, C.ROOT, table, 'dbp', log=lambda s: None, invalid=[])
    finally:
        T.build_bundle = original
    return built

def check_rebuild(built, test, smoke=False):
    stored = {(b.domain, b.structure, int(b.M), int(b.seed)): b for b in test}
    bad = []
    if not smoke:
        want = {k for (k, b) in stored.items() if 'grow_ii' in b.reg}
        have = {(b.domain, b.structure, int(b.M), int(b.seed)) for b in built}
        for k in sorted(want - have, key=str):
            bad.append((k, 'stored inflow task not rebuilt'))
    for b in built:
        k = (b.domain, b.structure, int(b.M), int(b.seed))
        s = stored.get(k)
        if s is None:
            bad.append((k, 'not in stored test set'))
            continue
        if not (np.array_equal(s.sup_files.astype(str), b.sup_files.astype(str)) and np.array_equal(s.eval_files.astype(str), b.eval_files.astype(str))):
            bad.append((k, 'query files'))
            continue
        for kind in ('base', 'grow_ii'):
            if kind not in s.reg:
                bad.append((k, f'{kind} missing in stored'))
                continue
            (x, y) = (s.reg[kind], b.reg[kind])
            if int(x['M']) != int(y['M']):
                bad.append((k, f'{kind} M'))
            for f in ('Z_sup', 'Z_eval', 'Z_pos'):
                if not np.array_equal(np.asarray(x[f], float), np.asarray(y[f], float)):
                    bad.append((k, f'{kind} {f}'))
            if not np.array_equal(np.asarray(x['pos_variant']).astype(str), np.asarray(y['pos_variant']).astype(str)):
                bad.append((k, f'{kind} pos_variant'))
    return bad

def evaluate(S, tasks, seeds, ns, alphas):
    vn = S.CR.variant_names()
    fixed_tau = S.SIM.grid_ceil(FIXED_GAMMA)
    ft = C.stored(C.RESULTS / 'main' / 'fixed_thresholds.json')
    if ft.exists():
        stored_fixed = json.loads(ft.read_text(encoding='utf-8-sig'))['thresholds']['DBpHash fixed']
        if stored_fixed != fixed_tau:
            raise ValueError(f'fixed gamma {fixed_tau} != stored {stored_fixed}')
    C.prepare_test(tasks, fixed_tau, vn)
    rows = []
    for n in ns:
        for a in alphas:
            beta = round(1 - a, 2)
            for s in seeds:
                A = pd.read_parquet(C.arm_path(n, beta, MODE, s, CAL))
                if A.duplicated(C.TASK_KEY).any():
                    raise ValueError('stored arm not unique per registry')
                lam = A.Lambda.unique()
                if len(lam) != 1:
                    raise ValueError('global Lambda expected')
                lam = float(lam[0])
                look = {tuple(k): r for (k, r) in zip(A[C.TASK_KEY].itertuples(index=False, name=None), A.itertuples(index=False))}
                (obj, _, _) = C.load_model(S, n, MODE, a, s)
                for b in tasks:
                    for (kind, d) in b.reg.items():
                        q = C.predict(S, obj, d, a, MODE, n)
                        tau = S.SIM.strict_successor(S.FC.corrected_boundary(q, lam))
                        r = C.fast_eval(tau, d, a, vn)
                        rf = C.fast_eval(fixed_tau, d, a, vn)
                        t = C.target_quantile(S, d['Z_eval'], a)
                        if kind not in ('match', 'match_inflow'):
                            h = look[b.domain, b.structure, kind, int(b.M), int(b.seed)]
                            ok = abs(q - float(h.q_pred)) <= 1e-07 and tau == float(h.tau) and (r['FAR'] == float(h.FAR)) and (r['TPR23'] == float(h.TPR23)) and (r['violation'] == bool(h.violation))
                            if not ok:
                                raise ValueError('Stored registry metrics differ')
                        rows.append(dict(n=n, alpha=a, training_seed=s, domain=b.domain, structure=b.structure, M=int(b.M), seed=int(b.seed), kind=kind, M_eff=int(d['M']), n_eval=int(len(d['Z_eval'])), q_target=t, q_pred=q, residual=t - q, Lambda=lam, exceeds_lambda=bool(t - q > lam), tau=tau, FAR=r['FAR'], violation=bool(r['violation']), TPR23=r['TPR23'], FAR_fixed=rf['FAR'], TPR23_fixed=rf['TPR23']))
    return pd.DataFrame(rows)

def summarize(R, B, rng):
    R = R.assign(exceeds_lambda=R.exceeds_lambda.astype(float), violation=R.violation.astype(float))
    grp = ['n', 'alpha', 'domain', 'M']
    summ = R.groupby(grp + ['kind']).agg(tasks=('seed', 'nunique'), M_eff=('M_eff', 'mean'), q_target=('q_target', 'mean'), q_pred=('q_pred', 'mean'), residual=('residual', 'mean'), share_above_lambda=('exceeds_lambda', 'mean'), V=('violation', 'mean'), FAR=('FAR', 'mean'), TPR23=('TPR23', 'mean'), FAR_fixed=('FAR_fixed', 'mean'), TPR23_fixed=('TPR23_fixed', 'mean')).reset_index()
    T = R.groupby(grp + ['seed', 'kind'])[list(METRICS)].mean().reset_index()
    W = T.pivot_table(index=grp + ['seed'], columns='kind', values=list(METRICS))
    out = []
    for (key, g) in W.groupby(level=grp):
        for (label, hi, lo) in COMPARE:
            if hi not in g.columns.get_level_values(1) or lo not in g.columns.get_level_values(1):
                continue
            for m in METRICS:
                diff = (g[m, hi] - g[m, lo]).dropna().to_numpy()
                if not len(diff):
                    continue
                bs = diff[rng.integers(0, len(diff), size=(B, len(diff)))].mean(1)
                out.append(dict(zip(grp, key), comparison=label, metric=m, tasks=len(diff), mean_diff=float(diff.mean()), ci_low=float(np.percentile(bs, 2.5)), ci_high=float(np.percentile(bs, 97.5)), share_positive=float((diff > 0).mean()), share_negative=float((diff < 0).mean())))
    return (summ, pd.DataFrame(out))

def main(args, out):
    seeds = C.SEEDS[:1] if args.smoke else C.SEEDS
    ns = (100,) if args.smoke else NS
    alphas = (0.05,) if args.smoke else ALPHAS
    S = C.runner()
    _, _, _, _, _, _, test = C.load_reference()
    built = rebuild(S, args.smoke)
    bad = check_rebuild(built, test, args.smoke)
    if bad:
        raise RuntimeError(f'{len(bad)} rebuilt tasks differ from the stored cache')
    info = pd.DataFrame([b._info for b in built])
    C.save_csv(info, out / 'matched_registries.csv')
    stored = {(b.domain, b.structure, int(b.M), int(b.seed)): b for b in test}
    tasks = []
    for b in built:
        if 'match' not in b.reg:
            continue
        s = stored[b.domain, b.structure, int(b.M), int(b.seed)]
        s.reg['match'] = b.reg['match']
        s.reg['match_inflow'] = b.reg['match_inflow']
        tasks.append(s)
    if not tasks:
        raise RuntimeError('no matched registry could be drawn')
    ks = [dict(domain=b.domain, M=int(b.M), seed=int(b.seed), ks_match_vs_inflow=float(ks_2samp(b.reg['match']['Z_eval'], b.reg['match_inflow']['Z_eval']).statistic), ks_base_vs_match=float(ks_2samp(b.reg['base']['Z_eval'], b.reg['match']['Z_eval']).statistic)) for b in tasks]
    C.save_csv(pd.DataFrame(ks), out / 'score_ks_by_task.csv')
    R = evaluate(S, tasks, seeds, ns, alphas)
    C.save_parquet(R, out / 'rows.parquet')
    (summ, diff) = summarize(R, 200 if args.smoke else args.bootstrap, np.random.default_rng(20261212))
    C.save_csv(summ, out / 'summary.csv')
    C.save_csv(diff, out / 'paired_diff.csv')
    return {'tasks_with_inflow': len(built), 'matched': len(tasks), 'not_constructible': int((~info.constructible).sum()), 'rows': len(R)}
if __name__ == '__main__':
    C.run_step('matched_growth', 'Size-matched growth and inflow', main)
