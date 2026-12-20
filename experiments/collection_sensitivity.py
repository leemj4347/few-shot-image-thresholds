from __future__ import annotations
import json
from pathlib import Path
import numpy as np, pandas as pd
import experiment as C
SENS_NS = (10, 100)
ALPHAS = (0.01, 0.05)

def rebuild(S, smoke):
    import tasks as T
    R5 = S.R
    cfg = json.loads((C.REFERENCE / 'config_used.json').read_text(encoding='utf-8-sig'))
    root = C.ROOT
    table = T.load_role_table(C.INPUT_CACHE / 'role_table.csv')

    def members(pool, variants, role, domain, structure, M, seed, cfg):
        b = T.Bundle(role=role, domain=domain, structure=structure, M=M, seed=seed, scheme=pool.scheme)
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
        if cfg.get('support_random'):
            q = q[np.random.default_rng(seed + 90001).permutation(len(q))]
        n_sup = min(T.N_MAX, len(q) - 1) if cfg.get('eval_all') else min(T.N_MAX, len(q) // 3)
        sup_idx, eval_idx = (q[:n_sup], q[n_sup:])
        files = pool.df.file.to_numpy()
        grp = pool.df.group_id.to_numpy().astype(str)
        coll = pool.coll
        b.sup_files = files[sup_idx]
        b.eval_files = files[eval_idx]
        b.hold = set(hold)
        b.reserve = set(reserve)
        b._members = dict(registry={k: rg.idx for k, rg in [('base', reg)] + sorted(grown.items())}, sup=sup_idx, eval=eval_idx, group=grp, coll=coll)
        return b
    original = T.build_bundle
    T.build_bundle = members
    try:
        invalid = []
        bundles = R5.build_bundles(cfg, root, table, 'dbp', log=lambda s: None, invalid=invalid)
    finally:
        T.build_bundle = original
    return (bundles, invalid, cfg)

def check_against_cache(bundles, invalid):
    man = json.loads((C.REFERENCE / 'reference_manifest.json').read_text(encoding='utf-8-sig'))
    cache = Path(man['task_cache'])
    metas = {}
    for f in cache.glob('*.npz.json'):
        j = json.loads(f.read_text(encoding='utf-8-sig'))
        metas[j['role'], j['domain'], j['structure'], int(j['M']), int(j['seed'])] = (f, j)
    bad = []
    for b in bundles:
        k = (b.role, b.domain, b.structure, int(b.M), int(b.seed))
        f, j = metas[k]
        if not j['kinds']:
            bad.append((k, 'cache invalid, rebuilt valid'))
            continue
        if set(j['kinds']) != set(b._members['registry']):
            bad.append((k, 'kinds'))
            continue
        for kind, idx in b._members['registry'].items():
            if int(j['kinds'][kind]['M']) != len(idx):
                bad.append((k, f'M {kind}'))
        with np.load(str(f)[:-5], allow_pickle=True) as z:
            if not (np.array_equal(z['sup_files'].astype(str), b.sup_files.astype(str)) and np.array_equal(z['eval_files'].astype(str), b.eval_files.astype(str))):
                bad.append((k, 'query files'))
    for r in invalid:
        k = (r['role'], r['domain'], r['structure'], int(r['M']), int(r['seed']))
        if metas[k][1]['kinds']:
            bad.append((k, 'cache valid, rebuilt invalid'))
    return (bad, len(metas))

def incidence(sets, vocab):
    from scipy.sparse import csr_matrix
    rows, cols = ([], [])
    for i, s in enumerate(sets):
        ix = [vocab[x] for x in s]
        rows += [i] * len(ix)
        cols += ix
    return csr_matrix((np.ones(len(rows), dtype=np.int32), (rows, cols)), shape=(len(sets), len(vocab)))

def pair_stats(sets, label, domain_of):
    vocab = {x: i for i, x in enumerate(sorted(set().union(*sets)))}
    X = incidence(sets, vocab)
    O = (X @ X.T).toarray()
    size = np.asarray(X.sum(1)).ravel()
    iu = np.triu_indices(len(sets), 1)
    shared = O[iu]
    jac = shared / np.maximum(size[iu[0]] + size[iu[1]] - shared, 1)
    same = np.array([domain_of[i] == domain_of[j] for i, j in zip(*iu)])
    freq = np.asarray(X.sum(0)).ravel()
    out = []
    for scope, m in (('all pairs', np.ones_like(same)), ('same domain', same), ('different domain', ~same)):
        if not m.any():
            continue
        out.append(dict(item=label, pairs=scope, n_pairs=int(m.sum()), share_pairs_sharing=float((shared[m] > 0).mean()), mean_shared=float(shared[m].mean()), median_jaccard=float(np.median(jac[m])), mean_jaccard=float(jac[m].mean()), max_jaccard=float(jac[m].max())))
    fq = dict(item=label, distinct=int(len(vocab)), max_tasks_per_item=int(freq.max()), mean_tasks_per_item=float(freq.mean()), share_items_in_one_task=float((freq == 1).mean()))
    return (out, fq)

def part_overlap(S, out, smoke):
    bundles, invalid, cfg = rebuild(S, smoke)
    bad, n_meta = check_against_cache(bundles, invalid)
    C.save_csv(pd.DataFrame(bad, columns=['task', 'mismatch']) if bad else pd.DataFrame(columns=['task', 'mismatch']), out / 'cache_check.csv')
    if bad:
        raise ValueError(f'rebuilt tasks differ from the stored task cache: {len(bad)} (see cache_check.csv)')
    fit, cal = S.R.split_train_cal([b for b in bundles if b.role == 'train'], 0.5)
    dev = [b for b in bundles if b.role == 'dev' and b.M in cfg['train_M']]
    test = [b for b in bundles if b.role == 'test']
    if (len(fit), len(cal), len(dev)) != (324, 324, 568):
        raise ValueError((len(fit), len(cal), len(dev)))

    def reg_groups(b, kind='base'):
        mm = b._members
        return set(mm['group'][mm['registry'][kind]])

    def reg_colls(b, kind='base'):
        mm = b._members
        c = set(mm['coll'][mm['registry'][kind]])
        c.discard('')
        return c

    def query_groups(b):
        mm = b._members
        return set(mm['group'][np.concatenate([mm['sup'], mm['eval']])])

    def query_colls(b):
        mm = b._members
        c = set(mm['coll'][np.concatenate([mm['sup'], mm['eval']])])
        c.discard('')
        return c
    dom = [b.domain for b in cal]
    rows, freq = ([], [])
    for label, sets in (('registry images', [reg_groups(b) for b in cal]), ('registry collections', [reg_colls(b) for b in cal]), ('query images', [query_groups(b) for b in cal])):
        if not any(sets):
            continue
        r, f = pair_stats(sets, label, dom)
        rows += r
        freq.append(f)
    C.save_csv(pd.DataFrame(rows), out / 'calibration_pairs.csv')
    C.save_csv(pd.DataFrame(freq), out / 'calibration_item_frequency.csv')
    rq = []
    Q = [query_groups(b) for b in cal]
    for i, b in enumerate(cal):
        g = reg_groups(b)
        rq.append(np.mean([len(g & Q[j]) > 0 for j in range(len(cal)) if j != i]))
    cross = []

    def union(fn, bs):
        return set().union(*[fn(b) for b in bs]) if bs else set()
    cal_g = union(reg_groups, cal) | union(query_groups, cal)
    cal_c = union(reg_colls, cal) | union(query_colls, cal)
    for name, bs in (('fit (training tasks)', fit), ('development', dev), ('test', test)):
        allg = set().union(*[set().union(*[set(b._members['group'][ix]) for ix in b._members['registry'].values()]) | query_groups(b) for b in bs])
        allc = set().union(*[set().union(*[set(b._members['coll'][ix]) for ix in b._members['registry'].values()]) | query_colls(b) for b in bs]) - {''}
        cross.append(dict(compared_with=name, tasks=len(bs), shared_images_with_calibration=len(cal_g & allg), shared_collections_with_calibration=len(cal_c & allc), calibration_images=len(cal_g), calibration_collections=len(cal_c)))
    cross.append(dict(compared_with='calibration registry image used as query in another calibration task', tasks=len(cal), share_pairs=float(np.mean(rq))))
    C.save_csv(pd.DataFrame(cross), out / 'calibration_vs_other_roles.csv')
    tc = []
    for b in bundles:
        for kind, ix in b._members['registry'].items():
            cs = pd.Series(b._members['coll'][ix])
            cs = cs[cs != '']
            for c, k in cs.value_counts().items():
                tc.append(dict(role=b.role, domain=b.domain, structure=b.structure, M=int(b.M), seed=int(b.seed), kind=kind, collection=c, images=int(k)))
    C.save_parquet(pd.DataFrame(tc), out / 'task_collections.parquet')
    return {'rebuilt_valid': len(bundles), 'rebuilt_invalid': len(invalid), 'cache_tasks': n_meta, 'cache_mismatches': len(bad), 'fit_cal_dev_test': [len(fit), len(cal), len(dev), len(test)]}

def file_collections():
    m = {}
    for name in ('hashes_solana.parquet', 'hashes_nft.parquet'):
        d = pd.read_parquet(C.INPUT_CACHE / name, columns=['file', 'collection'])
        for f, c in zip(d.file.astype(str), d.collection.fillna('').astype(str)):
            if c:
                m[f] = c
    return m

def load_methods(n, a):
    beta = round(1 - a, 2)
    frames = []
    for s in C.SEEDS:
        for cal in ('np_global', 'fisch_global'):
            frames.append(pd.read_parquet(C.arm_path(n, beta, 'base_set', s, cal)))
    B = pd.read_parquet(C.arm_path(n, beta, baseline=True))
    frames.append(B[B.method == 'DBpHash fixed'])
    Z = pd.read_parquet(C.stored(C.RESULTS / 'support_baselines' / 'rows_new_baselines.parquet'))
    frames.append(Z[(Z.method == 'Z-norm + NP rank') & (Z.n == n) & np.isclose(Z.alpha, a)])
    return pd.concat(frames, ignore_index=True)

def part_sens(S, out, smoke):
    tcp = out.parent / 'OVERLAP' / 'task_collections.parquet'
    if not tcp.exists():
        raise FileNotFoundError(f'run --part OVERLAP first: {tcp}')
    TC = pd.read_parquet(tcp)
    TC = TC[TC.role == 'test']
    S_, m, cfg, fit, cal, dev, test = C.load_reference()
    fc = file_collections()
    ev = {}
    for b in test:
        for kind, d in b.reg.items():
            z = np.asarray(d['Z_eval'], float)
            f = np.asarray(b.eval_files).astype(str)
            if len(z) != len(f):
                raise ValueError('evaluation scores and files not aligned')
            col = np.array([fc.get(x, '') for x in f], dtype=object)
            per = {c: np.sort(z[col == c]) for c in set(col) - {''}}
            ev[b.domain, b.structure, kind, int(b.M), int(b.seed)] = (np.sort(z), per)
    reg_coll = TC.groupby(['domain', 'structure', 'kind', 'M', 'seed']).collection.apply(set).to_dict()
    colls = sorted(set(TC.collection))
    if smoke:
        colls = colls[:2]

    def count_ge(arr, tau):
        return 0 if not np.isfinite(tau) else len(arr) - np.searchsorted(arr, tau, side='left')
    rows = []
    for n in (100,) if smoke else SENS_NS:
        for a in ALPHAS:
            A = load_methods(n, a)
            keys = list(zip(A.domain, A.structure, A.kind, A.M.astype(int), A.seed.astype(int)))
            A = A.assign(_key=keys)
            G = A[A.method == 'DBpHash fixed'].set_index('_key')
            tpr_g = G.TPR23.to_dict()
            tau_g = G.tau.to_dict()
            for c in ['(none)'] + colls:
                keep = [k for k in ev if c == '(none)' or c not in reg_coll.get(k, set())]
                far_new, n_new = ({}, {})
                for k in keep:
                    allz, per = ev[k]
                    zc = per.get(c, np.zeros(0)) if c != '(none)' else np.zeros(0)
                    n_new[k] = len(allz) - len(zc)
                    if n_new[k] == 0:
                        continue
                    far_new[k] = lambda tau, allz=allz, zc=zc, nn=n_new[k]: (count_ge(allz, tau) - count_ge(zc, tau)) / nn
                empty_query_registries = len(keep) - len(far_new)
                keep = [k for k in keep if k in far_new]
                ks = set(keep)
                base_ba = {k: (tpr_g[k] + 1 - far_new[k](tau_g[k])) / 2 for k in keep}
                X = A[A._key.isin(ks)].copy()
                X['FAR'] = [far_new[k](t) if not s else 0.0 for k, t, s in zip(X._key, X.tau, X.sentinel)]
                X['violation'] = X.FAR > a + 1e-12
                X['BA23'] = (X.TPR23 + 1 - X.FAR) / 2
                X['baseline_BA23'] = [base_ba[k] for k in X._key]
                cond = C.condition_table(X.drop(columns='_key'))
                summ = C.method_summary(cond.assign(training_seed=cond.training_seed.fillna(-1)))
                for r in summ.itertuples(index=False):
                    rows.append(dict(left_out=c, registries_kept=len(keep), empty_query_registries=empty_query_registries, n=n, alpha=a, method=r.method, conditions=int(r.conditions), passing=float(r.passing), V=float(r.V), FAR=float(r.FAR), TPR23=float(r.TPR23)))
    L = pd.DataFrame(rows)
    C.save_csv(L, out / 'leave_one_collection_out.csv')
    full = L[L.left_out == '(none)'].set_index(['n', 'alpha', 'method'])
    loo = L[L.left_out != '(none)']
    summ = []
    for (n, a, meth), g in loo.groupby(['n', 'alpha', 'method']):
        f = full.loc[n, a, meth]
        i_min = g.passing.idxmin()
        i_max_v = g.V.idxmax()
        summ.append(dict(n=n, alpha=a, method=meth, passing_full=float(f.passing), passing_min=float(g.passing.min()), passing_max=float(g.passing.max()), collection_at_min_passing=g.loc[i_min, 'left_out'], V_full=float(f.V), V_min=float(g.V.min()), V_max=float(g.V.max()), collection_at_max_V=g.loc[i_max_v, 'left_out'], TPR_full=float(f.TPR23), TPR_min=float(g.TPR23.min()), TPR_max=float(g.TPR23.max()), conditions_min=int(g.conditions.min())))
    C.save_csv(pd.DataFrame(summ), out / 'leave_one_collection_out_summary.csv')
    h = L[L.method.isin(['Meta set + np_global', 'DBpHash fixed']) & (L.n == 100)]
    if len(h):
        H = h.pivot_table(index=['left_out', 'alpha'], columns='method', values='passing').reset_index()
        H = H.groupby('left_out')[['Meta set + np_global', 'DBpHash fixed']].sum().reset_index()
        H['difference'] = H['Meta set + np_global'] - H['DBpHash fixed']
        C.save_csv(H, out / 'h1_difference_by_left_out_collection.csv')
    return {'collections': len(colls), 'rows': len(L)}

def main(args, out):
    parts = ('OVERLAP', 'SENS') if args.part in ('all', '') else tuple((x.strip().upper() for x in args.part.split(',')))
    S = C.runner()
    res = {}
    for part in parts:
        o = C.output_path(out / part)
        o.mkdir(parents=True, exist_ok=True)
        if part == 'OVERLAP':
            res[part] = part_overlap(S, o, args.smoke)
        elif part == 'SENS':
            res[part] = part_sens(S, o, args.smoke)
        else:
            raise ValueError(part)
    return res
if __name__ == '__main__':
    C.run_step('collections', 'Task overlap and collection sensitivity', main)
