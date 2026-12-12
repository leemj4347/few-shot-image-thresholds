from pathlib import Path
import argparse
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import experiment as C
from experiments import matched_growth as MG


def rebuild_sets(task_data, info):
    images = pd.read_parquet(task_data / 'images.parquet')
    tasks = pd.read_parquet(task_data / 'tasks.parquet')
    pools = {}
    for domain in MG.DOMAINS:
        sources = ('solana',) if domain == 'solana' else ('solana', 'nft', 'disc21_bg')
        pool = images[images.readable & images.representative & images.source_pool.isin(sources)]
        pool = pool.sort_values('image_id').drop_duplicates('pixel_digest', keep='first')
        pools[domain] = pool[pool.role == 'test']
    out = []
    for row in info.itertuples(index=False):
        selected = tasks[(tasks.role == 'test') & (tasks.domain == row.domain)
                         & (tasks.structure == row.structure) & (tasks.M == row.M)
                         & (tasks.seed == row.seed) & tasks.constructible]
        if len(selected) != 1:
            raise ValueError('Expected one matching task manifest')
        task = selected.iloc[0]
        pool = pools[row.domain]
        ids = pool.image_id.to_numpy(dtype=np.uint32)
        collections = pool.collection_id.to_numpy()
        with np.load(task_data / task.member_file, allow_pickle=False) as members:
            def local(name):
                values = members[name]
                ix = np.searchsorted(ids, values)
                if np.any(ix >= len(ids)) or not np.array_equal(ids[ix], values):
                    raise ValueError('Image ID missing from task pool')
                return ix
            base, inflow = local('registry_base'), local('registry_grow_ii')
            support, evaluation = local('support'), local('evaluation')
            excluded = set(members['heldout_collection']) | set(members['reserved_collection'])
            growth, new_inflow, available, k, full = MG.matched_indices(
                base, inflow, support, evaluation, collections, excluded, int(row.seed))
        if available != row.growth_available or k != row.k_added or (growth is not None) != row.constructible:
            raise ValueError('Matched membership disagrees with registry counts')
        if growth is None:
            continue
        if len(growth) != row.M_match or full != row.match_inflow_is_N:
            raise ValueError('Matched membership disagrees with registry sizes')
        if len(set(collections[growth]) - {''}) != row.n_coll_match:
            raise ValueError('Matched membership disagrees with collection count')
        out.append(dict(task_id=task.task_id, domain=row.domain, structure=row.structure,
                        M=int(row.M), seed=int(row.seed), k_added=k,
                        registry_growth=ids[growth].tolist(), registry_inflow=ids[new_inflow].tolist()))
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser(description='Recalculate size-matched growth and inflow summaries.')
    ap.add_argument('--data', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--task-data', type=Path)
    ap.add_argument('--bootstrap', type=int, default=2000)
    args = ap.parse_args()
    data, out = args.data.resolve(), args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    rows = pd.read_parquet(data / 'rows.parquet')
    summary, diff = MG.summarize(rows, args.bootstrap, np.random.default_rng(20261212))
    C.save_csv(summary, out / 'summary.csv')
    C.save_csv(diff, out / 'paired_diff.csv')
    if args.task_data is not None:
        info = pd.read_csv(data / 'matched_registries.csv')
        sets = rebuild_sets(args.task_data.resolve(), info)
        C.save_parquet(sets, out / 'matched_sets.parquet')


if __name__ == '__main__':
    main()
