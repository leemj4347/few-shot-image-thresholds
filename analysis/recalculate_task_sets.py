from pathlib import Path
import argparse
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.collection_sensitivity import pair_stats


def main():
    parser = argparse.ArgumentParser(description='Recalculate task counts and overlap from the published manifests.')
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    data = args.data.resolve()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    tasks = pd.read_parquet(data / 'tasks.parquet')
    keys = ['role', 'domain', 'M', 'structure']
    counts = tasks.groupby(keys).agg(designed=('seed', 'size'), constructible=('constructible', 'sum')).reset_index()
    counts['excluded'] = counts.designed - counts.constructible
    counts['excluded_share'] = counts.excluded / counts.designed
    counts.to_csv(output / 'design_vs_constructible.csv', index=False)
    tasks[~tasks.constructible].groupby(keys + ['reason']).size().rename('excluded').reset_index().to_csv(output / 'excluded_by_cell.csv', index=False)
    images = pd.read_parquet(data / 'images.parquet').sort_values('image_id')
    if not np.array_equal(images.image_id, np.arange(len(images))):
        raise ValueError('Image identifiers must follow the catalog row order')
    groups = images.pixel_digest.to_numpy()
    collections = images.collection_id.fillna('').to_numpy()
    cal = []
    others = {p: dict(tasks=0, groups=set(), collections=set()) for p in ['fit', 'development', 'test']}
    for task in tasks[tasks.constructible].itertuples():
        with np.load(data / task.member_file, allow_pickle=False) as arrays:
            base = arrays['registry_base']
            all_registry = np.concatenate([arrays[k] for k in arrays.files if k.startswith('registry_')])
            queries = np.concatenate([arrays['support'], arrays['evaluation']])
            if task.partition == 'calibration':
                cal.append(dict(domain=task.domain, base_groups=set(groups[base]), base_collections=set(collections[base]) - {''},
                                query_groups=set(groups[queries]), query_collections=set(collections[queries]) - {''}))
            else:
                other = others[task.partition]
                other['tasks'] += 1
                other['groups'].update(groups[all_registry])
                other['groups'].update(groups[queries])
                other['collections'].update(collections[all_registry])
                other['collections'].update(collections[queries])
                other['collections'].discard('')
    domains = [x['domain'] for x in cal]
    pairs, frequencies = [], []
    for label, key in [('registry images', 'base_groups'), ('registry collections', 'base_collections'), ('query images', 'query_groups')]:
        sets = [x[key] for x in cal]
        if any(sets):
            rows, frequency = pair_stats(sets, label, domains)
            pairs.extend(rows)
            frequencies.append(frequency)
    pd.DataFrame(pairs).to_csv(output / 'calibration_pairs.csv', index=False)
    pd.DataFrame(frequencies).to_csv(output / 'calibration_item_frequency.csv', index=False)
    cal_groups = set().union(*(x['base_groups'] | x['query_groups'] for x in cal))
    cal_collections = set().union(*(x['base_collections'] | x['query_collections'] for x in cal))
    cross = []
    for label, partition in [('fit (training tasks)', 'fit'), ('development', 'development'), ('test', 'test')]:
        other = others[partition]
        cross.append(dict(compared_with=label, tasks=other['tasks'], shared_images_with_calibration=len(cal_groups & other['groups']),
                          shared_collections_with_calibration=len(cal_collections & other['collections']),
                          calibration_images=len(cal_groups), calibration_collections=len(cal_collections)))
    share = np.mean([np.mean([bool(x['base_groups'] & y['query_groups']) for j, y in enumerate(cal) if i != j]) for i, x in enumerate(cal)])
    cross.append(dict(compared_with='calibration registry image used as query in another calibration task', tasks=len(cal), share_pairs=share))
    pd.DataFrame(cross).to_csv(output / 'calibration_vs_other_roles.csv', index=False)


if __name__ == '__main__':
    main()
