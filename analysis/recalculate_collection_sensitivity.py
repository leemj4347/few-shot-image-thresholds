from pathlib import Path
import argparse
import hashlib
import json
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import experiment as C


def evaluate(main_data, task_data, score_inputs, output):
    images = pd.read_parquet(task_data / 'images.parquet').sort_values('image_id')
    if not np.array_equal(images.image_id, np.arange(len(images))):
        raise ValueError('Unexpected image identifier order')
    collections = images.collection_id.fillna('').to_numpy()
    tasks = pd.read_parquet(task_data / 'tasks.parquet').set_index('task_id')
    metadata = json.loads((score_inputs / 'tasks.json').read_text(encoding='utf-8'))
    evaluation, registry_collections = {}, {}
    for item in metadata:
        if item['scheme'] != 'dbp' or item['partition'] != 'test':
            continue
        path = score_inputs / item['file']
        if hashlib.sha256(path.read_bytes()).hexdigest() != item['sha256']:
            raise ValueError('Score checksum mismatch')
        task = tasks.loc[item['task_id']]
        if not task.constructible:
            raise ValueError('Ineligible task in score inputs')
        with np.load(task_data / task.member_file, allow_pickle=False) as members, np.load(path, allow_pickle=False) as values:
            query_collections = collections[members['scoring_evaluation']]
            for kind in item['kinds']:
                z = np.asarray(values[kind + '|Z_eval'], dtype=float)
                registry_ids = members['registry_' + kind]
                if len(z) != len(query_collections) or len(registry_ids) != item['kinds'][kind]['M']:
                    raise ValueError('Score and membership sizes disagree')
                key = (item['domain'], item['structure'], kind, int(item['M']), int(item['seed']))
                per = {c: np.sort(z[query_collections == c]) for c in set(query_collections) - {''}}
                evaluation[key] = (np.sort(z), per)
                registry_collections[key] = set(collections[registry_ids]) - {''}
    colls = sorted(set().union(*registry_collections.values()))
    if len(evaluation) != 1016:
        raise ValueError('Unexpected registry count')
    support = pd.read_parquet(main_data / 'support_baselines/rows_new_baselines.parquet')
    rows = []
    for n in (10,100):
        for alpha in (0.01,0.05):
            beta = int(round((1-alpha)*100))
            frames = []
            for seed in C.SEEDS:
                for cal in ('np_global','fisch_global'):
                    frames.append(pd.read_parquet(main_data / f'main/arms/n{n}_b{beta:02d}_base_set_s{seed}_{cal}.parquet'))
            fixed = pd.read_parquet(main_data / f'main/arms/baseline_n{n}_b{beta:02d}.parquet')
            frames.append(fixed[fixed.method == 'DBpHash fixed'])
            frames.append(support[(support.method == 'Z-norm + NP rank') & (support.n == n) & np.isclose(support.alpha,alpha)])
            frame = pd.concat(frames, ignore_index=True)
            frame['_key'] = list(frame[C.TASK_KEY].itertuples(index=False, name=None))
            base = frame[frame.method == 'DBpHash fixed'].set_index('_key')
            tpr = base.TPR23.to_dict();tau = base.tau.to_dict()
            for collection in ['(none)'] + colls:
                kept = {k for k in evaluation if collection == '(none)' or collection not in registry_collections[k]}
                far = {}
                empty = set()
                for key in kept:
                    full, per = evaluation[key]
                    excluded = per.get(collection,np.zeros(0)) if collection != '(none)' else np.zeros(0)
                    count = len(full)-len(excluded)
                    if count <= 0:
                        empty.add(key)
                        continue
                    far[key] = lambda threshold, a=full,b=excluded,N=count: 0.0 if not np.isfinite(threshold) else ((len(a)-np.searchsorted(a,threshold,side='left'))-(len(b)-np.searchsorted(b,threshold,side='left')))/N
                kept -= empty
                baseline = {k:(tpr[k]+1-far[k](tau[k]))/2 for k in kept}
                selected = frame[frame._key.isin(kept)].copy()
                selected['FAR'] = [far[k](t) for k,t in zip(selected._key,selected.tau)]
                selected['violation'] = selected.FAR > alpha+1e-12
                selected['BA23'] = (selected.TPR23+1-selected.FAR)/2
                selected['baseline_BA23'] = [baseline[k] for k in selected._key]
                summary = C.method_summary(C.condition_table(selected.drop(columns='_key')))
                for row in summary.itertuples(index=False):
                    rows.append(dict(left_out=collection,registries_kept=len(kept),empty_query_registries=len(empty),n=n,alpha=alpha,method=row.method,conditions=int(row.conditions),passing=float(row.passing),V=float(row.V),FAR=float(row.FAR),TPR23=float(row.TPR23)))
    result = pd.DataFrame(rows)
    C.save_csv(result,output/'leave_one_collection_out.csv')
    full = result[result.left_out == '(none)'].set_index(['n','alpha','method'])
    summaries = []
    for (n,alpha,method),g in result[result.left_out != '(none)'].groupby(['n','alpha','method']):
        ref = full.loc[n,alpha,method];i=g.passing.idxmin();j=g.V.idxmax()
        summaries.append(dict(n=n,alpha=alpha,method=method,passing_full=float(ref.passing),passing_min=float(g.passing.min()),passing_max=float(g.passing.max()),collection_at_min_passing=g.loc[i,'left_out'],V_full=float(ref.V),V_min=float(g.V.min()),V_max=float(g.V.max()),collection_at_max_V=g.loc[j,'left_out'],TPR_full=float(ref.TPR23),TPR_min=float(g.TPR23.min()),TPR_max=float(g.TPR23.max()),conditions_min=int(g.conditions.min())))
    C.save_csv(pd.DataFrame(summaries),output/'leave_one_collection_out_summary.csv')
    h=result[result.method.isin(['Meta set + np_global','DBpHash fixed']) & (result.n==100)]
    h=h.pivot_table(index=['left_out','alpha'],columns='method',values='passing').reset_index().groupby('left_out')[['Meta set + np_global','DBpHash fixed']].sum().reset_index()
    h['difference']=h['Meta set + np_global']-h['DBpHash fixed']
    C.save_csv(h,output/'h1_difference_by_left_out_collection.csv')


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--main-data',type=Path,required=True)
    parser.add_argument('--task-data',type=Path,required=True)
    parser.add_argument('--score-inputs',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();output=args.output.resolve();output.mkdir(parents=True,exist_ok=False)
    evaluate(args.main_data.resolve(),args.task_data.resolve(),args.score_inputs.resolve(),output)


if __name__=='__main__':main()
