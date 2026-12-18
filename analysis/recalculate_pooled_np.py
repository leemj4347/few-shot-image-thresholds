from pathlib import Path
import argparse
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import experiment as C
from score_experiments import load_tasks, read_json
from experiments import support_baselines as B


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--inputs', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--n', type=int, nargs='+', choices=[10,20,50,100], default=[10,20,50,100])
    parser.add_argument('--alpha', type=float, nargs='+', choices=[0.01,0.05], default=[0.01,0.05])
    args = parser.parse_args()
    inputs = args.inputs.resolve()
    tasks = load_tasks(inputs, 'dbp', 'internal')
    fit = [b for b in tasks if b.partition == 'fit']
    test = [b for b in tasks if b.partition == 'test']
    if len(fit) != 324 or sum(len(b.reg) for b in test) != 1016:
        raise ValueError('Unexpected task partition sizes')
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    names = read_json(inputs / 'schema.json')['evaluated_edits']
    baseline = read_json(inputs / 'thresholds.json')['dbp']['DBpHash fixed']
    C.prepare_test(test, baseline, names)
    pooled, sizes, fitted = B.pooled_thresholds(fit, args.alpha, C.grid())
    regs = [(b, kind, d) for b in test for kind, d in b.reg.items()]
    rows = []
    for n in args.n:
        for alpha in args.alpha:
            rows.extend(B.pooled_rows(regs, n, alpha, pooled, sizes, names))
    frame = pd.DataFrame(rows)
    C.save_parquet(frame, output / 'rows.parquet')
    conditions = C.condition_table(frame)
    C.save_csv(conditions, output / 'conditions.csv')
    C.save_csv(C.method_summary(conditions), output / 'summary.csv')
    thresholds = []
    for record in fitted:
        a = record['alpha']
        for size in ['global'] + sizes:
            tau, rank = pooled[a, size]
            thresholds.append(dict(alpha=a, pool=size, tau=tau, rank=rank))
    C.save_csv(pd.DataFrame(thresholds), output / 'thresholds.csv')


if __name__ == '__main__':
    main()
