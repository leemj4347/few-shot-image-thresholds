from pathlib import Path
import argparse
import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

import experiment as C

LABELS = {
    'proposed': 'Meta set',
    'h256': 'Summary H256',
    'h440': 'Summary H440',
    'no_standardization': 'Meta set w/o standardization',
    'no_registry_size': 'Meta set w/o log M',
    'original_deepset': 'Fisch DeepSet (no log M, no standardization)',
}


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def load_tasks(root, scheme, evaluation):
    name = 'external_tasks.json' if evaluation == 'disc21' else 'tasks.json'
    result = []
    for meta in read_json(root / name):
        if meta['scheme'] != scheme:
            continue
        path = root / meta['file']
        if hashlib.sha256(path.read_bytes()).hexdigest() != meta['sha256']:
            raise ValueError('Score input checksum mismatch: ' + meta['file'])
        b = SimpleNamespace(**{k: meta[k] for k in ['task_id','scheme','role','domain','structure','M','seed','partition']})
        b.reg = {}
        with np.load(path, allow_pickle=False) as values:
            b.S_gen = values['S_gen']
            b.gen_variant = values['gen_variant']
            for kind, sizes in meta['kinds'].items():
                d = {k: sizes[k] for k in ['M','n_coll','n_pos_orig']}
                d.update({key: values[kind + '|' + key] for key in ['Z_sup','Z_eval','Z_pos','pos_variant']})
                d['hist_sup'] = {n: values[f'{kind}|hist|{n}'] for n in sizes['hist_n']}
                b.reg[kind] = d
        result.append(b)
    return result


def configure(S, case):
    n = case['n']
    def encode(d, alpha, mode, domain):
        z = np.asarray(d['Z_sup'], dtype=np.float64)[:n]
        if len(z) != n:
            raise ValueError('Insufficient normal support scores')
        if mode == 'set_plain':
            return z[:, None]
        return C.encode(S, d, alpha, mode, n)
    S.encode = encode


def checkpoint(S, case, models, output, fit, dev, train):
    if train:
        S.CACHE = output / 'models' / case['scheme'] / case['family'] / f'n{case["n"]}'
        obj, metadata, folder = S.model(case['mode'], case['variant'], case['alpha'], case['training_seed'], fit, dev)
        keep = ['mode','variant','alpha','beta','training_seed','epochs','best_epoch','development_mse','mu','sd','pool','parameter_count']
        (folder / 'metadata.json').write_text(json.dumps({k: metadata[k] for k in keep}, indent=2), encoding='utf-8')
        return obj
    path = models / case['file']
    if hashlib.sha256(path.read_bytes()).hexdigest() != case['sha256']:
        raise ValueError('Model checksum mismatch: ' + case['file'])
    torch.manual_seed(case['training_seed'])
    obj = S.Predictor(case['mode'], case['mu'], case['sd'], case['pool'])
    obj.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
    return obj.eval()


def select_cases(args, cases):
    scheme = None if args.scheme == 'all' or (args.all and args.scheme is None) else (args.scheme or 'dbp')
    filters = {'scheme': scheme, 'family': args.family, 'n': args.n, 'alpha': args.alpha, 'training_seed': args.seed}
    if not args.all and args.scheme != 'all':
        for key, value in {'family':'proposed','n':100,'alpha':0.01,'training_seed':42}.items():
            if filters[key] is None:
                filters[key] = value
    selected = [c for c in cases if all(value is None or c[key] == value for key, value in filters.items())]
    if args.evaluation == 'disc21':
        selected = [c for c in selected if c['scheme'] in ['dbp','sscd'] and c['family'] in ['proposed','h256'] and c['n'] in [10,100] and c['alpha'] in [0.01,0.05]]
    if not selected:
        raise ValueError('No model matches the requested settings')
    return selected


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--inputs', type=Path, required=True)
    parser.add_argument('--models', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--scheme', choices=['dbp','phash','sscd','all'])
    parser.add_argument('--family', choices=list(LABELS))
    parser.add_argument('--n', type=int, choices=[10,20,50,100])
    parser.add_argument('--alpha', type=float)
    parser.add_argument('--seed', type=int)
    parser.add_argument('--calibration', nargs='+', choices=['np_global','fisch_global'], default=['np_global','fisch_global'])
    parser.add_argument('--evaluation', choices=['internal','disc21'], default='internal')
    parser.add_argument('--all', action='store_true')
    parser.add_argument('--train', action='store_true')
    args = parser.parse_args()
    inputs = args.inputs.resolve()
    models = args.models.resolve() if args.models else inputs.parent / 'trained-models'
    output = args.output.resolve()
    cases = select_cases(args, read_json(inputs / 'models.json'))
    output.mkdir(parents=True, exist_ok=False)
    S = C.runner()
    frames = []
    schemes = sorted({case['scheme'] for case in cases})
    thresholds = read_json(inputs / 'thresholds.json')
    for scheme in schemes:
        names = read_json(inputs / 'schema.json')['evaluated_edits']
        tasks = load_tasks(inputs, scheme, 'internal')
        fit = [b for b in tasks if b.partition == 'fit']
        cal = [b for b in tasks if b.partition == 'calibration']
        dev = [b for b in tasks if b.partition == 'development']
        test = [b for b in tasks if b.partition == 'test']
        if (len(fit), len(cal), len(dev), len(test)) != (324,324,568,412):
            raise ValueError('Unexpected task partition sizes')
        if args.evaluation == 'disc21':
            test = load_tasks(inputs, scheme, 'disc21')
            names = ['real_edit']
        baseline_name = 'DBpHash fixed' if scheme == 'dbp' else ('Hash convention (10 bits)' if scheme == 'phash' else 'Equal error rate')
        C.prepare_test(test, thresholds[scheme][baseline_name], names)
        grid = C.grid(S.SIM.W_SINGLE if scheme == 'phash' else S.SIM.W_FIXED)
        successor = C.cont_succ if scheme == 'sscd' else lambda value: C.succ(value, grid)
        for case in (c for c in cases if c['scheme'] == scheme):
            configure(S, case)
            obj = checkpoint(S, case, models, output, fit, dev, args.train)
            for calibration in args.calibration:
                correction = S.calibration(obj, case['mode'], case['alpha'], cal, calibration)
                lam = correction['global']['Lambda']
                rows = []
                for b in test:
                    for kind, d in b.reg.items():
                        q = S.predict(obj, d, case['alpha'], case['mode'], b.domain)
                        tau = successor(S.FC.corrected_boundary(q, lam))
                        rows.append(C.row(b, kind, d, tau, case['n'], case['alpha'], LABELS[case['family']] + ' + ' + calibration,
                                          names, seed=case['training_seed'], scheme=scheme, q_pred=q, Lambda=lam))
                frame = pd.DataFrame(rows)
                token = f'{scheme}_{case["family"]}_n{case["n"]}_a{case["alpha"]}_s{case["training_seed"]}_{calibration}'
                C.save_parquet(frame, output / 'arms' / (token + '.parquet'))
                frames.append(C.condition_table(frame))
        del tasks, fit, cal, dev, test
    conditions = pd.concat(frames, ignore_index=True)
    C.save_csv(conditions, output / 'conditions.csv')
    by = ('scheme','method','n','alpha') if len(schemes) > 1 else ('method','n','alpha')
    C.save_csv(C.method_summary(conditions, by=by), output / 'summary.csv')



if __name__ == '__main__':
    main()
