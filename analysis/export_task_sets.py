from pathlib import Path
import argparse
import json

import numpy as np
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description='Export one registry task from the published manifests.')
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--task', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    data = args.data.resolve()
    tasks = pd.read_parquet(data / 'tasks.parquet')
    selected = tasks[tasks.task_id == args.task]
    if len(selected) != 1:
        raise ValueError('Task identifier not found')
    task = selected.iloc[0]
    if not task.constructible:
        raise ValueError(f'Task was excluded: {task.reason}')
    images = pd.read_parquet(data / 'images.parquet').set_index('image_id', drop=False)
    edits = json.loads((data / 'edits.json').read_text())['positive_edit_names']
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    with np.load(data / task.member_file, allow_pickle=False) as arrays:
        for name in arrays.files:
            if name in ('positive_original', 'positive_edit'):
                continue
            if name.endswith('_collection'):
                table = pd.DataFrame({'collection_id': arrays[name]})
            else:
                table = images.loc[arrays[name]].reset_index(drop=True)
                table.insert(0, 'position', np.arange(len(table)))
            table.to_csv(output / f'{name}.csv', index=False)
        positives = images.loc[arrays['positive_original']].reset_index(drop=True)
        positives.insert(0, 'position', np.arange(len(positives)))
        positives['edit'] = [edits[i] for i in arrays['positive_edit']]
        positives.to_csv(output / 'positives.csv', index=False)


if __name__ == '__main__':
    main()
