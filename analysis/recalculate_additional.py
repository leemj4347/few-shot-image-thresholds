from pathlib import Path
import argparse
import sys

import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import experiment as C
from experiments import review_analysis as RA


def operating_points(rows):
    keys=['n','alpha','method','training_seed','target','domain','structure','kind','M']
    cond=rows.groupby(keys).agg(V=('violation','mean'),FAR=('FAR','mean'),TPR23=('TPR23','mean'),BA23=('BA23','mean'),baseline_BA23=('baseline_BA23','mean'),sentinel_rate=('sentinel','mean')).reset_index()
    cond['meets']=(cond.V<=C.DELTA+1e-12)&(cond.BA23>=cond.baseline_BA23-1e-12)
    ps=cond.groupby(['n','alpha','method','training_seed','target']).agg(V=('V','mean'),FAR=('FAR','mean'),TPR23=('TPR23','mean'),BA23=('BA23','mean'),passing=('meets','sum')).reset_index()
    summary=ps.groupby(['n','alpha','method','target']).agg(seeds=('training_seed','nunique'),V=('V','mean'),V_sd=('V','std'),FAR=('FAR','mean'),TPR23=('TPR23','mean'),TPR_sd=('TPR23','std'),BA23=('BA23','mean'),passing=('passing','mean')).reset_index()
    return cond,summary


def main():
    ap=argparse.ArgumentParser(description='Recalculate additional registry-level results.')
    ap.add_argument('--data',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--bootstrap',type=int,default=2000)
    args=ap.parse_args();data=args.data.resolve();out=args.output.resolve();out.mkdir(parents=True,exist_ok=False)
    C.RESULTS=data;C.BASE_RESULTS=data
    frames=[pd.read_parquet(f) for f in sorted((data/'capacity/arms').glob('*.parquet'))]
    if not frames:raise FileNotFoundError(data/'capacity/arms')
    cond=C.condition_table(pd.concat(frames,ignore_index=True))
    C.save_csv(cond,out/'capacity_conditions.csv');C.save_csv(C.method_summary(cond),out/'capacity_summary.csv')
    cond,summary=operating_points(pd.read_parquet(data/'operating_points/rows.parquet'))
    C.save_csv(cond,out/'operating_points_conditions.csv');C.save_csv(summary,out/'operating_points_summary.csv')
    f=pd.read_parquet(data/'review_analysis/FARCI/farci_rows.parquet');classified=[]
    for a,g in f.groupby('alpha'):classified.append(RA.classify(g,a))
    f=pd.concat(classified,ignore_index=True)
    group=['method','n','alpha']
    f['above']=f.ci_class=='above';f['below']=f.ci_class=='below';f['ci_includes_alpha']=f.ci_class=='undetermined'
    C.save_csv(f.groupby(group)[['point_violation','above','below','ci_includes_alpha']].mean().reset_index(),out/'far_intervals_by_method.csv')
    C.save_parquet(f,out/'far_interval_rows.parquet')
    RA.part_resid(out/'residuals')
    RA.part_disc(out/'disc21',args.bootstrap)
    loo=pd.read_csv(data/'collections/SENS/leave_one_collection_out.csv')
    rows=[]
    for (n,a,m),g in loo[loo.left_out!='(none)'].groupby(['n','alpha','method']):
        rows.append(dict(n=n,alpha=a,method=m,passing_min=g.passing.min(),passing_max=g.passing.max(),V_min=g.V.min(),V_max=g.V.max(),TPR_min=g.TPR23.min(),TPR_max=g.TPR23.max()))
    C.save_csv(pd.DataFrame(rows),out/'collection_sensitivity.csv')


if __name__=='__main__':main()
