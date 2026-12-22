#!/usr/bin/env python3
"""Independent recomputation of M4.2 subject x seed and group metrics."""
from pathlib import Path
import argparse
import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

CLASSES=['left_hand','right_hand','feet','tongue']
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--results-dir',type=Path,required=True,help='Extracted original M4.2 result directory')
    ap.add_argument('--output-dir',type=Path,required=True)
    a=ap.parse_args(); a.output_dir.mkdir(parents=True,exist_ok=True)
    p=pd.read_csv(a.results_dir/'oof_predictions.csv')
    rows=[]
    for (s,seed),g in p.groupby(['subject','base_seed']):
        rows.append({'subject':int(s),'base_seed':int(seed),'accuracy':accuracy_score(g.y_true,g.y_pred),'balanced_accuracy':balanced_accuracy_score(g.y_true,g.y_pred),'macro_f1':f1_score(g.y_true,g.y_pred,labels=CLASSES,average='macro',zero_division=0)})
    m=pd.DataFrame(rows); m.to_csv(a.output_dir/'subject_seed_metrics_recomputed.csv',index=False)
    sub=m.groupby('subject')[['accuracy','balanced_accuracy','macro_f1']].agg(['mean','std'])
    sub.columns=['_'.join(x) for x in sub.columns]; sub.reset_index().to_csv(a.output_dir/'subject_summary_corrected.csv',index=False)
    rows=[]
    for k in ['accuracy','balanced_accuracy','macro_f1']:
        v=sub[(k,'mean')].to_numpy(); rows.append({'metric':k,'mean_across_subjects':v.mean(),'sd_between_subjects_sample':v.std(ddof=1),'n_subjects':len(v)})
    pd.DataFrame(rows).to_csv(a.output_dir/'group_summary_corrected.csv',index=False)
    assert len(p)==12960
    assert p.groupby(['subject','base_seed']).size().eq(288).all()
    assert not p.duplicated(['subject','base_seed','epoch_index']).any()
    print('Audit passed: 12,960 OOF predictions; 9 subjects x 5 seeds x 288 epochs.')
if __name__=='__main__': main()
