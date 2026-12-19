#!/usr/bin/env python3
"""Verify archived seed-42 outputs and regenerate numerical report tables.
Original images are restored byte-for-byte, not redrawn. Full model regeneration
requires the original training data, environment and (for exact replay) saved checkpoints.
"""
from pathlib import Path
import argparse, hashlib, json, shutil
import numpy as np
import pandas as pd

P = Path(__file__).resolve().parent
T = P/'seed42_outputs/tables'
F = P/'seed42_outputs/figures'
OUT = P/'regenerated'
METRICS = ['Accuracy','Precision','Recall','F1','Macro_F1']
ORDER = ['Baseline MobileNet','CNN','RF','SVM','GB','Ensemble']
MAP = {'Baseline MobileNet':'Baseline MobileNetV2','CNN':'Custom CNN','RF':'Random Forest (RF)','SVM':'SVM','GB':'Gradient Boosting (GB)','Ensemble':'Weighted ensemble'}

def metrics(y, pred):
    y, pred = np.asarray(y), np.asarray(pred)
    acc = 100 * np.mean(y == pred)
    fs = []
    for pos in (0,1):
        tp = np.sum((y==pos)&(pred==pos)); fp = np.sum((y!=pos)&(pred==pos)); fn = np.sum((y==pos)&(pred!=pos))
        pr = tp/(tp+fp) if tp+fp else 0.; rc = tp/(tp+fn) if tp+fn else 0.
        f1 = 2*pr*rc/(pr+rc) if pr+rc else 0.
        fs.append(f1)
        if pos == 0: a = [acc,100*pr,100*rc,100*f1]
    return np.array(a+[100*np.mean(fs)])

def verify():
    for line in (P/'SHA256SUMS.txt').read_text().splitlines():
        h, f = line.split('  ',1)
        assert hashlib.sha256((P/f).read_bytes()).hexdigest() == h, f
    c=json.loads((P/'seed42_outputs/run_config.json').read_text())
    assert c['seed']==42 and c['manifest']=='a8970beb902978cb' and c['total_epochs_completed']==100
    m=pd.read_csv(T/'dataset_manifest.csv')
    assert len(m)==1982 and m.label.value_counts().to_dict()=={0:991,1:991}
    v=pd.read_csv(T/'validation_predictions.csv')
    assert len(v)==397 and v.True_label.value_counts().to_dict()=={1:199,0:198}
    reported=pd.read_csv(T/'table08_09_metrics.csv').query("Scope=='validation'").set_index('Model')
    for model in ['RF','SVM','GB','Ensemble','CNN']:
        np.testing.assert_allclose(metrics(v.True_label,v[model+'_prediction']),reported.loc[model,METRICS].to_numpy(dtype=float),atol=.00501,rtol=0)
    e=pd.read_csv(T/'independent_predictions.csv'); assert len(e)==4120
    scopes={'all':np.ones(len(e),dtype=bool),'exclude_exact_training_duplicates':~e.Exact_training_duplicate,'exclude_exact_primary_duplicates':~e.Exact_primary_duplicate,'exclude_exact_primary_and_training_near_candidates':~(e.Exact_primary_duplicate|e.Potential_training_near_duplicate)}
    report=pd.read_csv(T/'table10_independent.csv')
    for scope,mask in scopes.items():
        d=e.loc[mask]
        for model in ('CNN','Ensemble'):
            r=report.loc[(report.Model==model)&(report.Scope==scope)].iloc[0]
            assert len(d)==r.N
            np.testing.assert_allclose(metrics(d.True_label,d[model+'_prediction']),r[METRICS].to_numpy(dtype=float),atol=.00501,rtol=0)
    print('Archive checksums and available image-level predictions verified.')

def tables(three_seed_raw=None):
    o=OUT/'tables';o.mkdir(parents=True,exist_ok=True)
    m=pd.read_csv(T/'table08_09_metrics.csv').query("Scope=='validation'")[['Model']+METRICS]
    b=pd.read_csv(T/'table12_baseline.csv').query("Model=='Baseline MobileNet'")[['Model']+METRICS]
    main=pd.concat([m,b]).set_index('Model').loc[ORDER].reset_index()
    a=main.copy();a.Model=a.Model.map(MAP);a.to_csv(o/'Table_1.csv',index=False,float_format='%.2f')
    if three_seed_raw is None:
        three_seed_raw=P/'three_seed_results/individual_seed_results.csv'
    if three_seed_raw is not None:
        r=pd.read_csv(three_seed_raw); assert len(r)==18 and set(r.Seed)=={42,43,44}
        assert r.groupby('Model').Seed.nunique().eq(3).all() and set(r.Model)==set(ORDER)
        old=r[r.Seed==42].set_index('Model').loc[ORDER,METRICS]; np.testing.assert_allclose(old.to_numpy(),main.set_index('Model')[METRICS].to_numpy(),atol=.00501,rtol=0)
        pivot=r.pivot(index='Model',columns='Seed',values='Accuracy').loc[ORDER]
        pivot['Mean_pct']=pivot.mean(axis=1); pivot['SD_pp']=pivot[[42,43,44]].std(axis=1,ddof=1); pivot.index=pivot.index.map(MAP);pivot.to_csv(o/'Table_2.csv',float_format='%.3f')
        stat=r.groupby('Model')[METRICS].agg(['mean','std']);stat.to_csv(o/'All_metrics_mean_SD.csv',float_format='%.3f')
    ex=pd.read_csv(T/'table10_independent.csv').pivot(index='Model',columns='Scope',values='Accuracy').loc[['CNN','RF','SVM','GB','Ensemble'],['all','exclude_exact_training_duplicates','exclude_exact_primary_duplicates','exclude_exact_primary_and_training_near_candidates']];ex.index=ex.index.map(MAP);ex.to_csv(o/'Table_3.csv',float_format='%.2f')
    ab=pd.read_csv(T/'ablation_study.csv');ab[['Variant','Parameters','Accuracy','Precision','Recall','F1']].to_csv(o/'Table_4.csv',index=False,float_format='%.2f')
    # Exact published table presentation is stored in manuscript_table_values;
    # copy source evidence for the three supplementary tables as well.
    shutil.copy2(T/'model_efficiency_comparison.csv',o/'S1_model_efficiency_source.csv')
    shutil.copy2(P/'seed42_outputs/slurm_session_records.csv',o/'S1_slurm_session_records.csv')
    shutil.copy2(P/'published_reference_values.csv',o/'S2_published_values.csv')
    shutil.copy2(T/'table12_paper_comparison.csv',o/'S2_original_baseline_comparison.csv')
    shutil.copy2(T/'table10_paper_comparison.csv',o/'S2_original_external_comparison.csv')
    shutil.copy2(T/'confidence_threshold_experiment.csv',o/'S3_threshold_results.csv')
    for f in (P/'manuscript_table_values').glob('Supplementary*.csv'):
        shutil.copy2(f,o/f.name)
    print('Regenerated numerical tables in',o)

def figures():
    o=OUT/'figures';o.mkdir(parents=True,exist_ok=True)
    mapping=json.loads((P/'report_mapping.json').read_text())['figures']
    for label, files in mapping.items():
        for file in files:
            src=P/file
            name=src.name
            if 'outputs' in src.parts: name=src.parts[-4]+'_'+name
            shutil.copy2(src,o/name)
    print('Restored original manuscript figures in',o)

if __name__ == '__main__':
    p=argparse.ArgumentParser();p.add_argument('--all',action='store_true');p.add_argument('--tables',action='store_true');p.add_argument('--figures',action='store_true');p.add_argument('--verify',action='store_true');p.add_argument('--three-seed-raw',type=Path)
    args=p.parse_args()
    if not (args.all or args.tables or args.figures or args.verify): args.all=True
    if args.all or args.verify: verify()
    if args.all or args.tables: tables(args.three_seed_raw)
    if args.all or args.figures: figures()
