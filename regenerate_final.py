#!/usr/bin/env python3
"""Verify immutable cluster exports and regenerate manuscript evidence without training."""
from pathlib import Path
import argparse
import hashlib
import json
import shutil
import numpy as np
import pandas as pd
import prepare_report_outputs as original

ROOT = Path(__file__).resolve().parent
G = ROOT / 'three_seed_results'
OUT = ROOT / 'regenerated'
M = original.METRICS
ORDER = original.ORDER
MAP = original.MAP
REF = ROOT / 'manuscript_table_values'
T = ROOT / 'seed42_outputs/tables'
MAPPING = json.loads((ROOT / 'report_mapping.json').read_text())

def verify_and_aggregate():
    for line in (ROOT/'NEW_SHA256SUMS.txt').read_text().splitlines():
        h, f = line.split('  ',1)
        assert hashlib.sha256((ROOT/f).read_bytes()).hexdigest() == h, f
    original.verify()
    ref = pd.read_csv(T/'dataset_manifest.csv')
    assert ref.split.value_counts().to_dict() == {'train':1585,'validation':397}, ref.split.value_counts()
    rows = []
    for seed in (42,43,44):
        o = ROOT/'seed42_outputs' if seed==42 else ROOT/f'seed{seed}/outputs'
        t = o/'tables'
        pd.testing.assert_frame_equal(ref,pd.read_csv(t/'dataset_manifest.csv'))
        if seed != 42:
            x = json.loads((o/'seed_complete.json').read_text())
            assert x['completed'] and x['seed']==seed and x['epochs']==100 and x['baseline_epochs']==10
            assert x['dataset_manifest']=='a8970beb902978cb' and x['validation_images']==397
        assert len(pd.read_csv(t/'training_all.csv'))==100
        a = pd.read_csv(t/'table08_09_metrics.csv').query("Scope=='validation'")[['Model']+M]
        b = pd.read_csv(t/'table12_baseline.csv').query("Model=='Baseline MobileNet'")[['Model']+M]
        v = pd.read_csv(t/'validation_predictions.csv')
        assert len(v)==397 and v.Image.is_unique
        for model in ('CNN','RF','SVM','GB','Ensemble'):
            np.testing.assert_allclose(original.metrics(v.True_label,v[model+'_prediction']),
                a.set_index('Model').loc[model,M].to_numpy(dtype=float),atol=.0051,rtol=0)
        a=pd.concat([a,b],ignore_index=True)
        a['Seed']=seed
        rows.append(a)
    raw=pd.concat(rows,ignore_index=True)
    assert len(raw)==18 and raw.groupby('Model').Seed.nunique().eq(3).all()
    pd.testing.assert_frame_equal(raw.sort_values(['Seed','Model']).reset_index(drop=True),
        pd.read_csv(G/'individual_seed_results.csv').sort_values(['Seed','Model']).reset_index(drop=True),check_dtype=False)
    stat=raw.groupby('Model')[M].agg(['mean','std'])
    stat.columns=[f'{m}_{s}' for m,s in stat.columns]
    expected=pd.read_csv(G/'mean_standard_deviation.csv').set_index('Model')
    np.testing.assert_allclose(stat,expected.loc[stat.index,stat.columns],atol=1e-10,rtol=0)
    print('PASS: 3 seeds, 6 models, 18 rows; archived scores and sample SD verified.')
    return raw,stat

def table_frames(raw,stat):
    a=raw.query('Seed==42').set_index('Model').loc[ORDER,M].copy()
    a.index=a.index.map(MAP); a.index.name='Model'; a=a.rename(columns={'Macro_F1':'Macro F1'})
    pivot=raw.pivot(index='Model',columns='Seed',values='Accuracy').loc[ORDER]
    pivot['Mean (%)']=stat.loc[ORDER,'Accuracy_mean']
    pivot['SD (pp)']=stat.loc[ORDER,'Accuracy_std']
    pivot=pivot.rename(columns={s:f'Seed {s} (%)' for s in (42,43,44)})
    pivot.index=pivot.index.map(MAP);pivot.index.name='Model'
    f=pd.DataFrame(index=ORDER)
    for m in M:
        f[m]=[f'{stat.loc[s,m+"_mean"]:.3f} ± {stat.loc[s,m+"_std"]:.3f}' for s in ORDER]
    f.index=f.index.map(MAP); f.index.name='Model';f=f.rename(columns={'Macro_F1':'Macro F1'})
    ext=pd.read_csv(T/'table10_independent.csv').pivot(index='Model',columns='Scope',values='Accuracy')
    ext=ext.loc[['CNN','RF','SVM','GB','Ensemble'],['all','exclude_exact_training_duplicates','exclude_exact_primary_duplicates','exclude_exact_primary_and_training_near_candidates']]
    ext.columns=['All images (n=4,120)','No exact training matches (n=3,038)','No exact primary matches (n=2,769)','Screened set (n=2,763)']
    ext.index=ext.index.map(MAP);ext.index.name='Model'
    ab=pd.read_csv(T/'ablation_study.csv')[['Variant','Parameters','Accuracy','Precision','Recall','F1']]
    ab['Parameters']=ab.Parameters.map(lambda x:f'{x:,}')
    # Supplementary cost table: original values and scheduler accounting, not new measurements.
    eff=pd.read_csv(T/'model_efficiency_comparison.csv').set_index('Metric').Replication
    def val(k): return float(eff[k])
    old=pd.read_csv(ROOT/'seed42_outputs/slurm_session_records.csv').set_index('JobID').Elapsed
    new=pd.read_csv(ROOT/'new_slurm_session_records.csv').set_index('JobID').Elapsed
    def hms(v):
        h,m,s=map(int,v.split(':')); return f'{h} h {m:02d} min {s:02d} s'
    s1=pd.DataFrame([
        ['Total parameters',f'{int(val("Model parameters")):,}','Model count'],
        ['HDF5 weights file',f'{val("HDF5 weights size (MB)"):.2f} MB','Weights only'],
        ['TFLite file',f'{val("TFLite size (MB)"):.2f} MB','CNN only'],
        ['CNN mean / median / P95 latency',' / '.join(f'{val(k):.2f}' for k in ['CNN mean latency (ms)','CNN median latency (ms)','CNN P95 latency (ms)'])+' ms','Archived timing; device uncertain'],
        ['Hybrid mean latency',f'{val("Hybrid ensemble latency (ms)"):.2f} ms','Archived timing; device uncertain'],
        ['TFLite agreement / accuracy',f'{val("TFLite CNN prediction agreement (%)"):.0f}% / {val("TFLite validation accuracy (%)"):.0f}%','30 validation images only'],
        ['Completed CPU session',hms(old[21563]),'SLURM job 21563; eight CPUs'],
        ['Earlier CPU session',hms(old[21538]),'SLURM job 21538; timed out'],
        ['Peak RAM / FLOPs / Raspberry Pi 4 latency','Not measured','Do not infer from file size or paper'],
        ['Seed 43 job time',hms(new[23854]),'4 CPUs, 8 GB requested; complete job'],
        ['Seed 44 job time',hms(new[23855]),'4 CPUs, 8 GB requested; complete job'],
        ['Statistics / graph jobs',f'{int(new[23862].split(":")[-1])} s / {int(new[23863].split(":")[-1])} s','SLURM elapsed time; 1 CPU each']
    ],columns=['Measure','Value','Measurement condition'])
    # Literature values are transcribed published references, not re-trained models.
    s2=pd.read_csv(REF/'Supplementary_Table_S2.csv',dtype=str)
    pub=pd.read_csv(ROOT/'published_reference_values.csv')
    for i in range(5):
        assert abs(float(s2.iloc[i,2].split(' ± ')[0])-pub.iloc[i].Accuracy_pct)<1e-8
    for i,model in [(5,'Baseline MobileNet'),(6,'CNN')]:
        s2.iloc[i,2]=f'{stat.loc[model,"Accuracy_mean"]:.3f} ± {stat.loc[model,"Accuracy_std"]:.3f}'
    s2.iloc[7,2]=f'{ext.loc["Weighted ensemble"].iloc[0]:.2f}'
    s2.iloc[8,2]=f'{ext.loc["Weighted ensemble"].iloc[-1]:.2f}'
    s3=pd.read_csv(T/'confidence_threshold_experiment.csv')
    s3.columns=['Classifier','Below threshold (n)','Original accuracy','Probability argmax','Flipped accuracy']
    return {'Table_1':a.reset_index(),'Table_2':pivot.reset_index(),'Table_2a':f.reset_index(),
            'Table_3':ext.reset_index(),'Table_4':ab,'Supplementary_Table_S1':s1,
            'Supplementary_Table_S2':s2,'Supplementary_Table_S3':s3}

def compare_report_values(name,df):
    expected=pd.read_csv(REF/(name+'.csv'),dtype=str).fillna('')
    assert list(expected.columns)==list(df.columns),name
    actual=df.astype(str)
    assert actual.shape==expected.shape,name
    for i in range(len(df)):
        for j in range(len(df.columns)):
            x,y=actual.iat[i,j],expected.iat[i,j]
            try:
                assert abs(float(x)-float(y))<.00051,(name,i,j,x,y)
            except ValueError:
                assert x==y,(name,i,j,x,y)

def restore_figures(target=None):
    for label,paths in MAPPING['figures'].items():
        if target and label!=target: continue
        out=OUT/'figures'/label.replace(' ','_')
        out.mkdir(parents=True,exist_ok=True)
        for p in paths:
            src=ROOT/p
            dest=out/src.name
            shutil.copy2(src,dest)
            assert src.read_bytes()==dest.read_bytes()
        print('Restored',label)

def redraw(raw,stat):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    d=OUT/'redrawn';d.mkdir(parents=True,exist_ok=True)
    def finish(fig,name):
        fig.tight_layout();fig.savefig(d/name,dpi=300);plt.close(fig)
    # Replot all ten three-seed statistical graphs from the verified CSV data.
    for m in M:
        ax=raw.pivot(index='Model',columns='Seed',values=m).plot.bar(figsize=(11,6),width=.75)
        ax.set(xlabel='Model',ylabel=m+' (%)',title=m+' Across Three Random Seeds')
        ax.legend(title='Random Seed'); ax.tick_params(axis='x',labelrotation=20)
        finish(ax.figure,f'{m}_three_seeds.png')
        fig,ax=plt.subplots(figsize=(11,6))
        ax.bar(stat.index,stat[m+'_mean'],yerr=stat[m+'_std'],capsize=5)
        ax.set(xlabel='Model',ylabel=m+' (%)',title=m+' — Mean and Sample Standard Deviation')
        ax.tick_params(axis='x',labelrotation=20)
        finish(fig,f'{m}_mean_sd.png')
    for seed in (42,43,44):
        o=ROOT/'seed42_outputs' if seed==42 else ROOT/f'seed{seed}/outputs'
        h=pd.read_csv(o/'tables/training_all.csv')
        for k in ('loss','accuracy'):
            fig,ax=plt.subplots(figsize=(9,5))
            scale=100 if k=='accuracy' else 1
            ax.plot(h.epoch,h[k]*scale,label='Training')
            ax.plot(h.epoch,h['val_'+k]*scale,label='Validation')
            ax.set(xlabel='Epoch',ylabel=k.title()+(' (%)' if scale==100 else ''),title=f'Seed {seed} — {k.title()}')
            ax.legend();finish(fig,f'seed{seed}_{k}.png')
    def cm(ax,y,p,title):
        counts=np.array([[np.sum((y==i)&(p==j)) for j in (0,1)] for i in (0,1)])
        ax.imshow(counts,cmap='Blues')
        for i in (0,1):
            for j in (0,1): ax.text(j,i,str(counts[i,j]),ha='center',va='center',color='white' if counts[i,j]>counts.max()/2 else 'black')
        ax.set(xticks=[0,1],yticks=[0,1],xticklabels=['Early blight','Healthy'],yticklabels=['Early blight','Healthy'],xlabel='Predicted',ylabel='Actual',title=title)
    v=pd.read_csv(T/'validation_predictions.csv')
    fig,axes=plt.subplots(2,3,figsize=(13,8))
    for ax,m in zip(axes.flat,['RF','SVM','GB','Ensemble','CNN']): cm(ax,v.True_label,v[m+'_prediction'],m)
    axes.flat[-1].axis('off');finish(fig,'validation_confusion_matrices.png')
    e=pd.read_csv(T/'independent_predictions.csv')
    fig,ax=plt.subplots(figsize=(6,5));cm(ax,e.True_label,e.Ensemble_prediction,'Seed 42 external ensemble');finish(fig,'external_ensemble_confusion_matrix.png')
    a=pd.read_csv(T/'ablation_study.csv')
    fig,ax=plt.subplots(figsize=(11,6));ax.barh(a.Variant,a.Accuracy);ax.invert_yaxis();ax.set(xlabel='Validation accuracy (%)',title='Seed 42: ten-epoch ablations');finish(fig,'ablation_accuracy.png')
    print('Redrawn 19 data-backed plots. Archived report PNGs are separate.')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--table',choices=['1','2','2a','3','4','S1','S2','S3'])
    p.add_argument('--figure',choices=['1','2','3','4','5','6','S1','S2','S3','S4','S5','S6'])
    p.add_argument('--verify-only',action='store_true')
    p.add_argument('--redraw',action='store_true')
    args=p.parse_args()
    raw,stat=verify_and_aggregate()
    tables=table_frames(raw,stat)
    for name,df in tables.items(): compare_report_values(name,df)
    print('PASS: all eight manuscript table values match the report reference CSVs.')
    if args.verify_only: return
    OUT.mkdir(exist_ok=True)
    raw.to_csv(OUT/'individual_seed_results.csv',index=False)
    stat.to_csv(OUT/'mean_standard_deviation.csv')
    if not args.figure:
        d=OUT/'tables';d.mkdir(exist_ok=True)
        for name,df in tables.items():
            selected=('Supplementary_Table_'+args.table if args.table and args.table.startswith('S') else 'Table_'+str(args.table))
            if not args.table or name==selected:
                df.to_csv(d/(name+'.csv'),index=False,float_format='%.3f')
                print('Regenerated',name)
    if not args.table:
        label=None
        if args.figure: label=('Supplementary Figure ' if args.figure.startswith('S') else 'Figure ')+args.figure
        restore_figures(label)
    if args.redraw: redraw(raw,stat)
    print('SUCCESS — outputs in',OUT)

if __name__=='__main__': main()
