"""Verify the pool using historical failure masks. All row indices are zero-based."""
from pathlib import Path
import pandas as pd
import numpy as np
import json
from rdkit import Chem
base=Path(__file__).resolve().parent
p=base/'data/processed'
r=base/'data/representations'
a,b,c,d=[pd.read_csv(p/f'pcqm4mv2_{name}.csv') for name in ('pool_10000','pool_filtered','pool_final','benchmark_final')]
assert len(a)==10000 and a.dataset_index.is_unique
assert np.array_equal(a.sdf_position,np.sort(np.random.default_rng(2026).choice(3378606,10000,replace=False)))
report=a.copy()
report['stage']='retained'
report['evidence']=''
def drop(i,stage,reason):
    assert report.loc[i,'stage']=='retained'
    report.loc[i,['stage','evidence']]=[stage,reason]
def check(x):
    keep=report[report.stage=='retained']
    assert np.array_equal(x.pool_index,np.arange(len(x)))
    assert np.array_equal(x.original_pool_index,keep.pool_index)
    for k in ('dataset_index','smiles','sdf_position','idx'):
        assert np.array_equal(x[k],keep[k]), k
    np.testing.assert_allclose(x.homolumogap,keep.homolumogap,atol=1e-10,rtol=0)
for i,s in enumerate(a.smiles):
    other={at.GetSymbol() for at in Chem.MolFromSmiles(s).GetAtoms()}-set('H C N O F S Cl P Br Si B'.split())
    if other: drop(i,'element screen','Outside original descriptor list: '+','.join(sorted(other))+' (reconstructed rule)')
check(b)
def load(name,meta):
    data=np.load(r/(name+'.npz'))
    assert np.array_equal(data['ids'],meta.pool_index)
    if name.endswith('_benchmark'): assert np.array_equal(data['dataset_ids'],meta.dataset_index)
    X=data['X']
    assert X.shape==(len(meta),1431)
    return X
bad=~np.isfinite(load('3d_smiles',b)).all(1)
for i in b.original_pool_index[bad]: drop(i,'SMILES geometry','Nonfinite historical 3D SMILES vector')
check(c)
assert np.array_equal(c.pre_geometry_pool_index,b.pool_index[~bad])
for geo in ('dft','smiles'):
    failures=json.loads((r/'4d_checkpoints'/geo/'failures.json').read_text())
    for j,msg in failures.items(): drop(c.original_pool_index[int(j)],'GFN2-xTB '+geo,msg.replace('\n',' '))
check(d)
for k in ('pre_geometry_pool_index','pre_xtb_pool_index'):
    x=b if k.startswith('pre_geo') else c
    assert np.array_equal(x.pool_index[x.dataset_index.isin(d.dataset_index)],d[k])
for geo in ('smiles','dft'):
    X=load('3d_'+geo,b)[~bad]
    assert np.array_equal(X,load('3d_'+geo+'_final',c))
    assert np.array_equal(X[d.pre_xtb_pool_index],load('3d_'+geo+'_benchmark',d))
    assert np.isfinite(load('4d_'+geo+'_benchmark',d)).all()
for meta,name in [(b,'filtered'),(c,'geometry'),(d,'benchmark')]:
    report[name+'_index']=report.dataset_index.map(meta.set_index('dataset_index').pool_index).astype('Int64')
report["diagnostic_replay"]=""
mask=report.stage=="SMILES geometry"
report.loc[mask,"diagnostic_replay"]="RDKit 2026.09.3: embedding failed after retry"
report.loc[report.filtered_index.eq(1435),"diagnostic_replay"]="RDKit 2026.09.3: UFF angle-bending parameter error"
report['heavy_atoms']=[Chem.MolFromSmiles(s).GetNumHeavyAtoms() for s in a.smiles]
report.to_csv(base/'alignment.csv',index=False)
report[report.stage!='retained'].to_csv(base/'exclusions.csv',index=False)
print(report.groupby('stage').agg({'homolumogap':['size','mean','median','min','max'],'heavy_atoms':'mean'}).to_string())
print(report.groupby(report.stage=='retained').homolumogap.agg(['size','mean','median']))
print(report.nsmallest(500,'homolumogap').stage.value_counts())
# Export independent aligned arrays for comparison without overwriting historical inputs.
out=base/'reconstructed'
out.mkdir(exist_ok=True)
for geo in ('smiles','dft'):
    X=load('3d_'+geo,b)[d.pre_geometry_pool_index]
    np.savez_compressed(out/f'3d_{geo}_benchmark.npz',X=X,ids=d.pool_index.to_numpy(),dataset_ids=d.dataset_index.to_numpy())
    # Optional output from merge_4d_chunks.py, before the final two exclusions
    src=base/'regenerated_4d'/f'4d_{geo}.npz'
    if src.exists():
        data=np.load(src)
        assert np.array_equal(data['ids'],c.pool_index)
        X=data['X'][d.pre_xtb_pool_index]
        assert np.isfinite(X).all() and X.shape==(len(d),1431)
        np.savez_compressed(out/f'4d_{geo}_benchmark.npz',X=X,ids=d.pool_index.to_numpy(),dataset_ids=d.dataset_index.to_numpy())
        print(geo,'maximum 4D absolute difference',np.max(abs(X-load('4d_'+geo+'_benchmark',d))))
