"""Check sensitivity to atom ordering by comparing sorted vector entries."""
from pathlib import Path
import numpy as np
import pandas as pd
from rdkit import Chem
root=Path(__file__).resolve().parent
p=root/'data/processed'
df=pd.read_csv(p/'pcqm4mv2_benchmark_final.csv')
ids=df.set_index('dataset_index').pool_index.to_dict()
X=np.load(root/'data/representations/3d_smiles_benchmark.npz')['X']
rows=[]
for geo in ['smiles','dft']:
    for i,m in enumerate(Chem.SDMolSupplier(str(p/f'pcqm4mv2_{geo}_final.sdf'),sanitize=False,removeHs=False)):
        j=int(m.GetProp('dataset_index'))
        assert int(m.GetProp('pool_index'))==i
        if geo=='smiles' and j in ids:
            k=ids[j]
            z=np.array([a.GetAtomicNum() for a in m.GetAtoms()],float)
            pos=m.GetConformer().GetPositions()
            D=np.linalg.norm(pos[:,None]-pos[None,:],axis=2)
            M=np.outer(z,z)/(D+np.eye(len(z)))
            np.fill_diagonal(M,0.5*z**2.4)
            v=np.sort(M[np.triu_indices(len(z))].astype('f'))
            rows.append([k,float(np.max(abs(np.sort(X[k])[-len(v):]-v)))])
s=pd.DataFrame(rows,columns=['pool_index','max_sorted_error'])
assert len(s)==len(df)
s.to_csv(root/'sorted_check.csv',index=False)
print(s.max_sorted_error.describe())
