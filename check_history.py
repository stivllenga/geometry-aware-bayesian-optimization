"""Compare the four CX3 archives with any Git snapshot by content, then by arrays."""
from pathlib import Path
import subprocess, sys, hashlib, io
import numpy as np
repo=sys.argv[1]
ref=sys.argv[2] if len(sys.argv)>2 else 'f4416591'
def git(*args):
    return subprocess.check_output(['git','-C',repo,*args])
commit=git('rev-parse','--verify',ref+'^{commit}').decode().strip()
print('Historical commit',commit)
tree={}
for entry in git('ls-tree','-rz',commit).split(b'\0'):
    if entry:
        metadata,path=entry.split(b'\t',1)
        tree[path.decode()]=metadata.split()[2].decode()
files=sorted((Path(__file__).resolve().parent/'data/representations').glob('*_benchmark.npz'))
if len(files)!=4:raise RuntimeError('Expected four CX3 matrices')
unresolved=[]
for f in files:
    blob=f.read_bytes()
    oid=hashlib.sha1(b'blob '+str(len(blob)).encode()+b'\0'+blob).hexdigest()
    matches=[k for k,v in tree.items() if v==oid]
    if matches and git('cat-file','blob',oid)==blob:
        print(f.name,'BYTE IDENTICAL',matches)
        continue
    names=[k for k in tree if Path(k).name==f.name]
    if len(names)==1:
        old=git('cat-file','blob',tree[names[0]])
        if old.startswith(b'PK'):
            with np.load(io.BytesIO(old),allow_pickle=False) as a,np.load(f,allow_pickle=False) as b:
                print(f.name,'Different archive bytes. Equal arrays:',{k:k in a and k in b and a[k].dtype==b[k].dtype and np.array_equal(a[k],b[k]) for k in set(a.files)|set(b.files)})
        else:print(f.name,'Historical object is not a ZIP archive. Check for LFS.')
    unresolved.append(f.name)
if unresolved:sys.exit('Byte identity unconfirmed for '+', '.join(unresolved))
