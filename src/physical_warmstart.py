"""Physical-input supervised warm starts and explicit artifact provenance.

Training uses supplied circuit labels; prediction never requests target spectra.
Models are per grid/depth/mode, with circular angle targets. This is a baseline,
not a claim that angle regression resolves circuit redundancies.
"""
import hashlib,json,platform,subprocess
from pathlib import Path
import numpy as np
import joblib,sklearn
from scipy.ndimage import map_coordinates
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler

SCHEMA='physical_samples_v1'


def physical_features(solver,k=0):
    density=solver.plasma_potential_flat.reshape(2**solver.ny,2**solver.nx)*solver.c**2*solver.me*solver.eps0/solver.qe**2
    yy,xx=np.meshgrid(np.linspace(0,density.shape[0]-1,5),np.linspace(0,density.shape[1]-1,5),indexing='ij')
    samples=map_coordinates(density,[yy.ravel(),xx.ravel()],order=1,mode='nearest')
    return np.r_[solver.nx,solver.ny,solver._effective_layers(k),float(solver.mode_type=='TE'),k,
                 np.log10(solver.Lx),np.log10(solver.Ly),np.log10(1+samples)]


def coarse_feature(solver,k=0):
    """Explicit smaller-grid eigenvalue feature; never use the target grid."""
    from scipy import sparse
    nx=min(2,solver.nx-1);ny=min(2,solver.ny-1);Nx,Ny=2**nx,2**ny
    def lap(n,length):
        d=np.full(n,2.);d[[0,-1]]=3. if solver.mode_type=='TM' else 1.
        return sparse.diags([-np.ones(n-1),d,-np.ones(n-1)],[-1,0,1])/(length/n)**2
    density=np.array([solver.Ne_func((i+.5)*solver.Lx/Nx,(j+.5)*solver.Ly/Ny) for j in range(Ny) for i in range(Nx)])
    potential=density*solver.qe**2/(solver.me*solver.eps0*solver.c**2)
    H=sparse.kron(sparse.eye(Ny),lap(Nx,solver.Lx))+sparse.kron(lap(Ny,solver.Ly),sparse.eye(Nx))+sparse.diags(potential)
    values=np.linalg.eigvalsh(H.toarray())
    if solver._has_constant_null_mode():values=values[1:]
    if not 0<=k<len(values):raise ValueError('Requested mode does not fit the smaller feature grid.')
    return float(values[k]),Nx*Ny


def _key(s,k):
    return f'{s.nx}:{s.ny}:{s._effective_layers(k)}:{s.mode_type}:{k}'


class PhysicalWarmStartPredictor:
    def __init__(self,neighbors=3,coarse_features=False):
        if not isinstance(neighbors,int) or neighbors<1:raise ValueError('neighbors must be positive.')
        self.neighbors=neighbors;self.models={};self.metadata={};self.coarse_features=coarse_features;self.coarse_feature_calls=0

    def _features(self,solver,k):
        f=physical_features(solver,k)
        if self.coarse_features:
            value,dimension=coarse_feature(solver,k);self.coarse_feature_calls+=1
            self.last_coarse_dimension=dimension
            f=np.r_[f,np.log10(value)]
        return f

    def fit(self,solvers,parameters,groups,*,k=0,holdout_groups=()):
        if not len(solvers)==len(parameters)==len(groups) or not solvers:raise ValueError('Provide equally sized nonempty training records.')
        records=[];train={};held=set(holdout_groups)
        if not held.issubset(set(groups)):raise ValueError('Unknown holdout groups.')
        train_features=set();test_features=set()
        for s,p,group in zip(solvers,parameters,groups):
            f=self._features(s,k);p=np.asarray(p,float)
            if p.shape!=(s.n*s._effective_layers(k),) or not np.all(np.isfinite(p)):raise ValueError('Invalid parameter label.')
            if not isinstance(group,str) or not group:raise ValueError('Provide explicit physical-family group names.')
            key=_key(s,k);token=(key,tuple(f))
            (test_features if group in held else train_features).add(token)
            records.append(dict(key=key,features=f.tolist(),params=p.tolist(),group=group))
            if group not in held:train.setdefault(key,[]).append((f,p))
        if train_features & test_features:raise ValueError('Identical physical configurations cross the holdout boundary.')
        if not train:raise ValueError('No training groups remain.')
        self.models={}
        for key,rows in train.items():
            X=np.array([r[0] for r in rows]);Y=np.array([r[1] for r in rows]);scaler=StandardScaler().fit(X)
            model=KNeighborsRegressor(n_neighbors=min(self.neighbors,len(X)),weights='distance')
            model.fit(scaler.transform(X),np.c_[np.sin(Y),np.cos(Y)])
            self.models[key]=(scaler,model,Y.shape[1])
        root=Path(__file__).resolve().parents[1]
        rev=subprocess.run(['git','rev-parse','HEAD'],cwd=root,capture_output=True,text=True)
        self.metadata=dict(schema=SCHEMA,coarse_features=bool(self.coarse_features),training_groups=sorted(set(groups)-held),holdout_groups=sorted(held),
            record_sha256=hashlib.sha256(json.dumps(records,sort_keys=True,allow_nan=False).encode()).hexdigest(),
            source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            source_hashes={name:hashlib.sha256((root/'src'/name).read_bytes()).hexdigest() for name in ['physical_warmstart.py','coldplasma_vqe_waveguide.py']},git_revision=rev.stdout.strip() if rev.returncode==0 else None,
            python=platform.python_version(),numpy=np.__version__,sklearn=sklearn.__version__,neighbors=self.neighbors,
            conditioning='physical samples plus explicitly costed smaller-grid eigenvalue' if self.coarse_features else 'geometry and 5x5 sampled density only',labels='supervised circuit parameters')
        return self

    def predict_for_solver(self,solver,k=0,noise_std=0.,rng=None):
        entry=self.models.get(_key(solver,k))
        if entry is None:return None
        scaler,model,n=entry
        out=model.predict(scaler.transform(self._features(solver,k)[None,:]))[0]
        p=np.arctan2(out[:n],out[n:])
        return p+(rng or np.random.default_rng()).normal(0,noise_std,n)

    def save(self,path):
        path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
        joblib.dump(dict(metadata=self.metadata,models=self.models),path)
        path.with_suffix(path.suffix+'.json').write_text(json.dumps(self.metadata,indent=2)+'\n')

    @classmethod
    def load(cls,path):
        data=joblib.load(path)
        if data['metadata'].get('schema')!=SCHEMA:raise ValueError('Unsupported physical-feature schema; retrain explicitly.')
        obj=cls(data['metadata']['neighbors'],coarse_features=data['metadata'].get('coarse_features',False));obj.metadata=data['metadata'];obj.models=data['models'];return obj


class BasinCanonicalizer:
    """Choose an observed circular medoid per complete feature row.

    Does not average incompatible parameter basins or assert state equivalence.
    density_col is retained for the legacy call signature; grouping uses ALL
    features so distinct physical configurations cannot be merged by density.
    """
    def __init__(self,density_col=5):self.density_col=density_col
    def fit(self,X,Y):
        X=np.asarray(X,float);Y=np.asarray(Y,float)
        if X.ndim!=2 or Y.ndim!=2 or len(X)!=len(Y) or not len(X) or not np.all(np.isfinite(X)) or not np.all(np.isfinite(Y)):raise ValueError('Invalid canonicalization dataset.')
        self.targets={}
        for token in dict.fromkeys(map(tuple,np.round(X,9))):
            rows=Y[np.all(np.round(X,9)==token,axis=1)]
            distance=np.sum(1-np.cos(rows[:,None,:]-rows[None,:,:]),axis=2)
            self.targets[token]=rows[np.argmin(distance.sum(axis=1))].copy()
        return self
    def transform_dataset(self,X,Y):
        return np.array([self.targets[tuple(np.round(x,9))] for x in X])
