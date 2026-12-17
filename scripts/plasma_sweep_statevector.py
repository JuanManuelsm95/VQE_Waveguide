"""Exact dense statevector acceleration for the density figures in notebook 22.

Same Ry/CX ansatz and physical operators as the core solvers. Analytic adjoint
statevector derivatives accelerate ideal simulations; this is not a quantum
measurement-cost or speedup claim. No target eigenvector initializes the circuit.
The inherited X solver still uses classical lower modes for deflation.
"""
import numpy as np
from scipy.optimize import minimize
from src.coldplasma_vqe_waveguide import WaveguideModeVQA
from src.xmode_tensor_vqe_waveguide import XModeTensorVQA
from src.pinn_warmstart_vqe import ansatz_statevector, _apply_ry, _cx_perm


def energy_gradient(params, matrix, n, layers):
    params=np.asarray(params)
    state=np.zeros(2**n); state[0]=1.
    states=[]
    permutations=[np.asarray(_cx_perm(n,q,q+1)) for q in range(n-1)]
    for layer in range(layers):
        for q in range(n):
            state=_apply_ry(state,n,q,params[layer*n+q])
            states.append(state)
        for perm in permutations: state=state[perm]
    adjoint=matrix@state
    energy=float(state@adjoint)
    gradient=np.zeros_like(params)
    for layer in reversed(range(layers)):
        for perm in reversed(permutations): adjoint=adjoint[perm]
        for q in reversed(range(n)):
            idx=layer*n+q
            v=states[idx].reshape(2**(n-1-q),2,2**q)
            derivative=np.empty_like(v)
            derivative[:,0,:]=-.5*v[:,1,:]
            derivative[:,1,:]=.5*v[:,0,:]
            gradient[idx]=2*np.dot(adjoint,derivative.ravel())
            adjoint=_apply_ry(adjoint,n,q,-params[idx])
    return energy,gradient


class _AdjointLBFGSB:
    """SciPy callable method, compatible with the parent's method-name checks."""
    def __init__(self,matrix,n,layers):
        self.matrix,self.n,self.layers=matrix,n,layers
    def upper(self): return 'L-BFGS-B'
    def __call__(self,fun,x0,args=(),callback=None,**kwargs):
        options={key:kwargs[key] for key in ['maxiter','ftol','gtol'] if key in kwargs}
        return minimize(energy_gradient,x0,args=(self.matrix,self.n,self.layers),
            method='L-BFGS-B',jac=True,callback=callback,options=options)


class DenseOrdinarySweepVQA(WaveguideModeVQA):
    def _cost_function_statevector(self,params,k,beta):
        state=ansatz_statevector(params,self.n,self._effective_layers(k),self.ansatz_type)
        value=float(np.vdot(state,self.M_dense@state).real)
        if beta:
            value+=beta*sum(abs(np.vdot(v,state))**2 for v in self.optimized_states[:k])
            if self._has_constant_null_mode(): value+=beta*abs(state.sum())**2/state.size
        return float(value)

    def optimize_mode(self,k,method=None,**kwargs):
        if self.ansatz_type!='HEA' or self.simulation!='statevector':
            raise ValueError('Density acceleration supports noiseless HEA only.')
        if method not in (None,'L-BFGS-B'):
            return super().optimize_mode(k,method=method,**kwargs)
        beta=self.deflation_penalty()
        matrix=self.M_dense.copy()
        for v in self.optimized_states[:k]:
            matrix+=beta*np.outer(v,v.conj()).real
        if self._has_constant_null_mode(): matrix+=beta*np.ones_like(matrix)/len(matrix)
        adapter=_AdjointLBFGSB(matrix/(beta/2),self.n,self._effective_layers(k))
        return super().optimize_mode(k,method=adapter,**kwargs)


class AdjointXSweepVQA(XModeTensorVQA):
    def _vqe_lambda(self,omega,k,x0=None,n_restarts=1,maxiter=300,beta=None,
                    rng=None,max_evaluations=None):
        if self.ansatz_type!='HEA' or self.simulation!='statevector':
            raise ValueError('Density acceleration supports noiseless HEA only.')
        if max_evaluations is not None:
            raise ValueError('Use iteration budgets for the analytic-gradient density sweep.')
        rng=np.random.default_rng() if rng is None else rng
        H=self.build_H(omega)
        raw=self.realify(H)
        if beta is None: beta=2*float(np.max(np.sum(abs(raw),axis=1)))
        objective=raw.copy()
        for p in self._penalty_states(H,k): objective+=beta*np.outer(p,p)
        objective/=beta
        best=None; nfev=0
        for attempt in range(n_restarts):
            start=x0 if attempt==0 and x0 is not None else rng.uniform(-np.pi,np.pi,self._vqe_parameter_count(k))
            result=minimize(energy_gradient,start,args=(objective,self.n_vqe,self._effective_layers(k)),
                method='L-BFGS-B',jac=True,options=dict(maxiter=maxiter,ftol=1e-13,gtol=1e-9))
            nfev+=result.nfev
            if best is None or result.fun<best.fun: best=result
        if best is None or not np.isfinite(best.fun): raise RuntimeError('No finite frozen VQE result')
        state=self._vqe_state(best.x,k)
        self.last_frozen_vqe_diagnostics=dict(nfev=nfev,n_params=len(best.x),n_qubits=self.n_vqe,
            penalized_objective=float(best.fun*beta),gradient='exact statevector adjoint')
        return float(state@raw@state),best.x,state
