"""Strict objective-call caps for deterministic L-BFGS-B multistart studies."""
from dataclasses import dataclass
import numpy as np
from scipy.optimize import minimize


@dataclass
class BudgetedResult:
    x: np.ndarray
    fun: float
    nfev: int
    attempts: list


def budgeted_lbfgsb(cost, starts, *, max_evaluations, maxiter=1000):
    """Return the best finite point actually evaluated within a shared hard cap.

    Each remaining start receives an equal share of the remaining allowance;
    unused calls carry forward. Early convergence can leave budget unused.
    Finite-difference probes count too. A cap reached mid-gradient returns the
    best observed point, not an unevaluated optimizer proposal.
    """
    points=[np.asarray(x,dtype=float) for x in starts]
    if not points or points[0].ndim!=1 or not points[0].size or any(x.shape!=points[0].shape or not np.all(np.isfinite(x)) for x in points):
        raise ValueError('Starts must be finite vectors of the same nonzero dimension.')
    if (isinstance(max_evaluations,(bool,np.bool_)) or not isinstance(max_evaluations,(int,np.integer))
            or max_evaluations<len(points)):
        raise ValueError('Integer evaluation cap must allow at least one call per start.')
    if not isinstance(maxiter,(int,np.integer)) or maxiter<1:
        raise ValueError('maxiter must be a positive integer.')
    class Exhausted(Exception):
        pass
    total=0; best_value=np.inf; best_point=None; attempts=[]
    for index,point in enumerate(points):
        allowance=(max_evaluations-total)//(len(points)-index)
        used=0; local_best=np.inf
        def wrapped(x):
            nonlocal total,used,best_value,best_point,local_best
            if used>=allowance:
                raise Exhausted()
            used+=1; total+=1
            value=float(cost(x))
            if np.isfinite(value):
                local_best=min(local_best,value)
                if value<best_value:
                    best_value=value;best_point=np.array(x,copy=True)
            return value
        try:
            result=minimize(wrapped,point,method='L-BFGS-B',
                options={'maxiter':maxiter,'maxfun':max_evaluations+1,'ftol':1e-13,'gtol':1e-9})
            termination='converged' if result.success else 'optimizer_stopped'
        except Exhausted:
            termination='evaluation_cap'
        attempts.append(dict(start=index,allowance=allowance,nfev=used,
                             best_value=float(local_best),termination=termination))
    if best_point is None:
        raise RuntimeError('No finite objective value within the evaluation budget.')
    return BudgetedResult(best_point,float(best_value),total,attempts)
