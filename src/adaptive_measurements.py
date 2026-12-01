"""Two-stage sampled allocation for ordinary-mode objectives.

Pilot counts choose production budgets. Only fresh production counts estimate
the objective, avoiding reuse of observations that chose their own sample size.
"""
from dataclasses import dataclass
import numpy as np
from .measurement_resources import allocate_measurement_shots


@dataclass
class AdaptiveShotResult:
    value: float
    estimated_standard_error: float
    labels: list
    pilot_shots: np.ndarray
    production_shots: np.ndarray
    pilot_variances: np.ndarray
    allocation_variances: np.ndarray

    @property
    def total_shots(self):
        return int(self.pilot_shots.sum()+self.production_shots.sum())


def _moments(counts, outcome):
    n = sum(counts.values())
    values = np.array([outcome(key) for key in counts], dtype=float)
    weights = np.array(list(counts.values()))
    mean = float(weights@values/n)
    variance = float(weights@((values-mean)**2)/(n-1))
    return mean, variance


def sample_adaptive_objective(solver, params, k=0, beta=0., *, total_shots=32768,
                              pilot_shots=64):
    """Sample an ordinary energy plus requested deflation/gauge penalties.

    Total budget includes pilots and production for EVERY group. Requires stored
    preparation circuits for requested lower-state overlaps, with no exact-state
    fallback. The reported SE is a production sample estimate, not a confidence
    bound. Allocation uses regularized pilot variances, never exact states.
    """
    if hasattr(solver, 'build_H'):
        raise ValueError('Adaptive measurement supports the ordinary operator only.')
    if not isinstance(k, (int,np.integer)) or k < 0 or not np.isfinite(beta):
        raise ValueError('Require nonnegative integer k and finite beta.')
    if isinstance(pilot_shots,(bool,np.bool_)) or not isinstance(pilot_shots,(int,np.integer)) or pilot_shots < 2:
        raise ValueError('pilot_shots must be an integer of at least two.')
    if isinstance(total_shots,(bool,np.bool_)) or not isinstance(total_shots,(int,np.integer)):
        raise ValueError('total_shots must be an integer.')
    if beta and len(solver.optimized_circuits) < k:
        raise ValueError('Adaptive overlaps require stored preparation circuits for all lower modes.')
    qc = solver.ansatz(params,k)
    circuits, outcomes, ranges, labels = [], [], [], []
    def add(circuit, outcome, width, label):
        circuit.measure_all()
        circuits.append(circuit); outcomes.append(outcome)
        ranges.append(width); labels.append(label)
    for i,spec in enumerate(solver._shot_meas_specs):
        circuit = qc.copy()
        if i >= 2:
            circuit = solver.apply_transform(circuit,'V' if i < 5 else 'W')
        for q in spec['h_qubits']:
            circuit.h(q)
        terms = spec['terms']
        add(circuit, lambda key,terms=terms: sum(coef*(-1 if (key&mask).bit_count()%2 else 1) for coef,mask in terms),
            2*sum(abs(coef) for coef,mask in terms if mask), f'kinetic_{i}')
    uniform_plasma = solver._constant_plasma_offset()
    if solver.plasma_enabled and uniform_plasma is None:
        potential = solver.plasma_potential_flat
        add(qc.copy(), lambda key: potential[key], float(np.ptp(potential)), 'plasma')
    if beta:
        for i in range(k):
            add(qc.compose(solver.optimized_circuits[i].inverse()),
                lambda key: beta*float(key==0),abs(beta),f'overlap_{i}')
        if solver._has_constant_null_mode():
            circuit = qc.copy(); circuit.h(range(solver.n))
            add(circuit,lambda key: beta*float(key==0),abs(beta),'gauge')
    groups = len(circuits)
    production_budget = total_shots-groups*pilot_shots
    if production_budget < 2*groups:
        raise ValueError(f'Total budget must cover {groups} groups with pilots plus at least two production shots each.')
    solver.sampler.role = 'objective_pilot'
    pilot = solver.sampler.run(circuits,shots=int(pilot_shots)).result()
    variances = np.array([_moments(r.data.meas.get_int_counts(),f)[1] for r,f in zip(pilot,outcomes)])
    # A rare outcome absent from the pilot should not starve a group. This is a
    # heuristic variance floor from a known range, not a statistical bound.
    regularized = variances+np.square(ranges)/(4*pilot_shots)
    production = allocate_measurement_shots(regularized,production_budget-groups)+1
    solver.sampler.role = 'objective_production'
    results = solver.sampler.run([(c,None,int(n)) for c,n in zip(circuits,production)]).result()
    moments = [_moments(r.data.meas.get_int_counts(),f) for r,f in zip(results,outcomes)]
    value = 2/solver.dx**2+2/solver.dy**2+sum(m[0] for m in moments)+(uniform_plasma or 0.)
    se = np.sqrt(sum(m[1]/n for m,n in zip(moments,production)))
    return AdaptiveShotResult(float(value),float(se),labels,
        np.full(groups,pilot_shots,dtype=int),production,variances,regularized)
