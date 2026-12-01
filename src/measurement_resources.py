"""Statevector reference for raw ordinary-mode energy measurement resources.

Uses the actual independent H_ops measurement groups, retaining covariance within
one group. It needs a supplied normalized state, never a target eigenpair. Exact
variances are simulation diagnostics, not a free hardware allocation oracle.
Gauge/deflation measurements, optimizer calls, gate noise and circuit synthesis
are outside this raw-energy report. No sampler settings are changed.
"""
from dataclasses import dataclass
import numpy as np
from qiskit.quantum_info import Statevector


@dataclass
class MeasurementBudget:
    labels: list
    means: np.ndarray
    single_shot_variances: np.ndarray
    energy: float
    uniform_shots: np.ndarray
    allocated_shots: np.ndarray
    uniform_standard_error: float
    allocated_standard_error: float
    continuous_lower_bound: float

    @property
    def total_shots(self):
        return int(self.uniform_shots.sum())


def allocate_measurement_shots(variances, total_shots):
    """Near-optimal integer allocation with at least one shot per group.

    Start from the constrained continuous allocation n_i proportional to sigma_i,
    round down and assign the remaining shots by marginal variance reduction.
    Return the equal-allocation baseline if rounding made the candidate worse.
    Zero-variance groups retain one shot (matching the existing group inventory).
    """
    v = np.asarray(variances, dtype=float)
    if v.ndim != 1 or not len(v) or not np.all(np.isfinite(v)) or np.any(v < 0):
        raise ValueError('Variances must be a nonempty finite nonnegative vector.')
    if isinstance(total_shots, (bool, np.bool_)) or not isinstance(total_shots, (int, np.integer)) or total_shots < len(v):
        raise ValueError('Total shots must be an integer with at least one per group.')
    uniform = np.full(len(v), total_shots//len(v), dtype=np.int64)
    uniform[:total_shots % len(v)] += 1
    if not np.any(v):
        return uniform
    # Scale before square roots to avoid overflow in sums for large coefficients.
    weights = np.sqrt(v/v.max())
    fixed = weights == 0
    continuous = np.ones(len(v))
    while True:
        free = ~fixed
        continuous[free] = (total_shots-int(fixed.sum()))*weights[free]/weights[free].sum()
        newly_fixed = free & (continuous < 1)
        if not np.any(newly_fixed):
            break
        fixed |= newly_fixed
        continuous[fixed] = 1
    counts = np.maximum(1, np.floor(continuous).astype(np.int64))
    while counts.sum() < total_shots:
        benefit = (v/v.max())/counts/(counts+1)
        counts[np.argmax(benefit)] += 1
    # A floating-point roundoff at an integer boundary can add one extra shot.
    while counts.sum() > total_shots:
        eligible = counts > 1
        loss = np.full(len(v), np.inf)
        loss[eligible] = (v[eligible]/v.max())/counts[eligible]/(counts[eligible]-1)
        counts[np.argmin(loss)] -= 1
    if np.sum(v/counts) > np.sum(v/uniform):
        return uniform
    return counts


def ordinary_measurement_budget(solver, state, *, total_shots=32768):
    """Predict standard error for one raw energy estimate of a supplied state.

    Dimensions/units follow WaveguideModeVQA: energy and standard error in m^-2,
    single-shot variances in m^-4. Each H_ops group is independently sampled;
    plasma, when enabled, adds one position-basis group. The deterministic bias
    contributes no variance. This reports the existing ordinary kinetic/plasma
    measurement scheme, not X-mode tensor or augmented Maxwell measurements.
    """
    if hasattr(solver, 'build_H'):
        raise ValueError('This diagnostic supports the ordinary-mode operator only.')
    psi = np.asarray(state, dtype=complex)
    if psi.shape != (2**solver.n,) or not np.all(np.isfinite(psi)):
        raise ValueError('State must be a finite vector matching the solver dimension.')
    if not np.isclose(np.vdot(psi, psi).real, 1., rtol=0, atol=1e-10):
        raise ValueError('State must be normalized.')
    transformed = [psi, Statevector(psi).evolve(solver.V_dense).data,
                   Statevector(psi).evolve(solver.W_dense).data]
    means, variances, labels = [], [], []
    for i, op in enumerate(solver.H_ops):
        p = transformed[0 if i < 2 else 1 if i < 5 else 2]
        applied = op.to_matrix(sparse=True)@p
        mean = float(np.vdot(p, applied).real)
        centered = applied-mean*p
        means.append(mean)
        variances.append(float(np.vdot(centered, centered).real))
        labels.append(f'kinetic_{i}')
    uniform_plasma = solver._constant_plasma_offset()
    if solver.plasma_enabled and uniform_plasma is None:
        potential = solver.plasma_potential_flat
        mean = float(np.dot(abs(psi)**2, potential))
        variance = float(np.dot(abs(psi)**2, (potential-mean)**2))
        if np.all(potential == potential[0]):
            mean, variance = float(potential[0]), 0.
        means.append(mean); variances.append(variance); labels.append('plasma')
    means, variances = np.array(means), np.array(variances)
    allocated = allocate_measurement_shots(variances, total_shots)
    uniform = np.full(len(means), total_shots//len(means), dtype=np.int64)
    uniform[:total_shots % len(means)] += 1
    bias = 2/solver.dx**2+2/solver.dy**2+(uniform_plasma or 0.)
    return MeasurementBudget(labels, means, variances, float(bias+means.sum()),
        uniform, allocated, float(np.sqrt(np.sum(variances/uniform))),
        float(np.sqrt(np.sum(variances/allocated))),
        float(np.sqrt(variances).sum()/np.sqrt(total_shots)))
