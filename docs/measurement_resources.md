# Ordinary-mode measurement budgets

`ordinary_measurement_budget(solver, state, total_shots=32768)` reports the ideal
sampling precision of one raw ordinary-mode energy estimate. The supplied state
must be normalized. It can be a circuit state or an explicitly identified
classical diagnostic state; construction requests no target eigenpairs.

```python
from qiskit.quantum_info import Statevector
from src import WaveguideModeVQA, ordinary_measurement_budget

solver = WaveguideModeVQA(2, 2, 1)
state = Statevector(solver.ansatz([0.2, 0.6, -0.7, 1.2])).data
report = ordinary_measurement_budget(solver, state, total_shots=32768)
print(report.uniform_standard_error, report.allocated_standard_error)
print(report.labels, report.allocated_shots)
```

For independent group samples, the energy variance is `sum(v_i/n_i)`.
`v_i` is the variance of the complete observable in group `i`, preserving
covariance between Pauli terms measured together. The known kinetic bias has no
variance. An enabled plasma potential adds the current sampler's ninth group;
a constant potential has exactly zero variance. All existing groups retain at
least one allocated shot, including deterministic groups.

The report contains group means, single-shot variances, raw energy, equal and
variance-informed integer allocations, both predicted standard errors, and the
continuous-allocation lower bound `sum(sqrt(v_i))/sqrt(total_shots)`. Energy and
standard error use m^-2; single-shot variance uses m^-4. Remainder shots in the
equal baseline go to the first groups. The allocator conserves the requested
budget and falls back to the equal baseline if integer rounding worsens it.
It does not claim exact integer optimality.

These are exact-statevector resource diagnostics. The existing optimizer and
sampler still use equal shots per circuit. Pilot shots needed to estimate
variances on hardware are not included. Neither are deflation/gauge circuits,
optimizer iterations, hardware noise, state preparation, or shift synthesis.
The diagnostic explicitly rejects X-mode tensor solvers; their inherited
ordinary measurement groups do not implement the tensor operator.

The continuing experiment is
[`notebook 19`](../notebooks/19_formulation_comparison_and_progress.ipynb), with
all outputs embedded. It compares grid sizes and checks predictions against
4000 independent multinomial estimates drawn from the actual basis-change
probabilities. On the 16×16 vacuum grid, 32768 total shots give predicted
standard errors of 11701.9 m^-2 for equal allocation and 9440.5 m^-2 for
variance-informed allocation. This is a supplied-state result, not an optimizer
benchmark or a hardware advantage claim.

Run the focused tests with:

```bash
./.venv/bin/python -m pytest tests/test_measurement_resources.py
```

A separate [pilot-based sampled policy](adaptive_measurements.md) is now available
as an opt-in backend. The exact-statevector diagnostic above remains unchanged.
