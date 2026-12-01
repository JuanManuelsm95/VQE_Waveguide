# Pilot-based adaptive shot allocation

The ordinary solver now has an opt-in sampled allocation policy:

```python
from src import WaveguideModeVQA

solver = WaveguideModeVQA(2, 2, 2, simulation='shots', seed=7)
solver.set_shot_allocation('adaptive', total_shots=32768, pilot_shots=64)
# optimize_mode uses this policy for each shot objective evaluation.
# After a cost_function call, inspect solver.last_adaptive_measurement.
# Restore the original shots-per-circuit policy:
# solver.set_shot_allocation('equal')
```

`sample_adaptive_objective(solver, params, k=0, beta=0, ...)` is also available
as a direct sampling API, regardless of the solver's simulation switch. It
returns `AdaptiveShotResult` with the value, production estimated standard
error, group labels, pilot and production shot counts, raw pilot variances,
and regularized allocation variances. `total_shots` includes both stages.

Each evaluation obtains pilot counts for every group and estimates the sample
variance of the complete measured observable. Allocation adds a heuristic
`range^2/(4*pilot_shots)` term to protect against outcomes missed by short
pilots. This is a regularizer, not a confidence bound. Remaining shots are
allocated by the existing variance-informed helper with at least two production
shots per group. Production uses per-publication shot counts in a second
sampler job.

Only independent production outcomes enter the objective estimate. Pilot data
choose sample counts and are not pooled into those means. The reported standard
error uses production sample variances; it is not a rigorous confidence bound
and can miss rare outcomes. No statevector or eigensolve supplies allocation
variances. The ideal `StatevectorSampler` internally simulates its circuits,
as it does in the existing equal-shot backend.

The total budget covers all requested kinetic, plasma, gauge and lower-mode
penalty groups in that objective evaluation. Missing lower-state preparation
circuits raise an error instead of using exact overlaps. The minimum budget is
`number_of_groups * (pilot_shots + 2)`, checked before sampling. X-mode is
unsupported. The policy has no effect on statevector objectives.

An optimizer makes many evaluations, and raw final energy validation is another
evaluation. Independent final overlap-validation circuits retain `self.shots`
and are outside the per-objective budget. This API does not yet accumulate an
entire optimization's resource count. Two sampler jobs also introduce overhead;
shot-count comparisons do not establish runtime improvement.

Notebook 19 section 5 compares actual sampler outputs at equal paid cost:
8192 shots for equal allocation versus 256 pilots plus 7936 production shots.
In 160 repetitions per method, empirical standard-error ratios (adaptive/equal)
were 0.980 on the 4×4 grid and 0.893 on the 8×8 grid. The 4×4 difference is too
small to establish a win with this experiment; the 8×8 result is encouraging
but preliminary. These are fixed-circuit measurements, not optimizer-success
or hardware benchmarks. Pilot overhead can make adaptation worse.
