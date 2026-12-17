"""
Quantum VQE Waveguide Solver
─────────────────────────────
Variational Quantum Eigensolver for vacuum and cold-plasma-filled
rectangular waveguide modes.
"""

from .coldplasma_vqe_waveguide import WaveguideModeVQA
from .xmode_tensor_vqe_waveguide import XModeTensorVQA
from .budgeted_optimization import BudgetedResult, budgeted_lbfgsb
from .ml_warmstart_vqe import (
    WarmStartCollector,
    WarmStartPredictor,
    WarmStartVQA,
    benchmark_warmstart,
    plot_warmstart_quality,
)
from .pinn_warmstart_vqe import (
    PINNWarmStartPredictor,
    ansatz_statevector,
)
from .global_pinn_warmstart import GlobalPINNPredictor

from .reduced_basis_waveguide import solve_reduced_omode, omode_operator, ReducedModeResult

from .physical_warmstart import PhysicalWarmStartPredictor, physical_features

__all__ = [
    "PhysicalWarmStartPredictor",
    "physical_features",
    "BudgetedResult",
    "budgeted_lbfgsb",
    "solve_reduced_omode",
    "omode_operator",
    "ReducedModeResult",
    "WaveguideModeVQA",
    "XModeTensorVQA",
    "WarmStartCollector",
    "WarmStartPredictor",
    "WarmStartVQA",
    "benchmark_warmstart",
    "plot_warmstart_quality",
    "PINNWarmStartPredictor",
    "GlobalPINNPredictor",
    "ansatz_statevector",
]
