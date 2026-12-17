"""Sparse O-mode reference and vacuum-mode Galerkin compression at k_z=0.

Dirichlet E_z boundary conditions and the same cell-centred stencil as the
core solver. No target eigenvalues, neural network or circuit fitting are
needed to construct the basis. Projection residuals are measured in the full
discrete space; they are not continuum-error estimates.
"""
from dataclasses import dataclass
from typing import Callable, Optional
import numpy as np
from scipy import sparse


@dataclass
class ReducedModeResult:
    eigenvalues: np.ndarray
    states: np.ndarray
    relative_residuals: np.ndarray
    projected_operator: np.ndarray
    basis_indices: list


def omode_operator(nx: int, ny: int, *, Lx: float = .015, Ly: float = .010,
                   plasma_density: float = 0.,
                   Ne_func: Optional[Callable] = None):
    """Build a sparse SI-units operator without constructing quantum circuits."""
    if any(not isinstance(n, (int, np.integer)) or n < 1 for n in (nx, ny)):
        raise ValueError('nx and ny must be positive integer qubit counts.')
    if not all(np.isfinite(v) and v > 0 for v in (Lx, Ly)):
        raise ValueError('Waveguide lengths must be positive and finite.')
    Nx, Ny = 2**nx, 2**ny
    def lap(n, length):
        d = np.full(n, 2.); d[[0, -1]] = 3.
        return sparse.diags([-np.ones(n-1), d, -np.ones(n-1)], [-1, 0, 1], format='csr')/(length/n)**2
    x = (np.arange(Nx)+.5)*Lx/Nx
    y = (np.arange(Ny)+.5)*Ly/Ny
    density = (np.full((Ny, Nx), plasma_density) if Ne_func is None else
               np.array([[Ne_func(xi, yj) for xi in x] for yj in y]))
    if not np.all(np.isfinite(density)) or np.any(density < 0):
        raise ValueError('Electron density must be finite and nonnegative.')
    potential = (1.602176634e-19**2/(9.1093837015e-31*8.8541878128e-12*299792458.**2))*density.ravel()
    return (sparse.kron(sparse.eye(Ny), lap(Nx, Lx), format='csr')
            + sparse.kron(lap(Ny, Ly), sparse.eye(Nx), format='csr')
            + sparse.diags(potential, format='csr'))


def discrete_vacuum_basis(nx, ny, basis_size, *, Lx=.015, Ly=.010):
    """Normalized discrete Dirichlet modes, ordered without a target eigensolve."""
    Nx, Ny = 2**nx, 2**ny
    if not 1 <= basis_size <= Nx*Ny: raise ValueError('Invalid basis dimension.')
    def vacuum_energy(m, n):
        return (4/(Lx/Nx)**2*np.sin(m*np.pi/(2*Nx))**2
                + 4/(Ly/Ny)**2*np.sin(n*np.pi/(2*Ny))**2)
    indices = sorted(((m, n) for m in range(1, Nx+1) for n in range(1, Ny+1)),
                     key=lambda p: vacuum_energy(*p))[:basis_size]
    x=(np.arange(Nx)+.5)/Nx; y=(np.arange(Ny)+.5)/Ny
    Q=np.column_stack([np.outer(np.sin(n*np.pi*y), np.sin(m*np.pi*x)).ravel()
                       for m,n in indices])
    Q /= np.linalg.norm(Q, axis=0)
    return Q, indices


def solve_reduced_omode(nx: int, ny: int, *, basis_size: int = 16,
                        n_modes: int = 3, Lx: float = .015, Ly: float = .010,
                        plasma_density: float = 0., Ne_func: Optional[Callable] = None):
    """Rayleigh–Ritz solve in the lowest discrete vacuum sine modes.

    Returns normalized grid states as columns and full-space residuals.
    Increasing nested basis size lowers the Ritz eigenvalues toward the full
    discrete eigenvalues. A small projection residual does not bound grid error.
    """
    H = omode_operator(nx, ny, Lx=Lx, Ly=Ly,
                       plasma_density=plasma_density, Ne_func=Ne_func)
    Nx, Ny = 2**nx, 2**ny
    if not all(isinstance(n, (int, np.integer)) for n in (basis_size, n_modes)):
        raise ValueError('Basis size and mode count must be integers.')
    if not 1 <= n_modes <= basis_size <= Nx*Ny:
        raise ValueError('Require 1 <= n_modes <= basis_size <= grid dimension.')
    Q, indices = discrete_vacuum_basis(nx, ny, basis_size, Lx=Lx, Ly=Ly)
    reduced=Q.T@(H@Q)
    reduced=(reduced+reduced.T)/2
    values, vectors=np.linalg.eigh(reduced)
    values=values[:n_modes]; states=Q@vectors[:, :n_modes]
    residuals=np.linalg.norm(H@states-states*values, axis=0)/np.abs(values)
    return ReducedModeResult(values, states, residuals, reduced, indices)
