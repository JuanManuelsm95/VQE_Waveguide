import numpy as np
import pytest
from src import WaveguideModeVQA
from src.reduced_basis_waveguide import omode_operator, solve_reduced_omode


def test_sparse_operator_matches_core_for_nonuniform_density():
    profile=lambda x,y: 1e18*(1+x/.015+2*y/.010)
    s=WaveguideModeVQA(2,3,2,Ne_func=profile)
    assert np.allclose(omode_operator(2,3,Ne_func=profile).toarray(),s.M_dense)


def test_full_basis_reproduces_discrete_spectrum_and_normalized_fields():
    profile=lambda x,y: 1e18*(1+x/.015)
    result=solve_reduced_omode(2,2,basis_size=16,n_modes=5,Ne_func=profile)
    exact=np.linalg.eigvalsh(omode_operator(2,2,Ne_func=profile).toarray())[:5]
    assert np.allclose(result.eigenvalues,exact)
    assert np.max(result.relative_residuals)<1e-12
    assert np.allclose(result.states.T@result.states,np.eye(5))


def test_nested_bases_give_decreasing_ritz_upper_bounds():
    profile=lambda x,y: 9e18*np.exp(-.5*((x-.0075)/.00375)**2-.5*((y-.005)/.0025)**2)
    config=dict(nx=3,ny=3,Ne_func=profile)
    a=solve_reduced_omode(**config,basis_size=4)
    b=solve_reduced_omode(**config,basis_size=16)
    exact=np.linalg.eigvalsh(omode_operator(**config).toarray())[:3]
    assert np.all(a.eigenvalues>=b.eigenvalues-1e-7)
    assert np.all(b.eigenvalues>=exact-1e-7)


def test_vacuum_low_modes_are_exact_with_small_basis():
    result=solve_reduced_omode(3,2,basis_size=3)
    assert np.max(result.relative_residuals)<1e-12


def test_negative_density_rejected():
    with pytest.raises(ValueError,match='density'):
        omode_operator(2,2,plasma_density=-1)
