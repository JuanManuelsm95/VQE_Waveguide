Use changes.pdf for the preview and changes.tex for Overleaf. Replace both density figures and captions together. The original manuscript PDF is unchanged. The original figure files are backed up in original/ in the working tree.

Run from repository root with the repository environment and archived sweeps present.

    g++ -O3 -shared -fPIC paper/vqe_grids/adjoint.cpp -o paper/vqe_grids/adjoint.so
    OPENBLAS_NUM_THREADS=1 .venv/bin/python paper/vqe_grids/run.py
    OPENBLAS_NUM_THREADS=1 .venv/bin/python paper/vqe_grids/check.py
    .venv/bin/python paper/vqe_grids/references.py
    .venv/bin/python paper/vqe_grids/x_refinement.py
    .venv/bin/python paper/make_density_scans.py
    .venv/bin/python paper/vqe_grids/report.py

Results are pinned to results/vqe_grids/26fc42bb3e00. The renderer verifies hashes and expects that exact study. Gradients are checked against the NumPy adjoint. Checkpoints include optimized angles. Runs with different floating-point implementations can follow different optimization trajectories.

In attempts.csv, f and ref are GHz, res is fractional, fidelity is squared overlap, and long means the 6000-iteration rerun. Run .venv/bin/python paper/vqe_grids/references.py after report.py to verify the O-mode references and regenerate references.csv. The fine-grid reference comes from paper/final_additions/grid.csv. In summary.csv, ref_GHz is the classical frequency for the same grid and median_GHz is the median VQE cutoff. Signed differences are in Hz. Blank entries mean no validated estimate is available. Seed schedules are paired across grids and densities. The tighter X scan markers use 7965045abfea, replacing the older plasma values in the notebook sweep. The O and X vacuum markers and classical lines use shared_density/131ecb26fe68. The separate repeat protocols are in changes.tex.
Run references.py before report.py to refresh fine_comparison.csv for the percentage grid plot. The fine cutoffs use sparse diagonalization for each density and mode.

The scan_bars.csv file records the original markers, repeat limits, classical grid shifts and plotted endpoints. See changes.tex for the interval construction.
