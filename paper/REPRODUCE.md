# Reproduce the numerical results

Run the commands from the source root. The reference run used arm64 macOS with Python 3.11.16, NumPy 1.26.4 and SciPy 1.17.1. All data are synthetic. The experiments require no data downloads. An equivalent environment can be created using mamba.

```sh
mamba create -y -n isolation-tree-replay -c conda-forge python=3.11.16 numpy=1.26.4 scipy=1.17.1
```

## Replay and check the reports

```sh
(
  set -eu
  mkdir -p output/replay
  export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
  export VECLIB_MAXIMUM_THREADS=1 BLIS_NUM_THREADS=1

  mamba run -n isolation-tree-replay python artifact/verify.py > output/replay/finite-and-pool.json
  mamba run -n isolation-tree-replay python artifact/independent/reproduce.py > output/replay/independent.json
  mamba run -n isolation-tree-replay python artifact/revision.py > output/replay/convergence-and-variance.json

  mamba run -n isolation-tree-replay python artifact/followup.py > output/replay/followup.json

  shasum -a 256 -c paper/REPORTS.sha256
)
```

The first two scripts replay the finite exact checks, the original mean and insertion simulations, and the original shared-pool covariances. The third generates the values in Tables S1 and S2, the two quadrature resolutions for the leading constants, the paired Poisson profile checks, and the uniform two-support simulation. The fourth checks the finite-bag projection with paired insertions and runs the nonuniform two-support simulation. The two original programs each impose a 120-second run limit. The program assertions test their respective designs.

The checksums record the output bytes from the reference environment. Floating-point last digits can differ across platforms or library builds. If a checksum differs, compare the estimates and standard errors with the supplement and verify that the script assertions passed.
