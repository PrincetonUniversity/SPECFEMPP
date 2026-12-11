# Wave propagation through homogeneous medium with no interfaces

This example reproduces the results from Fig 9 of [Tromp et al. 2005](https://doi.org/10.1111/j.1365-246X.2004.02453.x). For a step-by-step guide on this example, please refer to the [documentation](https://specfem2d-kokkos.readthedocs.io/en/latest/sections/cookbooks/kernels/dim2/tromp-2005/index.html).

## Reference kernels

- `Reference_Kernels/Kernels.png`: the kernels this benchmark produces. SPECFEM++
  uses one formulation in 2D and 3D, with `n` the number of dimensions:
  `kappa = lambda + 2 mu / n`, a deviator with `1/n` in `K_mu`, and the factor
  `2 (n - 1) / n` in `K_alpha` and `K_beta`. In this 2D benchmark that is
  `kappa = lambda + mu`, `1/2` and `1`.
- `Reference_Kernels/Kernels_OLD_FORMULATION.png`: the same simulation with the
  old constants, `lambda + mu` together with the 3D values `1/3` and `4/3`. This
  mix changes `K_mu`, `K_alpha` and `K_rho'` and is **not** what SPECFEM++
  computes; the image is kept because it is the closest match to the published
  figure. No second simulation is needed: in this homogeneous model the old
  kernels are a recombination of the computed ones (`old_formulation` in
  `plot.py`).

The workflow writes both figures to `OUTPUT_FILES/figures`.

Both figures use the layout and the colour bar of the paper's Fig. 9.

The source is a horizontal point force with the first derivative of a Gaussian as
source time function (Eq. 95 of the paper, there called a Ricker wavelet).

## Running the examples

To run the examples, you first need to install uv following these
[instructions](https://docs.astral.sh/uv/getting-started/installation). Once you've done
so, you can install the dependencies for the examples by running the following
command in the current directory:

```bash
# verify uv is installed
uv --version

# install dependencies
uv sync --group examples

```

After installing the dependencies, you can run the examples by running the following command within the example directory you want to run:

```bash

cd <example directory>

# run the example
uv run snakemake -j 1

# or to run the example on a slurm cluster
uv run snakemake --executor slurm -j 1

```

The workflow can be started from any directory: all of its paths are relative to
the directory of the `Snakefile`, and everything it generates is written to
`OUTPUT_FILES` there.

```bash
snakemake -s <path>/Snakefile -j 1
```

The executables are taken from the `PATH`, or from the `bin_dir` entry of an
optional `benchmark_config.yaml` next to the `Snakefile`.

## Cleaning up

To clean up the example directory, you can run the following command in the directory of the example you want to clean up:

```bash

# clean up the example
uv run snakemake clean -j 1

```
