# Wave propagation through homogeneous medium with no interfaces

This example reproduces the results from Fig 9 of [Tromp et al. 2005](https://doi.org/10.1111/j.1365-246X.2004.02453.x). For a step-by-step guide on this example, please refer to the [documentation](https://specfem2d-kokkos.readthedocs.io/en/latest/cookbooks/dim2/kernels-example-tromp-2005/index.html).

## Reference kernels

- `Reference_Kernels/Kernels.png`: the kernels this benchmark produces, with
  `K_kappa` scaled by the bulk modulus `kappa = lambda + 2/3 mu` as in Eqs. 16-20
  of the paper.
- `Reference_Kernels/Kernels_OLD_FORMULATION.png`: the same simulation with
  `K_kappa` scaled by `lambda + mu`. This scaling is inconsistent with the rest of the kernel
  formulas and is **not** what SPECFEM++ computes; the image is kept because it
  is the closest match to the published figure. No second simulation is needed:
  in this homogeneous model the old kernels are a recombination of the computed
  ones (`old_formulation` in `plot.py`).

The workflow writes both figures to `OUTPUT_FILES`.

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

## Cleaning up

To clean up the example directory, you can run the following command in the directory of the example you want to clean up:

```bash

# clean up the example
uv run snakemake clean -j 1

```
