# `okada`

`okada` computes the Okada (1992) analytic displacement of a rectangular fault in an elastic half-space. It is the reference for a static-solver benchmark. It also writes the inputs a SPECFEM++ run of the same problem needs:

- point-source moment tensors and a station list

## Install

```bash
uv sync --group okada
```

The `okada` group holds `okada4py`, numpy, matplotlib and PyYAML. `okada4py` is GPL-3 and is built from source from GitHub, so the group is opt-in and left out of `all` and `docker`. SPECFEM++ never imports it; only `reference.py` does, and only when the Okada solution is evaluated. Add `--inexact` to keep packages already installed from other groups.

## Conventions

- x east, y north, z up; points below the surface have negative z.
- Metres, pascals and newton metres at every interface.
- Strike is measured clockwise from north; the fault dips to the right of the strike direction.
- `centre` is the centroid of the fault rectangle.
- Positive rake 90 is thrust: the hanging wall moves up dip.

## `fault.yaml`

The single description every subcommand reads. All keys are required; unknown keys are an error.

| key | unit | meaning |
| --- | --- | --- |
| `strike`, `dip`, `rake` | degrees | `dip` must satisfy 0 < dip <= 90 |
| `length` | m | along strike |
| `width` | m | down dip |
| `centre` | m | `[x, y, z]`, z negative; the top edge must lie below the surface |
| `slip` | m | not negative |
| `shear-modulus` | Pa | |
| `poisson-ratio` | | between -1 and 0.5 |
| `patch-size` | m | side of the square patches the fault is split into; must divide `length` and `width` |

## Subcommands

Run from `scripts/`: `python -m okada <subcommand> [fault.yaml]`; the command line lives in `cli.py`. The fault defaults to the one in this directory. `--help` lists all options.

- `reference [--output-directory reference] [--no-surface] [--no-plots]` evaluates Okada at the stations (`--station-half-width 16000 --station-spacing 4000 --station-depths 0 2000 10000`) and, unless `--no-surface`, on a surface grid (`--surface-half-width 20000 --surface-spacing 100`), then plots it. Each half-width must be a multiple of its spacing.
- `tensor-check [--stations reference/stations.txt]` checks our conversion of the fault into point moment tensors: the half-space displacement of those point sources at the surface stations is compared with Okada. Okada itself is assumed correct. It also checks the closed forms of that half-space solution. Prints the errors and PASS or FAIL; the exit status is 1 on FAIL.
- `sources [--stations reference/stations.txt] [--output-directory .]` writes `sources.yaml` and `DATA/STATIONS`. The sources file has no time function, which today's SPECFEM++ source reader does not accept yet.
- `truncation [--shape half-sphere|box] [--reaches 20000 50000 100000 150000 300000] [--depth-ratio 1] [--samples 101]` prints, for each reach, the largest Okada displacement on the clamped boundary as a fraction of the largest displacement on the surface grid, per component. It tells how much of the solution a clamped domain of that size cuts off.

## Files

| file | written by | content | committed |
| --- | --- | --- | --- |
| `reference/stations.txt` | `reference` | `x y z Ux Uy Uz`; m; 9 x 9 grid at 3 depths | yes |
| `reference/points_surface.txt` | `reference` | `x y z`; m; surface grid, x varies fastest | no |
| `reference/displacement_surface.txt` | `reference` | `Ux Uy Uz`; m; one row per surface point | no |
| `reference/stress_surface.txt` | `reference` | `Sxx Sxy Sxz Syy Syz Szz`; Pa; one row per surface point | no |
| `reference/displacement_surface.png` | `reference` | maps of Ux, Uy, Uz (m) at z = 0 | no |
| `reference/stress_surface.png` | `reference` | map of Sxy (Pa) at z = 0 | no |
| `sources.yaml` | `sources` | one static `moment-tensor` entry per patch: `x y z` in m, `Mxx` ... `Myz` in N m | no |
| `DATA/STATIONS` | `sources` | `name network y x elevation z`; m, elevation 0 | no |

`.gitignore` in this directory ignores everything under `reference/` except `stations.txt`, plus `sources.yaml` and `DATA/`.

## Tests

From the repository root:

```bash
uv run pytest tests/scripts-tests/okada -c tests/scripts-tests/pytest.toml
```

The tests import the package from `scripts/` through the `pythonpath` of that `pytest.toml`.
