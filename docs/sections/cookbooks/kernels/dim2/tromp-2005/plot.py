import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
from scipy.interpolate import griddata
from scipy.optimize import minimize_scalar

# Homogeneous model of the example (SI units)
DENSITY = 2600.0
P_VELOCITY = 5800.0
S_VELOCITY = 3198.6

# Source, receiver and free surface (m)
SOURCE = (50.0e3, 40.0e3)
RECEIVER = (150.0e3, 40.0e3)
SURFACE = 80.0e3

# Kernels are plotted in units of 1e-8 s m^-2, between -1.5 and 1.5
KERNEL_SCALE = 1.0e-8
KERNEL_LIMIT = 1.5

# Panels in the order of Tromp et al. (2005), Fig. 9, filled column by column
PANELS = [
    ("mu", r"$K_\mu$"),
    ("kappa", r"$K_\kappa$"),
    ("rho", r"$K_\rho$"),
    ("beta", r"$K_\beta$"),
    ("alpha", r"$K_\alpha$"),
    ("rhop", r"$K_{\rho'}$"),
]


# Load the kernels
def load_data(kernel_file):
    directory = kernel_file + "/elastic_psv_isotropic/"
    names = ["X", "Z", "rho", "kappa", "mu", "rhop", "alpha", "beta"]
    return {name: np.load(directory + name + ".npy") for name in names}


# Interpolate the kernels onto a regular grid for plotting
def preprocess_data(kernels):
    X = np.asarray(kernels["X"]).ravel()
    Z = np.asarray(kernels["Z"]).ravel()

    # 250 m spacing, so that thin wavefronts are not aliased by the plot grid
    spacing = 250.0
    xi = np.arange(X.min(), X.max() + spacing / 2, spacing)
    zi = np.arange(Z.min(), Z.max() + spacing / 2, spacing)

    X_grid, Z_grid = np.meshgrid(xi, zi)

    data = {}
    for key, _ in PANELS:
        value = np.asarray(kernels[key]).ravel()
        if value.size != X.size:
            raise ValueError(
                f"{key} has {value.size} values, but coordinates have {X.size}"
            )
        data[key] = griddata((X, Z), value, (X_grid, Z_grid), method="cubic")

    return X_grid, Z_grid, data


# Kernels as they come out when K_kappa is scaled with the plane-strain modulus
# lambda + mu instead of the bulk modulus kappa = lambda + 2/3 mu. This is NOT
# what SPECFEM++ computes; see the addendum of the cookbook. In a homogeneous
# model it is a recombination of the computed kernels, so no second run is needed.
def old_formulation(kernels):
    mu = DENSITY * S_VELOCITY**2
    lambda_ = DENSITY * P_VELOCITY**2 - 2.0 * mu
    bulk_modulus = lambda_ + 2.0 / 3.0 * mu
    plane_strain_modulus = lambda_ + mu

    old = dict(kernels)
    old["kappa"] = kernels["kappa"] * plane_strain_modulus / bulk_modulus
    old["alpha"] = 2.0 * (1.0 + 4.0 / 3.0 * mu / plane_strain_modulus) * old["kappa"]
    old["rhop"] = kernels["rho"] + old["kappa"] + kernels["mu"]
    # K_mu, K_beta and K_rho do not depend on the choice
    return old


# Smooth colour scale: red (negative), yellow (zero), blue (positive)
def smooth_colormap():
    colors = [
        "#7f0000",
        "#e31a1c",
        "#f98020",
        "#fdc530",
        "#ffee33",
        "#c4e03c",
        "#55bb66",
        "#2b6cc4",
        "#08306b",
    ]
    return LinearSegmentedColormap.from_list("tromp_2005", colors)


# The 21 steps of the colour bar of Tromp et al. (2005), Fig. 9, with black
# below and white above the range
def paper_colormap():
    colors = [
        "#8c2123",
        "#b02226",
        "#d32026",
        "#d42b27",
        "#d73726",
        "#dc5225",
        "#e47326",
        "#eb9928",
        "#f7c220",
        "#f8e82d",
        "#f3e525",
        "#f3e525",
        "#d6d926",
        "#96c035",
        "#6eb13a",
        "#63ad3b",
        "#58ab4a",
        "#2da57e",
        "#2d669f",
        "#314a88",
        "#2e3d7c",
    ]
    colormap = ListedColormap(colors)
    colormap.set_under("black")
    colormap.set_over("white")
    return colormap


# Points on the free surface where PS and SP convert
def bounce_points():
    height = SURFACE - SOURCE[1]
    offset = RECEIVER[0] - SOURCE[0]
    p_leg = minimize_scalar(
        lambda x: (
            np.hypot(x, height) / P_VELOCITY + np.hypot(offset - x, height) / S_VELOCITY
        ),
        bounds=(0.0, offset),
        method="bounded",
    ).x
    return [SOURCE[0] + offset - p_leg, SOURCE[0] + p_leg]


# Draw the six kernels with one shared colour bar
def plot_panels(X_grid, Z_grid, data, colormap, levels, paper_layout=False):
    fig, ax = plt.subplots(3, 2, figsize=(10, 8.4), sharex=True, layout="constrained")

    for (key, label), axis in zip(PANELS, ax.T.ravel()):
        contours = axis.contourf(
            X_grid / 1e3,
            Z_grid / 1e3,
            data[key] / KERNEL_SCALE,
            cmap=colormap,
            levels=levels,
            extend="both",
        )
        axis.set_title(label, loc="left")
        axis.set_aspect("equal")
        axis.set_xlim(X_grid.min() / 1e3, X_grid.max() / 1e3)
        axis.set_ylim(Z_grid.min() / 1e3, Z_grid.max() / 1e3)
        axis.set_ylabel("z (km)")
        axis.set_xticks([0, 50, 100, 150, 200])
        axis.set_yticks([0, 40, 80])

        if paper_layout:
            axis.plot(SOURCE[0] / 1e3, SOURCE[1] / 1e3, "*", ms=11, mfc="none", mec="k")
            axis.plot(
                RECEIVER[0] / 1e3, RECEIVER[1] / 1e3, "s", ms=7, mfc="none", mec="k"
            )
            for x in bounce_points():
                axis.plot(x / 1e3, 84.5, "v", ms=7, mfc="white", mec="k", clip_on=False)

    for axis in ax[2]:
        axis.set_xlabel("x (km)")

    colorbar = fig.colorbar(
        contours,
        ax=ax,
        orientation="horizontal",
        shrink=0.4,
        aspect=25,
        ticks=np.arange(-KERNEL_LIMIT, KERNEL_LIMIT + 0.1, 0.5),
        extendfrac=0.0 if paper_layout else None,
    )
    colorbar.set_label(r"traveltime kernel K ($10^{-8}$ s m$^{-2}$)")

    return fig


# The kernels SPECFEM++ computes
def plot_kernels(input_directory, output):
    kernels = load_data(input_directory)
    X_grid, Z_grid, data = preprocess_data(kernels)

    levels = np.linspace(-KERNEL_LIMIT, KERNEL_LIMIT, 301)
    fig = plot_panels(X_grid, Z_grid, data, smooth_colormap(), levels)
    fig.savefig(output, dpi=300)

    return


# The same kernels with the old K_kappa scaling, in the layout of the paper
def plot_old_formulation(input_directory, output):
    kernels = old_formulation(load_data(input_directory))
    X_grid, Z_grid, data = preprocess_data(kernels)

    levels = np.linspace(-KERNEL_LIMIT, KERNEL_LIMIT, 22)
    fig = plot_panels(X_grid, Z_grid, data, paper_colormap(), levels, paper_layout=True)
    fig.suptitle(
        "OLD FORMULATION\n"
        "Kκ scaled with λ + μ instead of the bulk modulus "
        "κ = λ + 2μ/3; not what SPECFEM++ computes",
        fontsize=11,
        fontweight="bold",
        color="#a00000",
    )
    fig.savefig(output, dpi=200)

    return


if __name__ == "__main__":
    plot_kernels("OUTPUT_FILES/Kernels", "Kernels_out.png")
    plot_old_formulation("OUTPUT_FILES/Kernels", "Kernels_OLD_FORMULATION_out.png")
