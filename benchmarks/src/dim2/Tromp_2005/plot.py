import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from scipy.interpolate import griddata


# Load the kernels
def load_data(kernel_file):
    X = np.load(kernel_file + "/elastic_psv_isotropic/X.npy")
    Z = np.load(kernel_file + "/elastic_psv_isotropic/Z.npy")

    rho = np.load(kernel_file + "/elastic_psv_isotropic/rho.npy")
    mu = np.load(kernel_file + "/elastic_psv_isotropic/mu.npy")
    kappa = np.load(kernel_file + "/elastic_psv_isotropic/kappa.npy")
    rhop = np.load(kernel_file + "/elastic_psv_isotropic/rhop.npy")
    alpha = np.load(kernel_file + "/elastic_psv_isotropic/alpha.npy")
    beta = np.load(kernel_file + "/elastic_psv_isotropic/beta.npy")

    return X, Z, rho, kappa, mu, rhop, alpha, beta


# Preprocess the data into a 2D grid for plotting
def preprocess_data(X, Z, **kwargs):
    X = np.asarray(X).ravel()
    Z = np.asarray(Z).ravel()

    # 250 m spacing, so that thin wavefronts are not aliased by the plot grid
    spacing = 250.0
    xi = np.arange(X.min(), X.max() + spacing / 2, spacing)
    zi = np.arange(Z.min(), Z.max() + spacing / 2, spacing)

    X_grid, Z_grid = np.meshgrid(xi, zi)

    data = {}
    for key, value in kwargs.items():
        value = np.asarray(value).ravel()
        if value.size != X.size:
            raise ValueError(
                f"{key} has {value.size} values, but coordinates have {X.size}"
            )
        data[key] = griddata((X, Z), value, (X_grid, Z_grid), method="cubic")

    return X_grid, Z_grid, data


# Colour scale of Tromp et al. (2005), Fig. 9: red (negative), yellow (zero),
# blue (positive), in units of 1e-8 s m^-2.
KERNEL_SCALE = 1.0e-8
LEVELS = np.linspace(-1.5, 1.5, 301)


def tromp_colormap():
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


# Plot the data
def plot_data(ax, X, Z, data, title, cmap):
    contours = ax.contourf(
        X, Z, data / KERNEL_SCALE, cmap=cmap, levels=LEVELS, extend="both"
    )
    ax.set_title(title)
    ax.set_xlabel("X (km)")
    ax.set_ylabel("Z (km)")

    ## set 5 ticks
    ax.set_xticks(np.linspace(X.min(), X.max(), 5))
    ax.set_yticks(np.linspace(Z.min(), Z.max(), 5))

    ## devide the ticks by 1000
    ax.set_xticklabels(["{:.0f}".format(x / 1000) for x in ax.get_xticks()])
    ax.set_yticklabels(["{:.0f}".format(x / 1000) for x in ax.get_yticks()])

    return contours


def plot_kernels(input_directory, output):
    # Load the kernels
    X, Z, rho, kappa, mu, rhop, alpha, beta = load_data(input_directory)

    # Preprocess the data
    X_grid, Z_grid, data = preprocess_data(
        X, Z, rho=rho, kappa=kappa, mu=mu, rhop=rhop, alpha=alpha, beta=beta
    )

    # Unpack the data
    rho_grid = data["rho"]
    kappa_grid = data["kappa"]
    mu_grid = data["mu"]
    rhop_grid = data["rhop"]
    alpha_grid = data["alpha"]
    beta_grid = data["beta"]

    # Plot the data
    fig, ax = plt.subplots(3, 2, figsize=(10, 8), layout="constrained")
    cmap = tromp_colormap()

    ## plot mu
    plot_data(ax[0, 0], X_grid, Z_grid, mu_grid, r"$\kappa_\mu$", cmap)

    # ## plot beta
    plot_data(ax[0, 1], X_grid, Z_grid, beta_grid, r"$\kappa_\beta$", cmap)

    # ## plot kappa
    plot_data(ax[1, 0], X_grid, Z_grid, kappa_grid, r"$\kappa_\kappa$", cmap)

    # ## plot alpha
    plot_data(ax[1, 1], X_grid, Z_grid, alpha_grid, r"$\kappa_\alpha$", cmap)

    # ## plot rho
    plot_data(ax[2, 0], X_grid, Z_grid, rho_grid, r"$\kappa_\rho$", cmap)

    # ## plot rhop
    contours = plot_data(ax[2, 1], X_grid, Z_grid, rhop_grid, r"$\kappa_\rho'$", cmap)

    # One colour bar for all six kernels
    colorbar = fig.colorbar(
        contours,
        ax=ax,
        orientation="horizontal",
        shrink=0.5,
        aspect=30,
        ticks=np.arange(-1.5, 1.6, 0.5),
    )
    colorbar.set_label(r"traveltime kernel K ($10^{-8}$ s m$^{-2}$)")

    plt.savefig(output, dpi=300)

    return


if __name__ == "__main__":
    plot_kernels("OUTPUT_FILES/Kernels", "Kernels_out.png")
