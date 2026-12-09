import os
import argparse
import numpy as np
import h5py

import matplotlib
matplotlib.use('Agg')
import matplotlib.pylab as plt
import matplotlib as mpl
mpl.style.use('./../figures/plotting.mplstyle')

# Plot reweighted Mtot/q posteriors for every event, under the full population and under each model
# with membership probability > min_prob, using the hdf5 output of compute_cluster_membership_probs.ipynb.
# The background is the median rate map from the gridded RFF results.
# Run from the figures/ directory, e.g.
#   python plot_reweighted_posteriors.py ../output/cluster_membership.h5 --events GW150914
parser = argparse.ArgumentParser()
parser.add_argument("results_file", type=str)
parser.add_argument("--grid_file", type=str,
                    default="../output/rff_grid_results_allTypes_261202_PsiMax_1e+05_PsiEvent_1.3_M_400_var_None.h5")
parser.add_argument("--events", type=str, nargs='+', default=None)
args = parser.parse_args()

outdir = 'reweighted-posteriors/'
min_prob = 0.2

# Cluster ellipses in the log10(Mtot)-q plane. If this file does not exist, run `make_Fig_12_13.ipynb`
clusters = np.load('cluster_definitions.npy', allow_pickle=True)[()]
cluster_names = list(clusters.keys())

# Names of all population models
models = ['full'] + cluster_names + ['none']


def ellipse_cov(cluster):

    """
    Helper function to build the 2x2 covariance matrix defining an ellipse

    Parameters
    ----------
    cluster : dict
        Ellipse parameters as defined above

    Returns
    -------
    C : np.array
        Matrix of shape (2, 2), over (logMtot, q)
    """

    width_logMtot = cluster['width_logMtot']
    width_q = cluster['width_q']
    rho = cluster['rho']

    C = np.array([[width_logMtot**2, rho*width_logMtot*width_q],
                  [rho*width_logMtot*width_q, width_q**2]])
    return C


def ellipse_outline(cluster, n_points=300):

    """
    Helper function to return points tracing the boundary of a cluster ellipse

    Parameters
    ----------
    cluster : dict
        Ellipse parameters
    n_points : int
        Number of points to draw along circumference (default 300)

    Returns
    -------
    Mtot_outline : np.array
        Total masses along the boundary
    q_outline : np.array
        Mass ratios along the boundary
    """

    # Map the unit circle onto the ellipse, using Cholesky
    L = np.linalg.cholesky(ellipse_cov(cluster))
    angles = np.linspace(0, 2*np.pi, n_points)
    unit_circle = np.array([np.cos(angles), np.sin(angles)])
    dlog10Mtot, dq = L @ unit_circle

    Mtot_outline = 10.**(np.log10(cluster['Mtot_center']) + dlog10Mtot)
    q_outline = cluster['q_center'] + dq
    return Mtot_outline, q_outline


def plot_reweighted(event, model, reweighted_Mtot, reweighted_q, filename):

    """
    Helper function to plot an event's reweighted samples over the median rate map

    Parameters
    ----------
    event : str
        Event name, used in the title
    model : str
        Population model used for reweighting ('full', a cluster name, or 'none')
    reweighted_Mtot : np.array
        Reweighted total mass samples
    reweighted_q : np.array
        Reweighted mass ratio samples
    filename : str
        Path at which to save the figure
    """

    fig, ax = plt.subplots(figsize=(6, 4))

    # Median rate map and contours
    ax.pcolormesh(Mtot_grid, q_grid, logR_median, cmap='viridis', vmin=logR_vmin, vmax=logR_vmax)
    ax.contour(Mtot_grid, q_grid, logR_median, levels=logR_contour_levels, colors='w', linewidths=0.3)

    # Outline every cluster
    for name in cluster_names:
        Mtot_outline, q_outline = ellipse_outline(clusters[name])
        if name == model:
            ax.plot(Mtot_outline, q_outline, color='red', lw=1.5)
        else:
            ax.plot(Mtot_outline, q_outline, color='black', lw=0.6, alpha=0.6)

    # Reweighted samples
    ax.scatter(reweighted_Mtot, reweighted_q, s=3, color='white', edgecolor='black', lw=0.2, zorder=3)

    title = event.replace('_', r'\_') + ', ' + model
    ax.set_title(title, fontsize=10)

    ax.set_xscale('log')
    ax.set_xlim(1, 600)
    ax.set_ylim(0.05, 1)
    ax.grid(False)
    ax.set_xlabel(r'$M_\mathrm{tot}$ [$M_\odot$]')
    ax.set_ylabel(r'$q$')
    fig.savefig(filename, dpi=100, bbox_inches='tight')
    plt.close(fig)


# Load grids over (ln Mtot, q) and the median of dR/dlnMtot dq, computed in chunks of q rows
# to limit memory. The median commutes with log10, so take the log afterward
with h5py.File(args.grid_file, 'r') as f:

    Mtot_grid = np.exp(f['mass_grids/ln_total_mass'][0, :])
    q_grid = f['mass_grids/mass_ratio'][:, 0]

    R_median = np.zeros((q_grid.size, Mtot_grid.size))
    n_rows = 20
    for start in range(0, q_grid.size, n_rows):
        R_median[start:start+n_rows] = np.median(f['posterior/rate'][:, start:start+n_rows, :], axis=0)

logR_median = np.log10(R_median)
logR_vmin = np.quantile(logR_median, 0.01)
logR_vmax = np.quantile(logR_median, 0.99)
logR_contour_levels = np.arange(-3, 4, 0.5)

# Loop across events and models
with h5py.File(args.results_file, 'r') as f:

    # Choose events to plot
    if args.events is None:
        events = list(f.keys())
    else:
        events = args.events
        for event in events:
            if event not in f:
                raise KeyError(f"Event {event} not found in {args.results_file}")

    for event in events:

        # Plot full
        reweighted_Mtot = f[event]['full']['Mtot'][()]
        reweighted_q = f[event]['full']['q'][()]
        filename = outdir + f'{event}__full.png'
        plot_reweighted(event, 'full', reweighted_Mtot, reweighted_q, filename)

        for model in models[1:]:

            membership_prob = f[event][model]['prob'][()]
            if membership_prob > min_prob:

                print(event, model, membership_prob)
                reweighted_Mtot = f[event][model]['Mtot'][()]
                reweighted_q = f[event][model]['q'][()]
                filename = outdir + f'{event}__{model}.png'
                plot_reweighted(event, model, reweighted_Mtot, reweighted_q, filename)
