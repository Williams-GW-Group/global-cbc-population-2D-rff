import os
import sys
import argparse
import numpy as np
import arviz as az
import h5py
import tqdm

import matplotlib
matplotlib.use('Agg')
import matplotlib.pylab as plt
import matplotlib as mpl
mpl.style.use('./../figures/plotting.mplstyle')
from matplotlib.patches import Rectangle

import jax.numpy as jnp
sys.path.append("./../code/")
from utils import rff_sum

# Plot reweighted Mtot/q posteriors for every event, under the full population and under each model
# with membership probability > min_prob, using the hdf5 output of cluster_membership_2D.ipynb.
# Run from the figures/ directory, e.g.
#   python plot_reweighted_posteriors.py ../output/cluster_membership_2D_<run_name>.h5 --events GW150914_095045
parser = argparse.ArgumentParser()
parser.add_argument("results_file", type=str)
parser.add_argument("--events", type=str, nargs='+', default=None)
args = parser.parse_args()

outdir = 'reweighted-posteriors/'
min_prob = 0.2

# Recover the run name from the results filename, and load the corresponding hyperposterior
results_prefix = 'cluster_membership_2D_'
results_basename = os.path.basename(args.results_file)
if not results_basename.startswith(results_prefix) or not results_basename.endswith('.h5'):
    raise ValueError("Results filename must have the form cluster_membership_2D_<run_name>.h5")
run_name = results_basename[len(results_prefix):-len('.h5')]
data = az.from_netcdf(f"../output/{run_name}.cdf")
samps = data.posterior.stack(draws=("chain", "draw"))

# Number of RFFs, read from the run name
M = int(run_name.split('_M_')[1].split('_')[0])

# Downsample
n_draws = 200
draw_inds = np.linspace(0, samps.rate_gp_mu.size-1, n_draws)

# Cluster ellipses in the logMtot-q plane. These must match the definitions in cluster_membership_2D.ipynb
clusters = {
    "T1": {'Mtot_center': 2.8, 'q_center': 0.9, 'width_logMtot': 0.25, 'width_q': 0.25, 'rho': 0.0},
    "T2": {'Mtot_center': 17., 'q_center': 0.85, 'width_logMtot': 0.23, 'width_q': 0.20, 'rho': 0.0},
    "T3": {'Mtot_center': 60., 'q_center': 0.95, 'width_logMtot': 0.21, 'width_q': 0.15, 'rho': 0.0},
    "M1": {'Mtot_center': 7.5, 'q_center': 0.2, 'width_logMtot': 0.31, 'width_q': 0.25, 'rho': -0.5},
    "M2": {'Mtot_center': 32., 'q_center': 0.4, 'width_logMtot': 0.15, 'width_q': 0.2, 'rho': 0.0},
    "M3": {'Mtot_center': 95., 'q_center': 0.60, 'width_logMtot': 0.15, 'width_q': 0.15, 'rho': 0.0},
}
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

    rect = Rectangle((20, 0.05), width=10, height=0.1, edgecolor='black', facecolor='none', linewidth=1, ls=':')
    ax.add_patch(rect)
    rect = Rectangle((140, 0.5), width=150, height=0.5, edgecolor='black', facecolor='none', linewidth=1, ls=':')
    ax.add_patch(rect)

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


# Set up grid over (ln Mtot, q)
lnMtot_grid = np.linspace(np.log(1), np.log(1000), 200)
Mtot_grid = np.exp(lnMtot_grid)
q_grid = np.linspace(0.05, 1, 199)
LNMTOT, Q = np.meshgrid(lnMtot_grid, q_grid)
x_grid = jnp.array([LNMTOT.reshape(-1), Q.reshape(-1)])

# Initialize array to hold log rate maps
logR_grid = np.zeros((n_draws, LNMTOT.size))

# Loop across thinned draws
for j, draw_index in tqdm.tqdm((enumerate(draw_inds))):

    # Extract population  samples
    omegas = samps.RFF_omegas.values[:, :, int(draw_index)]
    rate_a_coeffs = samps.rate_RFF_a.values[:, int(draw_index)]
    rate_b_coeffs = samps.rate_RFF_b.values[:, int(draw_index)]
    rate_gp_sigma = samps.rate_gp_sigma.values[int(draw_index)]
    rate_gp_mu = samps.rate_gp_mu.values[int(draw_index)]

    # Evaluate ln(dR/dlnMtot dq)
    f_rate = rff_sum(x_grid, omegas, rate_a_coeffs, rate_b_coeffs)
    lnR = rate_gp_sigma/np.sqrt(M)*f_rate + rate_gp_mu

    # Convert to log10
    logR_grid[j] = lnR/np.log(10)

# Median map, reshaped onto the grid
logR_median = np.median(logR_grid, axis=0).reshape(LNMTOT.shape)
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
