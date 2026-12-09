import json
import jax
import jax.numpy as jnp
from datetime import datetime, timezone
import h5py
import sys
import numpy as np
import tqdm
import hashlib

#####################
# Helper functions
#####################

@jax.jit
def R_rff(omegas, a_coeffs, b_coeffs, M, sigma, mu, lnMtots, qs):
    """
    Helper function to construct rate density
    """
    rff = sigma/jnp.sqrt(M) * (a_coeffs @ jnp.cos(omegas@jnp.array([lnMtots, qs])) \
                   + b_coeffs @ jnp.sin(omegas@jnp.array([lnMtots, qs]))) \
                   + mu
    return jnp.exp(rff)


@jax.jit
def mu_chi_rff(omegas, a_coeffs, b_coeffs, M, sigma, mu, lnMtots, qs):
    """
    Helper function to construct mean effective spin
    """
    logit_mu_chi = sigma/jnp.sqrt(M) * (a_coeffs @ jnp.cos(omegas@jnp.array([lnMtots, qs])) \
                   + b_coeffs @ jnp.sin(omegas@jnp.array([lnMtots, qs]))) \
                   + mu
    return (2*jax.scipy.special.expit(logit_mu_chi)-1)


@jax.jit
def logsig_chi_rff(omegas, a_coeffs, b_coeffs, M, sigma, mu, lnMtots, qs):
    """
    Helper function to construct log standard-deviation of effective spin
    """
    logit_logsig_chi = sigma/jnp.sqrt(M) * (a_coeffs @ jnp.cos(omegas@jnp.array([lnMtots, qs])) \
                   + b_coeffs @ jnp.sin(omegas@jnp.array([lnMtots, qs]))) \
                   + mu

    return (2*jax.scipy.special.expit(logit_logsig_chi)-1.5)


@jax.jit
def kappa_rff(omegas, a_coeffs, b_coeffs, M, sigma, mu, lnMtots, qs):
    """
    Helper function to construct kappa parameter
    """
    kappa = sigma/jnp.sqrt(M) * (a_coeffs @ jnp.cos(omegas@jnp.array([lnMtots, qs])) \
                   + b_coeffs @ jnp.sin(omegas@jnp.array([lnMtots, qs]))) \
                   + mu
    return kappa


def generate_results_over_grid(LNMTOT, Q, samps_file, M=400):

    """
    Helper function to construct and evaluate RFFs over a square grid in log
    total mass and mass ratio

    Parameters
    ---------- 
    LNMTOT : array
        Two-dimensional array of log-total mass values
    Q : array
        Two-dimensional array of mass ratio values
    samps_file : str
        Filepath to processed h5 file containing posterior samples
    M : int
        Number of Fourier features. Default `400`

    Returns
    -------
    R_lnM_qs : np.ndarray
        Merger rate density (Gpc**-3 yr**-1) evaluated over two-dimensional
        space of log-total mass and mass ratio. 
    mu_chi_lnM_qs : np.ndarray
        Mean effective spin evaluated over LNMTOT and Q
    logsig_chi_lnM_qs : np.ndarray
        Log10 standard deviation of effective spins evaluated over LNMTOT and Q
    kappa_lnM_qs : np.ndarray
        Redshift evolution index evaluated over LNMTOT and Q
    """

    # Load data
    samps = h5py.File(samps_file, "r")
    samps = samps['posterior']

    # Reshape to 1D arrays
    LNMTOT_1d = LNMTOT.reshape(-1)
    Q_1d = Q.reshape(-1)

    # Initialize arrays to hold RFF surface posteriors
    R_lnM_qs = np.zeros((samps['mu_chi_gp_mu'].size, *LNMTOT.shape))
    mu_chi_lnM_qs = np.zeros((samps['mu_chi_gp_mu'].size, *LNMTOT.shape))
    logsig_chi_lnM_qs = np.zeros((samps['mu_chi_gp_mu'].size, *LNMTOT.shape))
    kappa_lnM_qs = np.zeros((samps['mu_chi_gp_mu'].size, *LNMTOT.shape))

    # Loop across samples
    for i in tqdm.tqdm(range(samps['mu_chi_gp_mu'].size)):

        # Extract samples
        omegas = samps['RFF_wavevectors'][i, :, :]

        rate_a_coeffs = samps['rate_RFF_a'][i, :]
        rate_b_coeffs = samps['rate_RFF_b'][i, :]
        rate_gp_sigma = samps['rate_gp_sigma'][i]
        rate_gp_mu = samps['rate_gp_mu'][i]

        logsig_chi_a_coeffs = samps['logsig_chi_RFF_a'][i, :]
        logsig_chi_b_coeffs = samps['logsig_chi_RFF_b'][i, :]
        logsig_chi_gp_sigma = samps['logsig_chi_gp_sigma'][i]
        logsig_chi_gp_mu = samps['logsig_chi_gp_mu'][i]

        mu_chi_a_coeffs = samps['mu_chi_RFF_a'][i, :]
        mu_chi_b_coeffs = samps['mu_chi_RFF_b'][i, :]
        mu_chi_gp_sigma = samps['mu_chi_gp_sigma'][i]
        mu_chi_gp_mu = samps['mu_chi_gp_mu'][i]

        kappa_a_coeffs = samps['kappa_RFF_a'][i, :]
        kappa_b_coeffs = samps['kappa_RFF_b'][i, :]
        kappa_gp_sigma = samps['kappa_gp_sigma'][i]
        kappa_gp_mu = samps['kappa_gp_mu'][i]

        # Evaluate RFFs
        R_lnM_qs[i, :, :] = \
            R_rff(omegas, rate_a_coeffs, rate_b_coeffs, M,
                rate_gp_sigma,
                rate_gp_mu,
                LNMTOT_1d, Q_1d).reshape(LNMTOT.shape)
        
        mu_chi_lnM_qs[i, :, :] = \
            mu_chi_rff(omegas, mu_chi_a_coeffs, mu_chi_b_coeffs, M,
                mu_chi_gp_sigma,
                mu_chi_gp_mu,
                LNMTOT_1d, Q_1d).reshape(LNMTOT.shape)
        
        logsig_chi_lnM_qs[i, :, :] = \
            logsig_chi_rff(omegas, logsig_chi_a_coeffs, logsig_chi_b_coeffs, M,
                logsig_chi_gp_sigma,
                logsig_chi_gp_mu,
                LNMTOT_1d, Q_1d).reshape(LNMTOT.shape)
        
        kappa_lnM_qs[i, :, :] = \
            kappa_rff(omegas, kappa_a_coeffs, kappa_b_coeffs, M,
                kappa_gp_sigma,
                kappa_gp_mu,
                LNMTOT_1d, Q_1d).reshape(LNMTOT.shape)

    return R_lnM_qs, mu_chi_lnM_qs, logsig_chi_lnM_qs, kappa_lnM_qs


"""
############
# All CBCs
############

filepath = "rff_allTypes_261202_PsiMax_1e+05_PsiEvent_1.3_M_400_var_None.h5"
with open(filepath, "rb") as f:
    filepath_md5 = hashlib.file_digest(f, "md5").hexdigest()

# Set up grid over total mass and mass ratio space
lnMtot_grid = np.linspace(np.log(1), np.log(1000), 200)
q_grid = np.linspace(0.05, 1, 199)
LNMTOT, Q = np.meshgrid(lnMtot_grid, q_grid)

# Evaluate RFFs
R_lnM_qs, mu_chi_lnM_qs, logsig_chi_lnM_qs, kappa_lnM_qs \
    = generate_results_over_grid(LNMTOT, Q, filepath, 400)

with h5py.File("rff_grid_results_allTypes_261202_PsiMax_1e+05_PsiEvent_1.3_M_400_var_None.h5", "w") as f:

    # File-level attributes
    f.attrs["author"] = "Tom Callister"
    f.attrs["created_utc"] = datetime.now(timezone.utc).isoformat()
    f.attrs["zenodo_doi"] = "10.5281/zenodo.24910907"
    f.attrs["created_by"] = "make_h5_gridded_rff_results.py"
    f.attrs["created_from"] = (filepath, filepath_md5)

    # Create posterior surface dataset
    post = f.create_group("posterior")
    post.create_dataset("rate", data=R_lnM_qs, dtype=np.float32, compression='gzip')
    post.create_dataset("mean_chi_effective", data=mu_chi_lnM_qs, dtype=np.float32, compression='gzip')
    post.create_dataset("log10_std_chi_effective", data=logsig_chi_lnM_qs, dtype=np.float32, compression='gzip')
    post.create_dataset("kappa", data=kappa_lnM_qs, dtype=np.float32, compression='gzip')

    post['rate'].attrs['units'] = "Gpc^{-3} yr^{-1}" 
    post['mean_chi_effective'].attrs['units'] = "None" 
    post['log10_std_chi_effective'].attrs['units'] = "None" 
    post['kappa'].attrs['units'] = "None" 

    # Record grid locations
    grids = f.create_group("mass_grids")
    grids.create_dataset("ln_total_mass", data=LNMTOT, dtype=np.float32)
    grids.create_dataset("mass_ratio", data=Q, dtype=np.float32)

    grids['ln_total_mass'].attrs['units'] = "ln_Msun"
    grids['mass_ratio'].attrs['units'] = "None"
"""

"""
############
# BBHs
############

filepath = "rff_BBH_261202_PsiMax_1e+05_PsiEvent_1.3_M_400_var_None.h5"
with open(filepath, "rb") as f:
    filepath_md5 = hashlib.file_digest(f, "md5").hexdigest()

# Set up grid over total mass and mass ratio space
lnMtot_grid = np.linspace(np.log(3), np.log(1000), 200)
q_grid = np.linspace(0.05, 1, 199)
LNMTOT, Q = np.meshgrid(lnMtot_grid, q_grid)

# Evaluate RFFs
R_lnM_qs, mu_chi_lnM_qs, logsig_chi_lnM_qs, kappa_lnM_qs \
    = generate_results_over_grid(LNMTOT, Q, filepath, 400)

with h5py.File("rff_grid_results_BBH_261202_PsiMax_1e+05_PsiEvent_1.3_M_400_var_None.h5", "w") as f:

    # File-level attributes
    f.attrs["author"] = "Tom Callister"
    f.attrs["created_utc"] = datetime.now(timezone.utc).isoformat()
    f.attrs["zenodo_doi"] = "10.5281/zenodo.24910907"
    f.attrs["created_by"] = "make_h5_gridded_rff_results.py"
    f.attrs["created_from"] = (filepath, filepath_md5)

    # Create posterior surface dataset
    post = f.create_group("posterior")
    post.create_dataset("rate", data=R_lnM_qs, dtype=np.float32, compression='gzip')
    post.create_dataset("mean_chi_effective", data=mu_chi_lnM_qs, dtype=np.float32, compression='gzip')
    post.create_dataset("log10_std_chi_effective", data=logsig_chi_lnM_qs, dtype=np.float32, compression='gzip')
    post.create_dataset("kappa", data=kappa_lnM_qs, dtype=np.float32, compression='gzip')

    post['rate'].attrs['units'] = "Gpc^{-3} yr^{-1}" 
    post['mean_chi_effective'].attrs['units'] = "None" 
    post['log10_std_chi_effective'].attrs['units'] = "None" 
    post['kappa'].attrs['units'] = "None" 

    # Record grid locations
    grids = f.create_group("mass_grids")
    grids.create_dataset("ln_total_mass", data=LNMTOT, dtype=np.float32)
    grids.create_dataset("mass_ratio", data=Q, dtype=np.float32)

    grids['ln_total_mass'].attrs['units'] = "ln_Msun"
    grids['mass_ratio'].attrs['units'] = "None"
"""

"""
#######################
# BBH, mass ratio bins
#######################

filepath = "rff_BBH_261202_PsiMax_1e+05_PsiEvent_1.3_M_400_var_None.h5"
with open(filepath, "rb") as f:
    filepath_md5 = hashlib.file_digest(f, "md5").hexdigest()

# Set up grid over total mass and specify mass ratio bins
lnMtot_grid = np.linspace(np.log(3), np.log(1000), 200)
q_bins = np.arange(0, 1.2, 0.2)
n_q_per_bin = 40

with h5py.File("rff_grid_results_BBH_by_massratio_261202_PsiMax_1e+05_PsiEvent_1.3_M_400_var_None.h5", "w") as f:

    # File-level attributes
    f.attrs["author"] = "Tom Callister"
    f.attrs["created_utc"] = datetime.now(timezone.utc).isoformat()
    f.attrs["zenodo_doi"] = "10.5281/zenodo.24910907"
    f.attrs["created_by"] = "make_h5_gridded_rff_results.py"
    f.attrs["created_from"] = (filepath, filepath_md5)

    # Loop across mass ratio bins
    for j in range(q_bins.size - 1):

        # Construct mass ratio grid across bins and mesh with total masses
        binned_q_grid = np.linspace(q_bins[j], q_bins[j+1], n_q_per_bin)
        binned_LNMTOT, binned_Q = np.meshgrid(lnMtot_grid, binned_q_grid)
        binned_LNMTOT_1d = binned_LNMTOT.reshape(-1)
        binned_Q_1d = binned_Q.reshape(-1)

        # Evaluate RFFs
        R_lnM_qs_withinBin, mu_chi_lnM_qs_withinBin, logsig_chi_lnM_qs_withinBin, kappa_lnM_qs_withinBin \
            = generate_results_over_grid(binned_LNMTOT, binned_Q, filepath, 400)

        R_lnM_qs_integrated = np.trapezoid(R_lnM_qs_withinBin, binned_q_grid, axis=1)
        mu_chis_lnM_qs_integrated = np.trapezoid(mu_chi_lnM_qs_withinBin*R_lnM_qs_withinBin, binned_q_grid, axis=1)/R_lnM_qs_integrated
        logsig_chis_lnM_qs_integrated = np.trapezoid(logsig_chi_lnM_qs_withinBin*R_lnM_qs_withinBin, binned_q_grid, axis=1)/R_lnM_qs_integrated
        kappa_lnM_qs_integrated = np.trapezoid(kappa_lnM_qs_withinBin*R_lnM_qs_withinBin, binned_q_grid, axis=1)/R_lnM_qs_integrated

        # Create posterior surface dataset
        bin_group = f.create_group(f"qbin_{j}")

        post = bin_group.create_group("posterior")
        post.create_dataset("rate", data=R_lnM_qs_integrated, dtype=np.float32, compression='gzip')
        post.create_dataset("mean_chi_effective", data=mu_chis_lnM_qs_integrated, dtype=np.float32, compression='gzip')
        post.create_dataset("log10_std_chi_effective", data=logsig_chis_lnM_qs_integrated, dtype=np.float32, compression='gzip')
        post.create_dataset("kappa", data=kappa_lnM_qs_integrated, dtype=np.float32, compression='gzip')

        post['rate'].attrs['units'] = "Gpc^{-3} yr^{-1}" 
        post['mean_chi_effective'].attrs['units'] = "None" 
        post['log10_std_chi_effective'].attrs['units'] = "None" 
        post['kappa'].attrs['units'] = "None" 

        # Record grid locations
        grids = bin_group.create_group("mass_grids")
        grids.create_dataset("ln_total_mass", data=lnMtot_grid, dtype=np.float32)
        grids.create_dataset("mass_ratio_bounds", data=(q_bins[j], q_bins[j+1]), dtype=np.float32)

        grids['ln_total_mass'].attrs['units'] = "ln_Msun"
        grids['mass_ratio_bounds'].attrs['units'] = "None"
"""

"""
##########################
# All CBCs, lnm1 vs. lnm2
##########################

filepath = "rff_allTypes_261202_PsiMax_1e+05_PsiEvent_1.3_M_400_var_None.h5"
with open(filepath, "rb") as f:
    filepath_md5 = hashlib.file_digest(f, "md5").hexdigest()

# Set up grid over component masses
lnm1_grid = np.linspace(np.log(1), np.log(1000), 200)
lnm2_grid = np.linspace(np.log(1), np.log(1000), 200)
m1_grid = np.exp(lnm1_grid)
m2_grid = np.exp(lnm2_grid)

# Covert
LNM1, LNM2 = np.meshgrid(lnm1_grid, lnm2_grid)
MTOT = np.exp(LNM1) + np.exp(LNM2)
LNMTOT = np.log(MTOT)
Q = np.exp(LNM2)/np.exp(LNM1)

# Evaluate RFFs
R_lnM_qs, mu_chi_lnM_qs, logsig_chi_lnM_qs, kappa_lnM_qs \
    = generate_results_over_grid(LNMTOT, Q, filepath, 400)

# Jacobian to lnm1 vs. lnm2 space
R_lnm1_lnm2s = R_lnM_qs * Q

with h5py.File("rff_grid_results_allTypes_m1m2_261202_PsiMax_1e+05_PsiEvent_1.3_M_400_var_None.h5", "w") as f:

    # File-level attributes
    f.attrs["author"] = "Tom Callister"
    f.attrs["created_utc"] = datetime.now(timezone.utc).isoformat()
    f.attrs["zenodo_doi"] = "10.5281/zenodo.24910907"
    f.attrs["created_by"] = "make_h5_gridded_rff_results.py"
    f.attrs["created_from"] = (filepath, filepath_md5)

    # Create posterior surface dataset
    post = f.create_group("posterior")
    post.create_dataset("rate", data=R_lnm1_lnm2s, dtype=np.float32, compression='gzip')
    post.create_dataset("mean_chi_effective", data=mu_chi_lnM_qs, dtype=np.float32, compression='gzip')
    post.create_dataset("log10_std_chi_effective", data=logsig_chi_lnM_qs, dtype=np.float32, compression='gzip')
    post.create_dataset("kappa", data=kappa_lnM_qs, dtype=np.float32, compression='gzip')

    post['rate'].attrs['units'] = "Gpc^{-3} yr^{-1}" 
    post['mean_chi_effective'].attrs['units'] = "None" 
    post['log10_std_chi_effective'].attrs['units'] = "None" 
    post['kappa'].attrs['units'] = "None" 

    # Record grid locations
    grids = f.create_group("mass_grids")
    grids.create_dataset("ln_m1", data=LNM1, dtype=np.float32)
    grids.create_dataset("ln_m2", data=LNM2, dtype=np.float32)

    grids['ln_m1'].attrs['units'] = "ln_Msun"
    grids['ln_m2'].attrs['units'] = "ln_Msun"
"""


##########################
# All CBCs, lnm1 vs. q
##########################

filepath = "rff_allTypes_261202_PsiMax_1e+05_PsiEvent_1.3_M_400_var_None.h5"
with open(filepath, "rb") as f:
    filepath_md5 = hashlib.file_digest(f, "md5").hexdigest()

# Set up grid
lnm1_grid = np.linspace(np.log(1), np.log(500), 200)
m1_grid = np.exp(lnm1_grid)
q_grid = np.linspace(0.05, 1, 199)

LNM1, Q = np.meshgrid(lnm1_grid, q_grid)
M1 = np.exp(LNM1)
M2 = Q*M1
LNMTOT = np.log(M1+M2)

# Evaluate RFFs
R_lnM_qs, mu_chi_lnM_qs, logsig_chi_lnM_qs, kappa_lnM_qs \
    = generate_results_over_grid(LNMTOT, Q, filepath, 400)

# Jacobian to lnm1 vs. q is unity
R_lnm1_qs = R_lnM_qs

with h5py.File("rff_grid_results_allTypes_m1q_261202_PsiMax_1e+05_PsiEvent_1.3_M_400_var_None.h5", "w") as f:

    # File-level attributes
    f.attrs["author"] = "Tom Callister"
    f.attrs["created_utc"] = datetime.now(timezone.utc).isoformat()
    f.attrs["zenodo_doi"] = "10.5281/zenodo.24910907"
    f.attrs["created_by"] = "make_h5_gridded_rff_results.py"
    f.attrs["created_from"] = (filepath, filepath_md5)

    # Create posterior surface dataset
    post = f.create_group("posterior")
    post.create_dataset("rate", data=R_lnm1_qs, dtype=np.float32, compression='gzip')
    post.create_dataset("mean_chi_effective", data=mu_chi_lnM_qs, dtype=np.float32, compression='gzip')
    post.create_dataset("log10_std_chi_effective", data=logsig_chi_lnM_qs, dtype=np.float32, compression='gzip')
    post.create_dataset("kappa", data=kappa_lnM_qs, dtype=np.float32, compression='gzip')

    post['rate'].attrs['units'] = "Gpc^{-3} yr^{-1}" 
    post['mean_chi_effective'].attrs['units'] = "None" 
    post['log10_std_chi_effective'].attrs['units'] = "None" 
    post['kappa'].attrs['units'] = "None" 

    # Record grid locations
    grids = f.create_group("mass_grids")
    grids.create_dataset("ln_m1", data=LNM1, dtype=np.float32)
    grids.create_dataset("mass_ratio", data=Q, dtype=np.float32)

    grids['ln_m1'].attrs['units'] = "ln_Msun"
    grids['mass_ratio'].attrs['units'] = "None"
