import numpyro
import numpyro.distributions as dist
import jax.numpy as jnp
from jax import random
from jax.scipy.special import expit
import numpy as np

from gwpoptools.models import * 
from gwpoptools.sampling_utils import * 
from gwpoptools.gaussianprocess_utils import * 
from gwpoptools.mass_models import *
from gwpoptools.spin_models import *
from gwpoptools.redshift_models import *
from utils import rff_sum

tmp_min = 3.

def rff_2D_spins_kappa(flatSampleDict, injectionDict, epsilon_RFFs, rff_hyperparams, var_threshold=None):

    """
    Population model in which all parameters vary over (ln Mtot, q), each
    described by an RFF Gaussian process with shared length scales.

    Contents:
        * Rate density at z=0.2 over (ln Mtot, q): exp(RFF)
        * Effective spin: Truncated normal on (-1, 1), with mean
          mu_chi = 2*expit(RFF) - 1 and log10 width logsig_chi = 2*expit(RFF) - 1.5
        * Redshift: Power law in (1+z), with index kappa = RFF

    Parameters
    ----------
    flatSampleDict : dict
        Flattened posterior samples for all events in our catalog, as returned by `getData.flattenSamples`
    injectionDict : dict
        Precomputed dictionary containing successfully recovered injections
    epsilon_RFFs : array
        Unscaled RFF frequencies, of shape (M, 2)
    rff_hyperparams : dict
        RFF hyperprior parameters, with keys 'Sigma_sig', 'Mu_ln_tau_Mtot',
        'Sigma_ln_tau_Mtot', 'Mu_ln_tau_q', 'Sigma_ln_tau_q',
        'Sigma_ratio_Mtot', 'Sigma_ratio_q', 'Sigma_sig_mu_chi',
        'Sigma_sig_logsig_chi', and 'Sigma_sig_kappa'
    var_threshold : float, optional
        If given, penalize likelihood variance above this threshold
    """

    # Unpack RFF hyperprior parameters
    Sigma_sig = rff_hyperparams['Sigma_sig']
    Mu_ln_tau_Mtot = rff_hyperparams['Mu_ln_tau_Mtot']
    Sigma_ln_tau_Mtot = rff_hyperparams['Sigma_ln_tau_Mtot']
    Mu_ln_tau_q = rff_hyperparams['Mu_ln_tau_q']
    Sigma_ln_tau_q = rff_hyperparams['Sigma_ln_tau_q']
    Sigma_ratio_Mtot = rff_hyperparams['Sigma_ratio_Mtot']
    Sigma_ratio_q = rff_hyperparams['Sigma_ratio_q']
    Sigma_sig_mu_chi = rff_hyperparams['Sigma_sig_mu_chi']
    Sigma_sig_logsig_chi = rff_hyperparams['Sigma_sig_logsig_chi']
    Sigma_sig_kappa = rff_hyperparams['Sigma_sig_kappa']

    ############################
    # Sample our hyperparameters
    ############################

    # Sample over gaussian process means and std devs for rate, mu_chi, logsig_chi, and kappa
    rate_gp_mu = numpyro.sample("rate_gp_mu", dist.Normal(0, 10))
    rate_gp_sigma = numpyro.sample("rate_gp_sigma", dist.HalfNormal(Sigma_sig))
    mu_chi_gp_mu = numpyro.sample("mu_chi_gp_mu", dist.Normal(0, 1))
    mu_chi_gp_sigma = numpyro.sample("mu_chi_gp_sigma", dist.HalfNormal(Sigma_sig_mu_chi))
    logsig_chi_gp_mu = numpyro.sample("logsig_chi_gp_mu", dist.Normal(0, 1))
    logsig_chi_gp_sigma = numpyro.sample("logsig_chi_gp_sigma", dist.HalfNormal(Sigma_sig_logsig_chi))
    kappa_gp_mu = numpyro.sample("kappa_gp_mu", dist.Normal(0, 4))
    kappa_gp_sigma = numpyro.sample("kappa_gp_sigma", dist.HalfNormal(Sigma_sig_kappa))

    # Length scales, shared between rate, mu_chi, logsig_chi, and kappa
    ln_l_Mtot = numpyro.sample("gp_ln_l_Mtot", dist.Normal(Mu_ln_tau_Mtot, Sigma_ln_tau_Mtot))
    l_Mtot = numpyro.deterministic("gp_l_Mtot", jnp.exp(ln_l_Mtot))  
    ln_l_q = numpyro.sample("gp_ln_l_q", dist.Normal(Mu_ln_tau_q, Sigma_ln_tau_q))
    l_q = numpyro.deterministic("gp_l_q", jnp.exp(ln_l_q))  

    # Rescale RFF frequencies (shared) and draw fourier coefficients for rate, mu_chi, logsig_chi, and kappa
    # `omegas` is an array of shape (M, 2), while all `a` and `b`
    # are of shape (M,)
    M = epsilon_RFFs.shape[0]
    omegas = numpyro.deterministic("RFF_omegas", epsilon_RFFs / jnp.array([l_Mtot, l_q]))
    rate_RFF_a = numpyro.sample("rate_RFF_a", dist.Normal(jnp.zeros(M), jnp.ones(M)))
    rate_RFF_b = numpyro.sample("rate_RFF_b", dist.Normal(jnp.zeros(M), jnp.ones(M)))
    mu_chi_RFF_a = numpyro.sample("mu_chi_RFF_a", dist.Normal(jnp.zeros(M), jnp.ones(M)))
    mu_chi_RFF_b = numpyro.sample("mu_chi_RFF_b", dist.Normal(jnp.zeros(M), jnp.ones(M)))
    logsig_chi_RFF_a = numpyro.sample("logsig_chi_RFF_a", dist.Normal(jnp.zeros(M), jnp.ones(M)))
    logsig_chi_RFF_b = numpyro.sample("logsig_chi_RFF_b", dist.Normal(jnp.zeros(M), jnp.ones(M)))
    kappa_RFF_a = numpyro.sample("kappa_RFF_a", dist.Normal(jnp.zeros(M), jnp.ones(M)))
    kappa_RFF_b = numpyro.sample("kappa_RFF_b", dist.Normal(jnp.zeros(M), jnp.ones(M)))

    # Stack coefficients as columns of shape (M, 4), so that all four RFFs can share
    # a single feature evaluation. Order must match the unpacking of `rff_sum` below
    RFF_a_all = jnp.stack([rate_RFF_a, mu_chi_RFF_a, logsig_chi_RFF_a, kappa_RFF_a], axis=1)
    RFF_b_all = jnp.stack([rate_RFF_b, mu_chi_RFF_b, logsig_chi_RFF_b, kappa_RFF_b], axis=1)


    ###############################
    # Expected number of detections
    ###############################

    # Read out found injections
    Xeff_det = injectionDict['Xeff']
    m1_det = injectionDict['m1']
    m2_det = injectionDict['m2']
    z_det = injectionDict['z']
    dVdz_det = injectionDict['dVdz']
    p_draw = injectionDict['p_m1_m2_z_Xeff']

    # Construct total mass and mass ratio
    Mtot_det = m1_det + m2_det
    log_Mtot_det = jnp.log(Mtot_det)
    q_det = m2_det/m1_det
    x_det = jnp.array([log_Mtot_det, q_det])

    # Sum Fourier features in chunks, without building the full (M, n_inj) feature arrays
    f_rate_det, f_mu_chi_det, f_logsig_chi_det, f_kappa_det = rff_sum(x_det, omegas, RFF_a_all, RFF_b_all)
    R_Mtot_q_det = jnp.exp(rate_gp_sigma/jnp.sqrt(M)*f_rate_det + rate_gp_mu)/Mtot_det
    R_m1_m2_det = R_Mtot_q_det * (Mtot_det/m1_det**2)

    # Mean effective spin, mapped onto (-1, 1)
    mu_chi_det = 2.*expit(mu_chi_gp_sigma/jnp.sqrt(M)*f_mu_chi_det + mu_chi_gp_mu) - 1.

    # Log effective spin width, mapped onto (-1.5, 0.5)
    logsig_chi_det = 2.*expit(logsig_chi_gp_sigma/jnp.sqrt(M)*f_logsig_chi_det + logsig_chi_gp_mu) - 1.5

    # Redshift power-law index (unbounded)
    kappa_det = kappa_gp_sigma/jnp.sqrt(M)*f_kappa_det + kappa_gp_mu

    # Additional distributions
    p_Xeff_det = truncatedNormal(Xeff_det, mu_chi_det, 10.**logsig_chi_det, -1, 1)
    f_z_det = dVdz_det*(1.+z_det)**(kappa_det-1.)
    f_z_norm_det = (1.+0.2)**kappa_det
    R_pop_det = (R_m1_m2_det)*(f_z_det/f_z_norm_det)*p_Xeff_det

    # Form ratio of proposed weights over draw weights
    obs_time_in_years = injectionDict['time']/(365.25*24*3600)
    inj_weights = injectionDict['mixture_weights']*R_pop_det/(p_draw/obs_time_in_years)
    
    # As a fit diagnostic, compute effective number of injections
    Nexp, nEff_inj, variance_Nexp = monteCarloIntegralAndDiagnostics(inj_weights, injectionDict['nTrials'])
    nObs = 1.0*flatSampleDict['n_per_event'].size
    numpyro.deterministic("nEff_inj_per_event", nEff_inj/nObs) 
    numpyro.factor("rate", -Nexp)


    ###############################
    # Individual event likelihoods
    ###############################
    
    # Read out flattened posterior samples, concatenated across all events
    m1_samples = flatSampleDict['m1']
    m2_samples = flatSampleDict['m2']
    z_samples = flatSampleDict['z']
    dVdz_samples = flatSampleDict['dVc_dz']
    Xeff_samples = flatSampleDict['Xeff']
    priors = flatSampleDict['z_prior']*flatSampleDict['Xeff_priors']

    # Construct total mass and mass ratio
    Mtot_samples = m1_samples + m2_samples
    log_Mtot_samples = jnp.log(Mtot_samples)
    q_samples = m2_samples/m1_samples
    x_samples = jnp.array([log_Mtot_samples, q_samples])

    # Sum Fourier features in chunks, over all events' samples at once
    f_rate_samples, f_mu_chi_samples, f_logsig_chi_samples, f_kappa_samples = rff_sum(x_samples, omegas, RFF_a_all, RFF_b_all)
    R_Mtot_q = jnp.exp(rate_gp_sigma/jnp.sqrt(M)*f_rate_samples + rate_gp_mu)/Mtot_samples
    R_m1_m2 = R_Mtot_q*(Mtot_samples/m1_samples**2)

    # Mean effective spin, mapped onto (-1, 1)
    mu_chi_samples = 2.*expit(mu_chi_gp_sigma/jnp.sqrt(M)*f_mu_chi_samples + mu_chi_gp_mu) - 1.

    # Log effective spin width, mapped onto (-1.5, 0.5)
    logsig_chi_samples = 2.*expit(logsig_chi_gp_sigma/jnp.sqrt(M)*f_logsig_chi_samples + logsig_chi_gp_mu) - 1.5

    # Redshift power-law index (unbounded)
    kappa_samples = kappa_gp_sigma/jnp.sqrt(M)*f_kappa_samples + kappa_gp_mu

    # Additional dimensions
    p_Xeff = truncatedNormal(Xeff_samples, mu_chi_samples, 10.**logsig_chi_samples, -1, 1)
    f_z = dVdz_samples*(1.+z_samples)**(kappa_samples-1.)
    f_z_norm = (1.+0.2)**kappa_samples
    R_pop = (R_m1_m2)*(f_z/f_z_norm)*p_Xeff

    # Monte Carlo averages within each event, allowing different sample counts per event
    mc_weights = R_pop/priors
    likelihoods, n_effs, variances = perEventMonteCarloIntegralAndDiagnostics(
                        mc_weights, flatSampleDict['event_ids'], flatSampleDict['n_per_event'])
    log_ps = jnp.log(likelihoods)
    variance_lnLs = variances/likelihoods**2

    # As a diagnostic, save minimum number of effective samples across all events
    min_log_neff = numpyro.deterministic('min_log_neff', jnp.min(jnp.log10(n_effs)))
    numpyro.deterministic("logL_variance_events", variance_lnLs) 
    numpyro.deterministic("logL_variance_selection", variance_Nexp) 
    logL_variance = numpyro.deterministic("logL_variance", jnp.sum(variance_lnLs) + variance_Nexp) 

    # Penalize 
    if var_threshold is not None:
        numpyro.factor("logL_variance_penalty", jnp.log(1./(1.+(logL_variance/var_threshold)**60.))) 

    # Add ratio  (if sigma/l get too large, penalizes by giving it a low probability) 
    numpyro.factor("ratio_penalty_Mtot", dist.Normal(0, Sigma_ratio_Mtot).log_prob(rate_gp_sigma/l_Mtot))
    numpyro.factor("ratio_penalty_q", dist.Normal(0, Sigma_ratio_q).log_prob(rate_gp_sigma/l_q))

    # Tally log-likelihoods across our catalog
    numpyro.factor("logp", jnp.sum(log_ps))
