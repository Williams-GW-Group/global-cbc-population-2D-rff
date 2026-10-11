import numpyro
import numpyro.distributions as dist
import jax.numpy as jnp
from jax import random
from jax import vmap
import numpy as np

from gwpoptools.models import * 
from gwpoptools.sampling_utils import * 
from gwpoptools.gaussianprocess_utils import * 
from gwpoptools.mass_models import *
from gwpoptools.spin_models import *
from gwpoptools.redshift_models import *

tmp_min = 3.

def rff_1D_spins_kappa_beta(sampleDict, injectionDict, epsilon_RFFs, Sigma_sig, Mu_ln_tau, Sigma_ln_tau, Sigma_ratio, var_threshold=None):

    """
    Baseline population model.

    Contents:
        * Primary mass: Power Law + Peak
        * Mass ratio: Power law conditioned on primary mass
        * Spin magnitude: Truncated normal
        * Spin tilt: Truncated normal in cos(tilt)
        * Redshift: Power law in (1+z)

    Parameters
    ----------
    sampleDict : dict
        Precomputed dictionary containing posterior samples for each event in our catalog
    injectionDict : dict
        Precomputed dictionary containing successfully recovered injections
    """
    
    ############################
    # Sample our hyperparameters
    ############################

    # Sample over gaussian process mean, std dev, and scale
    mu = numpyro.sample("gp_mu", dist.Normal(0, 10))
    sigma = numpyro.sample("gp_sigma", dist.HalfNormal(Sigma_sig))
    ln_l = numpyro.sample("gp_ln_l", dist.Normal(Mu_ln_tau, Sigma_ln_tau))
    l = numpyro.deterministic("gp_l", jnp.exp(ln_l))  

    # Rescale RFF frequencies and draw fourier coefficients
    M = epsilon_RFFs.size
    omegas = numpyro.deterministic("RFF_omegas", epsilon_RFFs / l)
    a = numpyro.sample("RFF_a_m1", dist.Normal(jnp.zeros(M), jnp.ones(M)))
    b = numpyro.sample("RFF_b_m1", dist.Normal(jnp.zeros(M), jnp.ones(M))) 

    # Mass ratio and redshift
    bq = numpyro.sample("bq", dist.Normal(0, 3))
    kappa = numpyro.sample("kappa", dist.Normal(0, 5))

    # Spins
    mu_chi = sampleUniformFromLogit("mu_chi",0,1)
    logsig_chi = sampleUniformFromLogit("logsig_chi",-1.5,0)

    # Normalization
    f_z_norm = (1.+0.2)**kappa


    ###############################
    # Expected number of detections
    ###############################

    # Read out found injections
    Xeff_det = injectionDict['Xeff']
    m1_det = injectionDict['m1']
    log_m1_det = injectionDict['log_m1']
    m2_det = injectionDict['m2']
    z_det = injectionDict['z']
    dVdz_det = injectionDict['dVdz']
    p_draw = injectionDict['p_m1_m2_z_Xeff']

    # Construct arrays of scaled Fourier features and combine
    omegas_times_m1_det = jnp.outer(omegas, log_m1_det)
    cosine_vals_det = jnp.cos(omegas_times_m1_det)
    sine_vals_det = jnp.sin(omegas_times_m1_det)
    R_m1_det = (jnp.exp(sigma/jnp.sqrt(M) * (a.dot(cosine_vals_det) + b.dot(sine_vals_det)) + mu)) / m1_det

    # Additional distributions
    p_m2_det = truncatedPowerLaw(m2_det, bq, tmp_min, m1_det)
    p_Xeff_det = truncatedNormal(Xeff_det, mu_chi, 10.**logsig_chi, -1, 1)
    f_z_det = dVdz_det*(1.+z_det)**(kappa-1.)
    R_pop_det = (R_m1_det)*p_m2_det*(f_z_det/f_z_norm)*p_Xeff_det

    # Form ratio of proposed weights over draw weights
    obs_time_in_years = injectionDict['time']/(365.25*24*3600)
    inj_weights = injectionDict['mixture_weights']*R_pop_det/(p_draw/obs_time_in_years)
    
    # As a fit diagnostic, compute effective number of injections
    Nexp, nEff_inj, variance_Nexp = monteCarloIntegralAndDiagnostics(inj_weights, injectionDict['nTrials'])
    nObs = 1.0*len(sampleDict) 
    numpyro.deterministic("nEff_inj_per_event", nEff_inj/nObs) 
    numpyro.factor("rate", -Nexp)


    ###############################
    # Individual event likelihoods
    ###############################
    
    # This function defines the per-event log-likelihood
    def logp(m1_sample, log_m1_sample, m2_sample, z_sample, dVdz_sample, Xeff_sample, priors):

        # Evaluate arrays of Fourier features and combine
        omegas_times_m1_sample = jnp.outer(omegas, log_m1_sample)
        cosine_vals_sample = jnp.cos(omegas_times_m1_sample)
        sine_vals_sample = jnp.sin(omegas_times_m1_sample)
        R_m1 = (jnp.exp(sigma/jnp.sqrt(M) * (a.dot(cosine_vals_sample) + b.dot(sine_vals_sample)) + mu)) / m1_sample 
        
        # Additional dimensions
        p_m2 = truncatedPowerLaw(m2_sample, bq, tmp_min, m1_sample)
        p_Xeff = truncatedNormal(Xeff_sample, mu_chi, 10.**logsig_chi, -1, 1)
        f_z = dVdz_sample*(1.+z_sample)**(kappa-1.)
        R_pop = (R_m1)*p_m2*(f_z/f_z_norm)*p_Xeff

        # Compute effective number of samples and return log-likelihood
        mc_weights = R_pop/priors
        likelihood, n_eff, variance = monteCarloIntegralAndDiagnostics(mc_weights, mc_weights.size) 
        variance_lnL = variance / likelihood**2   
        return jnp.log(likelihood), n_eff, variance_lnL 
    
    # Map the log-likelihood function over each event in our catalog
    log_ps, n_effs, variance_lnLs = vmap(logp)(
                        jnp.array([sampleDict[k]['m1'] for k in sampleDict]),
                        jnp.array([sampleDict[k]['log_m1'] for k in sampleDict]), # add this 
                        jnp.array([sampleDict[k]['m2'] for k in sampleDict]),
                        jnp.array([sampleDict[k]['z'] for k in sampleDict]),
                        jnp.array([sampleDict[k]['dVc_dz'] for k in sampleDict]),
                        jnp.array([sampleDict[k]['Xeff'] for k in sampleDict]),
                        jnp.array([sampleDict[k]['z_prior']*sampleDict[k]['Xeff_priors'] for k in sampleDict]))
        
    # As a diagnostic, save minimum number of effective samples across all events
    min_log_neff = numpyro.deterministic('min_log_neff', jnp.min(jnp.log10(n_effs)))
    numpyro.deterministic("logL_variance_events", variance_lnLs) 
    numpyro.deterministic("logL_variance_selection", variance_Nexp) 
    logL_variance = numpyro.deterministic("logL_variance", jnp.sum(variance_lnLs) + variance_Nexp) 

    # Penalize 
    if var_threshold is not None:
        numpyro.factor("logL_variance_penalty", jnp.log(1./(1.+(logL_variance/var_threshold)**60.))) 

    # Add ratio  (if sigma/l get too large, penalizes by giving it a low probability) 
    numpyro.factor("ratio_penalty", dist.Normal(0, Sigma_ratio).log_prob(sigma/l))

    # Tally log-likelihoods across our catalog
    numpyro.factor("logp", jnp.sum(log_ps))
