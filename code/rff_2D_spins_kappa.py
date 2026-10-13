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

def rff_2D_spins_kappa(sampleDict, injectionDict, epsilon_RFFs, Sigma_sig, Mu_ln_tau_Mtot, Sigma_ln_tau_Mtot, Mu_ln_tau_q, Sigma_ln_tau_q, Sigma_ratio_Mtot, Sigma_ratio_q, var_threshold=None):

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
    ln_l_Mtot = numpyro.sample("gp_ln_l_Mtot", dist.Normal(Mu_ln_tau_Mtot, Sigma_ln_tau_Mtot))
    l_Mtot = numpyro.deterministic("gp_l_Mtot", jnp.exp(ln_l_Mtot))  
    ln_l_q = numpyro.sample("gp_ln_l_q", dist.Normal(Mu_ln_tau_q, Sigma_ln_tau_q))
    l_q = numpyro.deterministic("gp_l_q", jnp.exp(ln_l_q))  

    # Rescale RFF frequencies and draw fourier coefficients
    # `omegas` is an array of shape (M, 2), while `a` and `b`
    # are of shape (M,)
    M = epsilon_RFFs.shape[0]
    omegas = numpyro.deterministic("RFF_omegas", epsilon_RFFs / jnp.array([l_Mtot, l_q]))
    a = numpyro.sample("RFF_a_m1", dist.Normal(jnp.zeros(M), jnp.ones(M)))
    b = numpyro.sample("RFF_b_m1", dist.Normal(jnp.zeros(M), jnp.ones(M))) 

    # Redshift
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
    m2_det = injectionDict['m2']
    z_det = injectionDict['z']
    dVdz_det = injectionDict['dVdz']
    p_draw = injectionDict['p_m1_m2_z_Xeff']

    # Construct total mass and mass ratio
    Mtot_det = m1_det + m2_det
    log_Mtot_det = jnp.log(Mtot_det)
    q_det = m2_det/m1_det

    # Construct arrays of scaled Fourier features and combine
    RFF_arg = omegas @ jnp.array([log_Mtot_det, q_det]) # (M, n_inj)
    cosine_vals_det = jnp.cos(RFF_arg)
    sine_vals_det = jnp.sin(RFF_arg)
    R_Mtot_q_det = (jnp.exp(sigma/jnp.sqrt(M) * (a.dot(cosine_vals_det) + b.dot(sine_vals_det)) + mu)) / Mtot_det
    R_m1_m2_det = R_Mtot_q_det * (Mtot_det/m1_det**2)

    # Additional distributions
    p_Xeff_det = truncatedNormal(Xeff_det, mu_chi, 10.**logsig_chi, -1, 1)
    f_z_det = dVdz_det*(1.+z_det)**(kappa-1.)
    R_pop_det = (R_m1_m2_det)*(f_z_det/f_z_norm)*p_Xeff_det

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
    def logp(m1_sample, m2_sample, z_sample, dVdz_sample, Xeff_sample, priors):

        # Compute total mass and mass ratio
        Mtot_sample = m1_sample + m2_sample
        log_Mtot_sample = jnp.log(Mtot_sample)
        q_sample = m2_sample/m1_sample

        # Evaluate arrays of Fourier features and combine
        RFF_arg = omegas @ jnp.array([log_Mtot_sample, q_sample])
        cosine_vals_sample = jnp.cos(RFF_arg)
        sine_vals_sample = jnp.sin(RFF_arg)
        R_Mtot_q = (jnp.exp(sigma/jnp.sqrt(M) * (a.dot(cosine_vals_sample) + b.dot(sine_vals_sample)) + mu)) / Mtot_sample
        R_m1_m2 = R_Mtot_q * (Mtot_sample / m1_sample**2)
        
        # Additional dimensions
        p_Xeff = truncatedNormal(Xeff_sample, mu_chi, 10.**logsig_chi, -1, 1)
        f_z = dVdz_sample*(1.+z_sample)**(kappa-1.)
        R_pop = (R_m1_m2)*(f_z/f_z_norm)*p_Xeff

        # Compute effective number of samples and return log-likelihood
        mc_weights = R_pop/priors
        likelihood, n_eff, variance = monteCarloIntegralAndDiagnostics(mc_weights, mc_weights.size) 
        variance_lnL = variance / likelihood**2   
        return jnp.log(likelihood), n_eff, variance_lnL 
    
    # Map the log-likelihood function over each event in our catalog
    log_ps, n_effs, variance_lnLs = vmap(logp)(
                        jnp.array([sampleDict[k]['m1'] for k in sampleDict]),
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
    numpyro.factor("ratio_penalty_Mtot", dist.Normal(0, Sigma_ratio_Mtot).log_prob(sigma/l_Mtot))
    numpyro.factor("ratio_penalty_q", dist.Normal(0, Sigma_ratio_q).log_prob(sigma/l_q))

    # Tally log-likelihoods across our catalog
    numpyro.factor("logp", jnp.sum(log_ps))
