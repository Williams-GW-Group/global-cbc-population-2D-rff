import numpyro
nChains = 1
numpyro.set_host_device_count(nChains)
numpyro.set_platform(platform='cuda')
from numpyro.infer import NUTS,MCMC
import jax
jax.config.update("jax_enable_x64", True)
from jax import random
import jax.numpy as jnp
import arviz as az
from gwpoptools.gaussianprocess_utils import compute_gp_prior_params
import sys
import argparse
print(jax.devices())

sys.path.append('./../code/')
from getData import *
from rff_2D_all import rff_2D_spins_kappa
from checkpoint_utils import run_with_checkpoints

parser = argparse.ArgumentParser()
parser.add_argument("--M", type=int, default=100)
parser.add_argument("--sample_limit", type=int, default=4000)
parser.add_argument("--injection_limit", type=int, default=1400000)
parser.add_argument("--Psi_max", type=float, default=1e6)
parser.add_argument("--Psi_event", type=float, default=2.0)
parser.add_argument("--np_seed", type=int, default=42)
parser.add_argument("--jax_seed", type=int, default=111)
parser.add_argument("--max_tree_depth", type=int, default=9)
parser.add_argument("--num_warmup", type=int, default=500)
parser.add_argument("--num_samples", type=int, default=1000)
parser.add_argument("--var_threshold", type=float, default=None)
parser.add_argument("--n_stride_save", type=int, default=100)
parser.add_argument("--resume", type=str, default=None)
args = parser.parse_args()

import numpy as np
np.random.seed(args.np_seed)

M = args.M
sample_limit = args.sample_limit
injection_limit = args.injection_limit
dPsi_max = args.Psi_max
dPsi_event = args.Psi_event
n_stride_save = min(args.n_stride_save, args.num_samples)

# Get dictionaries holding injections and posterior samples
injectionDict = getInjections(sample_limit=args.injection_limit, min_mass=1.)
sampleDict = getSamples(sample_limit=args.sample_limit, bbh_only=False, min_mass=1.)
flatSampleDict = flattenSamples(sampleDict)

# Compute prior parameters for GP over lnM and q
# Note the different scales in each dimension; the difference in scales
# will yield different priors on `ln_tau` and `sigma/tau` ratios.
# `Sigma_sig` depends only on `dPsi_max` and so is identical between parameters
N_events = len(sampleDict) 
deltaX_lnM = np.log(1000./1.0)   
deltaX_q = 1.   
Sigma_sig, Mu_ln_tau_lnM, Sigma_ln_tau_lnM, Sigma_ratio_lnM = compute_gp_prior_params(np.log(dPsi_max), np.log(dPsi_event), deltaX_lnM, N_events)
Sigma_sig, Mu_ln_tau_q, Sigma_ln_tau_q, Sigma_ratio_q = compute_gp_prior_params(np.log(dPsi_max), np.log(dPsi_event), deltaX_q, N_events)

# Bundle RFF hyperprior parameters for the likelihood
rff_hyperparams = {
    'Sigma_sig': Sigma_sig,
    'Mu_ln_tau_Mtot': Mu_ln_tau_lnM,
    'Sigma_ln_tau_Mtot': Sigma_ln_tau_lnM,
    'Mu_ln_tau_q': Mu_ln_tau_q,
    'Sigma_ln_tau_q': Sigma_ln_tau_q,
    'Sigma_ratio_Mtot': Sigma_ratio_lnM,
    'Sigma_ratio_q': Sigma_ratio_q,
    'Sigma_sig_mu_chi': 2.,
    'Sigma_sig_logsig_chi': 2.,
    'Sigma_sig_kappa': 3.,
}

# Draw unscaled RFF frequencies
epsilon_RFFs = np.random.normal(0, 1, size=(M, 2))

# Set up NUTS sampler over our likelihood
kernel = NUTS(rff_2D_spins_kappa, max_tree_depth=args.max_tree_depth)
mcmc = MCMC(kernel,num_warmup=args.num_warmup,num_samples=n_stride_save,num_chains=nChains)

# Choose a random key (only used for warmup; a resumed run carries its own key)
rng_key = random.PRNGKey(args.jax_seed)
rng_key,rng_key_ = random.split(rng_key)

# Run settings, checked against any checkpoint we resume from
meta = {
    'M': M,
    'sample_limit': args.sample_limit,
    'injection_limit': args.injection_limit,
    'Psi_max': dPsi_max,
    'Psi_event': dPsi_event,
    'np_seed': args.np_seed,
    'jax_seed': args.jax_seed,
    'epsilon_RFFs': epsilon_RFFs,
    'var_threshold': args.var_threshold,
    'max_tree_depth': args.max_tree_depth
}

# Output filepath
if args.var_threshold is None:
    var_string = "None"
else:
    var_string = "{0:.1f}".format(args.var_threshold)
out_base = "/shared/tac7/repositories/spins-redshift-2D-gp/output/rff_2D_allTypes_PsiMax_{0:.0e}_PsiEvent_{1:.1f}_M_{2}_npseed_{3}_var_{4}".format(\
        dPsi_max, dPsi_event, M, args.np_seed, var_string)

# Run over our model, saving chain and sampler state every n_stride_save draws
model_args = (flatSampleDict, injectionDict, epsilon_RFFs, rff_hyperparams, args.var_threshold)
data = run_with_checkpoints(mcmc, rng_key_, model_args, out_base, meta,
                            args.num_samples, n_stride_save, resume=args.resume)
