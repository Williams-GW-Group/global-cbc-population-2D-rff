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
from gp_1D_spins_kappa_beta_noVarCut import gp_1D_spins_kappa_beta 

parser = argparse.ArgumentParser()
parser.add_argument("--M", type=int, default=100)
parser.add_argument("--sample_limit", type=int, default=3000)
parser.add_argument("--injection_limit", type=int, default=60000)
parser.add_argument("--Psi_max", type=float, default=1e6)
parser.add_argument("--Psi_event", type=float, default=2.0)
parser.add_argument("--np_seed", type=int, default=42)
parser.add_argument("--jax_seed", type=int, default=111)
args = parser.parse_args()

import numpy as np
np.random.seed(args.np_seed)

M = args.M
sample_limit = args.sample_limit
injection_limit = args.injection_limit
Psi_max = args.Psi_max
Psi_event = args.Psi_event

# Get dictionaries holding injections and posterior samples
injectionDict = getInjections(sample_limit=600000)
sampleDict = getSamples(sample_limit=3000)

# Precompute log masses outside the model
injectionDict['log_m1'] = np.log(injectionDict['m1'])
for k in sampleDict:
    sampleDict[k]['log_m1'] = np.log(sampleDict[k]['m1'])

# Compute prior parameters for GP on m1
N_events = len(sampleDict) 
dPsi_max = np.log(10**6)      
dPsi_event = np.log(2.)
deltaX = np.log(300./3.0)   
Sigma_sig, Mu_ln_tau, Sigma_ln_tau, Sigma_ratio = compute_gp_prior_params(dPsi_max, dPsi_event, deltaX, N_events)

# Draw unscaled RFF frequencies
M = 100
epsilon_RFFs = np.random.normal(0, 1, size=M)

# Set up NUTS sampler over our likelihood
kernel = NUTS(gp_1D_spins_kappa_beta)
mcmc = MCMC(kernel,num_warmup=100,num_samples=10,num_chains=nChains)

# Choose a random key and run over our model
rng_key = random.PRNGKey(args.jax_seed)
rng_key,rng_key_ = random.split(rng_key)
mcmc.run(rng_key_, sampleDict, injectionDict, epsilon_RFFs, Sigma_sig, Mu_ln_tau, Sigma_ln_tau, Sigma_ratio)
mcmc.print_summary()

# Save data
data = az.from_numpyro(mcmc)
data.to_netcdf("/shared/tac7/repositories/spins-redshift-2D-gp/output/gp_1D_spins_kappa_beta.cdf")
