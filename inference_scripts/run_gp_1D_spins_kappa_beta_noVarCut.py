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
from gwpoptools.sampling_utils import build_interpolation_map
import sys
import argparse
print(jax.devices())

sys.path.append('./../code/')
from getData import *
from gp_1D_spins_kappa_beta import gp_1D_spins_kappa_beta 

parser = argparse.ArgumentParser()
parser.add_argument("--sample_limit", type=int, default=3000)
parser.add_argument("--injection_limit", type=int, default=600000)
parser.add_argument("--Psi_max", type=float, default=1e6)
parser.add_argument("--Psi_event", type=float, default=2.0)
#parser.add_argument("--gp_length", type=float, default=1.0)
parser.add_argument("--np_seed", type=int, default=42)
parser.add_argument("--jax_seed", type=int, default=111)
args = parser.parse_args()

import numpy as np
np.random.seed(args.np_seed)

sample_limit = args.sample_limit
injection_limit = args.injection_limit
dPsi_max = args.Psi_max
dPsi_event = args.Psi_event

# Get dictionaries holding injections and posterior samples
injectionDict = getInjections(sample_limit=1400000)
sampleDict = getSamples(sample_limit=4000)

# Precompute log masses outside the model
injectionDict['log_m1'] = np.log(injectionDict['m1'])
for k in sampleDict:
    sampleDict[k]['log_m1'] = np.log(sampleDict[k]['m1'])

# Precompute log-mass grid and interpolation weight matrix
ln_m1_grid = jnp.linspace(jnp.log(3.), jnp.log(1000), 300)
injectionDict['lnm1_interp_weights'] = build_interpolation_map(ln_m1_grid, injectionDict['log_m1'])
for k in sampleDict:
    sampleDict[k]['lnm1_interp_weights'] = build_interpolation_map(ln_m1_grid, sampleDict[k]['log_m1'])

# Compute prior parameters for GP on m1
N_events = len(sampleDict) 
deltaX = np.log(1000./3.0)   
Sigma_sig, Mu_ln_tau, Sigma_ln_tau, Sigma_ratio = compute_gp_prior_params(np.log(dPsi_max), np.log(dPsi_event), deltaX, N_events)

# Set up NUTS sampler over our likelihood
kernel = NUTS(gp_1D_spins_kappa_beta)
mcmc = MCMC(kernel, num_warmup=500, num_samples=1000, num_chains=nChains)

# Choose a random key and run over our model
rng_key = random.PRNGKey(args.jax_seed)
rng_key,rng_key_ = random.split(rng_key)
mcmc.run(rng_key_, sampleDict, injectionDict, Sigma_sig, Mu_ln_tau, Sigma_ln_tau, Sigma_ratio, ln_m1_grid)
mcmc.print_summary()

# Save data
data = az.from_numpyro(mcmc)
data.to_netcdf("/shared/tac7/repositories/spins-redshift-2D-gp/output/gp_1D_spins_kappa_beta_moreSamples_correctLog_PsiMax_{0:.0e}_PsiEvent_{1:.1f}.cdf".format(dPsi_max, dPsi_event))
