import json
from datetime import datetime, timezone
import h5py
import sys
import numpy as np

sys.path.append("./../code/")
from utils import pool_draws

# Open and merge netCDF files
data = pool_draws([\
    "rff_2D_allTypes_261202_PsiMax_1e+05_PsiEvent_1.3_M_400_npseed_11_jaxseed_17_var_None.cdf",
    "rff_2D_allTypes_261202_PsiMax_1e+05_PsiEvent_1.3_M_400_npseed_11_jaxseed_18_var_None.cdf"
    ])
samps = data.posterior.to_dataset().stack(draws=("chain", "draw"))

# Save hdf file
with h5py.File("rff_allTypes_261202_PsiMax_1e+05_PsiEvent_1.3_M_400_var_None.h5", "w") as f:

    # File-level attributes
    f.attrs["author"] = "Tom Callister"
    f.attrs["created_utc"] = datetime.now(timezone.utc).isoformat()
    f.attrs["zenodo_doi"] = "10.5281/zenodo.24910907"
    f.attrs["created_by"] = "make_h5_allTypes_261202_PsiMax_1e+05_PsiEvent_1.3_M_400_var_None.py"

    # Posterior
    post = f.create_group("posterior")

    # Global parameters
    post.create_dataset("RFF_wavevectors", data=np.transpose(samps.RFF_omegas.values, (2, 0, 1)))
    post.create_dataset("gp_l_lnMtot", data=samps.gp_l_Mtot.values)
    post.create_dataset("gp_l_q", data=samps.gp_l_q.values)

    # Rate RFF params
    post.create_dataset("rate_RFF_a", data=np.transpose(samps.rate_RFF_a.values))
    post.create_dataset("rate_RFF_b", data=np.transpose(samps.rate_RFF_b.values))
    post.create_dataset("rate_gp_mu", data=samps.rate_gp_mu.values)
    post.create_dataset("rate_gp_sigma", data=samps.rate_gp_sigma.values)

    # Kappa RFF params
    post.create_dataset("kappa_RFF_a", data=np.transpose(samps.kappa_RFF_a.values))
    post.create_dataset("kappa_RFF_b", data=np.transpose(samps.kappa_RFF_b.values))
    post.create_dataset("kappa_gp_mu", data=samps.kappa_gp_mu.values)
    post.create_dataset("kappa_gp_sigma", data=samps.kappa_gp_sigma.values)

    # Mean Chi RFF params
    post.create_dataset("mu_chi_RFF_a", data=np.transpose(samps.mu_chi_RFF_a.values))
    post.create_dataset("mu_chi_RFF_b", data=np.transpose(samps.mu_chi_RFF_b.values))
    post.create_dataset("mu_chi_gp_mu", data=samps.mu_chi_gp_mu.values)
    post.create_dataset("mu_chi_gp_sigma", data=samps.mu_chi_gp_sigma.values)

    # Logsig Chi RFF params
    post.create_dataset("logsig_chi_RFF_a", data=np.transpose(samps.logsig_chi_RFF_a.values))
    post.create_dataset("logsig_chi_RFF_b", data=np.transpose(samps.logsig_chi_RFF_b.values))
    post.create_dataset("logsig_chi_gp_mu", data=samps.logsig_chi_gp_mu.values)
    post.create_dataset("logsig_chi_gp_sigma", data=samps.logsig_chi_gp_sigma.values)

    # Sampling stats
    post.create_dataset("log_likelihood_variance", data=samps.logL_variance.values)
    post.create_dataset("min_log_neff", data=samps.min_log_neff.values)
    post.create_dataset("nEff_inj_per_event", data=samps.nEff_inj_per_event.values)


