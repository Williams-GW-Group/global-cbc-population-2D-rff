import os
import pickle
import jax
import numpy as np
import arviz as az
import xarray as xr


def save_checkpoint(path: str, state, n_draws: int, cdf_path: str, meta: dict) -> None:

    """
    Helper function to checkpoing numpyro run.
    Pickles the current sampler and chain, alongside bookkeeping
    needed to later resume sampling.

    The pickle is first written to a temporary file and then moved into place,
    so that a job killed mid-write cannot corrupt an existing checkpoint.

    Parameters
    ----------
    path : str
        Destination of the pickled checkpoint
    state : numpyro.infer.hmc.HMCState
        Sampler state, e.g. `mcmc.post_warmup_state` or `mcmc.last_state`
    n_draws : int
        Number of posterior draws already saved to `cdf_path` (0 if warmup-only)
    cdf_path : str
        Location of the netcdf file holding the cumulative posterior chain
    meta : dict
        Run settings (e.g. seeds, M, epsilon_RFFs), checked for consistency on resume
    """

    # Move state off of the GPU so that it can be pickled
    checkpoint = {
        'state': jax.device_get(state),
        'n_draws': n_draws,
        'cdf_path': cdf_path,
        'meta': meta,
    }

    # Write to temporary file, then atomically replace
    tmp_path = path + '.tmp'
    with open(tmp_path, 'wb') as f:
        pickle.dump(checkpoint, f)
    os.replace(tmp_path, path)


def load_checkpoint(path: str) -> dict:

    """
    Helper function to load a pickled checkpoint, as written by `save_checkpoint`

    Parameters
    ----------
    path : str
        Location of pickled checkpoint

    Returns
    -------
    dict
        Checkpoint, with keys 'state', 'n_draws', 'cdf_path', and 'meta'
    """

    with open(path, 'rb') as f:
        return pickle.load(f)


def check_meta(saved: dict, current: dict) -> None:

    """
    Helper function to verify that the run settings stored in a checkpoint
    match those of the current run.

    Parameters
    ----------
    saved : dict
        Run settings stored in checkpoint
    current : dict
        Run settings of the current run
    """

    # Compare each setting; np.array_equal also handles arrays like epsilon_RFFs
    for key in saved:
        if not np.array_equal(saved[key], current[key]):
            raise ValueError("Checkpoint and current run disagree on '{0}'".format(key))


def concat_draws(data: xr.DataTree, chunk: xr.DataTree) -> xr.DataTree:

    """
    Helper function to append `chunk` to `data` along the draw dimension.
    Needed because ArviZ >= 1.0 no longer provides `az.concat`.

    Parameters
    ----------
    data : xr.DataTree
        Existing cumulative chain
    chunk : xr.DataTree
        New draws to append

    Returns
    -------
    xr.DataTree
        Combined chain, with draw coordinates reset to 0, 1, 2, ...
    """

    # Concatenate each group that has a draw dimension; copy others as-is
    groups = {}
    for name in data.children:
        ds_old = data[name].to_dataset()
        if 'draw' in ds_old.dims:
            ds = xr.concat([ds_old, chunk[name].to_dataset()], dim='draw')
            groups[name] = ds.assign_coords(draw=np.arange(ds.sizes['draw']))
        else:
            groups[name] = ds_old

    combined = xr.DataTree.from_dict(groups)
    combined.attrs = data.attrs
    return combined


def run_with_checkpoints(mcmc, rng_key, model_args: tuple, out_base: str, meta: dict,
                         num_samples: int, n_stride: int, resume: str = None) -> xr.DataTree:

    """
    Function to run numpyro MCMC in chunks of `n_stride` draws, saving the
    cumulative chain and sampler state to disk after each chunk.

    Writes three files:
        * `out_base`.warmup.pkl : Sampler state after warmup (never overwritten)
        * `out_base`.checkpoint.pkl : Sampler state after most recent chunk
        * `out_base`.cdf : Cumulative posterior chain

    Parameters
    ----------
    mcmc : numpyro.infer.MCMC
        MCMC object; `num_samples` is overwritten with `n_stride`
    rng_key : jax.random.PRNGKey
        Random key used for warmup (ignored if resuming)
    model_args : tuple
        Arguments passed to the numpyro model
    out_base : str
        Output path, without file extension
    meta : dict
        Run settings (e.g. seeds, M, epsilon_RFFs), checked for consistency on resume
    num_samples : int
        Number of new draws to add, rounded up to a whole number of chunks
    n_stride : int
        Number of draws between checkpoints
    resume : str, optional
        Path to a pickled checkpoint (warmup or sampling) from which to resume

    Returns
    -------
    xr.DataTree
        Cumulative posterior chain
    """

    cdf_path = out_base + '.cdf'
    warmup_path = out_base + '.warmup.pkl'
    checkpoint_path = out_base + '.checkpoint.pkl'

    if resume:

        # Load checkpoint and restore sampler state
        checkpoint = load_checkpoint(resume)
        check_meta(checkpoint['meta'], meta)
        mcmc.post_warmup_state = checkpoint['state']
        n_draws = checkpoint['n_draws']

        # Reload existing chain, trimming any draws saved after the checkpoint
        if n_draws > 0:
            data = az.from_netcdf(cdf_path).isel(draw=slice(0, n_draws)).load()
        else:
            data = None

    else:

        # Run warmup and save the adapted state
        mcmc.warmup(rng_key, *model_args)
        save_checkpoint(warmup_path, mcmc.post_warmup_state, 0, cdf_path, meta)
        save_checkpoint(checkpoint_path, mcmc.post_warmup_state, 0, cdf_path, meta)
        n_draws = 0
        data = None

    # Sample in chunks of n_stride draws
    mcmc.num_samples = n_stride
    n_chunks = int(np.ceil(num_samples/n_stride))
    for i in range(n_chunks):

        # Continue the chain from the most recent state
        mcmc.run(mcmc.post_warmup_state.rng_key, *model_args)
        mcmc.post_warmup_state = mcmc.last_state

        # Append new draws to cumulative chain
        chunk = az.from_numpyro(mcmc)
        if data is None:
            data = chunk
        else:
            data = concat_draws(data, chunk)
        n_draws += n_stride

        # Save chain first, then sampler state (see `n_draws` in `save_checkpoint`)
        tmp_path = cdf_path + '.tmp'
        data.to_netcdf(tmp_path)
        os.replace(tmp_path, cdf_path)
        save_checkpoint(checkpoint_path, mcmc.post_warmup_state, n_draws, cdf_path, meta)
        print("Chunk {0}/{1} saved; {2} total draws".format(i+1, n_chunks, n_draws))

    return data
