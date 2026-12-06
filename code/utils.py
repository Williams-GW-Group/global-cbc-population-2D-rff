import arviz as az
import jax
import jax.numpy as jnp
import numpy as np
import xarray as xr

def rff_sum(
        x: jnp.ndarray,
        omegas: jnp.ndarray,
        a: jnp.ndarray,
        b: jnp.ndarray,
        chunk_size: int = 350000):

    """
    Helper function to evaluate the core RFF sum over a*cos(omega*x) + b*sin(omega*x)
    in batched chunks, to divert memory catastrophe

    x is flattened and processed in chunks with lax.map. Each chunk is wrapped in
    jax.checkpoint, so reverse-mode autodiff recomputes the features instead of
    storing them. Peak memory is ~chunk_size*M rather than x.size*M.

    Parameters
    ----------
    x : jnp.ndarray
        Points in parameter space at which to evaluate the sum, shape (d, N)
    omegas : jnp.ndarray
        RFF frequencies, shape (M, d)
    a, b : jnp.ndarray
        Fourier coefficients, both of shape (M, ) for a single RFF, or (M, K) for
        K RFFs sharing the same frequencies
    chunk_size : int
        Number of points per chunk

    Returns
    -------
    jnp.ndarray
        RFF sum at each point, shape (N,) for a single RFF or (K, N) for K RFFs
    """

    @jax.checkpoint
    def chunk_sum(x_chunk):
        # x_chunk has shape (d, chunk_size); phases has shape (M, chunk_size)
        # Features are computed once and shared across all K coefficient sets
        phases = omegas @ x_chunk
        return a.T @ jnp.cos(phases) + b.T @ jnp.sin(phases)

    # Zero-pad along the points axis to a whole number of chunks
    d, N = x.shape
    n_pad = (-N) % chunk_size
    x_padded = jnp.pad(x, ((0, 0), (0, n_pad)))

    # Split into (n_chunks, d, chunk_size) and map sequentially over chunks
    x_chunks = x_padded.reshape(d, -1, chunk_size).transpose(1, 0, 2)
    f = jax.lax.map(chunk_sum, x_chunks)

    # Single RFF: reshape (n_chunks, chunk_size) to (N,), dropping the padding
    if a.ndim == 1:
        return f.ravel()[:N]

    # K RFFs: reshape (n_chunks, K, chunk_size) to (K, N), dropping the padding
    return f.transpose(1, 0, 2).reshape(a.shape[1], -1)[:, :N]


def concat_chains(paths):

    """
    Helper function to load in multiple numpyro runs and stack together
    into a single DataTree as separate chains. Longer runs are cut to the shortest run's
    length, keeping their first draws.

    Parameters
    ----------
    paths : list
        List of paths to .cdf files to be joined as separate chains

    Returns
    -------
    xr.DataTree
        Combined results, with chains renumbered 0, 1, 2, ...
    """

    # Load individual files
    trees = [az.from_netcdf(p).load() for p in paths]

    # Trim all runs to the shortest draw count
    n_draws = [t['posterior'].sizes['draw'] for t in trees]
    n_min = min(n_draws)
    if len(set(n_draws)) > 1:
        print("concat_chains: draw counts differ ({0}); keeping the first {1} draws of each run".format(
            dict(zip(paths, n_draws)), n_min))
        trees = [t.isel(draw=slice(0, n_min)) for t in trees]

    # Stack groups along chain and renumber chains 0, 1, 2, ...
    # Groups without a chain dim (e.g. observed_data) are kept from the first run
    groups = {}
    for name in trees[0].children:
        ds_list = [t[name].to_dataset() for t in trees]
        if 'chain' in ds_list[0].dims:
            ds = xr.concat(ds_list, dim='chain')
            groups[name] = ds.assign_coords(chain=np.arange(ds.sizes['chain']))
        else:
            groups[name] = ds_list[0]

    combined = xr.DataTree.from_dict(groups)
    combined.attrs = trees[0].attrs
    return combined


def pool_draws(paths):

    """
    Helper function to directly merge numpyro results from different runs
    into a single set of samples.

    Parameters
    ----------
    paths : list
        Paths to .cdf files to be stacked

    Returns
    -------
    xr.DataTree
        Combined results, with draws renumbered 0, 1, 2, ...
    """

    trees = [az.from_netcdf(p).load() for p in paths]

    # Join groups end to end along draw and renumber draws 0, 1, 2, ...
    # Groups without a draw dim (e.g. observed_data) are kept from the first run
    groups = {}
    for name in trees[0].children:
        ds_list = [t[name].to_dataset() for t in trees]
        if 'draw' in ds_list[0].dims:
            ds = xr.concat(ds_list, dim='draw')
            groups[name] = ds.assign_coords(draw=np.arange(ds.sizes['draw']))
        else:
            groups[name] = ds_list[0]

    combined = xr.DataTree.from_dict(groups)
    combined.attrs = trees[0].attrs
    return combined
