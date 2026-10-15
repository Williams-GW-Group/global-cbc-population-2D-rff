import jax
import jax.numpy as jnp

def rff_sum(x: jnp.ndarray, omegas: jnp.ndarray, a: jnp.ndarray, b: jnp.ndarray,
            chunk_size: int = 350000) -> jnp.ndarray:

    """
    Helper function to evaluate the core RFF sum over a*cos(omega*x) + b*sin(omega*x)
    in batched chunks, to divert memory catastrophe

    x is flattened and processed in chunks with lax.map. Each chunk is wrapped in
    jax.checkpoint, so reverse-mode autodiff recomputes the features instead of
    storing them. Peak memory is ~chunk_size*M rather than x.size*M.

    Parameters
    ----------
    x : jnp.ndarray
        Points at which to evaluate the sum, shape (d, N)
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

