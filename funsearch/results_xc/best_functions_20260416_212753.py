# FunSearch best functions
# Updated: 2026-04-16 21:31:36  |  evaluations: 2  |  best score: -0.127023

import numpy as np


# Rank 1  |  score: -0.127023  |  iteration: 1
# params_opt = [-0.93269546, 0.53576986, 0.0024369041]
def xc_energy(rho: jnp.ndarray, params: jnp.ndarray) -> jnp.ndarray:
    """Candidate exchange-correlation energy density as a function of density.

    IMPORTANT: Use jax.numpy (jnp) operations only, not numpy.
    Use params[0], params[1], ... as all numerical coefficients.

    Args:
        rho:    Scalar electron density value at a grid point (>= 0).
        params: Free coefficients, optimised automatically each round.

    Returns:
        Scalar exchange-correlation energy density at this grid point.
    """
    return params[0] * rho ** (1.0 / 3.0)


# Rank 2  |  score: -0.583252  |  iteration: 2
# params_opt = [-5.6252607, 1.1373282, 0.0099295384]
def xc_energy(rho: jnp.ndarray, params: jnp.ndarray) -> jnp.ndarray:
    """Candidate exchange-correlation energy density as a function of density.

    IMPORTANT: Use jax.numpy (jnp) operations only, not numpy.
    Use params[0], params[1], ... as all numerical coefficients.

    Args:
        rho:    Scalar electron density value at a grid point (>= 0).
        params: Free coefficients, optimised automatically each round.

    Returns:
        Scalar exchange-correlation energy density at this grid point.
    """
    return params[0] * rho **2


