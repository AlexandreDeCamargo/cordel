"""GGA XC functional seeds — seeded into the ProgramsDatabase.

Each entry is the BODY of  xc_energy(rho, sigma, params) -> jnp scalar.
These get evaluated and registered before the evolutionary loop starts,
giving the LLM real physics to build on.

ALL numerical constants MUST be expressed as params[i].
jnp (jax.numpy) is available in scope.
"""

XC_SEEDS = [
    # Slater exchange (LDA baseline — no sigma dependence)
    """\
    return params[0] * rho ** (1.0 / 3.0)
""",
    # Simple PBE-like enhancement: LDA * (1 + s²) where s = sigma/rho^(8/3)
    """\
    rho_safe = jnp.maximum(rho, 1e-30)
    s2 = sigma / (rho_safe ** (8.0 / 3.0) + 1e-30)
    enhancement = params[1] + params[2] * s2 / (params[2] * s2 + 1.0)
    return params[0] * rho_safe ** (1.0 / 3.0) * enhancement
""",
    # B88-like exchange: LDA + gradient correction
    """\
    rho_safe = jnp.maximum(rho, 1e-30)
    x = jnp.sqrt(jnp.maximum(sigma, 0.0)) / (rho_safe ** (4.0 / 3.0) + 1e-30)
    return params[0] * rho_safe ** (1.0 / 3.0) - params[1] * x ** 2 / (1.0 + params[2] * x * jnp.arcsinh(x + 1e-30))
""",
    # LYP-like correlation: depends on both rho and sigma
    """\
    rho_safe = jnp.maximum(rho, 1e-30)
    t = sigma / (rho_safe ** (5.0 / 3.0) + 1e-30)
    return -params[0] * rho_safe / (params[1] + rho_safe) * (1.0 + params[2] * t * jnp.exp(-params[1] * rho_safe))
""",
]
