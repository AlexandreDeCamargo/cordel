"""Known XC functional forms — seeded into the ProgramsDatabase.

Each entry is the BODY of  xc_energy(rho, params) -> np.ndarray.
These get evaluated and registered before the evolutionary loop starts,
giving the LLM real physics to build on.

The function signature is:  xc_energy(rho: np.ndarray, params: np.ndarray) -> np.ndarray
Available in scope: np (numpy), rho (1-D density array), params (1-D coefficient array).
Initial params = [1.0]*10, optimised by Nelder-Mead each round.

ALL numerical constants MUST be expressed as params[i].
"""

XC_SEEDS = [
    # ------------------------------------------------------------------
    # Dirac-Slater exchange
    # ------------------------------------------------------------------
    """\
    rho_safe = np.maximum(rho, 1e-30)
    return -params[0] * rho_safe ** params[1]
""",

    # ------------------------------------------------------------------
    # Full LDA: Dirac exchange + VWN5 correlation
    # ------------------------------------------------------------------
    """\
    rho_safe = np.maximum(rho, 1e-30)
    exchange = -params[0] * rho_safe ** params[1]
    rs = (params[2] / (params[3] * np.pi * rho_safe)) ** params[4]
    x = np.sqrt(rs)
    X = x * x + params[5] * x + params[6]
    Q = np.sqrt(np.abs(params[7] * params[6] - params[5]**2) + 1e-30)
    X0 = params[8]**2 + params[5] * params[8] + params[6]
    ec = params[9] * (
        np.log(x * x / X)
        + 2 * params[5] / Q * np.arctan(Q / (2 * x + params[5]))
        - params[5] * params[8] / X0 * (
            np.log((x - params[8])**2 / X)
            + 2 * (params[5] + 2 * params[8]) / Q * np.arctan(Q / (2 * x + params[5]))
        )
    )
    return exchange + ec * rho_safe
""",

    # ------------------------------------------------------------------
    # Dirac exchange + Gunnarsson-Lundqvist correlation
    # ------------------------------------------------------------------
    """\
    rho_safe = np.maximum(rho, 1e-30)
    exchange = -params[0] * rho_safe ** params[1]
    rs = (params[2] / (params[3] * np.pi * rho_safe)) ** params[4]
    x = rs / params[5]
    ec = -params[6] * ((1 + x**3) * np.log(1 + 1.0 / x) + x / 2 - x**2 - params[7])
    return exchange + ec
""",

    # ------------------------------------------------------------------
    # Xalpha exchange
    # ------------------------------------------------------------------
    """\
    alpha = np.abs(params[0]) + params[1]
    return -params[2] * alpha * (params[3] / (params[4] * np.pi)) ** params[5] * rho ** params[6]
""",
]
