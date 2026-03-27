"""Known XC functional forms — seeded into the ProgramsDatabase.

Each entry is the BODY of  xc_energy(rho, params) -> np.ndarray.
These get evaluated and registered before the evolutionary loop starts,
giving the LLM real physics to build on.

To add a new seed: append a triple-quoted string with 4-space indentation.
The function signature is:  xc_energy(rho: np.ndarray, params: np.ndarray) -> np.ndarray
Available in scope: np (numpy), rho (1-D density array), params (1-D coefficient array).
"""

XC_SEEDS = [
    # ------------------------------------------------------------------
    # Dirac-Slater exchange (exact for uniform electron gas)
    # Ref: P.A.M. Dirac, Proc. Cambridge Phil. Soc. 26, 376 (1930)
    # ------------------------------------------------------------------
    """\
    Cx = 0.7385587663820223
    return -Cx * rho ** (1.0 / 3.0)
""",

    # ------------------------------------------------------------------
    # Full LDA: Dirac exchange + VWN5 correlation
    # Ref: Vosko, Wilk, Nusair, Can. J. Phys. 58, 1200 (1980)
    # ------------------------------------------------------------------
    """\
    rho_safe = np.maximum(rho, 1e-30)
    exchange = -0.7385587663820223 * rho_safe ** (1.0 / 3.0)
    rs = (3.0 / (4.0 * np.pi * rho_safe)) ** (1.0 / 3.0)
    x = np.sqrt(rs)
    A, x0, b, c = 0.0310907, -0.10498, 3.72744, 12.9352
    Q = np.sqrt(4 * c - b * b)
    X = x * x + b * x + c
    X0 = x0 * x0 + b * x0 + c
    ec = A * (np.log(x * x / X)
              + 2 * b / Q * np.arctan(Q / (2 * x + b))
              - b * x0 / X0 * (np.log((x - x0) ** 2 / X)
                                + 2 * (b + 2 * x0) / Q * np.arctan(Q / (2 * x + b))))
    return exchange + ec
""",

    # ------------------------------------------------------------------
    # Dirac exchange + Gunnarsson-Lundqvist correlation
    # Ref: Gunnarsson, Lundqvist, Phys. Rev. B 13, 4274 (1976)
    # ------------------------------------------------------------------
    """\
    rho_safe = np.maximum(rho, 1e-30)
    exchange = -0.7385587663820223 * rho_safe ** (1.0 / 3.0)
    rs = (3.0 / (4.0 * np.pi * rho_safe)) ** (1.0 / 3.0)
    x = rs / 11.4
    ec = -0.0333 * ((1 + x ** 3) * np.log(1 + 1.0 / x) + x / 2 - x ** 2 - 1.0 / 3.0)
    return exchange + ec
""",

    # ------------------------------------------------------------------
    # Xalpha exchange (alpha tunable via params[0])
    # Ref: J.C. Slater, Phys. Rev. 81, 385 (1951)
    # ------------------------------------------------------------------
    """\
    alpha = np.abs(params[0]) + 0.5
    return -1.5 * alpha * (3.0 / (4.0 * np.pi)) ** (1.0 / 3.0) * rho ** (1.0 / 3.0)
""",

    # ------------------------------------------------------------------
    # VWN5 correlation only (no exchange)
    # Ref: Vosko, Wilk, Nusair, Can. J. Phys. 58, 1200 (1980)
    # ------------------------------------------------------------------
    """\
    rho_safe = np.maximum(rho, 1e-30)
    rs = (3.0 / (4.0 * np.pi * rho_safe)) ** (1.0 / 3.0)
    x = np.sqrt(rs)
    A, x0, b, c = 0.0310907, -0.10498, 3.72744, 12.9352
    Q = np.sqrt(4 * c - b * b)
    X = x * x + b * x + c
    X0 = x0 * x0 + b * x0 + c
    ec = A * (np.log(x * x / X)
              + 2 * b / Q * np.arctan(Q / (2 * x + b))
              - b * x0 / X0 * (np.log((x - x0) ** 2 / X)
                                + 2 * (b + 2 * x0) / Q * np.arctan(Q / (2 * x + b))))
    return ec
""",
]
