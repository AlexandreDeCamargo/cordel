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
    """\
    return -params[0] * np.log(rho) * (params[1] / (params[2] * np.pi)) * rho ** params[0]
""",
]
