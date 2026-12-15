"""Burrows & Sharp (1999) chemistry as LFRic runs it: an offline mirror of the kernel, bugs included.

Mirrors, operation for operation, the arithmetic of
    interfaces/physics_schemes_interface/source/kernel/flexchem_bs1999_kernel_mod.F90
in MetOffice/lfric_apps main (f01487f), which is the kernel the HD 209458b simulations of the benchmark
paper ran with, so that it reproduces, for the model's own temperature and pressure, the abundances the
model writes. It is the reference for checking the model output and for the scheme's transition isotherms in
the benchmark paper's maps figure (Gaseous-Abundances-Maps notebook).

Its twin, bs1999_without_bugs.py, mirrors the kernel with the bugs below fixed; the two differ only there. Kept here on
purpose, because the model has them (defect IDs of the audit of this scheme):
    D4   R_GAS_CAL is R in International Steam Table calories; the fits are in thermochemical calories.
    D3   B_CO = W - sqrt(W^2 - 4 A_C A_O'), which returns exactly 0 where CH4 holds the carbon.
    D10  B_CH4 = 2 A_C - B_CO, which returns 0 (negative before the final clamp) where CO holds the carbon.
    L2   the temperature is capped at 300 K before the chemistry (in LFRic only, not in the UM).
Not fixed in either module (decisions pending): D6 (no P_crit for TiO and VO, one shared curve), D7 (no
validity guards), D9 (metallicity hard-coded in the model).

The scheme: CO, CH4, H2O, NH3 from the two quadratics of the Appendix of Burrows & Sharp (1999, ApJ 512,
843), with 3.28 O atoms per Si removed into silicates below 1500 K; the alkalis atomic above their chemical
transformation curves (atom to chloride) and TiO, VO present above their condensation curve, each as a
Fermi-Dirac ramp (Amundsen et al. 2016). Equations in Amundsen's PhD thesis (Exeter, 2015), section 3.6.

Element abundances default to solar, as in the simulations; set_metallicity(1.0) gives the 10x of the kernel
at f01487f. Everything is in float64.
"""

import numpy as np

# ------------------------------------------------------------------ kernel constants
HYDROGEN_NUM_FRAC = 0.91183  # hydrogen_num_frac
HELIUM_NUM_FRAC = 1.0 - HYDROGEN_NUM_FRAC  # helium_num_frac
ATM_PER_PA = 1.0 / 1.01325e5  # atm_per_pa
X_SI = 3.28  # x_si: O atoms removed per Si atom by silicate condensation
T_REMOVE_O = 1500.0  # [K] t_remove_o: centre of the silicate oxygen sink
T_TRANS_O = 10.0  # [K] t_trans_scale_remove_o: width of the oxygen sink ramp
T_FLOOR = 300.0  # [K] temperature_capped = max(T, 300) before the chemistry (L2)
MAX_EXP = 50.0  # max_exp: cap on the Fermi-Dirac exponents
R_GAS_CAL = 1.9858775  # [cal mol-1 K-1] r_gas_cal, IT calorie (D4)

# Solar log(eps_X) = log10(N_X / N_H) + 12, as in the UM: C, N, O from Caffau et al. (2011); Na, Si, K, Ti,
# V, Rb photospheric and Li, Cs meteoritic from Asplund et al. (2009)
LOG_EPS_SOLAR = {
    "C": 8.50,
    "N": 7.86,
    "O": 8.76,
    "Na": 6.24,
    "Si": 7.51,
    "K": 5.03,
    "Ti": 4.95,
    "V": 3.93,
    "Li": 3.26,
    "Rb": 2.52,
    "Cs": 1.08,
}
LOG_EPS, NUM_ATOMS = {}, {}  # current log(eps_X) and number of atoms per H atom, N_X / N_H
DEX = None  # current metallicity relative to solar [dex]


def set_metallicity(dex):
    """Set LOG_EPS and NUM_ATOMS to solar + `dex`, in place, so that names imported earlier follow."""
    global DEX
    DEX = float(dex)
    LOG_EPS.update({k: round(v + DEX, 6) for k, v in LOG_EPS_SOLAR.items()})  # round: 7.86 + 1 -> 8.86 exactly
    NUM_ATOMS.update({k: 10 ** (v - 12.0) for k, v in LOG_EPS.items()})


set_metallicity(0.0)

# Equilibrium constant fits (BS99 eqs. A5, A9)
EQ_CO_CH4 = (1.106131e6, -5.6895e4, 62.565, -5.81396e-4, 2.346515e-8)  # CO + 3H2 <-> H2O + CH4
EQ_N2_NH3 = (8.16413e5, -2.9109e4, 58.5878, -7.8284e-4, 4.729048e-8)  # N2 + 3H2 <-> 2NH3

# Transition curves, 1/T = a*log10(p/bar) + b on a low- and a high-pressure branch: the alkalis' chemical
# transformation curves (atom to chloride) and the shared condensation curve of TiO and VO.
# species: (low-p (a, b), high-p (a, b), log10(p/bar) of the switch, ramp width [K], element)
CONDENSATES = {
    "tio": ((-2.91788901e-05, 5.11801742e-04), (-3.96274342e-05, 5.20741797e-04), 1.0, 10.0, "Ti"),
    "vo": ((-2.91788901e-05, 5.11801742e-04), (-3.96274342e-05, 5.20741797e-04), 1.0, 10.0, "V"),
    "na": ((-6.69921629e-05, 8.90116829e-04), (-5.58256919e-05, 8.81851644e-04), 1.0, 20.0, "Na"),
    "k": ((-6.46633572e-05, 8.29549449e-04), (-5.46977180e-05, 8.19104478e-04), 1.0, 20.0, "K"),
    "li": ((-3.55469185e-05, 6.52116945e-04), (-3.50995394e-05, 6.51993843e-04), 1.0, 20.0, "Li"),
    "rb": ((-3.19328287e-05, 8.69542964e-04), (-6.06654087e-05, 8.09569974e-04), -2.0, 20.0, "Rb"),
    "cs": ((-3.85306167e-05, 7.63040762e-04), (-5.29210264e-05, 7.71577097e-04), 1.0, 20.0, "Cs"),
}
ALKALIS = ["na", "k", "li", "rb", "cs"]
MAJOR = ["h2o", "co", "ch4", "nh3"]
SPECIES = ["h2", "he", *MAJOR, "tio", "vo", *ALKALIS]  # also the order used in figures

# Molar masses [g mol-1], from SOCRATES src/radiance_core/gas_list_pcf.F90 (the same as `gases.yaml` in
# Denis Sergeev's lfric_egp_bench); they reproduce the model's linear closures to 7e-8.
MOLAR_WEIGHT = {
    "h2": 2.01588,
    "he": 4.002602,
    "h2o": 18.0153,
    "co": 28.0106,
    "ch4": 16.0430,
    "nh3": 17.0306,
    "tio": 63.866,
    "vo": 66.9409,
    "na": 22.98976928,
    "k": 39.0983,
    "li": 6.941,
    "rb": 85.4678,
    "cs": 132.9054519,
}

LABEL = {
    "h2": "H$_2$",
    "he": "He",
    "h2o": "H$_2$O",
    "co": "CO",
    "ch4": "CH$_4$",
    "nh3": "NH$_3$",
    "tio": "TiO",
    "vo": "VO",
    "na": "Na",
    "k": "K",
    "li": "Li",
    "rb": "Rb",
    "cs": "Cs",
}


def keq(temp, coeffs, r_gas_cal=R_GAS_CAL):
    """Equilibrium constant (`calc_k1`, `calc_k2`)."""
    a, b, c, d, e = coeffs
    return np.exp((a / temp + b + c * temp + d * temp**2 + e * temp**3) / (r_gas_cal * temp))


def h2_he_partial_pressures(pres):
    """Partial pressures of H2 and He (`calc_H2_He_pp`), in the units of `pres`."""
    denom = HYDROGEN_NUM_FRAC / 2.0 + HELIUM_NUM_FRAC
    return pres * (HYDROGEN_NUM_FRAC / 2.0) / denom, pres * HELIUM_NUM_FRAC / denom


def cond_temp(species, pres):
    """Transition temperature [K] of `species` at pressure `pres` [Pa] (`calc_cond_temp`).

    For the alkalis the chemical transformation temperature (atom to chloride), for TiO and VO the
    condensation temperature. The two branches are blended over 0.1 dex in pressure.
    """
    lo, hi, log_p_switch, _, _ = CONDENSATES[species]
    log_p = np.log10(pres / 1.0e5)
    w = 1.0 / (np.exp(-(log_p - log_p_switch) / 0.1) + 1.0)
    return (1.0 / (lo[0] * log_p + lo[1])) * (1.0 - w) + (1.0 / (hi[0] * log_p + hi[1])) * w


def oxygen_frac_removed(temp):
    """Fraction of the silicate oxygen sink that is active: 1 when cold, 0 when hot."""
    return 1.0 / (np.exp(np.minimum((temp - T_REMOVE_O) / T_TRANS_O, MAX_EXP)) + 1.0)


def available_oxygen(temp):
    """A_O', the oxygen nuclei per H nucleus left in the gas phase after the silicate sink."""
    temp = np.maximum(temp, T_FLOOR)
    return NUM_ATOMS["O"] - X_SI * NUM_ATOMS["Si"] * oxygen_frac_removed(temp)


def partial_pressure_ratios(temp, pres):
    """Partial pressure of each species relative to H2, B_X = p_X / p_H2, exactly as the kernel computes it.

    Parameters
    ----------
    temp, pres: array-like
        Temperature [K] and pressure [Pa].

    Returns
    -------
    dict of numpy.ndarray
    """
    n_at = NUM_ATOMS
    temp = np.maximum(temp, T_FLOOR)
    p_h2, p_he = h2_he_partial_pressures(pres)
    p_h2_atm = p_h2 * ATM_PER_PA

    a_o = n_at["O"] - X_SI * n_at["Si"] * oxygen_frac_removed(temp)

    cw = n_at["C"] + a_o + p_h2_atm**2 / (2.0 * keq(temp, EQ_CO_CH4))
    b_co = cw - np.sqrt(np.maximum(cw**2 - 4.0 * n_at["C"] * a_o, 0.0))  # D3: cancels where CH4 dominates
    b_ch4 = 2.0 * n_at["C"] - b_co  # D10: cancels where CO dominates

    w = p_h2_atm**2 / (8.0 * keq(temp, EQ_N2_NH3))
    b_nh3 = np.where(
        n_at["N"] / w < 1.0e-10,
        2.0 * n_at["N"],
        2.0 * (np.sqrt(w * (2.0 * n_at["N"] + w)) - w),
    )

    ratios = {
        "h2": np.ones_like(temp),
        "he": p_he / p_h2,
        "co": b_co,
        "ch4": b_ch4,
        "h2o": 2.0 * a_o - b_co,
        "nh3": b_nh3,
    }
    for s, (_, _, _, dt, el) in CONDENSATES.items():
        ratios[s] = 2.0 * n_at[el] / (np.exp(np.minimum(-(temp - cond_temp(s, pres)) / dt, MAX_EXP)) + 1.0)
    return ratios


def distance_from_curve(temp, pres, species):
    """(T - T_trans) / dT: distance from the transition curve in ramp widths."""
    return (np.maximum(temp, T_FLOOR) - cond_temp(species, pres)) / CONDENSATES[species][3]


def gas_fraction(temp, pres, species):
    """Fraction of a transforming or condensing species' element in that species, the Fermi-Dirac ramp."""
    return 1.0 / (np.exp(np.minimum(-distance_from_curve(temp, pres, species), MAX_EXP)) + 1.0)


def mass_fractions(temp, pres):
    """Mass fractions [kg kg-1] of all species, as passed to the radiation scheme.

    The mass fractions are relative to the H2 + He mass, so the metals take the sum over all species above 1.
    """
    ratios = partial_pressure_ratios(temp, pres)
    p_h2, p_he = h2_he_partial_pressures(pres)
    denom = MOLAR_WEIGHT["h2"] * p_h2 + MOLAR_WEIGHT["he"] * p_he  # tot_mass_dens x (R T)
    return {s: np.maximum(r * p_h2 * MOLAR_WEIGHT[s] / denom, 0.0) for s, r in ratios.items()}


def mass_fraction_to_ratio(mmr, species, pres):
    """Invert a mass fraction back to B_X = p_X / p_H2 (the relation is linear in B)."""
    p_h2, p_he = h2_he_partial_pressures(pres)
    denom = MOLAR_WEIGHT["h2"] * p_h2 + MOLAR_WEIGHT["he"] * p_he
    return mmr * denom / (p_h2 * MOLAR_WEIGHT[species])


def mass_fraction_to_gas_fraction(mmr, pres, species):
    """Invert a transforming or condensing species' mass fraction to the fraction of its element in it."""
    return mass_fraction_to_ratio(mmr, species, pres) / (2.0 * NUM_ATOMS[CONDENSATES[species][4]])


def ugrid_face_areas(cube, radius=1.0):
    """Areas of the faces of the UGRID mesh of `cube`, as a numpy array.

    Each face is split into triangles from its first node, and each spherical
    triangle's area is its spherical excess (Van Oosterom & Strackee 1983).
    `aeolus.coord.area_weights_cube` works on lat-lon grids only, hence this.
    """
    mesh = cube.mesh
    lon = np.radians(mesh.node_coords.node_x.points)
    lat = np.radians(mesh.node_coords.node_y.points)
    xyz = np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], axis=-1)
    fnc = mesh.face_node_connectivity
    nodes = fnc.indices_by_location() - fnc.start_index
    area = np.zeros(nodes.shape[0])
    a = xyz[nodes[:, 0]]
    for j in range(1, nodes.shape[1] - 1):
        b, c = xyz[nodes[:, j]], xyz[nodes[:, j + 1]]
        num = np.abs(np.einsum("ij,ij->i", a, np.cross(b, c)))
        den = 1.0 + np.einsum("ij,ij->i", a, b) + np.einsum("ij,ij->i", b, c) + np.einsum("ij,ij->i", c, a)
        area += 2.0 * np.arctan2(num, den)
    return area * radius**2
