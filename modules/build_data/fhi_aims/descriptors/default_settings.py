# Default descriptors settings

# Consult https://singroup.github.io/dscribe/latest/tutorials/tutorials.html
# for details on how to fill the settings

# Special parameters not present in the website above:
# site_size: size of the hypothetical adsorption size

DEFAULT_CM_SETTINGS = {}

DEFAULT_CUTCM_SETTINGS = {"site_size": 6}

DEFAULT_SOAP_SETTINGS = {
    "r_cut": 3.5,
    "n_max": 2,
    "l_max": 1,
    "sigma": 1.0,
    "periodic": "false",
}

DEFAULT_CUTSOAP_SETTINGS = {
    "site_size": 6,
    "r_cut": 3.5,
    "n_max": 2,
    "l_max": 1,
    "sigma": 1.0,
    "periodic": "false",
}

DEFAULT_SPSOAP_SETTINGS = {
    "r_cut": 3.5,
    "n_max": 2,
    "l_max": 1,
    "sigma": 1.0,
    "periodic": "false",
}

DEFAULT_AASOAP_SETTINGS = {
    "site_size": 6,
    "r_cut": 3.5,
    "n_max": 2,
    "l_max": 1,
    "sigma": 1.0,
    "periodic": "false",
}

DEFAULT_MBTR_SETTINGS = {
    "geometry": {"function": "inverse_distance"},
    "grid": {"min": 0.1, "max": 2, "sigma": 0.1, "n": 50},
    "weighting": {"function": "exp", "scale": 0.5, "threshold": 1e-3},
    "normalization": "l2",
    "periodic": "false",
}

DEFAULT_LMBTR_SETTINGS = {
    "geometry": {"function": "inverse_distance"},
    "grid": {"min": 0.1, "max": 2, "sigma": 0.1, "n": 50},
    "weighting": {"function": "exp", "scale": 0.5, "threshold": 1e-3},
    "normalization": "l2",
    "periodic": "false",
}

DEFAULT_ACSF_SETTINGS = {
    "r_cut": 6.0,
    "g2_params": [[1, 1], [1, 2], [1, 3]],
    "g4_params": [[1, 1, 1], [1, 2, 1], [1, 1, -1], [1, 2, -1]],
    "periodic": "false",
}
