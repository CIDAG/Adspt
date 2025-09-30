# Extract features, given XYZ data and a descriptor set

# Imports

import numpy as np

import numpy.typing as npt

from modules.build_data.fhi_aims.descriptors.cm import cm
from modules.build_data.fhi_aims.descriptors.cutcm import cutcm
from modules.build_data.fhi_aims.descriptors.soap import soap
from modules.build_data.fhi_aims.descriptors.cutsoap import cutsoap
from modules.build_data.fhi_aims.descriptors.spsoap import spsoap
from modules.build_data.fhi_aims.descriptors.aasoap import aasoap
from modules.build_data.fhi_aims.descriptors.mbtr import mbtr
from modules.build_data.fhi_aims.descriptors.lmbtr import lmbtr
from modules.build_data.fhi_aims.descriptors.acsf import acsf

from modules.tools.list_manipulation import unique_keep_order

from modules.tools.types_abbrv import DESCRIPTOR


def extract_features(
    folders: list[int, str, str, str], descriptor: str, ds_path: str | None
) -> tuple[list[str], npt.NDArray[np.float64], DESCRIPTOR, int | None]:
    """Extract features, given XYZ data and a descriptor set

    Params
    ------
    folders: Folders containing the idxs, sys, mols and clus folders to be used
    descriptor: Descriptor set to generate features based on XYZ files
    ds_path: Descritptor settings path (default if None)

    Returns
    -------
    list[str]: list of chemical symbols for each row
    npt.NDArray[float]: features
    DESCRIPTOR: descriptor algorithm

    """

    print("Extract features, given XYZ data and a descriptor set.")

    # list with unique folders keeping original ordering
    systems_folder = unique_keep_order([f[1] for f in folders])

    if descriptor == "cm":
        return cm(systems_folder, ds_path)

    if descriptor == "cutcm":
        return cutcm(systems_folder, ds_path)

    elif descriptor == "soap":
        return soap(systems_folder, ds_path)

    elif descriptor == "cutsoap":
        return cutsoap(systems_folder, ds_path)

    elif descriptor == "spsoap":
        return spsoap(systems_folder, ds_path)

    elif descriptor == "aasoap":
        return aasoap(systems_folder, ds_path)

    elif descriptor == "mbtr":
        return mbtr(systems_folder, ds_path)

    elif descriptor == "lmbtr":
        return lmbtr(systems_folder, ds_path)

    elif descriptor == "acsf":
        return acsf(systems_folder, ds_path)

    else:
        print("\t- [ERROR] Invalid descriptor. Valid choices:")
        print("\t\t- cm")
        print("\t\t- cutcm")
        print("\t\t- soap")
        print("\t\t- cutsoap")
        print("\t\t- spsoap")
        print("\t\t- aasoap")
        print("\t\t- mbtr")
        print("\t\t- lmbtr")
        print("\t\t- acsf")
        print("\t- Terminating execution.")
        exit()
