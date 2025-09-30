# AASOAP descriptor functions

# Imports
import json
import glob

import numpy as np
import numpy.typing as npt
import ase
import ase.io
import dscribe.descriptors

from modules.build_data.fhi_aims.descriptors.default_settings import (
    DEFAULT_AASOAP_SETTINGS,
)

from modules.tools.strings import xyz2formula

from modules.tools.system_cutoff import find_closest_atoms_to_mol

from modules.tools.types_abbrv import DESCRIPTOR


def aasoap(
    system_folders: list[str], ds_path: str | None
) -> tuple[list[str], npt.NDArray[np.float64], DESCRIPTOR, int]:
    """Generate SOAP features

    Params
    ------
    system_folders: Folder containing the systems used in the training
    ds_path: Descritptor settings path (default if None)

    Returns
    -------
    list[str]: list of chemical symbols for each row
    npt.NDArray[float]: soap features
    DESCRIPTOR: descriptor used
    int: site size

    """

    print("\t- Starting SOAP descriptor process")

    # Load settings
    if ds_path:
        print("\t- Loading specified descriptor settings file")
        with open(ds_path) as json_file:
            settings = json.load(json_file)

    else:
        print("\t- [WARNING] Using default descriptor settings")
        print(f"\t\t- {DEFAULT_AASOAP_SETTINGS}")
        settings = DEFAULT_AASOAP_SETTINGS

    # Create lists of molecules and clusters XYZ files
    mol_path = []
    clus_path = []

    # Load files into the lists
    for system_folder in system_folders:
        mol_path.extend(
            sorted(
                glob.glob(f"{system_folder}/geometries/*_molecule.xyz", recursive=True)
            )  # has to be sorted
        )
        clus_path.extend(
            sorted(
                glob.glob(f"{system_folder}/geometries/*_cluster.xyz", recursive=True)
            )  # has to be sorted
        )

    # process settings
    settings["periodic"] = settings["periodic"] == "true"

    # Get site_size
    site_size = settings["site_size"]

    # collect all unique atom types for SOAP
    full_systems = []
    all_unique_atoms_list = []
    row_symbols = []  # Chemical symbols for each row (for reference)

    for m, c in zip(mol_path, clus_path):
        # Load XYZ
        molecule = ase.io.read(m)
        cluster = ase.io.read(c)

        # Convert XYZ file to formula string
        mol_formula = xyz2formula(m)
        clus_formula = xyz2formula(c)

        # Fill symbols array
        row_symbols.append(mol_formula + " " + clus_formula)

        # Get site atoms
        site_atoms = find_closest_atoms_to_mol(molecule, cluster, site_size)

        # "Repositioned SOAP"
        # full_system = molecule + cluster

        # "Cut SOAP"
        full_system = molecule + site_atoms

        # Get all atomic species
        full_systems.append(
            {
                "system": full_system,
            }
        )

        all_unique_atoms_list.extend(full_system.get_chemical_symbols())

    species_set = set(all_unique_atoms_list)

    # Remove unecessary settings for this step
    settings.pop("site_size")

    # Start descriptor
    soap = dscribe.descriptors.SOAP(**settings, species=species_set)

    # Calculate SOAP features
    features_raw = []
    for fs in full_systems:
        feats = soap.create(fs["system"], n_jobs=-1)
        features_raw.append(feats.flatten())

    # Find the length of the longest sub-array
    max_len = max(len(sub_list) for sub_list in features_raw)

    padded_features = [
        np.pad(arr, (0, max_len - len(arr)), "constant") for arr in features_raw
    ]

    # Success - Return features dataset
    print("\t- [OK] SOAP calculated")
    return row_symbols, np.array(padded_features), soap, site_size
