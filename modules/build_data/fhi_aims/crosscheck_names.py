# Crosscheck folder names and geometry.in data

import os
import glob
import collections

import numpy.typing as npt

from modules.tools.strings import get_clus_and_mol, get_atoms_and_amount
from modules.tools.error import display_traceback
from modules.tools.xyz_tools import convert_geometry_in_to_xyz, generate_xyz

# Store if an atom intersection has been found
found_atom_intersection_msg = False

def crosscheck_parts_with_xyz(
    clus: list[tuple[str, int]],
    mol: list[tuple[str, int]],
    xyz: npt.NDArray[object],
) -> tuple[npt.NDArray[object], npt.NDArray[object]] | None:
    """Verify if the parts are present in the XYZ file

    Params
    ------
    clus: list of tuples of elements and their respective amounts in clus
    mol: list of tuples of elements and their respective amounts in mol
    xyz: XYZ data

    Returns
    -------
    - tuple[npt.NDArray[object], npt.NDArray[object]]: clus and mol XYZ data
    - None: clus and mol do not match with XYZ data
    """

    # transform (atom, amt) format into [atom_0, atom_1, ... atom_amt]
    clus_lst = []
    mol_lst = []
    for e in clus:
        clus_lst.extend([e[0]] * int(e[1]))
    for e in mol:
        mol_lst.extend([e[0]] * int(e[1]))

    # OBSOLETE SINCE MAJOR REFACTOR
    # check if either the cluster or the molecule are empty. If so, error.
    # if not clus_lst or not mol_lst:
    #    return None

    # Do the parts share one or more atom types
    parts_intersect = bool(set(clus_lst) & set(mol_lst))

    # Generate counters for clus and mol lists
    clus_lst_count = collections.Counter(clus_lst)
    mol_lst_count = collections.Counter(mol_lst)

    # There is an intersection between cluster and molecule atoms
    if parts_intersect:
        global found_atom_intersection_msg
        if not found_atom_intersection_msg:
            print("\t- [WARNING] Atom intersection. Assuming molecule comes 1st.")
            found_atom_intersection_msg = True

        mol_xyz_split = xyz[: len(mol_lst)]
        clus_xyz_split = xyz[len(mol_lst) :]

        mol_ok = mol_lst_count == collections.Counter(mol_xyz_split[:, 0])
        clus_ok = clus_lst_count == collections.Counter(clus_xyz_split[:, 0])

        # Parts not matching means there is an error. Return None
        if not (clus_ok and mol_ok):
            # print(f"\t- [WARNING] Parts not matching:")
            # print(f"Molecule: {mol_lst}")
            # print(f"Cluster: {clus_lst}")
            # print(mol_xyz_split[:, 0])
            # print(clus_xyz_split[:, 0])
            # print(
            #    "Molecule count:",
            #    mol_lst_count,
            #    collections.Counter(mol_xyz_split[:, 0]),
            # )
            # print(
            #    "Cluster count:",
            #    clus_lst_count,
            #    collections.Counter(clus_xyz_split[:, 0]),
            # )
            return None

        return clus_xyz_split, mol_xyz_split

    # There is no intersection between cluster and molecule atoms
    else:
        # xyz atoms in list format
        xyz_atoms = xyz[:, 0].tolist()

        # Separate cluster from mol XYZ data
        xyz_atoms_clus_e = []  # Cluster elements
        xyz_atoms_clus_i = []  # Cluster XYZ indices
        xyz_atoms_mol_e = []  # Molecule elements
        xyz_atoms_mol_i = []  # Molecule XYZ indices
        for index, atom in enumerate(xyz_atoms):
            if atom in clus_lst:
                xyz_atoms_clus_e.append(atom)
                xyz_atoms_clus_i.append(index)
            else:
                xyz_atoms_mol_e.append(atom)
                xyz_atoms_mol_i.append(index)

        # Generate counters for XYZ parts
        xyz_atoms_clus_count = collections.Counter(xyz_atoms_clus_e)
        xyz_atoms_mol_count = collections.Counter(xyz_atoms_mol_e)

        # Check if the clus and mol match with XYZ data
        clus_ok = clus_lst_count == xyz_atoms_clus_count
        mol_ok = mol_lst_count == xyz_atoms_mol_count

        # Parts not matching means there is an error. Return None
        if not (clus_ok and mol_ok):
            return None

        # Cluster and molecule XYZ data
        clus_xyz = xyz[xyz_atoms_clus_i]
        mol_xyz = xyz[xyz_atoms_mol_i]

        return clus_xyz, mol_xyz


def crosscheck_names(systems_folder: str):
    """Crosscheck folder names with geometry.in contents

    Params
    ------
    systems_folder: Folder containing the systems used in the training

    """

    print("Crosscheck folder names with geometry.in contents")

    geo_files = glob.glob(f"{systems_folder}/**/geometr*.in", recursive=True)

    defective_folders = []  # all defective folders will go in here

    for file in geo_files:
        # XYZ save path
        xyz_path = "/".join(file.split("/")[:-1])
        xyz_name = file.split("/")[-1].split(".")[0]

        try:
            clus, mol = get_clus_and_mol(file)  # Split into cluster and mol
        except Exception:
            print(f"\t- [ERROR] {file} is inside a folder with improper name")
            display_traceback()
            print("\t- Terminating execution.")
            exit()

        clus_desc = get_atoms_and_amount(clus)  # Atoms and amts for cluster
        mol_desc = get_atoms_and_amount(mol)  # Atoms and amts for molecule

        xyz = convert_geometry_in_to_xyz(file)  # Convert geometry.in to XYZ

        # Crosscheck if cluster and molecules match XYZ file
        result = crosscheck_parts_with_xyz(clus_desc, mol_desc, xyz)

        if result is None:
            defective_folders.append(xyz_path)
            continue

        generate_xyz(result[0], f"{xyz_path}/{xyz_name}_cluster.xyz")
        generate_xyz(result[1], f"{xyz_path}/{xyz_name}_molecule.xyz")

    # There is one or more defective folders
    if len(defective_folders) > 0:
        print("\t- [ERROR] Mismatching geometry.in in folder(s):")
        for folder in defective_folders:
            print(f"\t\t- {folder}")
        print("\t- XYZ files cannot be generated for the folder(s) above.")
        print("\t- Terminating execution.")
        exit()

    print("\t- [OK] All folders match their geometry.in")
    print("\t- Files cluster.xyz and molecule.xyz have been generated.")


def validate_references(
    systems_folder: list[str],
) -> dict:
    """validate reference geometry.in files according to system information

    params
    ------
    systems_folder: folder containing the systems used in the training

    return
    ------
    dict: dictionary that separates data by systems, clusters and molecules

    """

    print("Validate reference geometry.in files according to system info.")

    # Get all folders that contain a molecule
    mol_folders = glob.glob(f"{systems_folder}/**/mol_*", recursive=True)

    # Create empty systems dictionary
    sys_dict = dict()

    # For each molecule folder
    for f in mol_folders:
        # Get parent's folder path and name and create entry in dict
        parent_path = "/".join(f.split("/")[:-1])
        # parent_dir = f.split("/")[-2]
        sys_dict[parent_path] = {"clus": None, "mol": None, "sys": []}

        # Add each folder in parent's path to their correct key in the dict
        dir_list = os.listdir(parent_path)
        for d in dir_list:
            # Prefix can be mol, clus or none of them (which would be a system)
            prefix = d.split("_")[0]

            # Molecule reference
            if prefix == "mol":
                sys_dict[parent_path]["mol"] = f"{parent_path}/{d}"

            # Cluster reference
            elif prefix == "clus":
                sys_dict[parent_path]["clus"] = f"{parent_path}/{d}"

            # System reference
            else:
                sys_dict[parent_path]["sys"].append(f"{parent_path}/{d}")

                # OBSOLETE
                # Even though it's not necessary to check the geometries folder
                # since it's generated by QCalc, it needs to be added to the
                # dictionary for use in the next steps
                # dir_list_in = os.listdir(f"{parent_path}/{d}")
                # if "geometries" in dir_list_in:
                #    sys_dict[parent_path]["sys"].append(
                #        f"{parent_path}/{d}/geometries"
                #    )

    for k in sys_dict:
        validate_single_reference(sys_dict[k])

    print("\t- [OK] All references match the systems needs.")

    return sys_dict


def validate_single_reference(ref_dict: dict):
    """validate reference geometry.in files according to system information

    params
    ------
    ref_dict: dictionary containing the path to systems and references

    """

    # Get systems geometry.in
    sys_files = []
    for ref in ref_dict["sys"]:
        sys_files.append(f"{ref}/geometry.in")

    # Get cluster geometry.in
    clus_file = f"{ref_dict['clus']}/geometry.in"

    # Get molecule geometry.in
    mol_file = f"{ref_dict['mol']}/geometry.in"

    # Get cluster name
    clus_xyz_path = "/".join(clus_file.split("/")[:-1])
    clus = clus_xyz_path.split("/")[-1].split("_")[1]

    # Convert geometry.in to XYZ, count atoms and add to dictionary
    clus_xyz = convert_geometry_in_to_xyz(clus_file)
    clus_atoms_count = collections.Counter(clus_xyz[:, 0])

    # Generate XYZ file
    # print(f"\t- [DEBUG] Generating XYZ for {xyz_path}")
    generate_xyz(clus_xyz, f"{ref_dict['clus']}/cluster.xyz")

    # Get molecule name
    mol_xyz_path = "/".join(mol_file.split("/")[:-1])
    mol = mol_xyz_path.split("/")[-1].split("_")[1]

    # Convert geometry.in to XYZ, count atoms and add to dictionary
    mol_xyz = convert_geometry_in_to_xyz(mol_file)
    mol_atoms_count = collections.Counter(mol_xyz[:, 0])

    # Generate XYZ file
    # print(f"\t- [DEBUG] Generating XYZ for {xyz_path}")
    generate_xyz(mol_xyz, f"{ref_dict['mol']}/molecule.xyz")

    # Error logger
    val_errors = []

    # Check systems needs for clusters and molecules. Validate everything
    for file in sys_files:
        # XYZ save path
        xyz_path = "/".join(file.split("/")[:-1])

        try:
            clus, mol = get_clus_and_mol(file)  # Split into clus and mol
        except Exception:
            print(f"\t- [ERROR] Invalid file name: {file}")
            display_traceback()
            print("\t- Terminating execution.")
            exit()

        clus_desc = get_atoms_and_amount(clus)  # Atoms and amts for cluster
        mol_desc = get_atoms_and_amount(mol)  # Atoms and amts for molecule

        # transform (atom, amt) format into [atom_0, atom_1, ... atom_amt]
        clus_lst = []
        mol_lst = []
        for e in clus_desc:
            clus_lst.extend([e[0]] * int(e[1]))
        for e in mol_desc:
            mol_lst.extend([e[0]] * int(e[1]))

        # Generate counters for clus and mol lists
        sys_clus_count = collections.Counter(clus_lst)
        sys_mol_count = collections.Counter(mol_lst)

        try:
            if mol_atoms_count != sys_mol_count:
                val_errors.append(f"Sys {xyz_path} and mol '{mol}' mismatch.")
        except KeyError:
            val_errors.append(f"Could not locate reference for '{mol}'")

        try:
            if clus_atoms_count != sys_clus_count:
                val_errors.append(f"Sys {xyz_path} and clus '{mol}' mismatch.")
        except KeyError:
            val_errors.append(f"Could not locate reference for '{clus}'")

    if val_errors:
        print("\t- [ERROR] There were errors validating the references:")
        for err in val_errors:
            print(f"\t\t- {err}")
        display_traceback()
        print("\t- Terminating execution.")
        exit()
