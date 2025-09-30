# System cutoff techniques for local analyses

# Imports
import sys
import ase
import ase.io
import ase.atoms
import numpy as np


def find_atom_order_to_interface(
    mol_xyz: ase.atoms.Atoms, clus_xyz: ase.atoms.Atoms, site_size: int
) -> ase.atoms.Atoms:
    """From the molecule and cluster xyz files, returns two lists which
    are the molecule and site atoms ordered from the smallest to biggest
    distance to the each of the closest atoms molecule and cluster atoms.

    Params
    ------
    mol_xyz: molecule XYZ converted to ASE Atoms
    clus_xyz: cluster XYZ converted to ASE Atoms
    site_size: How many atoms compose the adsorption site

    Returns
    -------
    ???
    """

    # Get position information
    mol_xyz_pos = mol_xyz.get_positions()
    clus_xyz_pos = clus_xyz.get_positions()

    # Create list of tuples (mol_atom_index, clus_atom_index, distance)
    distances = []
    for i, m in enumerate(mol_xyz_pos):
        for j, c in enumerate(clus_xyz_pos):
            distances.append((i, j, np.linalg.norm(m - c)))

    # Sort by shortest distances
    distances = np.array(sorted(distances, key=lambda x: x[2]))

    cluster_atoms = np.array([[-1, -1, -1]])
    mol_atoms = np.array([[-1, -1, -1]])

    for d in distances:
        if d[0] not in mol_atoms[:, 0]:
            mol_atoms = np.vstack([mol_atoms, d])

        if d[1] not in cluster_atoms[:, 1]:
            cluster_atoms = np.vstack([cluster_atoms, d])
        if len(cluster_atoms) == site_size + 1:
            break  # stop early if N atoms have already been found

    return (
        mol_xyz[mol_atoms[1:, 0].astype(int)],
        clus_xyz[cluster_atoms[1:, 1].astype(int)],
    )


def find_closest_atoms_to_mol(
    mol_xyz: ase.atoms.Atoms, clus_xyz: ase.atoms.Atoms, site_size: int
) -> ase.atoms.Atoms:
    """This function finds the N closest atoms in the cluster to the molecule
    and returns their XYZ data. These atoms compose a hypothesized adsp site

    Params
    ------
    mol_path: molecule XYZ converted to ASE Atoms
    clus_path: cluster XYZ converted to ASE Atoms
    site_size: How many atoms compose the adsorption site

    Returns
    -------
    ase.atom.Atoms: Atomic data of the closest cluster atoms to the mol

    """

    # Get position information
    mol_xyz_pos = mol_xyz.get_positions()
    clus_xyz_pos = clus_xyz.get_positions()

    # Create list of tuples (mol_atom_index, clus_atom_index, distance)
    distances = []
    for i, m in enumerate(mol_xyz_pos):
        for j, c in enumerate(clus_xyz_pos):
            distances.append((i, j, np.linalg.norm(m - c)))

    # Sort by shortest distances
    distances = np.array(sorted(distances, key=lambda x: x[2]))

    # Get N unique cluster atoms that have not already been processed so that
    # only the best (smallest) values of distance for each are kept
    best_atoms = np.array([[-1, -1, -1]])
    for d in distances:
        if d[1] not in best_atoms[:, 1]:
            best_atoms = np.vstack([best_atoms, d])
        if len(best_atoms) == site_size + 1:
            break  # stop early if N atoms have already been found

    return clus_xyz[best_atoms[1:, 1].astype(int)]


def find_closest_pair_of_atoms(
    mol_xyz: ase.atoms.Atoms, clus_xyz: ase.atoms.Atoms
) -> ase.atoms.Atoms:
    """This function finds the closest pair of atoms, where one is in the
    molecule and the other is in the cluster. and returns their XYZ data.

    Params
    ------
    mol_path: molecule XYZ converted to ASE Atoms
    clus_path: cluster XYZ converted to ASE Atoms

    Returns
    -------
    ase.atom.Atoms: Atomic data of the closest pair of atoms

    """

    # Get position information
    mol_xyz_pos = mol_xyz.get_positions()
    clus_xyz_pos = clus_xyz.get_positions()

    # Create list of tuples (mol_atom_index, clus_atom_index, distance)
    distances = []
    closest_pair = (-1, -1, sys.maxsize)
    for i, m in enumerate(mol_xyz_pos):
        for j, c in enumerate(clus_xyz_pos):
            dist = np.linalg.norm(m - c)
            if dist < closest_pair[2]:
                closest_pair = (i, j, dist)

    return mol_xyz[closest_pair[0]], clus_xyz[closest_pair[1]]
