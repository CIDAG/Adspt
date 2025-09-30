import numpy as np
import numpy.typing as npt


def generate_xyz(array: npt.NDArray, path: str):
    """Generate Vesta-like XYZ file from a numpy array

    Params
    ------
    array: Numpy array containing XYZ information
    path: Path+Name to save the XYZ file

    """

    f = open(path, "w")  # Open the file

    # First line: number of atoms in XYZ file after 3 spaces
    f.write(f"   {len(array)}\n")

    # Second line: description (blank, in this case)
    f.write("\n")

    # Third line onwards: columns [ ATOM | X | Y | Z ] separated by Tab
    for row in array:
        f.write(f"{row[0]}\t{row[1]:.6f}\t{row[2]:.6f}\t{row[3]:.6f}\n")

    f.close()  # Close the file


def convert_geometry_in_to_xyz(geometry_in: str) -> npt.NDArray[object]:
    """Parse geometry.in file

    Params
    ------
    geometry_in: geometry.in file path

    Returns
    -------
    npt.NDArray: XYZ-formatted information

    """

    # read file
    with open(geometry_in) as f:
        lines_raw = f.readlines()

    # convert geometry.in into text
    data_list = []
    for line in lines_raw:
        splitted = line.split()
        if len(splitted) > 0 and splitted[0] == "atom":
            data_list.append(splitted)
    arr = np.array(data_list)

    # extract atom symbols and coordinates
    atoms = np.array([arr[:, 4]]).T
    coordinates = arr[:, 1:4].astype(float)

    # return an array with atoms and coordinates concatenated
    return np.concatenate((atoms, coordinates), axis=1, dtype=object)


def convert_vesta_to_xyz(vesta: str) -> npt.NDArray[object]:
    """Parse geometry.in file

    Params
    ------
    vesta: vesta xyz file path

    Returns
    -------
    npt.NDArray: XYZ-formatted information

    """

    # read file
    with open(vesta) as f:
        lines_raw = f.readlines()

    # convert geometry.in into text
    data_list = []
    for line in lines_raw:
        splitted = line.split()
        if len(splitted) > 1:
            data_list.append(splitted)
    arr = np.array(data_list)

    # extract atom symbols and coordinates
    atoms = np.array([arr[:, 0]]).T
    coordinates = arr[:, 1:4].astype(float)

    # return an array with atoms and coordinates concatenated
    return np.concatenate((atoms, coordinates), axis=1, dtype=object)
