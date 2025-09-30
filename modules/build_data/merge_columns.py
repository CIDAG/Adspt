# Build dataset (join features and property)

# Imports
import numpy as np
import numpy.typing as npt
import pandas as pd

from sklearn.model_selection import train_test_split

# Shorthand for npt.NDArray[float]
F_ARR = npt.NDArray[float]


def remove_positive_energy_rows(
    prop_file: str, feat_file: str, csym_file: str, path_file: str
):
    """Remove rows from the dataset where PES > 0

    prop_file: property CSV file
    feat_file: features CSV file
    csym_file: chemical symbols CSV file
    path_file: paths CSV file

    """
    # Read CSV files into DataFrame
    df_a = pd.read_csv(prop_file)
    df_b = pd.read_csv(feat_file)
    df_c = pd.read_csv(csym_file)
    df_d = pd.read_csv(path_file)

    # Filter rows with positive energy values
    mask = df_a["d_etot"] <= 0
    df_a_filtered = df_a[mask]
    df_b_filtered = df_b[mask]
    df_c_filtered = df_c[mask]
    df_d_filtered = df_d[mask]

    # Write filtered DataFrames back to CSV files
    df_a_filtered.to_csv(prop_file, index=False)
    df_b_filtered.to_csv(feat_file, index=False)
    df_c_filtered.to_csv(csym_file, index=False)
    df_d_filtered.to_csv(path_file, index=False)

    print("\t- Rows with positive energy removed successfully.")


def separate_for_testing(
    output_folder: str,
    chem_sym: list[str],
    features: npt.NDArray[float],
    energy: npt.NDArray[float],
    folders: list[list[int, str, str, str]],
    test_pct: float,
) -> tuple[F_ARR, F_ARR, F_ARR, F_ARR, F_ARR, F_ARR]:
    """Separate some random datapoints for testing

    Params
    ------
    output_folder: Folder to save the datapoints
    chem_sym: Chemical symbols for each row
    features: Features array
    energy: Property array
    folders: indices, systems, molecules and clusters folders
    test_pct: Percentage of the dataset to be separated for testing

    """

    # Converting parameters into dataframes
    chem_sym_df = pd.DataFrame({"chem_sym": chem_sym})
    features_df = pd.DataFrame(features)
    energy_df = pd.DataFrame(energy)
    folders_df = pd.DataFrame(np.array(folders, dtype=object))

    y_train, y_test = train_test_split(
        chem_sym_df, test_size=test_pct / 100, stratify=chem_sym_df["chem_sym"]
    )

    # Splitting chem_sym, features and energy
    chem_sym_test = chem_sym_df.loc[y_test.index]
    chem_sym_train = chem_sym_df.loc[y_train.index]
    features_test = features_df.loc[y_test.index]
    features_train = features_df.loc[y_train.index]
    energy_test = energy_df.loc[y_test.index]
    energy_train = energy_df.loc[y_train.index]
    folders_test = folders_df.loc[y_test.index]
    folders_train = folders_df.loc[y_train.index]

    # Converting back to numpy arrays
    chem_sym_test = chem_sym_test.to_numpy().T[0]
    chem_sym_train = chem_sym_train.to_numpy().T[0]
    features_test = features_test.to_numpy()
    features_train = features_train.to_numpy()
    energy_test = energy_test.to_numpy().T[0]
    energy_train = energy_train.to_numpy().T[0]
    folders_test = folders_test.to_numpy()
    folders_train = folders_train.to_numpy()

    # Return everything
    return (
        chem_sym_train,
        features_train,
        energy_train,
        folders_train,
        chem_sym_test,
        features_test,
        energy_test,
        folders_test,
    )


def merge_columns(
    output_folder: str,
    chem_sym: list[str],
    features: F_ARR,
    energy: F_ARR,
    folders: list[list[int, str, str, str]],
    prefix: str,
    del_pos_pes: bool,
):
    """Join the features and the property (energy) and save as a file

    Params
    ------
    systems_folder: Folder containing the systems used in the training
    chem_sym: Chemical symbols for each row
    features: Features array
    energy: Property array
    folders: indices, systems, molecules and clusters folders
    prefix: Prefix to append to file names

    """

    print(f"Building and saving the full dataset with prefix '{prefix}'.")

    prop_file = f"{output_folder}/{prefix}_dataset_property.csv"
    feat_file = f"{output_folder}/{prefix}_dataset_features.csv"
    csym_file = f"{output_folder}/{prefix}_dataset_chem_sym.csv"
    path_file = f"{output_folder}/{prefix}_dataset_paths.csv"

    # Save chemical symbols to file
    print(f"\t- Saving chemical symbols to {csym_file}")
    with open(csym_file, "w") as f:
        f.write("chem_sym\n")
        for cs in chem_sym:
            f.write(f"{cs}\n")

    # Save folders to file
    print(f"\t- Saving file paths to {path_file}")
    with open(path_file, "w") as f:
        f.write("idx,system,molecule,cluster\n")
        for fo in folders:
            f.write(f"{fo[0]},{fo[1]},{fo[2]},{fo[3]}\n")

    # Save features to file
    print(f"\t- Saving features to {feat_file}")
    columns = [f"feat_{i}" for i in range(features.shape[1])]
    df_feat = pd.DataFrame(features, columns=columns)
    df_feat.to_csv(feat_file, index=False)

    # Save property to file
    print(f"\t- Saving property to {prop_file}")
    with open(prop_file, "w") as f:
        f.write("d_etot\n")
        for e in energy:
            f.write(f"{e}\n")

    if del_pos_pes:
        remove_positive_energy_rows(prop_file, feat_file, csym_file, path_file)

    # Success
    print("\t- [OK] Saved successfully")
