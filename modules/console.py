# CLI Parser

import argparse
import modules.train
import modules.predict
import modules.build_dataset
import modules.convert

# Settings
INPUT_FORMATS_DATASET = ["fhi-aims"]
INPUT_FORMATS_NEW_DATA = ("geometry.in", "VESTA")
DESCRIPTORS = (
    "cm",
    "cutcm",
    "soap",
    "cutsoap",
    "spsoap",
    "aasoap",
    "mbtr",
    "lmbtr",
    "acsf",
)
ML_ALGOS = ("linear", "krr", "mlp")


def run_program(parser: argparse.ArgumentParser, args: argparse.Namespace):
    """Run the program

    Params
    ------
    parser: current argument parser
    args: current arguments in the parser namespace

    """

    # Run build train data program
    if args.command == "build_dataset":
        modules.build_dataset.run_all(
            args.input_format,
            args.descriptor,
            args.systems_folder,
            args.output_folder,
            args.ds_path,
            args.test_pct,
            args.rm_corr,
            args.delpospes,
        )

    # Run train program
    if args.command == "train":
        modules.train.run_all(
            args.ml_algorithm,
            args.features_path,
            args.property_path,
            args.output_folder,
            args.hp_path,
            args.scale_data,
        )

    # Run predictor program
    elif args.command == "predict":
        modules.predict.run_all(
            args.trained_model_file,
            args.features_file,
            args.scaler_path,
            args.output_path,
        )

    # Run convert program
    elif args.command == "convert":
        modules.convert.run_all(
            args.systems_folder,
            args.output_folder,
            args.descriptor,
        )


def parse_build_dataset(parser: argparse.ArgumentParser):
    """Parse build train data parser

    Params
    ------
    parser: current build train data parser

    """

    # Positional arguments
    parser.add_argument(
        "input_format",
        help="What type of input format will be used",
        choices=INPUT_FORMATS_DATASET,
    )
    parser.add_argument(
        "descriptor",
        help="Which descriptor to use",
        choices=DESCRIPTORS,
    )
    parser.add_argument(
        "systems_folder",
        help="Path to folder containing the systems used for training",
        type=str,
    )
    parser.add_argument(
        "output_folder",
        help="Folder to output the files to (path must exist)",
        type=str,
    )

    # Optional arguments
    parser.add_argument(
        "--dspath",
        dest="ds_path",
        action="store",
        help="Path to file with settings for the selected descriptor",
    )
    parser.add_argument(
        "--testpct",
        dest="test_pct",
        action="store",
        help="Percentage of the data to be separated as testing",
    )
    parser.add_argument(
        "--rmcorr",
        dest="rm_corr",
        action="store",
        help="Columns with correlation above this value are removed",
    )
    parser.add_argument(
        "--delpospes",
        action="store_true",
        help="Delete data with positive PES from the dataset",
    )

    # Default behavior
    parser.set_defaults(func=run_program)


def parse_train(parser: argparse.ArgumentParser):
    """Parse train parser

    Params
    ------
    parser: current argument parser

    """

    # Positional arguments
    parser.add_argument(
        "ml_algorithm",
        help="Which Machine Learning model to use",
        choices=ML_ALGOS,
    )
    parser.add_argument(
        "features_path",
        help="Path to CSV file containing the features",
        type=str,
    )
    parser.add_argument(
        "property_path",
        help="Path to CSV file containing the property",
        type=str,
    )
    parser.add_argument(
        "output_folder",
        help="Folder to save BIN file with predictor and scaler parameters",
        type=str,
    )

    # Optional arguments
    parser.add_argument(
        "--hppath",
        dest="hp_path",
        action="store",
        help="Path to file with manually specified hyperparams for the model",
    )
    parser.add_argument(
        "--scaledata",
        dest="scale_data",
        action="store_true",
        help="Scale the training dataset and save the scaler parameters",
    )

    # Default behavior
    parser.set_defaults(func=run_program)


def parse_predict(parser):
    """Parse train parser"""

    # Positional arguments
    parser.add_argument(
        "trained_model_file",
        help="Path to file containing a valid trained ML model",
        type=str,
    )
    parser.add_argument(
        "features_file",
        help="Path to CSV file containing the features",
        type=str,
    )
    parser.add_argument(
        "scaler_path",
        help="Path to scaler used in the training",
        type=str,
    )
    parser.add_argument(
        "output_path",
        help="Path to save predicted properties",
        type=str,
    )

    # Default behavior
    parser.set_defaults(func=run_program)


def parse_convert(parser):
    """Parse convert parser"""

    # Positional arguments
    parser.add_argument(
        "systems_folder",
        help="Path to folder containing the systems to convert",
        type=str,
    )
    parser.add_argument(
        "output_folder",
        help="Path to the folder to output files",
        type=str,
    )
    parser.add_argument(
        "descriptor",
        help="Path to descriptor algorithm",
        type=str,
    )

    # Default behavior
    parser.set_defaults(func=run_program)


def parse_all_args():
    """Parse all arguments"""

    # Main parser
    parser = argparse.ArgumentParser(
        prog="adspt.py",
        description="Trains ML models and predicts PES",
        epilog="See '<command> --help' to read about a specific sub-command.",
    )
    sub_parsers = parser.add_subparsers(dest="command", help="Sub-commands")

    # Build train data parser
    build_dataset_parser = sub_parsers.add_parser(
        "build_dataset", help="Build training dataset from a folder"
    )
    parse_build_dataset(build_dataset_parser)

    # Train parser
    train_parser = sub_parsers.add_parser(
        "train", help="Train a ML model to predict PES"
    )
    parse_train(train_parser)

    # Predict parser
    predict_parser = sub_parsers.add_parser(
        "predict", help="Predict PES using a trained ML model"
    )
    parse_predict(predict_parser)

    # Convert parser
    convert_parser = sub_parsers.add_parser(
        "convert", help="Convert new data to ML-friendly format"
    )
    parse_convert(convert_parser)

    # Parse everything
    args = parser.parse_args()
    if args.command is not None:
        args.func(parser, args)
    else:
        parser.print_help()


def main():
    parse_all_args()


if __name__ == "__main__":
    main()
