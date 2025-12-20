"""Data downloading utilities."""

from pathlib import Path
import shutil
import subprocess


def download_from_kaggle(data_dir: Path) -> bool:
    """
    Download dataset from Kaggle using Kaggle API.

    Args:
        data_dir: Path to data directory

    Returns:
        True if download was successful, False otherwise
    """
    try:
        import kaggle

        print("Downloading dataset from Kaggle...")
        dataset_name = "pratik2901/multiclass-weather-dataset"

        # Download to temporary directory
        temp_dir = data_dir.parent / "temp_kaggle_download"
        temp_dir.mkdir(parents=True, exist_ok=True)

        # Download dataset
        kaggle.api.dataset_download_files(dataset_name, path=str(temp_dir), unzip=True)

        # Find the class directories (Cloudy, Rain, Shine, Sunrise)
        class_dirs = [
            d
            for d in temp_dir.iterdir()
            if d.is_dir() and d.name in ["Cloudy", "Rain", "Shine", "Sunrise"]
        ]

        if class_dirs:
            # Move class directories directly
            for class_dir in class_dirs:
                dest = data_dir / class_dir.name
                if dest.exists():
                    shutil.rmtree(dest)
                shutil.move(str(class_dir), str(dest))
            print(f"Dataset extracted to {data_dir}")
        else:
            # Try to find nested structure
            for subdir in temp_dir.iterdir():
                if subdir.is_dir():
                    nested_class_dirs = [
                        d
                        for d in subdir.iterdir()
                        if d.is_dir()
                        and d.name in ["Cloudy", "Rain", "Shine", "Sunrise"]
                    ]
                    if nested_class_dirs:
                        for class_dir in nested_class_dirs:
                            dest = data_dir / class_dir.name
                            if dest.exists():
                                shutil.rmtree(dest)
                            shutil.move(str(class_dir), str(dest))
                        print(f"Dataset extracted to {data_dir}")
                        break

        # Cleanup
        shutil.rmtree(temp_dir)
        print("Dataset downloaded successfully from Kaggle!")
        return True

    except ImportError:
        print(
            "Kaggle package not installed. Install with: pip install kaggle "
            "or uv pip install kaggle"
        )
        return False
    except Exception as e:
        print(f"Failed to download from Kaggle: {e}")
        print(
            "Please ensure you have configured Kaggle API credentials. "
            "See: https://github.com/Kaggle/kaggle-api#api-credentials"
        )
        return False


def download_data(data_dir: Path) -> None:
    """
    Download dataset from DVC remote storage or Kaggle.

    Tries DVC first, then falls back to Kaggle API.

    Args:
        data_dir: Path to data directory
    """
    # Try DVC first
    try:
        subprocess.run(
            ["dvc", "pull"],
            check=True,
            cwd=data_dir.parent,
            capture_output=True,
            timeout=60,
        )
        print("Data pulled successfully from DVC remote.")
        return
    except (
        subprocess.CalledProcessError,
        subprocess.TimeoutExpired,
        FileNotFoundError,
    ):
        print("Could not pull data from DVC (remote not configured or unavailable).")

    # Try Kaggle as fallback
    print("Attempting to download from Kaggle...")
    if download_from_kaggle(data_dir):
        return

    # If both fail, raise error with instructions
    msg = (
        "Could not download data automatically. Please download manually:\n"
        "1. Visit: https://www.kaggle.com/datasets/pratik2901/multiclass-weather-dataset\n"
        "2. Download and extract to the 'data/' directory\n"
        "3. Ensure folder structure: data/Cloudy/, data/Rain/, data/Shine/, data/Sunrise/"
    )
    raise FileNotFoundError(msg)


def check_data_exists(data_dir: Path) -> bool:
    """
    Check if dataset exists in the data directory (case-insensitive).

    Supports both lowercase (cloudy, rain, shine, sunrise) and
    capitalized (Cloudy, Rain, Shine, Sunrise) directory names
    to work with the original Kaggle dataset structure.

    Args:
        data_dir: Path to data directory

    Returns:
        True if data exists, False otherwise
    """
    # Check for expected class directories
    expected_classes = ["cloudy", "rain", "shine", "sunrise"]

    for class_name in expected_classes:
        # Try lowercase first
        class_dir = data_dir / class_name
        # Try capitalized (original Kaggle dataset naming)
        class_dir_capitalized = data_dir / class_name.capitalize()

        # Check if either version exists with images
        lowercase_exists = class_dir.exists() and any(class_dir.iterdir())
        capitalized_exists = class_dir_capitalized.exists() and any(
            class_dir_capitalized.iterdir()
        )

        if not (lowercase_exists or capitalized_exists):
            return False

    return True


def ensure_data(data_dir: Path) -> None:
    """
    Ensure dataset is available. Download if not present.

    Args:
        data_dir: Path to data directory
    """
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)

    if not check_data_exists(data_dir):
        print(f"Data not found in {data_dir}. Attempting to download...")
        download_data(data_dir)

        if not check_data_exists(data_dir):
            msg = (
                f"Data still not available in {data_dir}. "
                "Please download manually from Kaggle."
            )
            raise FileNotFoundError(msg)
    else:
        print(f"Data found in {data_dir}")
