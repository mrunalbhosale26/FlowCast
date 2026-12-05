
from pathlib import Path
import argparse
import sys
import traceback

import nbformat
from nbclient import NotebookClient


# Project root is the parent directory of this script.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
NOTEBOOK_DIR = PROJECT_ROOT / "notebooks"

# Run notebooks in dependency order.
PIPELINE_STAGES = [
    "02_cleaning.ipynb",
    "01_eda.ipynb",
    "03_modelling.ipynb",
    "04_deep_learning.ipynb",
]


def validate_pipeline():
    """Check that all required notebooks exist."""
    missing = []

    for notebook_name in PIPELINE_STAGES:
        notebook_path = NOTEBOOK_DIR / notebook_name

        if not notebook_path.is_file():
            missing.append(str(notebook_path))

    if missing:
        print("ERROR: Required notebook files are missing:")
        for path in missing:
            print(f"  - {path}")
        return False

    return True


def run_notebook(notebook_name):
    """Execute one notebook without modifying its saved notebook file."""
    notebook_path = NOTEBOOK_DIR / notebook_name

    print("\n" + "=" * 70)
    print(f"STARTING: {notebook_name}")
    print("=" * 70)

    notebook = nbformat.read(notebook_path, as_version=4)

    client = NotebookClient(
        notebook,
        timeout=3600,
        kernel_name="python3",
        resources={"metadata": {"path": str(NOTEBOOK_DIR)}},
        allow_errors=False,
    )

    try:
        client.execute()
        print(f"\nSUCCESS: {notebook_name}")
        return True

    except Exception:
        print(f"\nFAILED: {notebook_name}")
        traceback.print_exc()
        return False


def main():
    parser = argparse.ArgumentParser(
        description="Run the FlowCast machine learning pipeline."
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate notebooks and show execution order without running them.",
    )

    parser.add_argument(
        "--execute",
        action="store_true",
        help="Actually execute the pipeline. This can overwrite generated models and reports.",
    )

    parser.add_argument(
        "--skip-deep-learning",
        action="store_true",
        help="Skip the LSTM deep-learning stage.",
    )

    args = parser.parse_args()

    print("=" * 70)
    print("FLOWCAST PIPELINE RUNNER")
    print("=" * 70)
    print(f"Project: {PROJECT_ROOT}")

    if not validate_pipeline():
        sys.exit(1)

    stages = PIPELINE_STAGES.copy()

    if args.skip_deep_learning:
        stages.remove("04_deep_learning.ipynb")

    print("\nPipeline execution order:")

    for index, notebook_name in enumerate(stages, start=1):
        print(f"{index}. {notebook_name}")

    if args.dry_run:
        print("\nDRY RUN PASSED.")
        print("All required notebooks exist.")
        print("No notebooks were executed.")
        return

    if not args.execute:
        print("\nSafety check:")
        print("No notebooks were executed.")
        print("Use --dry-run to validate the pipeline.")
        print("Use --execute to run the pipeline.")
        return

    print("\nWARNING: Execution may overwrite generated models and reports.")
    print("The original notebook files will not be modified.")

    for notebook_name in stages:
        if not run_notebook(notebook_name):
            print("\nPIPELINE STOPPED because a notebook failed.")
            sys.exit(1)

    print("\n" + "=" * 70)
    print("FLOWCAST PIPELINE COMPLETED SUCCESSFULLY")
    print("=" * 70)


if __name__ == "__main__":
    main()
