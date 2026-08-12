# ==============================================================================
# AgriGuard AI — Epic 2, Story 1: Google Colab Setup
# GPU Verification · Dependency Installation · Drive Mount · Dataset Validation
# Python 3.10+ | Compatible with Google Colab T4 / V100 / A100
# Last updated: 2026-08
# ==============================================================================

# ── Imports (standard library only — always available) ──────────────────────
import os
import sys
import platform
import subprocess
import time
import textwrap
from pathlib import Path
from datetime import datetime

# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  SECTION 1 — Hardware & GPU Runtime Verification                           ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

def _banner(title: str, width: int = 65) -> None:
    """Print a formatted section banner."""
    print("\n" + "═" * width)
    print(f"  {title}")
    print("═" * width)


def check_gpu_environment() -> dict:
    """
    Verify CUDA / GPU availability and return a status report dict.

    Returns
    -------
    dict
        Keys: cuda_available, gpu_name, gpu_count, gpu_memory_gb,
              torch_version, python_version, platform_info
    """
    _banner("1 ▸ Hardware & GPU Runtime Verification")

    try:
        import torch
    except ImportError:
        print("  ⚠️  PyTorch not yet installed — will be installed in Section 2.")
        return {"cuda_available": False, "gpu_name": "N/A", "torch_version": "not_installed"}

    status = {
        "cuda_available":  torch.cuda.is_available(),
        "gpu_name":        "N/A",
        "gpu_count":       0,
        "gpu_memory_gb":   0.0,
        "torch_version":   torch.__version__,
        "python_version":  sys.version.split()[0],
        "platform_info":   platform.platform(),
    }

    print(f"  Python Version  : {status['python_version']}")
    print(f"  PyTorch Version : {status['torch_version']}")
    print(f"  Platform        : {status['platform_info']}")
    print()

    if status["cuda_available"]:
        status["gpu_count"] = torch.cuda.device_count()
        status["gpu_name"]  = torch.cuda.get_device_name(0)
        mem_bytes           = torch.cuda.get_device_properties(0).total_memory
        status["gpu_memory_gb"] = round(mem_bytes / (1024 ** 3), 2)

        print(f"  ✅ CUDA Available   : True")
        print(f"  🖥️  GPU Device       : {status['gpu_name']}")
        print(f"  🔢 GPU Count        : {status['gpu_count']}")
        print(f"  💾 VRAM (Total)     : {status['gpu_memory_gb']} GB")

        # Warn if VRAM is insufficient for T5 fine-tuning
        if status["gpu_memory_gb"] < 12:
            print("\n  ⚠️  WARNING: < 12 GB VRAM detected.")
            print("     T5-Large fine-tuning may OOM. Consider upgrading to V100/A100.")
    else:
        print("  ❌ CUDA NOT Available!")
        print()
        print(textwrap.dedent("""\
              ACTION REQUIRED ──────────────────────────────────────────
              1. Go to  Runtime > Change runtime type
              2. Set Hardware accelerator → GPU (T4 / V100 / A100)
              3. Click Save, then re-run this cell.
              ───────────────────────────────────────────────────────────"""))

    return status


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  SECTION 2 — Dependency Installation                                       ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

# Pin versions for reproducibility — update as new releases are validated.
PINNED_PACKAGES = [
    "transformers>=4.40.0,<5.0.0",
    "peft>=0.11.0,<1.0.0",
    "datasets>=2.19.0,<3.0.0",
    "accelerate>=0.30.0",
    "sentencepiece>=0.2.0",
    "bitsandbytes>=0.43.0",  # QLoRA / 4-bit quant support
    "evaluate>=0.4.0",       # Metric evaluation (ROUGE, BLEU)
    "rouge-score>=0.1.2",
    "scipy>=1.13.0",
    "scikit-learn>=1.4.0",
    "matplotlib>=3.8.0",
    "seaborn>=0.13.0",
    "pandas>=2.2.0",
    "openpyxl>=3.1.0",       # Excel export support
    "tqdm>=4.66.0",
]


def install_dependencies(quiet: bool = True) -> bool:
    """
    Install all required packages via pip with version pinning.

    Parameters
    ----------
    quiet : bool
        If True, suppress verbose pip output (default: True).

    Returns
    -------
    bool
        True if all packages installed successfully, False otherwise.
    """
    _banner("2 ▸ Dependency Installation (Transformers · PEFT · Datasets · ...)")

    print(f"  📦 Installing {len(PINNED_PACKAGES)} packages...\n")

    pip_cmd = [sys.executable, "-m", "pip", "install"]
    if quiet:
        pip_cmd.append("-q")
    pip_cmd += PINNED_PACKAGES

    start_time = time.time()
    result = subprocess.run(pip_cmd, capture_output=quiet, text=True)
    elapsed = time.time() - start_time

    if result.returncode == 0:
        print(f"  ✅ All dependencies installed successfully  ({elapsed:.1f}s)")
        _print_package_table()
        return True
    else:
        print("  ❌ Installation encountered errors:")
        if result.stderr:
            # Surface only the last 20 lines of pip error output
            err_lines = result.stderr.strip().splitlines()
            for line in err_lines[-20:]:
                print(f"     {line}")
        return False


def _print_package_table() -> None:
    """Print installed versions of key packages in a compact table."""
    import importlib.metadata as meta

    key_packages = [
        "torch", "transformers", "peft", "datasets",
        "accelerate", "bitsandbytes", "evaluate",
    ]

    print()
    print(f"  {'Package':<18} {'Version':>12}")
    print(f"  {'-'*18} {'-'*12}")

    for pkg in key_packages:
        try:
            version = meta.version(pkg)
        except meta.PackageNotFoundError:
            version = "not found"
        print(f"  {pkg:<18} {version:>12}")


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  SECTION 3 — Google Drive Mount                                            ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

DRIVE_MOUNT_POINT = "/content/drive"
DRIVE_DATA_DIR    = f"{DRIVE_MOUNT_POINT}/MyDrive/AgriGuard_AI/data/raw"


def mount_google_drive(mount_point: str = DRIVE_MOUNT_POINT) -> bool:
    """
    Mount Google Drive and verify the AgriGuard data directory is accessible.

    Parameters
    ----------
    mount_point : str
        Filesystem path at which to mount Google Drive.

    Returns
    -------
    bool
        True if Drive mounted successfully, False on failure.
    """
    _banner("3 ▸ Google Drive Mount")

    # Check if already mounted (avoids redundant auth prompts on re-run)
    mount_path = Path(mount_point)
    if mount_path.exists() and any(mount_path.iterdir()):
        print(f"  ℹ️  Google Drive already mounted at: {mount_point}")
        return True

    try:
        from google.colab import drive
        drive.mount(mount_point, force_remount=False)
        print(f"  ✅ Google Drive mounted at: {mount_point}")
        return True
    except ModuleNotFoundError:
        print("  ⚠️  Not running in Google Colab — Drive mount skipped.")
        print("     (Running locally? Set DRIVE_DATA_DIR to your local data path.)")
        return False
    except Exception as exc:
        print(f"  ❌ Drive mount failed: {exc}")
        return False


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  SECTION 4 — Dataset Verification & Historical Completeness Check          ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

# Dataset manifest: filename → (expected_min_mb, description)
DATASET_MANIFEST: dict = {
    "Multilingual_Expert_Advisory.csv": (
        15.0,
        "Multilingual expert advisory corpus (hi/te/ta/en)"
    ),
    "merged_feature_store.csv": (
        35.0,
        "Merged crop/climate/soil feature store (2015-2024)"
    ),
    "Unified_Decadal_Master_2015_2024.csv": (
        1.0,
        "Unified decadal master dataset — crop yield + climate + advisory"
    ),
}

# Columns to search for year data in the decadal master
YEAR_COLUMN_CANDIDATES = ["year", "Year", "YEAR", "date_year", "harvest_year"]
EXPECTED_YEAR_RANGE    = range(2015, 2025)  # 2015–2024 inclusive


def verify_datasets(data_dir: str = DRIVE_DATA_DIR) -> dict:
    """
    Verify all required datasets exist, meet minimum size thresholds,
    and check year-range completeness for the decadal master CSV.

    Parameters
    ----------
    data_dir : str
        Path to the directory containing raw CSV datasets.

    Returns
    -------
    dict
        {filename: {"exists": bool, "size_mb": float, "issues": list[str]}}
    """
    _banner("4 ▸ Dataset Verification & Historical Completeness (2015–2024)")

    data_path = Path(data_dir)

    # Create directory if absent (before first data upload)
    if not data_path.exists():
        print(f"  📁 Creating dataset directory: {data_dir}")
        data_path.mkdir(parents=True, exist_ok=True)

    report: dict = {}
    all_ok = True

    print(f"  📂 Scanning: {data_dir}\n")
    print(f"  {'File':<44} {'Size':>8}  Status")
    print(f"  {'-'*44} {'-'*8}  {'-'*30}")

    for filename, (min_mb, description) in DATASET_MANIFEST.items():
        file_path = data_path / filename
        entry = {"exists": False, "size_mb": 0.0, "issues": []}

        if file_path.exists():
            entry["exists"] = True
            size_mb = file_path.stat().st_size / (1024 * 1024)
            entry["size_mb"] = round(size_mb, 2)

            issues = []

            # File size sanity check
            if size_mb < min_mb:
                issues.append(
                    f"size {size_mb:.1f} MB < expected minimum {min_mb} MB — file may be truncated"
                )

            # Temporal completeness check (decadal master only)
            if "Decadal_Master" in filename and not issues:
                issues += _check_year_coverage(file_path)

            entry["issues"] = issues
            status = "✅ OK" if not issues else f"⚠️  {issues[0]}"
            print(f"  {filename:<44} {size_mb:>7.2f}MB  {status}")

        else:
            entry["issues"].append("file not found")
            all_ok = False
            print(f"  {filename:<44} {'—':>8}   ❌ Missing")
            print(f"     ↳ Expected at: {file_path}")

        report[filename] = entry

    print(f"\n  {'─'*80}")

    missing = [f for f, v in report.items() if not v["exists"]]
    warned  = [f for f, v in report.items() if v["exists"] and v["issues"]]

    if not missing and not warned:
        print("  🚀 All datasets verified — Ready for Story 2 (EDA & Corpus Analysis)")
    else:
        if missing:
            print(f"  ❌ {len(missing)} file(s) missing. Upload them to:")
            print(f"     {data_dir}")
        if warned:
            print(f"  ⚠️  {len(warned)} file(s) have warnings — review above for details.")

        print("\n  💡 TIP: List what is already in the folder with:")
        print(f'     !ls -lh "{data_dir}"')

    return report


def _check_year_coverage(file_path: Path) -> list:
    """
    Load the decadal master CSV and verify 2015-2024 year coverage.

    Returns
    -------
    list[str]
        Issue strings (empty if all years present).
    """
    try:
        import pandas as pd

        # Read headers only first to find year column cheaply
        df_headers = pd.read_csv(file_path, nrows=0)
        year_col = next(
            (c for c in df_headers.columns if c in YEAR_COLUMN_CANDIDATES), None
        )

        if year_col is None:
            return [f"no year column found (expected one of: {YEAR_COLUMN_CANDIDATES})"]

        # Read full year column
        df = pd.read_csv(file_path, usecols=[year_col], dtype={year_col: "Int64"})
        present_years = set(df[year_col].dropna().unique().tolist())
        missing_years = sorted(set(EXPECTED_YEAR_RANGE) - present_years)

        if missing_years:
            return [f"missing years in dataset: {missing_years}"]
        return []

    except Exception as exc:
        return [f"could not validate year coverage: {exc}"]


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  SECTION 5 — Session Summary & Next Steps                                  ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

def print_session_summary(
    gpu_status: dict,
    dep_ok: bool,
    drive_ok: bool,
    dataset_report: dict
) -> None:
    """Print a compact status table and next-step guidance."""
    _banner("5 ▸ Session Summary")

    checks = {
        "GPU / CUDA":        gpu_status.get("cuda_available", False),
        "Dependencies":      dep_ok,
        "Google Drive":      drive_ok,
        "Datasets Present":  all(v["exists"] for v in dataset_report.values()),
        "Data Completeness": all(not v["issues"] for v in dataset_report.values()),
    }

    for check, passed in checks.items():
        icon = "✅" if passed else "❌"
        print(f"  {icon}  {check}")

    overall = all(checks.values())
    print()

    if overall:
        print("  🎉 Environment fully configured.")
        print("  ➡️  Proceed to: Epic 2 · Story 2 — EDA & Corpus Analysis")
    else:
        print("  🛠️  Resolve the ❌ items above before proceeding to Story 2.")

    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"\n  Session logged at: {ts}")


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  ENTRY POINT — Run all setup steps in sequence                             ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

if __name__ == "__main__":
    print("╔══════════════════════════════════════════════════════════════════╗")
    print("║   AgriGuard AI  ·  Epic 2 · Story 1  ·  Colab Environment Setup ║")
    print("╚══════════════════════════════════════════════════════════════════╝")

    # Step 1: GPU check (before pip install; torch may already be present in Colab)
    gpu_status = check_gpu_environment()

    # Step 2: Install / upgrade all dependencies
    dep_ok = install_dependencies(quiet=True)

    # Step 3: Mount Google Drive
    drive_ok = mount_google_drive()

    # Step 4: Verify datasets and temporal completeness
    dataset_report = verify_datasets(DRIVE_DATA_DIR)

    # Step 5: Print session summary
    print_session_summary(gpu_status, dep_ok, drive_ok, dataset_report)
