"""Project path constants.

Every file path in the project is built from these constants (contract sections 2 and 9.6).
Never write absolute or user-specific paths anywhere else.
"""

from pathlib import Path

ROOT: Path = Path(__file__).resolve().parents[2]

# Data
DATA_RAW: Path = ROOT / "data" / "raw"
DATA_PROCESSED: Path = ROOT / "data" / "processed"
DATA_ATTACKS: Path = ROOT / "data" / "attacks"
DATA_COLLECTED: Path = ROOT / "data" / "collected"

CMU_CSV: Path = DATA_RAW / "DSL-StrongPasswordData.csv"
CMU_NPZ: Path = DATA_PROCESSED / "cmu.npz"
NORM_STATS_FILE: Path = DATA_PROCESSED / "norm_stats.json"
COLLECTED_NPZ: Path = DATA_COLLECTED / "collected.npz"
COLLECTED_RAW: Path = DATA_COLLECTED / "raw"

# Splits and configs
SPLITS_FILE: Path = ROOT / "splits" / "splits.json"
CONFIGS: Path = ROOT / "configs"

# Results
RESULTS_RUNS: Path = ROOT / "results" / "runs"
RESULTS_ATTACKS_GAN: Path = ROOT / "results" / "attacks" / "gan"

# Report
REPORT_FIGURES: Path = ROOT / "report" / "figures"
REPORT_TABLES: Path = ROOT / "report" / "tables"
SLIDE_NOTES: Path = ROOT / "report" / "slide_notes"

# Demo
DEMO_DIR: Path = ROOT / "demo"
DEMO_THRESHOLD_FILE: Path = DEMO_DIR / "threshold.json"
