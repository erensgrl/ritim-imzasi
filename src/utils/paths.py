"""Project paths. Owner: A1 (Ahmet). Contract section 2.

Every module builds file paths only from these constants; no absolute or user-specific paths.
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
DATA_ATTACKS = ROOT / "data" / "attacks"
DATA_COLLECTED = ROOT / "data" / "collected"
SPLITS_FILE = ROOT / "splits" / "splits.json"
RESULTS_RUNS = ROOT / "results" / "runs"
REPORT_FIGURES = ROOT / "report" / "figures"
REPORT_TABLES = ROOT / "report" / "tables"

# Frequently used files
CMU_CSV = DATA_RAW / "DSL-StrongPasswordData.csv"
CMU_NPZ = DATA_PROCESSED / "cmu.npz"
NORM_STATS_FILE = DATA_PROCESSED / "norm_stats.json"
COLLECTED_NPZ = DATA_COLLECTED / "collected.npz"
COLLECTED_RAW = DATA_COLLECTED / "raw"
CONFIGS = ROOT / "configs"
DEMO_THRESHOLD_FILE = ROOT / "demo" / "threshold.json"
