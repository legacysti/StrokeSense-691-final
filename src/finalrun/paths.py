"""Where the final run reads from and writes to.

Inputs shared with the earlier runs are read-only: keypoints, manifests and the gold set live in data/. The earlier
v1/v2 record is in results/v1_v2/. Everything the final run produces goes under results/, models/ and figures/.
(2026-12-08 relayout: the final run was moved from final_run/ to the repository root; see LOCK.json "relayout".)
"""
from pathlib import Path

RUN = Path(__file__).resolve().parents[2]          # repository root
ROOT = RUN                                         # same folder since the 2026-12-08 relayout

# shared inputs (read-only)
KP = ROOT / "data" / "keypoints"
MANIFEST_COURT = ROOT / "data" / "manifest_court.csv"
MANIFEST_THETIS = ROOT / "data" / "manifest_thetis.csv"
OLD_CONTACT_V2 = ROOT / "results" / "v1_v2" / "contact_v2.csv"   # the locked-record contact, for comparison only

# final-run outputs
DATA = RUN / "data"
CONFIGS = RUN / "configs"
RESULTS = RUN / "results"
MODELS = RUN / "models"
FIGURES = RUN / "figures"
