"""Zip the final submission: executed notebook + everything it reads + the code that produced it.

    python scripts/make_submission.py      -> submission/StrokeSense_submission.zip

Allowlist only. Never included: videos/, data/raw, data/overlays, data/keypoints, data/_xfer, models/,
results/demo_cache*, results/review_cache, results/discrepancies (these hold video frames or bulk data).
The executed notebook itself contains the §1.4 stills of both players (approved by mo).
"""
from __future__ import annotations

import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INCLUDE = [
    "notebooks/StrokeSense_final.ipynb",
    "results/*.json", "results/*.csv",
    "figures/*.png",
    "data/manifest_thetis.csv", "data/manifest_court.csv", "data/thetis_handedness.csv", "data/thetis_venue.csv",
    "data/gold/*.csv", "data/review_discrepancies.csv", "data/coach_review_form.csv",
    "results/coach_review/key.csv",
    "specs/*.md", "report/*.md",
    "src/**/*.py", "scripts/*.py", "tests/*.py",
    "README.md", "NOTES.md", "pyproject.toml",
]
NEVER = ("videos/", "data/raw", "data/overlays", "data/keypoints", "data/_xfer", "models/",
         "results/demo_cache", "results/review_cache", "results/discrepancies", "results/coach_review/item_", ".venv", "__pycache__")


def main() -> None:
    nb = ROOT / "notebooks" / "StrokeSense_final.ipynb"
    if '"execution_count": null' in nb.read_text(encoding="utf-8"):
        raise SystemExit("notebook is not executed yet: run\n"
                         "  jupyter nbconvert --to notebook --execute --inplace notebooks\\StrokeSense_final.ipynb")
    files = sorted({p for pat in INCLUDE for p in ROOT.glob(pat) if p.is_file()})
    files = [p for p in files if not any(n in p.relative_to(ROOT).as_posix() for n in NEVER)]
    out = ROOT / "submission" / "StrokeSense_submission.zip"
    out.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for p in files:
            z.write(p, Path("StrokeSense") / p.relative_to(ROOT))
    print(f"{len(files)} files -> {out} ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
