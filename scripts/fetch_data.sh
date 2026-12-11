#!/usr/bin/env bash
# Fetch NAB, SMAP/MSL (Telemanom), and SMD (OmniAnomaly) into data/ and check the layout.
# Run on a machine with network access. The sandbox used to write this has none.
# Telemanom's data archive link is in its README; set TELEMANOM_ZIP_URL to that link if the default is stale.
set -euo pipefail
ROOT="${1:-data}"
mkdir -p "$ROOT"

# 1) NAB: a git clone. data/**/*.csv and labels/combined_windows.json live in the repo.
if [ ! -d "$ROOT/nab" ]; then
  git clone --depth 1 https://github.com/numenta/NAB.git "$ROOT/nab"
fi

# 2) SMAP/MSL (Telemanom). The archive is linked from the Telemanom README.
#    It must contain train/, test/ and labeled_anomalies.csv for both SMAP and MSL.
if [ ! -d "$ROOT/smap_msl" ] && [ -z "${TELEMANOM_ZIP_URL:-}" ]; then
  echo "SKIP SMAP/MSL: set TELEMANOM_ZIP_URL to the archive link to fetch it. Continuing with NAB and SMD."
elif [ ! -d "$ROOT/smap_msl" ]; then
  curl -L -o "$ROOT/telemanom.zip" "$TELEMANOM_ZIP_URL"
  mkdir -p "$ROOT/smap_msl_tmp"
  unzip -q "$ROOT/telemanom.zip" -d "$ROOT/smap_msl_tmp"
  # Move the folder that contains labeled_anomalies.csv to data/smap_msl
  SRC=$(dirname "$(find "$ROOT/smap_msl_tmp" -name labeled_anomalies.csv | head -n 1)")
  mv "$SRC" "$ROOT/smap_msl"
  rm -rf "$ROOT/smap_msl_tmp" "$ROOT/telemanom.zip"
fi

# 3) SMD (OmniAnomaly). Clone the repo, then find the machine files.
if [ ! -d "$ROOT/smd" ]; then
  git clone --depth 1 https://github.com/NetManAIOps/OmniAnomaly.git "$ROOT/omni_tmp"
  SRC=$(dirname "$(find "$ROOT/omni_tmp" -path '*test_label*' -name '*.txt' | head -n 1)")/..
  mkdir -p "$ROOT/smd"
  cp -r "$SRC/train" "$SRC/test" "$SRC/test_label" "$ROOT/smd/"
  rm -rf "$ROOT/omni_tmp"
fi

# Layout check
python3 - "$ROOT" << 'PY'
import sys
from pathlib import Path
root = Path(sys.argv[1])
checks = {
    "NAB csvs": len(list((root / "nab" / "data").rglob("*.csv"))) if (root / "nab" / "data").exists() else 0,
    "NAB labels": (root / "nab" / "labels" / "combined_windows.json").exists(),
    "SMAP/MSL labeled_anomalies.csv": (root / "smap_msl" / "labeled_anomalies.csv").exists(),
    "SMAP/MSL train/test": (root / "smap_msl" / "train").is_dir() and (root / "smap_msl" / "test").is_dir(),
    "SMD machines": len(list((root / "smd" / "test").glob("*.txt"))) if (root / "smd" / "test").exists() else 0,
    "SMD test_label": (root / "smd" / "test_label").is_dir(),
}
for k, v in checks.items():
    print(f"{k}: {v}")
ok = checks["NAB csvs"] > 0 and checks["NAB labels"] and checks["SMAP/MSL labeled_anomalies.csv"] and checks["SMD machines"] > 0
print("OK" if ok else "LAYOUT PROBLEM: see the counts above")
PY
