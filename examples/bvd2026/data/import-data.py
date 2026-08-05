from pathlib import Path

import pandas as pd


# Path to the BDBV2026 dataset (from https://github.com/INRB-UMIE/BDBV2026-Data/)
BASE_DIR = Path("../../../../BDBV2026-Data")


INPUT_FILE = BASE_DIR / "data" / "insp_sitrep" / "processed" / "insp_sitrep__national_cumulative_confirmed_cases__daily.csv"
OUTPUT_FILE = BASE_DIR / "bvd2026-confirmed-cases.csv"

df = pd.read_csv(INPUT_FILE)

# Number of new cases per row = diff of the cumulative count within each 'nom' group
df["new_cases"] = df.groupby("nom")["national_cumulative_confirmed_cases"].diff()
df["new_cases"] = df["new_cases"].fillna(df["national_cumulative_confirmed_cases"]).astype(int)

# Repeat each row 'new_cases' times
expanded = df.loc[df.index.repeat(df["new_cases"])].copy()

expanded = expanded.rename(columns={"date": "Date of symptom onset "})
expanded = expanded[["nom", "Date of symptom onset "]].reset_index(drop=True)
expanded.insert(0, "ID", range(1, len(expanded) + 1))

expanded.to_csv(OUTPUT_FILE, index=False)

print(f"Total rows generated: {len(expanded)}")