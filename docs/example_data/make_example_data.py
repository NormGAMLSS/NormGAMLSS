"""
Synthetic example data for the protocol (no real participants).

Writes reference.csv (six training sites, outcome as a column) and
new_site.csv (two unseen sites with diagnoses; the outcome is read from a
FreeSurfer-style stats/aseg.stats file per subject):

    python make_example_data.py path/to/data
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

out = Path(sys.argv[1]) if len(sys.argv) > 1 else sys.exit(__doc__)
out.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(7)
y_val = "EstimatedTotalIntraCranialVol"   # eTIV in mm^3


def etiv(age, sex, site_offset, spread=1.0):
    mu = 1.42e6 + 1.55e5 * (sex == "M") - 900 * (age - 50) - 12 * (age - 50) ** 2
    noise = rng.standard_t(8, len(age)) * 1.05e5 * spread      # heavier tails than normal
    return mu + site_offset + noise + 2.0e4 * rng.gamma(2, 1, len(age))  # slight right skew


def subjects(site, n, ages, first_id, diagnoses=("CN",), p=None):
    age = rng.uniform(*ages, n).round(1)
    return pd.DataFrame({"subject_id": [f"sub-{first_id + k:05d}" for k in range(n)],
                         "age": age, "sex": rng.choice(["F", "M"], n), "site": site,
                         "diagnosis": rng.choice(diagnoses, n, p=p)})


# Reference (training) sites: healthy individuals, outcome stored directly
reference = pd.concat([subjects(f"site_{s}", n, (20, 88), 1000 * i)
                       for i, (s, n) in enumerate(zip("ABCDEF", (220, 180, 150, 200, 130, 160)))])
offsets = dict(zip(sorted(set(reference.site)), (0, 3.5e4, -2.5e4, 1.5e4, -4e4, 6e3)))
reference[y_val] = etiv(reference.age.to_numpy(), reference.sex.to_numpy(),
                        reference.site.map(offsets).to_numpy()).round(3)
reference.to_csv(out / "reference.csv", index=False)

# New sites: shifted and wider, mixed diagnoses, outcome only in aseg.stats files
new = []
for i, (site, n, offset, spread) in enumerate([("site_G", 250, 9e4, 1.15), ("site_H", 200, -7e4, 1.0)]):
    d = subjects(site, n, (50, 90), 10000 + 1000 * i, ("CN", "MCI", "AD"), (0.6, 0.25, 0.15))
    for sid, value in zip(d.subject_id, etiv(d.age.to_numpy(), d.sex.to_numpy(), offset, spread)):
        stats = out / "freesurfer" / sid / "stats"
        stats.mkdir(parents=True, exist_ok=True)
        (stats / "aseg.stats").write_text(
            f"# Measure {y_val}, eTIV, Estimated Total Intracranial Volume, {value:.6f}, mm^3\n")
    new.append(d.assign(freesurfer_dir=[str(out / "freesurfer" / s) for s in d.subject_id]))
pd.concat(new).to_csv(out / "new_site.csv", index=False)
print(f"Wrote reference.csv and new_site.csv to {out}")
