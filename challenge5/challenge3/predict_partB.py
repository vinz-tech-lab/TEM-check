"""Part B predictions: python predict_partB.py <challenge-3 folder> [predictions.csv]
Keeps the part A rows already in predictions.csv."""
import csv, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import diffid

if __name__ == "__main__":
    root = sys.argv[1]; out = sys.argv[2] if len(sys.argv) > 2 else "predictions.csv"
    D = os.path.join(root, "data"); rows = []
    for c in csv.DictReader(open(os.path.join(D, "cases.csv"))):
        if c["part"] != "diffraction": continue
        r = diffid.measure_calibrated(np.load(os.path.join(D, c["file"]))["pattern"], float(c["k_per_px_invA"]), float(c["camera_length_mm"]))
        rows.append({"case": c["case"], "defocus_nm": "", "astigmatism_nm": "", "astigmatism_deg": "", "specimen": r["specimen"], "a_A": round(r["a_A"], 4)})
    old = {}
    if os.path.exists(out):
        old = {r["case"]: r for r in csv.DictReader(open(out)) if not r["case"].startswith("diff")}
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, ["case", "defocus_nm", "astigmatism_nm", "astigmatism_deg", "specimen", "a_A"])
        w.writeheader(); w.writerows(old.values()); w.writerows(rows)
    print(f"wrote {len(rows)} part B rows (+{len(old)} other rows kept) to {out}")
