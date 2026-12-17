"""Part A predictions: python predict_partA.py <challenge-3 folder> [predictions.csv]"""
import csv, os, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ctffit

def one(args):
    case, path, pix, kV, Cs = args
    r = ctffit.measure(np.load(path)["image"], pix, kV, Cs)
    return {"case": case, "defocus_nm": round(r["defocus_nm"], 2), "astigmatism_nm": round(r["astigmatism_nm"], 2),
            "astigmatism_deg": round(r["astigmatism_deg"], 1), "specimen": "", "a_A": ""}

if __name__ == "__main__":
    root = sys.argv[1]; out = sys.argv[2] if len(sys.argv) > 2 else "predictions.csv"
    D = os.path.join(root, "data")
    jobs = [(c["case"], os.path.join(D, c["file"]), float(c["pixel_A"]), float(c["kV"]), float(c["Cs_mm"]))
            for c in csv.DictReader(open(os.path.join(D, "cases.csv"))) if c["part"] == "ctf"]
    with ProcessPoolExecutor() as ex:
        rows = list(ex.map(one, jobs))
    old = {}
    if os.path.exists(out):                                     # keep any part B rows already there
        old = {r["case"]: r for r in csv.DictReader(open(out)) if not r["case"].startswith("ctf")}
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, ["case", "defocus_nm", "astigmatism_nm", "astigmatism_deg", "specimen", "a_A"])
        w.writeheader(); w.writerows(rows); w.writerows(old.values())
    print(f"wrote {len(rows)} part A rows to {out}")
