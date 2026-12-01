#!/usr/bin/env python3
"""Harvest naive-fusion baseline metrics (B/C/B'/C'/D) from an eval root and print
per-backbone/per-dataset cells in the rebuttal-table format (N/M/@10/@5/@1).

Usage:
  python3 harvest_dummy_bcd.py --root <eval_root> --variant dummy3|dummy4 [--root2 <root>]

Cell = N/M/@10/@5/@1 where
  N   = overlap@nodlt/points/auc@10cm(%)   (outside SfM support, Table-3 N)
  M   = overlap@1/points/auc@10cm(%)        (monocular pixels)
  @10 = points/auc@10cm(%)  @5 = points/auc@05cm(%)  @1 = points/auc@01cm(%)
(MV-dVRK uses the same cm keys; the paper prints them as mm.)
"""
import argparse, glob, json, os

DATASETS = ["scannetpp_4", "eth3d_4", "tandt_4", "4ddress", "mvdvrk"]

# backbone -> {dataset: method-stem}. h10scaffold on scannetpp/eth3d/tandt/mvdvrk;
# pi3scaffold (or pi3's own) on 4ddress.
def stems(variant: str):
    v = variant  # "dummy3" or "dummy4"
    h10 = {
        "Pi3":        f"ggpt_{v}_pi3_h10scaffold",
        "Pi3X":       f"ggpt_{v}_pi3x_h10scaffold",
        "VGGT":       f"ggpt_{v}_vggtbase_h10scaffold",
        "VGGT-Omega": f"ggpt_{v}_vggt_h10scaffold",
        "MapAnything":f"ggpt_{v}_mapanything_h10scaffold",
        "MASt3R†": f"ggpt_{v}_h10dga_11",
    }
    pi3s = {
        "Pi3":        f"ggpt_{v}_pi3",
        "Pi3X":       f"ggpt_{v}_pi3x_pi3scaffold",
        "VGGT":       f"ggpt_{v}_vggtbase_pi3scaffold",
        "VGGT-Omega": f"ggpt_{v}_vggt_pi3scaffold",
        "MapAnything":f"ggpt_{v}_mapanything_pi3scaffold",
        "MASt3R†": f"ggpt_{v}_h10dga_11_pi3scaffold",
    }
    out = {}
    for bb in h10:
        out[bb] = {}
        for ds in DATASETS:
            out[bb][ds] = pi3s[bb] if ds == "4ddress" else h10[bb]
    return out


def find_json(roots, ds, stem):
    for root in roots:
        # threshold suffix present on matched datasets, absent otherwise -> glob
        pats = [
            os.path.join(root, f"ggpt_{ds}", f"{stem}__SC_SP_{ds}.json"),
            os.path.join(root, f"ggpt_{ds}", f"{stem}__SC_SP__*_{ds}.json"),
        ]
        for p in pats:
            hits = sorted(glob.glob(p))
            if hits:
                return hits[0]
    return None


def cell(path):
    if path is None:
        return None
    try:
        d = json.load(open(path))
        a = d["average"]
    except Exception:
        return None
    u = str(d.get("unit", "cm")).strip() or "cm"  # cm for most, mm for MV-dVRK
    def g(k):
        v = a.get(k)
        return None if v is None else round(float(v), 1)
    n = g("overlap@nodlt/points/auc@10%s(%%)" % u)
    m = g("overlap@1/points/auc@10%s(%%)" % u)
    t10 = g("points/auc@10%s(%%)" % u)
    t5 = g("points/auc@05%s(%%)" % u)
    t1 = g("points/auc@01%s(%%)" % u)
    ns = len(d.get("per_scene", {}))
    return (n, m, t10, t5, t1, ns)


def fmt(c):
    if c is None:
        return "MISSING"
    n, m, t10, t5, t1, ns = c
    def s(x):
        return "--" if x is None else f"{x:.1f}"
    return f"{s(n)}/{s(m)}/{s(t10)}/{s(t5)}/{s(t1)}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--root2", default="")
    ap.add_argument("--variant", required=True, choices=["dummy3", "dummy4"])
    args = ap.parse_args()
    roots = [args.root] + ([args.root2] if args.root2 else [])
    st = stems(args.variant)
    print(f"# variant={args.variant} roots={[os.path.basename(r) for r in roots]}")
    print(f"{'Backbone':13} | " + " | ".join(f"{d:>28}" for d in DATASETS))
    for bb, dsmap in st.items():
        cells = []
        for ds in DATASETS:
            c = cell(find_json(roots, ds, dsmap[ds]))
            cells.append(fmt(c))
        print(f"{bb:13} | " + " | ".join(f"{c:>28}" for c in cells))


if __name__ == "__main__":
    main()
