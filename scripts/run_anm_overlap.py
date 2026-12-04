#!/usr/bin/env python3
"""Run ProDy ANM and mode-overlap calculations on aligned structures.

Run from the repository root with:
python github_scripts/run_anm_overlap.py
"""
import argparse
import csv
import shutil
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from prody import ANM, parsePDB, writeNMD, confProDy

confProDy(verbosity="none")

HERE = Path(__file__).resolve().parent


def find_root():
    for parent in (HERE, *HERE.parents):
        if (parent / "prediction_ready" / "trimmed_fatcat_aligned").is_dir():
            return parent
    return HERE.parent


ROOT = find_root()
ALIGNED = ROOT / "prediction_ready" / "trimmed_fatcat_aligned"
RESULTS = ROOT / "results" / "ANM_analysis" / "fatcat_aligned_to_pdb_wildtype"

SOURCES = {
    "PDB":  ("anm_matched_pdb_structures", ""),
    "ESM3": ("esm3_structures", "_ESM3"),
    "AF3":  ("alphafold3_structures", "_AF3"),
}
N_MODES = 20
CUTOFF = 15.0
N_MODES_CMP = 10


def run_anm(pdb_path, out_dir, force):
    """Compute (or load cached) ANM for one structure. Returns eigvecs (3N x 20)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    ev_file = out_dir / "eigenvalues.txt"
    vec_file = out_dir / "eigenvectors.txt"
    if not force and ev_file.exists() and vec_file.exists():
        vecs = np.loadtxt(vec_file)
        if vecs.ndim == 2 and vecs.shape[1] == N_MODES and vecs.shape[0] % 3 == 0:
            return vecs
    prot = parsePDB(str(pdb_path))
    calphas = prot.select("protein and name CA")
    if calphas is None or calphas.numAtoms() == 0:
        print(f"    ! no CA atoms in {pdb_path.name}", flush=True)
        return None
    anm = ANM(pdb_path.stem)
    anm.buildHessian(calphas, cutoff=CUTOFF)
    anm.calcModes(n_modes=N_MODES)
    eigvals = anm.getEigvals()
    eigvecs = anm.getEigvecs()
    np.savetxt(ev_file, eigvals, fmt="%.6f")
    with open(vec_file, "w") as f:
        for row in eigvecs:
            f.write(" ".join(f"{v:9.6f}" for v in row) + "\n")

    writeNMD(str(out_dir / "all_modes.nmd"), anm[:N_MODES], calphas)
    return eigvecs


def draw_heatmap(m, out_png):
    """Annotated overlap heatmap (values in each cell, 1-based mode labels)."""
    try:
        n = m.shape[0]
        fig, ax = plt.subplots(figsize=(8, 6))
        im = ax.imshow(m, cmap="Reds", vmin=0, vmax=1)
        fig.colorbar(im, ax=ax, label="|overlap|")
        for i in range(n):
            for j in range(n):
                ax.text(j, i, f"{m[i, j]:.2f}", ha="center", va="center", fontsize=7,
                        color="white" if m[i, j] > 0.5 else "black")
        ax.set_xticks(range(n)); ax.set_xticklabels(range(1, n + 1))
        ax.set_yticks(range(n)); ax.set_yticklabels(range(1, n + 1))
        ax.set_xlabel("WT/PDB mode"); ax.set_ylabel("mode")
        fig.tight_layout(); fig.savefig(out_png, dpi=150)
        plt.close(fig)
    except Exception:
        pass


def overlap_matrix(vecs_a, vecs_b, out_dir):
    """abs(dot) 10x10 overlap; save matrix + heatmap. Returns matrix."""
    out_dir.mkdir(parents=True, exist_ok=True)
    m = np.abs(np.dot(vecs_a[:, :N_MODES_CMP].T, vecs_b[:, :N_MODES_CMP]))
    np.savetxt(out_dir / "overlap_matrix.txt", m, fmt="%.4f")
    draw_heatmap(m, out_dir / "overlap_heatmap.png")
    return m


def try_overlap(v_a, v_b, out_dir, meta, skipped):
    """Compute overlap only if Cα counts match; else log and skip (no crash)."""
    if v_a.shape[0] != v_b.shape[0]:
        rec = {**meta, "ca_a": v_a.shape[0] // 3, "ca_b": v_b.shape[0] // 3}
        skipped.append(rec)
        print(f"    ! SKIP {meta['comparison']} {meta['group']}/{meta['src']}/{meta['base']}: "
              f"CA {rec['ca_a']} vs {rec['ca_b']} (mismatch)", flush=True)
        return
    overlap_matrix(v_a, v_b, out_dir)


def anm_dir_name(base_stem):
    """WT_9Q51 -> 9Q51_wildtype_aligned ; MUT_8HKB_K184D -> 8HKB_mutant_aligned"""
    parts = base_stem.split("_")
    role = "wildtype" if parts[0] == "WT" else "mutant"
    pdb = parts[1]
    return f"{pdb}_{role}_aligned"


def main():
    if not ALIGNED.is_dir():
        raise FileNotFoundError(
            f"Missing required input directory: {ALIGNED}"
        )
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--groups", nargs="*")
    args = ap.parse_args()
    if args.force and RESULTS.exists():
        print(f"--force: removing {RESULTS}")
        shutil.rmtree(RESULTS)

    exp_base = ALIGNED / "anm_matched_pdb_structures"
    group_dirs = sorted(d for d in exp_base.iterdir() if d.is_dir())
    if args.groups:
        want = set(args.groups)
        group_dirs = [g for g in group_dirs if g.name in want]

    computed = cached_n = failed = 0
    total = 0
    for gdir in group_dirs:
        nb = len(list(gdir.glob("WT_*.pdb"))) + len(list(gdir.glob("MUT_*.pdb")))
        total += nb * len(SOURCES)
    seen = 0
    skipped = []
    print(f"ANM on {len(group_dirs)} group(s), ~{total} structures total", flush=True)

    for gi, gdir in enumerate(group_dirs, 1):
        g = gdir.name
        wt_files = sorted(gdir.glob("WT_*.pdb"))
        if not wt_files:
            print(f"[{g}] no WT, skip", flush=True); continue
        wt_base = wt_files[0].stem
        base_stems = [wt_base] + [p.stem for p in sorted(gdir.glob("MUT_*.pdb"))]

        vecs = {}
        for src, (sub, suf) in SOURCES.items():
            for base in base_stems:
                pdb = ALIGNED / sub / g / f"{base}{suf}.pdb"
                if not pdb.exists():
                    continue
                seen += 1
                out_dir = RESULTS / src / anm_dir_name(base)
                cached = (not args.force and (out_dir / "eigenvectors.txt").exists())
                print(f"  [{seen}/{total}] (grp {gi}/{len(group_dirs)}) {src:4} {base}{suf} "
                      f"{'(cached)' if cached else '... ANM'}", flush=True)
                try:
                    v = run_anm(pdb, out_dir, args.force)
                except Exception as e:
                    print(f"    ! ANM failed {src}/{base}: {e}", flush=True)
                    failed += 1; continue
                if v is None:
                    failed += 1; continue
                vecs[(src, base)] = v
                if cached:
                    cached_n += 1
                else:
                    computed += 1

        for (src, base), v in vecs.items():
            wtv = vecs.get((src, wt_base))
            if wtv is None:
                continue
            try_overlap(v, wtv, RESULTS / src / anm_dir_name(base) / "comparison_with_wildtype",
                        {"group": g, "src": src, "base": base, "comparison": "with_wildtype"}, skipped)

        for (src, base), v in vecs.items():
            if src == "PDB":
                continue
            pdbv = vecs.get(("PDB", base))
            if pdbv is None:
                continue
            try_overlap(v, pdbv, RESULTS / src / anm_dir_name(base) / "comparison_with_PDB",
                        {"group": g, "src": src, "base": base, "comparison": "with_PDB"}, skipped)

        print(f"  [{g}] overlaps written ({len(base_stems)} structures x 3 sources)", flush=True)

    print("\n" + "=" * 60, flush=True)
    print("DONE", flush=True)
    print(f"  ANM computed (fresh this run) : {computed}", flush=True)
    print(f"  ANM cached (already present)  : {cached_n}   <- not errors, just reused", flush=True)
    print(f"  ANM failed (no CA / error)    : {failed}", flush=True)
    if skipped:
        skip_csv = RESULTS / "anm_skipped_mismatch.csv"
        with skip_csv.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["group", "src", "base", "comparison", "ca_a", "ca_b"])
            w.writeheader(); w.writerows(skipped)
        uniq = sorted({(r["group"], r["src"], r["base"]) for r in skipped})
        print(f"\n  OVERLAP COMPARISONS SKIPPED (Cα mismatch): {len(skipped)} "
              f"across {len(uniq)} structure(s) -- THESE NEED FIXING:", flush=True)
        for grp, src, base in uniq:
            print(f"    {grp} / {src} / {base}", flush=True)
        print(f"  full list -> {skip_csv.relative_to(ROOT)}", flush=True)
    else:
        print("\n  overlap comparisons skipped (Cα mismatch): 0", flush=True)
    print(f"\n  output -> {RESULTS.relative_to(ROOT)}/", flush=True)
    print("=" * 60, flush=True)


if __name__ == "__main__":
    main()
