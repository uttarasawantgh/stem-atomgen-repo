#!/usr/bin/env python3
"""Baseline for Microscopy Hackathon 3, Challenge 2.8 (STEM -> atomic structure).

Trains only on the train split, evaluates on a held-out validation split of train,
then retrains on the full train split and writes predictions for the test split in
jarvis-leaderboard AtomGen csv.zip convention.

Approach
--------
* Lattice lengths / angles: ExtraTrees regressors on
  - composition features derived from the full cell formula in the row id prefix
    (the question gives the reduced formula; the id prefix matches the answer's
    atom composition exactly),
  - image features (intensity stats, downsampled image, log radial FFT profile).
* Fractional coordinates: 1-nearest-neighbour retrieval among training structures
  with the same number of atoms, using standardized image + composition +
  predicted-lattice features, then deterministic element assignment from the
  target id-prefix formula.
* Structure RMSD follows jarvis-leaderboard's AtomGen anonymous StructureMatcher
  convention (species-agnostic, minimum-image periodic matching).
"""

from __future__ import annotations

import argparse
import io
import json
import re
import time
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy.optimize import linear_sum_assignment
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.preprocessing import StandardScaler

# ---------------------------------------------------------------------------
# Parsing helpers
# ---------------------------------------------------------------------------

_ATOM_RE = re.compile(
    r"^\s*([A-Z][a-z]?)\s+(-?\d*\.?\d+)\s+(-?\d*\.?\d+)\s+(-?\d*\.?\d+)"
)


def parse_answer(text: str) -> dict:
    """Parse the natural-language structure answer into abc, angles, atoms."""
    lines = [ln.strip() for ln in str(text).strip().splitlines() if ln.strip()]
    abc = [float(x) for x in lines[0].split()[:3]]
    angles = [float(x) for x in lines[1].split()[:3]]
    atoms = []
    for ln in lines[2:]:
        m = _ATOM_RE.match(ln)
        if m:
            atoms.append(
                (
                    m.group(1),
                    float(m.group(2)),
                    float(m.group(3)),
                    float(m.group(4).rstrip(".")),
                )
            )
    if len(abc) != 3 or len(angles) != 3 or not atoms:
        raise ValueError(f"Could not parse answer: {text!r}")
    return {"abc": abc, "angles": angles, "atoms": atoms}


def parse_formula(formula: str) -> dict[str, int]:
    """Parse a chemical formula such as 'MoSeS' or 'CuBr2Ca2S2'."""
    counts: Counter[str] = Counter()
    for el, num in re.findall(r"([A-Z][a-z]?)(\d*)", formula):
        if el:
            counts[el] += int(num) if num else 1
    return dict(counts)


def full_formula_from_id(row_id: str) -> str:
    """The id prefix (before '-<hash>_...') gives the exact cell composition."""
    return str(row_id).split("-")[0]


def format_prediction(abc, angles, atoms) -> str:
    """Format a structure prediction exactly like the dataset answer strings."""
    out = [f"\n{abc[0]:.2f} {abc[1]:.2f} {abc[2]:.2f}",
           f"{angles[0]:.0f} {angles[1]:.0f} {angles[2]:.0f}"]
    for i, (el, x, y, z) in enumerate(atoms):
        line = f"{el} {x:.3f} {y:.3f} {z:.3f}"
        if i == len(atoms) - 1:
            line += ". The miller index is (0 0 1). "
        out.append(line)
    return "\n".join(out)


# ---------------------------------------------------------------------------
# Composition features (jarvis-tools elemental properties)
# ---------------------------------------------------------------------------

_BASIC_PROPS = [
    "atom_mass", "atom_rad", "X", "first_ion_en", "elec_aff", "mp", "bp",
    "hfus", "mol_vol", "polzbl", "voro_coord", "avg_ion_rad", "max_oxid_s",
    "min_oxid_s", "Z", "row", "C-0", "C-1", "C-2", "C-3", "C-4", "C-5",
    "C-6", "C-7", "C-8", "C-9",
]


def _to_float(v) -> float:
    try:
        x = float(v)
        return x if np.isfinite(x) else np.nan
    except (TypeError, ValueError):
        return np.nan


class CompositionFeaturizer:
    def __init__(self):
        from jarvis.core.specie import chem_data

        self.elements = sorted(chem_data.keys())
        self.element_index = {el: i for i, el in enumerate(self.elements)}
        self.props = {el: chem_data[el] for el in self.elements}

    def transform(self, formulas: list[str]) -> np.ndarray:
        rows = []
        n_el = len(self.elements)
        for formula in formulas:
            counts = parse_formula(formula)
            total = max(sum(counts.values()), 1)
            feats: list[float] = [total, len(counts), np.log1p(total)]
            onehot = np.zeros(n_el, dtype=float)
            for el, c in counts.items():
                if el in self.element_index:
                    onehot[self.element_index[el]] = c / total
            feats.extend(onehot.tolist())
            for key in _BASIC_PROPS:
                vals, weights = [], []
                for el, c in counts.items():
                    v = _to_float(self.props.get(el, {}).get(key, np.nan))
                    if np.isfinite(v):
                        vals.append(v)
                        weights.append(c)
                if vals:
                    v = np.asarray(vals, dtype=float)
                    w = np.asarray(weights, dtype=float)
                    mean = float(np.average(v, weights=w))
                    feats.extend([
                        mean,
                        float(v.min()),
                        float(v.max()),
                        float(np.sqrt(np.average((v - mean) ** 2, weights=w))),
                    ])
                else:
                    feats.extend([0.0, 0.0, 0.0, 0.0])
            rows.append(feats)
        return np.asarray(rows, dtype=float)


# ---------------------------------------------------------------------------
# Image features
# ---------------------------------------------------------------------------

def _image_to_array(image_value) -> np.ndarray:
    """Accept HF image dict {'bytes': ...}, raw bytes, or PIL image."""
    if isinstance(image_value, dict) and "bytes" in image_value:
        img = Image.open(io.BytesIO(image_value["bytes"]))
    elif isinstance(image_value, (bytes, bytearray)):
        img = Image.open(io.BytesIO(image_value))
    elif isinstance(image_value, Image.Image):
        img = image_value
    else:
        raise TypeError(f"Unsupported image value type: {type(image_value)}")
    return np.asarray(img.convert("L"), dtype=float) / 255.0


def _radial_fft_log(a: np.ndarray, n_bins: int = 65) -> np.ndarray:
    z = a - a.mean()
    power = np.abs(np.fft.fftshift(np.fft.fft2(z))) ** 2
    n = z.shape[0]
    yy, xx = np.mgrid[-n // 2 : n // 2, -n // 2 : n // 2]
    radius = np.sqrt(xx ** 2 + yy ** 2).astype(int)
    counts = np.bincount(radius.ravel())
    radial = np.bincount(radius.ravel(), power.ravel()) / np.maximum(counts, 1)
    return np.log1p(radial[:n_bins])


def _image_stats(a: np.ndarray) -> list[float]:
    return [
        float(a.mean()),
        float(a.std()),
        float(np.median(a)),
        float(np.percentile(a, 10)),
        float(np.percentile(a, 90)),
    ]


def extract_image_features(image_values, lattice_size: int = 16,
                           retrieval_size: int = 32):
    """Return (lattice_features, retrieval_features)."""
    lat_rows, ret_rows = [], []
    for value in image_values:
        a = _image_to_array(value)
        stats = _image_stats(a)
        fft = _radial_fft_log(a)
        for size, bucket in ((lattice_size, lat_rows), (retrieval_size, ret_rows)):
            small = Image.fromarray((a * 255).astype(np.uint8)).resize(
                (size, size), Image.BILINEAR
            )
            bucket.append(stats + (np.asarray(small, dtype=float).ravel() / 255.0).tolist() + fft.tolist())
    return np.asarray(lat_rows, dtype=float), np.asarray(ret_rows, dtype=float)


# ---------------------------------------------------------------------------
# Structure geometry + RMSD (anonymous, periodic, minimum-image)
# ---------------------------------------------------------------------------

def lattice_matrix(abc, angles) -> np.ndarray:
    a, b, c = abc
    al, be, ga = np.radians(angles)
    va = np.array([a, 0.0, 0.0])
    vb = np.array([b * np.cos(ga), b * np.sin(ga), 0.0])
    cx = c * np.cos(be)
    cy = c * (np.cos(al) - np.cos(be) * np.cos(ga)) / np.sin(ga)
    cz = np.sqrt(max(c * c - cx * cx - cy * cy, 0.0))
    return np.array([va, vb, [cx, cy, cz]])


def _min_image_dists(f1: np.ndarray, f2: np.ndarray, lattice: np.ndarray) -> np.ndarray:
    d = f1[:, None, :] - f2[None, :, :]
    d = d - np.round(d)
    best = np.full((len(f1), len(f2)), np.inf)
    for i in (-1, 0, 1):
        for j in (-1, 0, 1):
            shift = np.array([i, j, 0.0])
            cart = (d + shift) @ lattice
            best = np.minimum(best, np.linalg.norm(cart, axis=2))
    return best


def structure_rmsd(frac1, lattice1, frac2, lattice2) -> float | None:
    """Anonymous structure RMSD: optimal permutation + periodic translation.

    Cartesian positions of structure 1 use lattice1 (so lattice mismatch is
    included); periodic minimum-image wrapping and matching use lattice2.
    """
    n = len(frac1)
    if n != len(frac2):
        return None
    c1 = (frac1 % 1.0) @ lattice1
    f2 = frac2 % 1.0
    inv_l2 = np.linalg.inv(lattice2)
    best = np.inf
    for i in range(n):
        for j in range(n):
            shifted = c1 + (f2[j] @ lattice2 - c1[i])
            g1 = shifted @ inv_l2
            dist = _min_image_dists(g1, f2, lattice2)
            r, c = linear_sum_assignment(dist)
            val = float(np.sqrt(np.mean(dist[r, c] ** 2)))
            if val < best:
                best = val
    return best


# ---------------------------------------------------------------------------
# Structure data extraction
# ---------------------------------------------------------------------------

def parse_rows(df: pd.DataFrame) -> list[dict]:
    parsed = []
    for answer in df["answer"]:
        p = parse_answer(answer)
        p["frac"] = np.array([[a[1], a[2], a[3]] for a in p["atoms"]], dtype=float)
        p["elements"] = [a[0] for a in p["atoms"]]
        parsed.append(p)
    return parsed


def target_elements_sorted(formula: str, z_lookup: dict[str, int]) -> list[str]:
    counts = parse_formula(formula)
    expanded = []
    for el, c in counts.items():
        expanded.extend([el] * c)
    expanded.sort(key=lambda el: (z_lookup.get(el, 0), el))
    return expanded


def assign_elements_to_sites(frac: np.ndarray, formula: str,
                             z_lookup: dict[str, int]) -> list[tuple]:
    """Assign target composition to retrieved geometry sites deterministically."""
    elements = target_elements_sorted(formula, z_lookup)
    if len(elements) != len(frac):
        raise ValueError("Composition/site count mismatch")
    wrapped = frac % 1.0
    order = np.lexsort((wrapped[:, 0], wrapped[:, 1], wrapped[:, 2]))
    atoms = []
    for site_idx, el in zip(order, elements):
        x, y, z = frac[site_idx]
        atoms.append((el, float(x), float(y), float(z)))
    return atoms


def fallback_atoms(n: int, formula: str, z_lookup: dict[str, int]) -> list[tuple]:
    elements = target_elements_sorted(formula, z_lookup)
    sites = np.linspace(0.0, 1.0, n, endpoint=False)
    return [
        (el, float((k * 0.37) % 1.0), float((k * 0.61) % 1.0), float(0.5))
        for k, el in enumerate(elements[:n])
    ]


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------

def build_targets(parsed: list[dict]) -> np.ndarray:
    return np.asarray([p["abc"] + p["angles"] for p in parsed], dtype=float)


def fit_lattice_models(X_train, Y_train, n_estimators: int, n_jobs: int,
                       seed: int) -> dict[int, ExtraTreesRegressor]:
    # alpha and beta are always 90 in this dataset; fit a, b, c, gamma.
    models = {}
    for col in (0, 1, 2, 5):
        model = ExtraTreesRegressor(
            n_estimators=n_estimators,
            n_jobs=n_jobs,
            random_state=seed,
        )
        model.fit(X_train, Y_train[:, col])
        models[col] = model
    return models


def predict_lattice(models: dict[int, ExtraTreesRegressor], X) -> np.ndarray:
    out = np.zeros((len(X), 6), dtype=float)
    out[:, 0] = models[0].predict(X)
    out[:, 1] = models[1].predict(X)
    out[:, 2] = models[2].predict(X)
    out[:, 3] = 90.0
    out[:, 4] = 90.0
    out[:, 5] = np.clip(models[5].predict(X), 45.0, 135.0)
    return out


def build_retrieval_matrix(img_ret, comp, lattice4) -> np.ndarray:
    return np.hstack([img_ret, comp, lattice4])


def retrieve_coords(query_ret_scaled, db_ret_scaled, db_atom_counts,
                    db_fracs, query_atom_count) -> np.ndarray | None:
    mask = db_atom_counts == query_atom_count
    if not np.any(mask):
        return None
    db_sub = db_ret_scaled[mask]
    d = np.sum((db_sub - query_ret_scaled) ** 2, axis=1)
    best_local = int(np.argmin(d))
    db_indices = np.flatnonzero(mask)
    return db_fracs[int(db_indices[best_local])]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path,
                        default=Path("data/microscopygpt-c2db-stem/data"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-frac", type=float, default=0.1)
    parser.add_argument("--n-estimators", type=int, default=300)
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument("--archive-name", type=str,
                        default="AI-AtomGen-c2db_stem-c2db_stem-test-rmse.csv.zip")
    args = parser.parse_args()

    t0 = time.time()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_parquet(args.data_dir / "train-00000-of-00001.parquet")
    test_df = pd.read_parquet(args.data_dir / "test-00000-of-00001.parquet")
    print(f"Loaded train={len(train_df)} test={len(test_df)}")

    train_parsed = parse_rows(train_df)
    Y_train_all = build_targets(train_parsed)

    featurizer = CompositionFeaturizer()
    from jarvis.core.specie import Specie
    z_lookup = {el: int(Specie(el).Z) for el in featurizer.elements}

    train_formulas = [full_formula_from_id(i) for i in train_df["id"]]
    test_formulas = [full_formula_from_id(i) for i in test_df["id"]]
    comp_train = featurizer.transform(train_formulas)
    comp_test = featurizer.transform(test_formulas)
    print(f"Composition features: {comp_train.shape}")

    img_lat_train, img_ret_train = extract_image_features(train_df["image"])
    img_lat_test, img_ret_test = extract_image_features(test_df["image"])
    print(f"Image features: lattice={img_lat_train.shape} retrieval={img_ret_train.shape}")

    X_lat_train = np.hstack([comp_train, img_lat_train])
    X_lat_test = np.hstack([comp_test, img_lat_test])

    train_atom_counts = np.array([len(p["atoms"]) for p in train_parsed])
    train_fracs = [p["frac"] for p in train_parsed]

    # ---- Held-out validation split of train ----
    rng = np.random.RandomState(args.seed)
    perm = rng.permutation(len(train_df))
    n_val = int(round(args.val_frac * len(train_df)))
    val_idx, fit_idx = perm[:n_val], perm[n_val:]
    print(f"Validation split: fit={len(fit_idx)} val={len(val_idx)}")

    val_models = fit_lattice_models(
        X_lat_train[fit_idx], Y_train_all[fit_idx],
        args.n_estimators, args.n_jobs, args.seed,
    )
    val_lat_pred = predict_lattice(val_models, X_lat_train[val_idx])

    # Retrieval database = fit subset only (no validation leakage)
    db_ret_raw = build_retrieval_matrix(
        img_ret_train[fit_idx], comp_train[fit_idx], Y_train_all[fit_idx][:, [0, 1, 2, 5]]
    )
    q_ret_raw = build_retrieval_matrix(
        img_ret_train[val_idx], comp_train[val_idx], val_lat_pred[:, [0, 1, 2, 5]]
    )
    scaler = StandardScaler().fit(db_ret_raw)
    db_ret_scaled = scaler.transform(db_ret_raw)
    q_ret_scaled = scaler.transform(q_ret_raw)
    fit_atom_counts = train_atom_counts[fit_idx]
    fit_fracs = [train_fracs[i] for i in fit_idx]

    val_pred_strings = []
    val_rmsds = []
    val_coord_rmsds_gt_lattice = []
    for k, row_i in enumerate(val_idx):
        abc = val_lat_pred[k, :3].tolist()
        angles = val_lat_pred[k, 3:].tolist()
        n_atoms = int(train_atom_counts[row_i])
        frac = retrieve_coords(
            q_ret_scaled[k], db_ret_scaled, fit_atom_counts, fit_fracs, n_atoms
        )
        if frac is None:
            atoms = fallback_atoms(n_atoms, train_formulas[row_i], z_lookup)
            frac = np.array([[a[1], a[2], a[3]] for a in atoms])
        else:
            atoms = assign_elements_to_sites(frac, train_formulas[row_i], z_lookup)
        val_pred_strings.append(format_prediction(abc, angles, atoms))

        truth = train_parsed[row_i]
        rmsd = structure_rmsd(
            frac, lattice_matrix(abc, angles), truth["frac"],
            lattice_matrix(truth["abc"], truth["angles"]),
        )
        if rmsd is not None:
            val_rmsds.append(rmsd)
        # coordinate-only error using ground-truth lattice
        coord_rmsd = structure_rmsd(
            frac, lattice_matrix(truth["abc"], truth["angles"]), truth["frac"],
            lattice_matrix(truth["abc"], truth["angles"]),
        )
        if coord_rmsd is not None:
            val_coord_rmsds_gt_lattice.append(coord_rmsd)

    Y_val_true = Y_train_all[val_idx]
    metrics = {
        "seed": args.seed,
        "val_frac": args.val_frac,
        "n_fit": int(len(fit_idx)),
        "n_val": int(len(val_idx)),
        "lattice_a_mae": float(mean_absolute_error(Y_val_true[:, 0], val_lat_pred[:, 0])),
        "lattice_b_mae": float(mean_absolute_error(Y_val_true[:, 1], val_lat_pred[:, 1])),
        "lattice_c_mae": float(mean_absolute_error(Y_val_true[:, 2], val_lat_pred[:, 2])),
        "gamma_mae_deg": float(mean_absolute_error(Y_val_true[:, 5], val_lat_pred[:, 5])),
        "structure_rmsd_mean": float(np.mean(val_rmsds)),
        "structure_rmsd_median": float(np.median(val_rmsds)),
        "structure_rmsd_frac_lt_0p1": float(np.mean(np.asarray(val_rmsds) < 0.1)),
        "coord_rmsd_gt_lattice_mean": float(np.mean(val_coord_rmsds_gt_lattice)),
        "coord_rmsd_gt_lattice_median": float(np.median(val_coord_rmsds_gt_lattice)),
        "n_val_rmsd_scored": int(len(val_rmsds)),
    }
    print("\n=== Validation metrics ===")
    for k, v in metrics.items():
        print(f"  {k}: {v if isinstance(v, (int, str)) else round(v, 4)}")

    with open(args.output_dir / "val_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    pd.DataFrame(
        {
            "id": train_df["id"].iloc[val_idx].values,
            "prediction": val_pred_strings,
            "actual": train_df["answer"].iloc[val_idx].values,
        }
    ).to_csv(args.output_dir / "val_predictions.csv", index=False)

    # ---- Final models on full train split -> test predictions ----
    print("\nRetraining on full train split and predicting test...")
    final_models = fit_lattice_models(
        X_lat_train, Y_train_all,
        args.n_estimators, args.n_jobs, args.seed,
    )
    test_lat_pred = predict_lattice(final_models, X_lat_test)

    db_ret_full_raw = build_retrieval_matrix(
        img_ret_train, comp_train, Y_train_all[:, [0, 1, 2, 5]]
    )
    q_ret_full_raw = build_retrieval_matrix(
        img_ret_test, comp_test, test_lat_pred[:, [0, 1, 2, 5]]
    )
    full_scaler = StandardScaler().fit(db_ret_full_raw)
    db_ret_full_scaled = full_scaler.transform(db_ret_full_raw)
    q_ret_full_scaled = full_scaler.transform(q_ret_full_raw)

    test_pred_strings = []
    for k in range(len(test_df)):
        abc = test_lat_pred[k, :3].tolist()
        angles = test_lat_pred[k, 3:].tolist()
        n_atoms = int(np.sum(list(parse_formula(test_formulas[k]).values())))
        frac = retrieve_coords(
            q_ret_full_scaled[k], db_ret_full_scaled, train_atom_counts,
            train_fracs, n_atoms,
        )
        if frac is None:
            atoms = fallback_atoms(n_atoms, test_formulas[k], z_lookup)
        else:
            atoms = assign_elements_to_sites(frac, test_formulas[k], z_lookup)
        test_pred_strings.append(format_prediction(abc, angles, atoms))

    pred_df = pd.DataFrame(
        {"id": test_df["id"].astype(str).values, "prediction": test_pred_strings}
    )
    assert len(pred_df) == len(test_df) == 352, f"Unexpected test count: {len(pred_df)}"
    assert pred_df["id"].is_unique
    csv_path = args.output_dir / "test_predictions.csv"
    pred_df.to_csv(csv_path, index=False)

    # jarvis-leaderboard AtomGen convention: <archive>.csv.zip containing
    # <archive>.csv with columns id,prediction.
    archive_base = args.archive_name[:-len(".csv.zip")] if args.archive_name.endswith(".csv.zip") else args.archive_name
    zip_path = args.output_dir / f"{archive_base}.csv.zip"
    inner_csv = args.output_dir / f"{archive_base}.csv"
    pred_df.to_csv(inner_csv, index=False)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(inner_csv, arcname=f"{archive_base}.csv")
    inner_csv.unlink()

    # Verify archive integrity + contents
    with zipfile.ZipFile(zip_path, "r") as zf:
        bad = zf.testzip()
        assert bad is None, f"Corrupt member in zip: {bad}"
        names = zf.namelist()
        assert names == [f"{archive_base}.csv"], f"Unexpected zip members: {names}"
        with zf.open(names[0]) as fh:
            reloaded = pd.read_csv(fh)
    assert list(reloaded.columns) == ["id", "prediction"]
    assert len(reloaded) == 352
    assert (reloaded["id"].astype(str) == test_df["id"].astype(str)).all()
    assert reloaded["prediction"].notna().all()

    print(f"\nTest predictions: {len(reloaded)} rows")
    print(f"Wrote {zip_path} (members: {names}, size={zip_path.stat().st_size} bytes)")
    print(f"Total runtime: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
