"""Queue A4 (Ch4 spec §6.6): the small structure-property regression on the Haldoupis IZA labels.

Labels: data/raw/haldoupis/hal.csv (189 IZA frameworks; CH4 and H2 Henry constants in mmol/(g atm) and
diffusion energy barriers in kJ/mol). Checked here against the source spreadsheet
`Pore size analysis of 250000 hypothetical zeolites_data.xlsx`, sheet IZA_zeolites (the ESI data of
Haldoupis, Nair, Sholl, PCCP 13, 5053 (2011), DOI 10.1039/c0cp02766a = c0cp02766a.pdf in the same folder).
Features: data/derived/iza_descriptors_v1 (describe(kind="bulk"), h = 0.1 Å; best axis).

Run from code/atomMKS:  uv run --group analysis python scripts/ch4/haldoupis_linkage.py [OUT]
Default OUT: data/derived/haldoupis_linkage_v1 (needs a clean tree). Writes label_check.csv, data.csv,
blocked.csv, folds.csv (one row per target, model, feature set, repeat, fold), results.csv, paired.csv,
summary.json and README.md.

Pre-registered (logbook 2026-11-29_A4-old-new-slab-similarity.md, root commit a2fc9f5):
  targets  log10 CH4 barrier (primary); log10 CH4 Henry constant (secondary); barriers > 1000 kJ/mol are
           "blocked", reported apart and excluded from both
  sets     A = PLD, LCD; B = A + 5 PCs of the distance histogram; C1 = B + channel min, max, mean, std,
           tortuosity; C2 = C1 + the profile at 32 evenly spaced points of normalised arc length
  models   ridge (StandardScaler + RidgeCV(alphas = logspace(-3, 3, 13)), penalty chosen inside the training
           fold) and RandomForestRegressor(random_state=0), otherwise default
  eval     KFold(10, shuffle=True, random_state=r), r = 0..4; scalers and PCA fitted inside each fold;
           R^2 and MAE per fold; spread = SD of the 5 repeat means; paired differences per fold
  "beat"   mean paired difference over the 50 folds > 0 for R^2 and < 0 for MAE
"""

import json
import os
import sys
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.compose import ColumnTransformer  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402
from sklearn.ensemble import RandomForestRegressor  # noqa: E402
from sklearn.linear_model import RidgeCV  # noqa: E402
from sklearn.metrics import mean_absolute_error, r2_score  # noqa: E402
from sklearn.model_selection import KFold  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
import provenance  # noqa: E402

from atommks import ch4_config  # noqa: E402

W = provenance.WORKSPACE
DER = provenance.DERIVED
HAL = W / "data" / "raw" / "haldoupis"
SHEET = "Pore size analysis of 250000 hypothetical zeolites_data.xlsx"
BLOCKED = 1000.0  # kJ/mol, spec §6.6
N_PROFILE, N_PC = 32, 5
REPEATS, FOLDS = 5, 10
SETS = ["A", "B", "C1", "C2"]
TARGETS = {"log10_barrier_CH4": "Ener_dif(kJ/mol)CH4", "log10_henry_CH4": "Kh(mmol/gratm) CH4"}


def label_check():
    """Every hal.csv row against the spreadsheet (CH4 and H2 Henry constants and barriers)."""
    hal = pd.read_csv(HAL / "hal.csv").set_index("REFCODE")
    raw = pd.read_excel(HAL / SHEET, sheet_name="IZA_zeolites", header=None)
    hdr = list(raw.iloc[0])
    # The sheet repeats the CH4 block of columns for H2: take the first and second occurrence of each name
    def col(name, k):
        return [i for i, h in enumerate(hdr) if str(h).strip() == name][k]
    sh = pd.DataFrame({"REFCODE": raw.iloc[1:, 0].astype(str).str.strip(),
                       "Kh CH4": raw.iloc[1:, col("Kh(mmol/gratm)", 0)].astype(float),
                       "Ediff CH4": raw.iloc[1:, col("Ener_dif(kJ/mol)", 0)].astype(float),
                       "Kh H2": raw.iloc[1:, col("Kh(mmol/gratm)", 1)].astype(float),
                       "Ediff H2": raw.iloc[1:, col("Ener_dif(kJ/mol)", 1)].astype(float),
                       "LCD_hal": raw.iloc[1:, 1].astype(float), "PLD_hal": raw.iloc[1:, 2].astype(float)}
                      ).set_index("REFCODE")
    rows = []
    pairs = {"Kh(mmol/gratm) CH4": "Kh CH4", "Ener_dif(kJ/mol)CH4": "Ediff CH4", "Kh(mmol/gratm)H2": "Kh H2",
             "Ener_dif(kJ/mol)H2": "Ediff H2"}
    for ref in hal.index:
        r = {"REFCODE": ref, "in_sheet": ref in sh.index}
        for hc, sc in pairs.items():
            r[hc] = hal.loc[ref, hc]
            r[sc + " (sheet)"] = sh.loc[ref, sc] if ref in sh.index else np.nan
            r[sc + " rel_diff"] = abs(hal.loc[ref, hc] / sh.loc[ref, sc] - 1) if ref in sh.index and sh.loc[ref, sc] else np.nan
        rows.append(r)
    chk = pd.DataFrame(rows)
    return chk, sh, int(len(sh))


def profile32(p):
    p = np.asarray(p, float)
    s = np.linspace(0.0, 1.0, len(p))
    return np.interp(np.linspace(0.0, 1.0, N_PROFILE), s, p)


def features(ids):
    rows, hist, prof = [], [], []
    for fid in ids:
        d = json.loads((DER / "iza_descriptors_v1" / "json" / f"{fid}.json").read_text())
        ch = d["channel"] or {}
        rows.append({"id": fid, "pld": d["pld"], "lcd": d["lcd"], "ch_min": ch.get("min"), "ch_max": ch.get("max"),
                     "ch_mean": ch.get("mean"), "ch_std": ch.get("std"), "ch_tortuosity": ch.get("tortuosity"),
                     "ch_check_ok": ch.get("check_ok"), "ch_off_axis": ch.get("off_axis"), "flags": len(d["flags"]),
                     "best_axis": d["best_axis"]})
        hist.append(d["distance_histogram"]["fractions"])
        prof.append(profile32(ch["profile"]) if ch.get("profile") else np.full(N_PROFILE, np.nan))
    X = pd.DataFrame(rows).set_index("id")
    H = pd.DataFrame(hist, index=X.index, columns=[f"h{i:03d}" for i in range(len(hist[0]))])
    P = pd.DataFrame(prof, index=X.index, columns=[f"p{i:02d}" for i in range(N_PROFILE)])
    return X, H, P


def columns(fs, hcols, pcols):
    base = ["pld", "lcd"]
    stats = ["ch_min", "ch_max", "ch_mean", "ch_std", "ch_tortuosity"]
    return {"A": (base, []), "B": (base, hcols), "C1": (base + stats, hcols),
            "C2": (base + stats + pcols, hcols)}[fs]


def pipeline(model, plain, hcols):
    tr = [("plain", "passthrough", plain)]
    if hcols:
        tr.append(("hist_pca", PCA(n_components=N_PC, svd_solver="full"), hcols))
    pre = ColumnTransformer(tr)
    if model == "ridge":
        return Pipeline([("pre", pre), ("scale", StandardScaler()), ("ridge", RidgeCV(alphas=np.logspace(-3, 3, 13)))])
    return Pipeline([("pre", pre), ("rf", RandomForestRegressor(random_state=0))])


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    out = Path(args[0]) if args else DER / "haldoupis_linkage_v1"
    out.mkdir(parents=True, exist_ok=True)
    head, state = provenance.check_tree(out, allow_dirty="--allow-dirty" in sys.argv)
    cfg = ch4_config.load()

    chk, sheet, n_sheet = label_check()
    chk.to_csv(out / "label_check.csv", index=False)
    rel = chk[[c for c in chk if c.endswith("rel_diff")]]
    check = {"hal_rows": int(len(chk)), "sheet_rows": n_sheet, "in_sheet": int(chk["in_sheet"].sum()),
             "max_rel_diff": float(np.nanmax(rel.values)), "rows_all_within_1e-6": int((rel < 1e-6).all(axis=1).sum()),
             "first_ten": chk.head(10)[["REFCODE", "Kh(mmol/gratm) CH4", "Kh CH4 (sheet)", "Ener_dif(kJ/mol)CH4",
                                        "Ediff CH4 (sheet)"]].to_dict("records")}

    hal = pd.read_csv(HAL / "hal.csv").set_index("REFCODE")
    iza_ids = {p.stem for p in (DER / "iza_descriptors_v1" / "json").glob("*.json")}
    missing = sorted(set(hal.index) - iza_ids)
    bar = hal["Ener_dif(kJ/mol)CH4"]
    blocked = hal[bar > BLOCKED]
    nonpos = hal[(bar <= 0) | (hal["Kh(mmol/gratm) CH4"] <= 0)]
    keep = hal[(bar <= BLOCKED) & (bar > 0) & (hal["Kh(mmol/gratm) CH4"] > 0)].index
    keep = [k for k in keep if k in iza_ids]
    blocked.assign(reason="barrier > 1000 kJ/mol").to_csv(out / "blocked.csv")
    X, H, P = features(keep)
    y = pd.DataFrame({t: np.log10(hal.loc[keep, c].astype(float)) for t, c in TARGETS.items()}, index=keep)
    data = X.join(y).join(P).join(H)
    data.to_csv(out / "data.csv")
    bad_ch = X.index[X[["ch_min", "ch_max", "ch_mean", "ch_std", "ch_tortuosity"]].isna().any(axis=1)].tolist()
    if bad_ch:
        sys.exit(f"missing channel features for {bad_ch}: the pre-registration has no rule for this")

    hcols, pcols = list(H.columns), list(P.columns)
    D = X.join(H).join(P)
    recs = []
    for t in TARGETS:
        yt = y[t].values
        for r in range(REPEATS):
            for k, (tr, te) in enumerate(KFold(FOLDS, shuffle=True, random_state=r).split(D)):
                for model in ("ridge", "rf"):
                    for fs in SETS:
                        plain, hc = columns(fs, hcols, pcols)
                        pipe = pipeline(model, plain, hc)
                        pipe.fit(D.iloc[tr], yt[tr])
                        pr = pipe.predict(D.iloc[te])
                        alpha = float(pipe.named_steps["ridge"].alpha_) if model == "ridge" else None
                        recs.append({"target": t, "model": model, "set": fs, "repeat": r, "fold": k,
                                     "n_test": int(len(te)), "r2": r2_score(yt[te], pr),
                                     "mae": mean_absolute_error(yt[te], pr), "ridge_alpha": alpha})
            print(f"{t}: repeat {r} done", flush=True)
    folds = pd.DataFrame(recs)
    folds.to_csv(out / "folds.csv", index=False)

    res = []
    for (t, m, fs), g in folds.groupby(["target", "model", "set"], sort=False):
        rep = g.groupby("repeat")[["r2", "mae"]].mean()
        res.append({"target": t, "model": m, "set": fs, "n_folds": int(len(g)),
                    "r2_mean": g["r2"].mean(), "r2_sd_folds": g["r2"].std(ddof=1), "r2_sd_repeats": rep["r2"].std(ddof=1),
                    "mae_mean": g["mae"].mean(), "mae_sd_folds": g["mae"].std(ddof=1),
                    "mae_sd_repeats": rep["mae"].std(ddof=1),
                    "ridge_alpha_median": g["ridge_alpha"].median() if m == "ridge" else None})
    res = pd.DataFrame(res)
    res.to_csv(out / "results.csv", index=False)
    key = ["target", "model", "repeat", "fold"]
    piv = folds.pivot_table(index=key, columns="set", values=["r2", "mae"])
    pr = []
    for t in TARGETS:
        for m in ("ridge", "rf"):
            sub = piv.loc[(t, m)]
            for a, b in (("C2", "A"), ("C2", "C1"), ("C1", "B"), ("B", "A"), ("C1", "A")):
                dr2 = sub[("r2", a)] - sub[("r2", b)]
                dmae = sub[("mae", a)] - sub[("mae", b)]
                pr.append({"target": t, "model": m, "comparison": f"{a} - {b}", "n_folds": int(len(dr2)),
                           "d_r2_mean": dr2.mean(), "d_r2_sd": dr2.std(ddof=1), "folds_r2_better": int((dr2 > 0).sum()),
                           "d_mae_mean": dmae.mean(), "d_mae_sd": dmae.std(ddof=1),
                           "folds_mae_better": int((dmae < 0).sum()),
                           "beats": bool(dr2.mean() > 0 and dmae.mean() < 0)})
    pr = pd.DataFrame(pr)
    pr.to_csv(out / "paired.csv", index=False)

    summary = {"label_check": check, "n_labels": int(len(hal)), "missing_from_iza": missing,
               "blocked": blocked.index.tolist(), "blocked_barriers": blocked["Ener_dif(kJ/mol)CH4"].round(1).tolist(),
               "nonpositive_excluded": nonpos.index.tolist(), "n_regression": int(len(keep)),
               "barriers_gt_50": int((bar > 50).sum()),
               "channel_off_axis_in_set": X.index[X["ch_off_axis"] == True].tolist(),  # noqa: E712
               "channel_check_not_ok_in_set": X.index[X["ch_check_ok"] != True].tolist(),  # noqa: E712
               "rule_C2_beats_A": pr[pr["comparison"] == "C2 - A"][["target", "model", "beats"]].to_dict("records")}
    from importlib.metadata import version

    prov = provenance.record(__file__, cfg, head, state, git_describe=provenance.git("describe", "--tags", head),
                             command=" ".join(["uv run --group analysis python", *sys.argv]),
                             sklearn=version("scikit-learn"),
                             inputs={"hal.csv": provenance.sha256(HAL / "hal.csv"),
                                     "iza_descriptors_v1/summary.csv": provenance.sha256(DER / "iza_descriptors_v1" / "summary.csv")})
    (out / "summary.json").write_text(json.dumps({"summary": summary, "provenance": prov}, indent=1, default=str) + "\n")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print(json.dumps({k: v for k, v in summary.items() if k != "label_check"}, indent=1, default=str))
    print(json.dumps({k: v for k, v in check.items() if k != "first_ten"}, indent=1))
    print(res.round(4).to_string())
    print(pr.round(4).to_string())


if __name__ == "__main__":
    main()
