"""
Small proof-of-feasibility analysis for the CIP Research Fellowship proposal
"Beyond Semantic Consensus: Pragmatic Integrity in Cross-Cultural AI Deliberation."

Input:
    global-dialogues/Data/GD8/GD8_aggregate_standardized.csv
    from https://github.com/collect-intel/global-dialogues

What the script does:
    1. Filters GD8 to Ask-Opinion responses.
    2. Computes simple English lexicon counts for:
       - epistemic hedges: "might", "probably", "seems", "I think", ...
       - approximate/vague markers: "some", "many", "roughly", ...
       - boosters: "definitely", "clearly", "always", "never", ...
    3. Normalizes counts per 100 words.
    4. Creates:
       - Panel A: English source responses by agreement quintile.
       - Panel B: hedge-marker density in machine-translated English by source language.
    5. Saves diagnostic tables and a small regression check.

Important limitations:
    This is a descriptive diagnostic, not a causal estimate.
    The lexicons are deliberately small and English-centric.
    The full project would validate pragmatic features against original-language text,
    semantic controls, pairwise preferences, and bridging outcomes.

Usage:
    python gd8_implicit_encoding_analysis_v3.py \
        --input global-dialogues/Data/GD8/GD8_aggregate_standardized.csv \
        --outfig gd8_implicit_encoding_v3.png \
        --outtables gd8_implicit_tables_v3
"""
from __future__ import annotations
import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl
import statsmodels.formula.api as smf

mpl.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.8, "xtick.major.width": 0.8, "ytick.major.width": 0.8,
})

EPISTEMIC = ["probably","possibly","perhaps","maybe","might","could","seems","seem",
             "appears","appear","likely","suggest","suggests","arguably","presumably",
             "apparently","allegedly","i think","i believe","i guess","i feel",
             "i suppose","i suspect"]
APPROX    = ["somewhat","rather","fairly","quite","sort of","kind of","about","around",
             "approximately","roughly","more or less","to some extent","in a way"]
VAGUEQ    = ["some","many","few","several","most","often","rarely","sometimes","usually",
             "generally","mostly","frequently","occasionally","a lot","a bit","a little",
             "plenty","numerous","various","certain"]
BOOSTERS  = ["very","extremely","absolutely","definitely","certainly","clearly",
             "obviously","undoubtedly","always","never","completely","totally","fully",
             "entirely","strongly","really","truly","indeed"]

LANGUAGE_RENAME = {"ChineseSimplified":"Chinese (Simpl.)","PortugueseBrazil":"Portuguese (BR)"}

def count_phrases(text, phrases):
    s = " " + str(text).lower() + " "
    n = 0
    for p in phrases:
        if " " in p:
            n += s.count(" " + p + " ")
        else:
            n += len(re.findall(r"\b" + re.escape(p) + r"\b", s))
    return n

def implicit_features(text):
    nw = max(len(str(text).split()), 1)
    epi = count_phrases(text, EPISTEMIC)
    app = count_phrases(text, APPROX)
    vq  = count_phrases(text, VAGUEQ)
    bst = count_phrases(text, BOOSTERS)
    return pd.Series({
        "nw": nw,
        "epistemic_p100": 100*epi/nw,
        "approx_p100":    100*app/nw,
        "vagueq_p100":    100*vq/nw,
        "booster_p100":   100*bst/nw,
        "hedge_p100":     100*(epi+app+vq)/nw,
    })

def mean_ci(x, nboot=2000, seed=123):
    arr = x.dropna().to_numpy()
    if len(arr) == 0: return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    boots = rng.choice(arr, size=(nboot, len(arr)), replace=True).mean(axis=1)
    return float(arr.mean()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))

def pick_question_col(df):
    """Prefer the question TEXT (richer FE) over the bare ID."""
    for c in ["Question", "Prompt", "Question Text", "Indicator", "Topic", "Title"]:
        if c in df.columns:
            return c, "text"
    for c in ["Question ID", "QuestionID", "question_id"]:
        if c in df.columns:
            return c, "id"
    return None, None

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--outfig", default="gd8_implicit_encoding_v3.png")
    ap.add_argument("--outtables", default="gd8_implicit_tables_v3")
    ap.add_argument("--min_words", type=int, default=3)
    args = ap.parse_args()

    outdir = Path(args.outtables); outdir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.input, low_memory=False)
    needed = {"Question Type", "Response", "Language", "All"}
    missing = needed - set(df.columns)
    if missing: raise ValueError(f"Missing columns: {sorted(missing)}")

    ao = df[df["Question Type"].eq("Ask Opinion")].copy()
    ao["agree_pct"] = pd.to_numeric(ao["All"].astype(str).str.replace("%","",regex=False), errors="coerce")
    ao = ao[ao["Response"].notna() & ao["Language"].notna()].copy()
    ao["Response"] = ao["Response"].astype(str)
    ao = ao[ao["Response"].str.split().str.len().ge(args.min_words)].reset_index(drop=True)
    ao = pd.concat([ao, ao["Response"].apply(implicit_features)], axis=1)

    qcol, qkind = pick_question_col(ao)

    # Panel A (English, with duplicates="drop" for tied agreement %s)
    en = ao[ao["Language"].eq("English") & ao["agree_pct"].notna()].copy()
    en["agree_bin"] = pd.qcut(en["agree_pct"], q=5, duplicates="drop",
                              labels=["Q1\n(low)","Q2","Q3","Q4","Q5\n(high)"][:5])
    rows = []
    for bin_name, g in en.groupby("agree_bin", observed=True):
        em, el, eh = mean_ci(g["epistemic_p100"])
        bm, bl, bh = mean_ci(g["booster_p100"])
        rows.append({"agree_bin":bin_name, "epistemic":em,"epistemic_lo":el,"epistemic_hi":eh,
                     "boosters":bm,"boosters_lo":bl,"boosters_hi":bh, "n":len(g)})
    panel_a = pd.DataFrame(rows)

    panel_b = ao.groupby("Language", as_index=False).agg(
        hedge_p100=("hedge_p100","mean"), n=("hedge_p100","size"), mean_words=("nw","mean"))
    panel_b = panel_b[panel_b["n"].ge(40)].copy()
    panel_b["Language"] = panel_b["Language"].replace(LANGUAGE_RENAME)
    panel_b = panel_b.sort_values("hedge_p100").reset_index(drop=True)
    panel_a.to_csv(outdir / "panel_a_english_quintiles.csv", index=False)
    panel_b.to_csv(outdir / "panel_b_language_diagnostic.csv", index=False)

    # Regressions on English subset
    reg_lines = []
    if qcol is not None:
        en_reg = en.copy()
        en_reg["question_fe"] = en_reg[qcol].astype(str).str.slice(0, 200)
        n_q = en_reg["question_fe"].nunique()
        reg_lines.append(f"Fixed-effect column: '{qcol}' ({qkind}); distinct values used as FE: {n_q}\n")
        reg_lines.append(f"English Ask-Opinion rows in regression: {len(en_reg)}\n\n")

        if n_q > 1 and len(en_reg) > 50:
            # Spec 1: collapsed (hedge_total + booster)
            m1 = smf.ols("agree_pct ~ hedge_p100 + booster_p100 + np.log1p(nw) + C(question_fe)",
                         data=en_reg).fit(cov_type="HC3")
            reg_lines.append("="*70 + "\nSPEC 1: hedge_total + booster (no decomposition)\n" + "="*70 + "\n")
            reg_lines.append(m1.summary().as_text())
            reg_lines.append("\n\n")

            # Spec 2: decomposed (epistemic + approx + vagueq + booster), no hedge_total
            m2 = smf.ols("agree_pct ~ epistemic_p100 + approx_p100 + vagueq_p100 + booster_p100 + np.log1p(nw) + C(question_fe)",
                         data=en_reg).fit(cov_type="HC3")
            reg_lines.append("="*70 + "\nSPEC 2: hedge components decomposed\n" + "="*70 + "\n")
            reg_lines.append(m2.summary().as_text())
            reg_lines.append("\n\n")

            # Practical-size summary using observed quintile differences
            q1 = en_reg[en_reg["agree_bin"].astype(str).str.startswith("Q1")]
            q5 = en_reg[en_reg["agree_bin"].astype(str).str.startswith("Q5")]
            d_booster = q1["booster_p100"].mean() - q5["booster_p100"].mean()
            d_hedge   = q1["hedge_p100"].mean()   - q5["hedge_p100"].mean()
            reg_lines.append("="*70 + "\nPRACTICAL SIZE SUMMARY\n" + "="*70 + "\n")
            reg_lines.append(f"Q1 (low consensus) mean booster density:  {q1['booster_p100'].mean():.3f}/100w\n")
            reg_lines.append(f"Q5 (high consensus) mean booster density: {q5['booster_p100'].mean():.3f}/100w\n")
            reg_lines.append(f"Q1-Q5 difference in boosters: {d_booster:+.3f}/100w\n")
            reg_lines.append(f"Spec 1 booster coefficient: {m1.params.get('booster_p100', np.nan):+.3f} pp/marker\n")
            reg_lines.append(f"Implied agreement-rate gap from boosters alone (Spec 1): "
                             f"{d_booster * m1.params.get('booster_p100', np.nan):+.2f} pp\n\n")
            reg_lines.append(f"Q1-Q5 difference in hedge_total: {d_hedge:+.3f}/100w\n")
            reg_lines.append(f"Spec 1 hedge coefficient (p): {m1.params.get('hedge_p100', np.nan):+.3f} "
                             f"(p={m1.pvalues.get('hedge_p100', np.nan):.3f})\n")
    else:
        reg_lines.append("No question identifier column found; FE regression skipped.\n")

    (outdir / "diagnostic_regression.txt").write_text("".join(reg_lines), encoding="utf-8")

    # Figure
    fig = plt.figure(figsize=(7.6, 3.05))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.18], wspace=0.55, top=0.86, bottom=0.22, left=0.08, right=0.98)
    axA = fig.add_subplot(gs[0,0]); axB = fig.add_subplot(gs[0,1])

    x = np.arange(len(panel_a))
    axA.errorbar(x, panel_a["epistemic"],
                 yerr=[panel_a["epistemic"]-panel_a["epistemic_lo"], panel_a["epistemic_hi"]-panel_a["epistemic"]],
                 fmt="-o", color="#1f4e79", lw=1.7, ms=5.5, capsize=2.5, label="Epistemic hedges")
    axA.errorbar(x, panel_a["boosters"],
                 yerr=[panel_a["boosters"]-panel_a["boosters_lo"], panel_a["boosters_hi"]-panel_a["boosters"]],
                 fmt="-s", color="#c23a3a", lw=1.7, ms=5.5, capsize=2.5, label="Boosters")
    axA.set_xticks(x); axA.set_xticklabels(panel_a["agree_bin"], fontsize=8)
    axA.set_ylabel("Markers per 100 words", fontsize=9)
    axA.set_xlabel("Statement consensus (agreement quintile)", fontsize=8.5)
    axA.set_title("A. English source responses", fontsize=10, loc="left", pad=4, fontweight="bold")
    axA.legend(fontsize=7, loc="lower center", frameon=False, bbox_to_anchor=(0.5,-0.52), ncol=1)
    axA.grid(axis="y", alpha=0.3, lw=0.5)

    y = np.arange(len(panel_b))
    colors = ["#bdbdbd" if L=="English" else "#1f4e79" for L in panel_b["Language"]]
    axB.barh(y, panel_b["hedge_p100"], color=colors, height=0.72)
    axB.set_yticks(y); axB.set_yticklabels(panel_b["Language"], fontsize=8)
    axB.set_xlabel("Hedge markers per 100 words (MT-English)", fontsize=8.5)
    axB.set_title("B. Translation-mediated diagnostic", fontsize=10, loc="left", pad=4, fontweight="bold")
    for yi,(v,n) in enumerate(zip(panel_b["hedge_p100"], panel_b["n"])):
        axB.text(v+0.05, yi, f"n={n}", va="center", fontsize=7, color="#444")
    axB.grid(axis="x", alpha=0.3, lw=0.5); axB.set_xlim(0, panel_b["hedge_p100"].max()*1.35)

    fig.savefig(args.outfig, dpi=240, bbox_inches="tight", facecolor="white")

    print(f"Rows analyzed: {len(ao):,}; English source rows: {len(en):,}")
    print(f"Question column used for FE: {qcol or 'None'} ({qkind})")
    print(f"Saved figure: {args.outfig}")
    print(f"Saved tables: {outdir}")

if __name__ == "__main__":
    main()
