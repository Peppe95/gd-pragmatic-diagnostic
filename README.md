# gd-pragmatic-diagnostic

Companion code for a CIP Research Fellowship application
("Beyond Semantic Consensus: Pragmatic Integrity in Cross-Cultural AI Deliberation").

This repository contains a single descriptive diagnostic script run on the
Global Dialogues GD8 dataset.

## What the script does

`gd8_implicit_encoding_analysis_v3.py` filters GD8 to Ask-Opinion responses
and computes simple English-lexicon counts per 100 words for four marker
classes: epistemic hedges, approximate/vague markers, vague quantifiers,
and boosters. It then produces:

- **Panel A** — marker densities for English-source responses, binned by
  agreement quintile.
- **Panel B** — hedge-marker density in machine-translated English, by
  source language. This panel is **translation-mediated**: hedge counts
  are computed on the English MT output, not the original-language text,
  so cross-language differences reflect a mix of source-language pragmatics
  and translator behavior. It is included as a diagnostic, not as a
  measurement of pragmatic encoding in the source languages.
- An OLS check on the English subset with question fixed effects
  (two specifications: collapsed hedges + boosters, and decomposed hedge
  components).

## Data

The script expects `GD8_aggregate_standardized.csv` from the Global Dialogues
repository, which is not vendored here. Clone it next to this repo:

```
git clone https://github.com/collect-intel/global-dialogues.git
```

The expected input path is
`global-dialogues/Data/GD8/GD8_aggregate_standardized.csv`.

## Usage

```
pip install -r requirements.txt
python gd8_implicit_encoding_analysis_v3.py \
    --input global-dialogues/Data/GD8/GD8_aggregate_standardized.csv \
    --outfig gd8_implicit_encoding_v3.png \
    --outtables gd8_implicit_tables_v3
```

## Outputs

- `gd8_implicit_encoding_v3.png` — two-panel figure (A and B above).
- `gd8_implicit_tables_v3/panel_a_english_quintiles.csv`
- `gd8_implicit_tables_v3/panel_b_language_diagnostic.csv`
- `gd8_implicit_tables_v3/diagnostic_regression.txt` — OLS summaries and a
  practical-size summary using observed Q1–Q5 differences.

A pre-computed run is checked in at the repo root
(`gd8_implicit_encoding_v3.png`, `panel_a_english_quintiles.csv`,
`panel_b_language_diagnostic.csv`, `diagnostic_regression.txt`).

## Scope and limitations

This is a **descriptive diagnostic, not a causal estimate.** The lexicons
are small and English-centric. Panel B is computed on machine-translated
text and conflates source-language pragmatics with translator behavior;
it should not be read as a measurement of hedging in the source languages.
A full study would validate pragmatic features against original-language
text, add semantic and length controls, use pairwise preference data, and
tie the features to bridging outcomes.
