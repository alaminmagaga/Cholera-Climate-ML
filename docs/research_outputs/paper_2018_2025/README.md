# 2018–2025 monthly paper materials

Evidence tables (CSV/MD), writing guides and manuscript drafts for the monthly state-level outbreak-classification study.

## ⚠️ Manuscript drafts are superseded

The Word drafts `cholera_nigeria_ml_paper_final.docx`, `_v2_checked.docx`, `_v2_final.docx` and `_v3_revised.docx` have two serious problems, and each now starts with a warning banner:

1. **Unreliable references.** Several cited works could not be found in Crossref, PubMed or publisher records and appear to be fabricated: Phelps 2022, Bhandari 2022, Tarpley 2017, Bertuzzo 2020 (eLife), Ratnayake 2021 (Conflict & Health), Bashorun 2014, and a dead WHO 2021 URL. Others are real but do not support the sentence they are cited for: Cash 1974, Weil 2009, Finger 2016, Kaper 1995, Kraemer, Rebaudet 2014.
2. **No simple baselines.** The drafts report recall ≈ 0.99 but do not compare against the "next month = this month" rule. That rule matches the best model's F1 (0.552 vs 0.556) with far fewer alerts. See `modeling/weekly_baselines_ablation/monthly_last_month_baseline.csv`.

**For any new writing, use:**

- [`CITATION_CORRECTIONS.md`](CITATION_CORRECTIONS.md): a claim-by-claim audit of every reference, with verified replacements and required text changes;
- [`references_verified.bib`](references_verified.bib): BibTeX entries, each with a DOI or URL that was checked to resolve;
- the "Weekly emergence/persistence benchmark" section of the repository [README](../../../README.md) for the current, baseline-controlled results.

The CSV evidence tables in this folder are generated from model outputs and remain valid as numeric records of the monthly experiments.
