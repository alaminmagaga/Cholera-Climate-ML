# Citation corrections for the 2018–2025 manuscript drafts

> **Warning.** The Word drafts in this folder (`cholera_nigeria_ml_paper_final.docx`, `_v2_checked.docx`, `_v2_final.docx`, `_v3_revised.docx`) contain references that **could not be found and look fabricated**, and others that **do not support the claims they are cited for**. Do not copy references from those drafts. Use [`references_verified.bib`](references_verified.bib) and the corrections below.

Audit date: 2026-12-20. Source checked: the reference list of `cholera_nigeria_ml_paper_final.docx` (the same list appears in all four drafts), against the claims each reference is cited for.
How it was checked: Crossref REST API (`api.crossref.org/works/<DOI>` and bibliographic/author queries), PubMed/PMC E-utilities (abstracts), publisher pages (Springer, NeurIPS proceedings), web search, and HTTP status checks for grey-literature URLs. No DOI was taken from memory; every DOI in `references_verified.bib` resolved in Crossref.

## Summary

- **31 original references.** 17 are real and correct or need only small fixes. 6 are real but have wrong metadata or a wrong venue. **5 could not be found and look fabricated:** Bashorun 2014, Bertuzzo 2020 (eLife), Bhandari 2022, Phelps 2022, Tarpley 2017. Ratnayake 2021 (Conflict & Health) is also not found, and 1 grey-literature URL is dead (WHO 2021).
- Several real papers **do not support the sentence they are cited for:** Cash 1974, Weil 2009, Finger 2016, Kaper 1995, Rebaudet 2014, Kraemer 2019, and Moore 2017 for the WASH and seasonality claims.
- Some claims need to be **rewritten, not just re-cited** (see the "Text changes" section).

## Audit table: original references

| # | Ref as cited | Exists? | Verified DOI / URL | Supports claim? | Action |
|---|---|---|---|---|---|
| 1 | Ali 2015, PLOS NTD | yes, correct | 10.1371/journal.pntd.0003832 | yes. Global burden of 1.3–4.0M cases and 21k–143k deaths | KEEP `ali2015burden` |
| 2 | Bashorun, Ihekweazu, Nguku, Odubanjo 2014, PAMJ 18(Suppl 1):11 | **no**. Not in Crossref, PubMed or web search. A PAMJ 18(S1) supplement exists but has no such article | n/a | n/a | **DROP**. Replace with `bashorun2013evaluation` (OJPHI 5(1):e146, 10.5210/ojphi.v5i1.4495). It reports a passive IDSR system, 75% completeness, 68.7% timeliness and poor data quality in Niger State. It is a conference abstract. |
| 3 | Bertuzzo 2010, *Proc R Soc B* 277(1701):2309 | **partially**. Real paper, but wrong journal/volume/pages and slightly wrong title | 10.1098/rsif.2009.0204 (J R Soc Interface 7(43):321–333) | weak. It is a spatially explicit mechanistic model, not "under-exploited outbreak history in EWS" | KEEP corrected `bertuzzo2010spatially`. Cite only as an example of mechanistic cholera models |
| 4 | Bertuzzo et al. 2020, eLife 9:e51611, Yemen | **no**. Crossref has no eLife cholera-Yemen paper; eLife cholera results are Haiti CATI and cholera toxin only | n/a | n/a | **DROP**. For Yemen use `camacho2018yemen` (10.1016/S2214-109X(18)30230-4). For "recent activity predicts near-term risk" use `charnley2022extremes` |
| 5 | Bhandari 2022, IJERPH 19(4):2342, ML cholera Nepal | **no**. Not found in Crossref, by author, or on the web | n/a | n/a | **DROP**. ML-cholera precedent: `campbell2020cholera`, `charnley2023past` |
| 6 | Bompangue 2008, EID | yes, but **author list wrong** | 10.3201/eid1405.071260 | weak. About DRC lakes; the paper uses it for the Lake Chad/Sahel claim | KEEP corrected `bompangue2008lakes`; add `lessler2018mapping` and `perezsaez2022seasonality` |
| 7 | Cash 1974, J Infect Dis | yes, correct (10.1093/infdis/129.1.45) | 10.1093/infdis/129.1.45 | **no**. Human volunteer challenge study, nothing on West African seasonality | **DROP** for this claim. Use `perezsaez2022seasonality` (West Africa/Sahel seasonal cluster, linked to precipitation) |
| 8 | Colwell 1996, Science | yes, correct | 10.1126/science.274.5295.2025 | yes | KEEP `colwell1996global` |
| 9 | Elimian 2019, BMC Public Health 19:1781 | **partially**. Real, but the title ends "...global roadmap strategy", the article number is 1264, and the author list was truncated or wrong | 10.1186/s12889-019-7559-6 | **no** for "characterised the 2021 outbreak". It covers **2018** | KEEP corrected `elimian2019descriptive` for the 2018 outbreak. Add `elimian2022epidemiology` (BMJ Open 12:e063703, 10.1136/bmjopen-2022-063703) for 2020–21 |
| 10 | Finger 2016, PNAS | yes, correct | 10.1073/pnas.1522305113 | **no**. About mobile-phone mobility and mass gatherings (Senegal). Says nothing on structural vulnerability or "ensemble feature integration" | **DROP**. The Discussion sentence about Finger 2016 and ensembles is false and must be deleted |
| 11 | Funk 2015, Sci Data (CHIRPS) | yes, correct | 10.1038/sdata.2015.66 | yes (data source) | KEEP `funk2015chirps` |
| 12 | Hersbach 2020, QJRMS (ERA5) | yes. 43 authors; the cited list is truncated | 10.1002/qj.3803 | yes (data source) | KEEP `hersbach2020era5` |
| 13 | Jutla 2011, AJTMH | yes, correct | 10.4269/ajtmh.2011.11-0181 | yes (general climate–cholera; Bengal) | KEEP `jutla2011warming` |
| 14 | Kaper 1995, Clin Microbiol Rev | yes, correct | 10.1128/CMR.8.1.48 | **no**. Microbiology/clinical review; nothing on temporal clustering in Nigeria | **DROP** for this claim. Use `charnley2022extremes` |
| 15 | Kraemer 2019, Epidemiol Infect 147:e52 | **partially**. Real, but the article number is **e34** (published online 2018) | 10.1017/S0950268818002881 | **no**. A review of *viral* epidemic reconstruction; not ML for subnational cholera | **DROP**. Use `campbell2020cholera`, `charnley2023past` |
| 16 | Lessler 2018, Lancet | yes, but **author list wrong** (about 8 non-authors listed) | 10.1016/S0140-6736(17)33050-7 | yes (SSA burden) | KEEP corrected `lessler2018mapping` |
| 17 | Lipp 2002, Clin Microbiol Rev | yes, correct | 10.1128/CMR.15.4.757-770.2002 | yes | KEEP `lipp2002effects` |
| 18 | Mengel 2014, CTMI 379:117–144 | yes (book chapter, vol. 379, *Cholera Outbreaks*) | 10.1007/82_2014_369 | yes (African outbreaks; WASH/structural context) | KEEP `mengel2014cholera` as `@incollection` |
| 19 | Moore 2017, PNAS | yes, correct | 10.1073/pnas.1617218114 | yes for climate variability (El Niño). **No** for "WASH indicator integration". **Weak** for July–Sept seasonality | KEEP `moore2017elnino`, only for ENSO/climate claims |
| 20 | NBS 2020, NLSS 2018/19 Final Report | **partially**. The May 2020 NBS document is "2019 Poverty and Inequality in Nigeria: Executive Summary" | https://nigerianstat.gov.ng/download/1092 (PDF verified) | yes. **Caution:** NBS excludes Borno from NLSS poverty estimates; say how Borno was imputed | KEEP corrected `nbs2020poverty` |
| 21 | NCDC 2024 sitreps URL | yes (HTTP 200, cholera sitreps listed) | https://ncdc.gov.ng/diseases/sitreps/?cat=7&name=An%20update%20of%20Cholera%20outbreak%20in%20Nigeria | yes (data source) | KEEP `ncdc2025sitreps` (year changed to 2025 to match coverage) |
| 22 | OPHI/UNDP 2022 Nigeria MPI | **partially**. The publisher/author is NBS (with NASSCO, UNDP, UNICEF, OPHI) | https://www.nigerianstat.gov.ng/elibrary/read/1241254 | yes (data source) | KEEP corrected `nbs2022mpi` |
| 23 | Pekel 2016, Nature | yes, correct | 10.1038/nature20584 | yes (data source) | KEEP `pekel2016surface` |
| 24 | Phelps 2022, BMJ Glob Health 7(4):e007547, "spatial ML fragile states" | **no**. No such paper. (Phelps M.D. has a real 2019 TMIH case-control review, 10.1111/tmi.13293, unrelated) | n/a | n/a | **DROP**. Fragile states: `ratnayake2020early`. Nigeria ML: `charnley2023past` |
| 25 | Ratnayake 2021, Conflict & Health 15:71 | **no**. No Ratnayake cholera article in Conflict & Health per Crossref. Real Ratnayake papers: BMC Med 2020; Lancet ID 2021 scoping review | n/a | n/a | **DROP**. Use `ratnayake2020early` and `charnley2022conflict` (EID 28(12), conflict raises cholera risk in Nigeria 3.6×) |
| 26 | Rebaudet 2014, PLOS NTD | yes, but **author list wrong** (Grais, Lessler, Metcalf, Langendorf, Magassouba are not authors) | 10.1371/journal.pntd.0002898 | **no**. Molecular/epidemiological origin of the Guinea 2012 epidemic; not a "climate-driven transmission model" and not Haiti | **DROP**. For Haiti forecasting use `pasetto2018haiti` (10.1371/journal.pcbi.1006127) |
| 27 | Tatem 2017, Sci Data (WorldPop) | yes, correct | 10.1038/sdata.2017.4 | yes (data source) | KEEP `tatem2017worldpop` |
| 28 | Tarpley, Moodley, Wilson 2017, JEGH 7(4) | **no**. Not found anywhere | n/a | n/a | **DROP**. Nigeria spatial/climate-socioeconomic prior work: `leckebusch2015climate`, `charnley2022extremes` |
| 29 | Weil 2009, Clin Infect Dis | yes, correct (10.1086/644779) | 10.1086/644779 | **no**. Household-contact clinical outcomes in Bangladesh; not structural WASH/poverty factors | **DROP**. Use `sikder2023water` (WASH & cholera incidence across SSA) |
| 30 | WHO 2021 Nigeria cholera sitrep URL | **URL dead** (HTTP 404). No WHO DON for Nigeria cholera in 2021 was found; WHO DONs exist for 2017 (Kwara) | n/a | n/a | **DROP**. Use `elimian2022epidemiology` (93,598 cases, 3,298 deaths, Oct 2020–Oct 2021) plus NCDC |
| 31 | WHO/UNICEF JMP 2021 | yes. Correct title is "Progress on household drinking water, sanitation and hygiene 2000–2020: Five years into the SDGs" | https://washdata.org/reports/jmp-2021-wash-households | yes (data source). Note: JMP gives national/regional estimates. State-level WASH must come from another source (e.g. MICS/NDHS); check this | KEEP corrected `jmp2021progress` |

## References to DROP (remove from the bib and the text)

Fabricated or not found: **Bashorun 2014, Bertuzzo 2020 (eLife), Bhandari 2022, Phelps 2022, Ratnayake 2021 (Conflict & Health), Tarpley 2017, WHO 2021 (dead URL).**
Real but do not support their claims: **Cash 1974, Finger 2016, Kaper 1995, Kraemer 2019, Rebaudet 2014, Weil 2009.**

## Verified additions

| Key | Reference | DOI / URL | Use for |
|---|---|---|---|
| bashorun2013evaluation | Bashorun et al. 2013, OJPHI 5(1):e146 | 10.5210/ojphi.v5i1.4495 | Passive surveillance limits in Nigeria |
| elimian2022epidemiology | Elimian et al. 2022, BMJ Open 12(9):e063703 | 10.1136/bmjopen-2022-063703 | 2021 epidemic severity; Nigeria-specific prior work |
| leckebusch2015climate | Leckebusch & Abdussalam 2015, Health & Place 34:107–117 | 10.1016/j.healthplace.2015.04.006 | Nigeria climate + socioeconomic cholera model (state-level, cross-validated) |
| perezsaez2022seasonality | Perez-Saez et al. 2022, Lancet Glob Health 10(6):e831–e839 | 10.1016/S2214-109X(22)00007-9 | West Africa/Sahel cholera seasonality linked to precipitation |
| sikder2023water | Sikder et al. 2023, Environ Sci Technol 57(28):10185–10192 | 10.1021/acs.est.3c01317 | WASH access and cholera in SSA |
| ratnayake2020early | Ratnayake et al. 2020, BMC Med 18:397 | 10.1186/s12916-020-01865-7 | Detection delays in fragile states |
| charnley2022conflict | Charnley et al. 2022, Emerg Infect Dis 28(12):2472–2481 | 10.3201/eid2812.212398 | Conflict and cholera in Nigeria (out-of-season / displacement) |
| charnley2022extremes | Charnley et al. 2022, PLOS Glob Public Health 2(12):e0000869 | 10.1371/journal.pgph.0000869 | Time-varying R in Nigeria; social/environmental extremes |
| charnley2023past | Charnley et al. 2023, PLOS NTD 17(5):e0011312 | 10.1371/journal.pntd.0011312 | Random-forest model of cholera R in Nigeria (closest ML prior work) |
| campbell2020cholera | Campbell et al. 2020, IJERPH 17(24):9378 | 10.3390/ijerph17249378 | ML (random forest) + climate variables for cholera risk |
| camacho2018yemen | Camacho et al. 2018, Lancet Glob Health 6(6):e680–e690 | 10.1016/S2214-109X(18)30230-4 | Yemen epidemic and rainfall |
| pasetto2018haiti | Pasetto et al. 2018, PLOS Comput Biol 14(5):e1006127 | 10.1371/journal.pcbi.1006127 | Real-time cholera forecasting (Haiti) |
| chen2016xgboost | Chen & Guestrin 2016, KDD | 10.1145/2939672.2939785 | XGBoost |
| ke2017lightgbm | Ke et al. 2017, NeurIPS (NIPS) 30 | proceedings.neurips.cc …6449f44a… (no DOI) | LightGBM |
| prokhorenkova2018catboost | Prokhorenkova et al. 2018, NeurIPS 31 | proceedings.neurips.cc …14491b75… (no DOI) | CatBoost |
| breiman2001random | Breiman 2001, Mach Learn 45(1):5–32 | 10.1023/A:1010933404324 | Random Forest |
| geurts2006extremely | Geurts et al. 2006, Mach Learn 63(1):3–42 | 10.1007/s10994-006-6226-1 | Extra Trees |
| zadrozny2002transforming | Zadrozny & Elkan 2002, KDD | 10.1145/775047.775151 | Isotonic calibration |
| niculescumizil2005predicting | Niculescu-Mizil & Caruana 2005, ICML | 10.1145/1102351.1102430 | Calibrating boosted trees / RF |
| bergmeir2012use | Bergmeir & Benítez 2012, Inf Sci 191:192–213 | 10.1016/j.ins.2011.12.028 | Time-series CV |
| tashman2000out | Tashman 2000, Int J Forecast 16(4):437–450 | 10.1016/S0169-2070(00)00065-0 | Rolling-origin out-of-sample evaluation |
| saito2015precision | Saito & Rehmsmeier 2015, PLOS ONE 10(3):e0118432 | 10.1371/journal.pone.0118432 | Why AP/PR curves under imbalance |
| brier1950verification | Brier 1950, Mon Weather Rev 78(1):1–3 | 10.1175/1520-0493(1950)078<0001:VOFEIT>2.0.CO;2 | Brier score |

Also verified but not added to the bib (optional): Abdussalam et al. 2014, *Weather, Climate, and Society* 6(1):62–76, "Climate influences on meningitis incidence in northwest Nigeria", 10.1175/WCAS-D-13-00004.1. This is the meningitis–climate Nigeria paper; the Leckebusch & Abdussalam 2015 paper is about **cholera**, not meningitis.

## Text changes required (claims that must be rewritten, not just re-cited)

1. **§1.1 "recurring epidemic waves in 2010, 2014, 2018, and 2021 [WHO 2021; NCDC 2024]"**: the WHO link is dead. Cite `elimian2022epidemiology`, `elimian2019descriptive` and `ncdc2025sitreps`. The 2010 and 2014 waves are not documented by any reference in the kept list. Either add a source or drop those years.
2. **§1.1 structural factors [Mengel 2014; Weil 2009]** → [Mengel 2014; Sikder 2023].
3. **§1.1 outbreak history [Bertuzzo 2010; Bertuzzo 2020]** → [Charnley 2022 PGPH; Bertuzzo 2010].
4. **§1.1 "ML ... rarely applied at subnational resolution within Nigeria" [Kraemer 2019; Phelps 2022]** → [Leckebusch & Abdussalam 2015; Charnley 2023; Campbell 2020]. Soften the claim, because Charnley 2023 already fit random-forest models to Nigerian state-level data.
5. **§4.1 Lake Chad/Sahel [Bompangue 2008; Ratnayake 2021]** → [Lessler 2018; Perez-Saez 2022; Charnley 2022 EID].
6. **§4.1 seasonality [Moore 2017; Cash 1974]** → [Perez-Saez 2022].
7. **§4.1 displacement [Ratnayake 2021]** → [Charnley 2022 EID].
8. **§4.1 structural vs exposure [Mengel 2014; Finger 2016]** → [Mengel 2014; Sikder 2023].
9. **§4.2 temporal clustering [Bertuzzo 2020; Kaper 1995]** → [Charnley 2022 PGPH].
10. **§4.2 [Moore 2017; Phelps 2022]** → [Leckebusch & Abdussalam 2015; Charnley 2023].
11. **§4.3 "ROC-AUC 0.65–0.68 consistent with published benchmarks [Phelps 2022; Bhandari 2022]"**: **delete this claim.** No verified source reports comparable subnational cholera AUC benchmarks. Compare against the paper's own simple baselines instead.
12. **§4.4**: delete the sentences on Finger 2016 (ensemble), Moore 2017 (WASH integration), Phelps 2022, and "Rebaudet ... climate-driven models in Haiti". Replace Tarpley 2017 with Leckebusch & Abdussalam 2015 / Charnley 2022–2023. Elimian 2019 covers 2018; use Elimian 2022 for 2021.
13. **Methods §2.5**: cite XGBoost, LightGBM, CatBoost, RF, Extra Trees, rolling-origin evaluation (Tashman 2000; Bergmeir & Benítez 2012), isotonic calibration (Zadrozny & Elkan 2002; Niculescu-Mizil & Caruana 2005), Brier (1950) and AP (Saito & Rehmsmeier 2015).

## Could not verify

- Nothing in the BibTeX file is unverified.
- Not checked: whether Elimian 2022 or another source documents the 2010 and 2014 Nigerian waves (see item 1).
