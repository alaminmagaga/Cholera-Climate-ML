# NCDC Manual QA Audit (2026-04-05)

## Scope

- Reviewed 6 month-periods from the compiled NCDC state-month table.
- This covers 222 compiled rows out of 1,591 total rows (13.9%), which exceeds the 10% checklist threshold.
- Sampled periods: 2018-10, 2021-12, 2022-05, 2023-01, 2024-08, 2025-02.
- Sample includes both `weekly_aggregation` and `monthly_report` extraction modes.

## Results

### 2018-10
- Source files reviewed:
  - `An update of Cholera outbreak in Nigeria_011018_40.pdf`
  - `An update of Cholera outbreak in Nigeria_231018_43.pdf`
  - `An update of Cholera outbreak in Nigeria_071018_41.pdf`
- Result: failed.
- Source evidence:
  - Week 40 report states `1,210` new suspected cases from `Katsina (342), Borno (363), Zamfara (327), Adamawa (80), Gombe (14), and Yobe (84)`.
  - Week 43 report states `173` new suspected cases from `Katsina (4), Borno (35), Zamfara (37), Adamawa (92), and Yobe (6)`.
  - `071018_41.pdf` is not a cholera report. It is a yellow fever report and should not be in the cholera sitrep folder.
- Compiled output currently has only `20` cases for October 2018, concentrated in `Adamawa (8), Borno (6), Yobe (6)`.
- Conclusion: the current compiled target data for at least October 2018 is not reliable.

### 2021-12
- Source files reviewed:
  - `041221_49.pdf`, `111221_50.pdf`, `181221_51.pdf`, `251221_52.pdf`
- Result: passed.
- Weekly source totals: `63 + 137 + 280 + 46 = 526`.
- Compiled output total: `526`.
- State allocations matched the weekly bullets after aggregation, including `Borno (244)`, `Nasarawa (83)`, `Lagos (63)`, and `Adamawa (53)`.

### 2022-05
- Source file reviewed:
  - `Cholera Situation Report_2022_EpiWeeks18-21.pdf`
- Result: passed.
- Source monthly bullet states `137` suspected cases from `Anambra (2), Gombe (1), Imo (3), Kaduna (4), Kano (68), Niger (1), Plateau (22) and Taraba (36)`.
- Compiled output total: `137`.
- State allocations matched exactly.

### 2023-01
- Source file reviewed:
  - `An update of Cholera outbreak in Nigeria_190123_4.pdf`
- Result: source inconsistency, parser behavior acceptable.
- Source monthly bullet names states totaling `424`: `Cross River (242), Ebonyi (86), Niger (38), Abia (35), Ondo (10), Katsina (5), Sokoto (3), Zamfara (3), Osun (1), Kano (1)`.
- The same page also says `11 states` reported and the cumulative table says `429` cases.
- Compiled output total: `424`, matching the named state list rather than the inconsistent monthly total line.
- Conclusion: this is a source-document inconsistency, not a clear parser failure.

### 2024-08
- Source file reviewed:
  - `An update of Cholera outbreak in Nigeria_290824_35.pdf`
- Result: passed.
- Source monthly bullet states `1,197` suspected cases with `22` named states.
- Compiled output total: `1,197`.
- State allocations matched the named monthly list, including `Lagos (745)`, `Katsina (102)`, `Jigawa (78)`, `Rivers (58)`, and `Kano (43)`.

### 2025-02
- Source file reviewed:
  - `An update of Cholera outbreak in Nigeria_010225_5.pdf`
- Result: passed.
- Source monthly bullet states `886` suspected cases with `22` named states.
- Compiled output total: `886`.
- State allocations matched the monthly list, including `Bayelsa (695)`, `Rivers (54)`, `Niger (33)`, and `Abia (32)`.

## Summary

- Exact pass: 4 of 6 sampled month-periods.
- Acceptable with source inconsistency noted: 1 of 6 sampled month-periods.
- Failed: 1 of 6 sampled month-periods.

## Implication

- The compiled NCDC table is reliable for the reviewed 2021-2025 periods.
- The early 2018 legacy weekly-aggregation period is not yet safe for modeling without repair or exclusion.
- The clearest immediate blocker is October 2018, and the presence of a yellow fever PDF in the cholera folder suggests the early archive needs a targeted cleanup pass.

## Recommendation

- Do not train a baseline model on the full 2018-2025 target table yet.
- Either:
  - repair the 2018-2019 legacy NCDC extraction, or
  - create a first-pass modeling dataset restricted to the more reliable 2021-2025 period.
