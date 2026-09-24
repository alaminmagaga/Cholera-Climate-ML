# Severity Cohort Audit

## Summary

- All state-month rows: `1591`
- Active state-month rows: `426`
- Active-row share: `0.2678`
- States represented in active cohort: `37`
- Active periods: `43`
- Active period range: `2018-07-01` to `2025-03-01`
- Median active-month cases: `11.0`
- Mean active-month cases: `98.3521`
- 95th percentile active-month cases: `316.25`
- Median incidence per 100k: `0.1896`

## Interpretation

- The severity paper should model burden among active state-months as the main cohort.
- `log1p(cases)` is likely to be more stable than raw case counts because the burden distribution is heavy-tailed.
- Incidence per 100,000 should remain a secondary target or sensitivity target.