# Transition Audit

## Summary

- Source panel rows: `1591`
- Source states: `37`
- Source observed periods: `43`
- Valid consecutive state-month pairs: `1369`
- States with valid pairs: `37`
- Inactive -> inactive: `833`
- Inactive -> active (emergence): `165`
- Active -> active (persistence): `212`
- Active -> inactive: `159`
- Emergence risk-set rows: `998`
- Emergence events: `165`
- Persistence risk-set rows: `371`
- Persistence events: `212`

## Interpretation

- Use `inactive->active` rows for the emergence model.
- Use `active->active` and `active->inactive` rows for the persistence model risk set.
- If emergence or persistence event counts are too sparse by year or zone, simplify validation before modeling.