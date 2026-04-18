# QA Checklist

Check the following before modeling:

- Duplicate `state-year-month` rows
- Missing values in required columns
- Invalid month values outside `1-12`
- Inconsistent state names across sources
- Suspicious zero values for climate or population fields
- CRS mismatches before any zonal aggregation
- At least 10 percent manual review of compiled NCDC rows against source reports
