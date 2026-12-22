---
id: cs-005
title: Billing data lake for a mobile operator
type: case_study
industry: telecom
client: Zenith Mobile (fictional)
year: 2023
status: completed
outcome: success
---
# Billing data lake for a mobile operator

## Context
Zenith Mobile had billing data in 5 systems after two company mergers. Finance needed 6 days each month to produce a single revenue view, and disputes with customers were hard to trace.

## Solution
A central data lake with three layers: raw, cleaned and business-ready. About 1.8 billion call and data records per month are loaded through a streaming pipeline. Business rules for rating and discounts were rewritten once, in code, with tests.

## Outcome
- Revenue view available on working day 2 instead of day 6.
- Billing dispute investigation time cut from 3 days to under 4 hours.
- Revenue leakage of about 0.7 percent identified and corrected in the first quarter.

## Effort
20 weeks, team of 9. The hardest part was agreeing rating rules; two of them were found to exist only in the memory of one retiring employee.
