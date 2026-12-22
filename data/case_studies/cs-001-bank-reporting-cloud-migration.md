---
id: cs-001
title: Monthly regulatory reporting moved to the cloud
type: case_study
industry: banking
client: Northbridge Savings Bank (fictional)
year: 2024
status: completed
outcome: success
---
# Monthly regulatory reporting moved to the cloud

## Situation
Northbridge Savings Bank produced 42 monthly regulatory and management reports on an on-premise reporting server. The monthly close took 9 working days and depended on two engineers who maintained hand-written SQL scripts.

## What we did
- Mapped all 42 reports and grouped them into 6 data domains (loans, deposits, cards, treasury, risk, finance).
- Moved the source extracts to a cloud data warehouse, with encryption at rest and role-based access.
- Rebuilt the 42 reports as scheduled, versioned jobs with automated reconciliation checks against the general ledger.
- Ran the old and new systems in parallel for 3 monthly cycles before switching off the old server.

## Results
- Monthly close reduced from 9 days to 4 days.
- Reconciliation differences found automatically; 11 historic report errors were discovered during parallel running.
- Infrastructure run cost down about 28 percent after year one.

## Effort and team
16 weeks, team of 7 (1 engagement lead, 1 architect, 3 data engineers, 1 tester, 1 analyst). About 2,100 person-days in total were avoided in manual work per year.

## Risks that appeared
Data-residency approval took 5 weeks longer than planned. Two reports depended on an undocumented spreadsheet macro.
