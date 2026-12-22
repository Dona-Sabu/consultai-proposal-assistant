---
id: cs-002
title: Core banking API layer for a mid-size bank
type: case_study
industry: banking
client: Harlow Union Bank (fictional)
year: 2023
status: completed
outcome: success
---
# Core banking API layer for a mid-size bank

## Situation
Harlow Union Bank ran a 20-year-old core banking system that could only be reached through nightly batch files. The mobile app team waited up to 3 weeks for any new data field.

## Approach
We did not replace the core. We put an API layer in front of it, in three phases.

**Phase 1 - Discovery (4 weeks).** Interviews with 14 staff, a review of 310 batch interfaces, and a ranking of which interfaces the mobile and partner teams needed first.

**Phase 2 - Build (14 weeks).** 38 REST APIs for accounts, balances, payments status and customer profile. An event stream publishes balance changes within seconds. An API gateway handles authentication, rate limits and audit logging.

**Phase 3 - Hardening (6 weeks).** Performance tests at 5 times peak load, security testing, and runbooks for the support team.

## Results
- New data fields reach the mobile app in 2 to 3 days instead of 3 weeks.
- 99.95 percent API availability in the first six months.
- 4 partner fintechs onboarded in the first year.

## Effort and team
24 weeks, team of 11. The largest uncertainty was the quality of data in the old core; 6 percent of customer records needed cleaning before they could be exposed.

## Notes
The core was left unchanged on purpose. A full replacement was estimated at 3 years and was rejected by the client's board.
