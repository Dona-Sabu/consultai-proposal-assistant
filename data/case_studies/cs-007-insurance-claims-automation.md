---
id: cs-007
title: Motor insurance claims intake automation
type: case_study
industry: insurance
client: Crestwood Mutual (fictional)
year: 2024
status: completed
outcome: success
---
# Motor insurance claims intake automation

## Situation
Crestwood Mutual received 9,000 motor claims a month by email, phone and web form. Staff retyped details from photos and PDFs into the claims system. First response took 2.5 days.

## Solution
- A document-reading step extracts policy number, date, damage description and repair estimate from emails, forms and photos.
- A rules service checks the policy, flags possible duplicates and sorts claims into simple, standard and complex.
- Simple claims (about 35 percent) go straight to a payment proposal, which a handler approves with one click.
- Every extracted field shows a confidence level; low-confidence fields are sent to a person.

## Results
- First response time down from 2.5 days to 6 hours.
- Handler time per simple claim down by 55 percent.
- Extraction accuracy of 96 percent on key fields after 3 months of tuning.

## Effort and team
18 weeks, team of 8. Privacy review and the audit trail for automated decisions took 4 weeks, more than expected.
