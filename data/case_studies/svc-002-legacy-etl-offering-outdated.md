---
id: svc-002
title: On-premise batch ETL build service (DEPRECATED)
type: service_description
industry: all
year: 2018
status: deprecated
---
# On-premise batch ETL build service (DEPRECATED)

**Status: no longer offered since 2022.** Kept for reference only. Do not propose this service to new clients.

## What it was
Custom nightly batch jobs written for a client's on-premise data warehouse, using a proprietary ETL tool. A job was scheduled for 01:00 and loaded data for the previous day.

## Why it was retired
- The ETL tool vendor ended support in 2022.
- Clients now expect data within minutes, not the next morning.
- Cloud data platforms made the same work cheaper and faster.

## Replacement
Use the cloud data platform and streaming pipeline approach shown in the billing data lake and regulatory reporting case studies (cs-005, cs-001).

Old effort figure (do not reuse): 6 weeks for 20 jobs.
