# Data

Raw and processed data are **not committed** to git. To reproduce:

```
python -m src.download_data   # ~350 MB: 8 zip files -> data/raw/narratives_archive/
python -m src.data_prep       # -> data/processed/{train,val,test}.parquet, results/issue_counts.csv
```

## Source
The CFPB stopped publishing consumer complaint narratives on **August 14, 2026**. The current
Consumer Complaint Database download (`complaints.csv.zip`) no longer includes the
`Consumer complaint narrative` column. The historical narratives are in the CFPB's FOIA Reading Room:
[CFPB Consumer Complaint Database Narratives Archive](https://www.consumerfinance.gov/foia-requests/foia-electronic-reading-room/cfpb-consumer-complaint-database-narratives-archive/)
(21 zip files, Dec 2011 to Aug 2026). We use files #12–#19, covering **July 2025 – June 2026**.

## Why July 2025 – June 2026
Narratives were published with a delay, so the last months before the shutdown are mostly empty:

| Month | Credit card complaints | With narrative |
|---|---|---|
| 2025-07 … 2026-06 | ~7,400–9,500 / month | ~27–53% |
| 2026-07 | 8,027 | 22.7% (partly published) |
| 2026-08 | 7,996 | 0% |

## Processed files (`data/processed/`)
| File | Rows | Dates |
|---|---|---|
| `train.parquet` | 3,679 | 2025-07-01 → 2026-03-17 |
| `val.parquet` | 307 | 2026-03-18 → 2026-04-12 |
| `test.parquet` | 1,014 | 2026-04-13 → 2026-06-30 |

Columns: `complaint_id`, `date_received`, `narrative`, `issue`, `company_response`, `n_words`.
