# Data

Raw and processed data are **not committed** to git (the archive is several GB). To reproduce:

1. Download the CFPB Consumer Complaint Database narratives archive (details are added in Step 1).
2. Put the file in `data/raw/`.
3. Run the Step 1 data-prep script to create `data/processed/` (train / val / test splits).

Source: CFPB Consumer Complaint Database, credit card complaints with narratives.
Narratives were published up to August 14, 2026, so this is a fixed snapshot.
