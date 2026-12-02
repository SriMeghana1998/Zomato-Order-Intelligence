# Part A – Data Foundation and Statistical Audit

## 1. Raw Dataset Overview

The original orders dataset contains 12,400 rows and 16 columns.

There are 12,000 unique order IDs and 400 exact duplicate rows.

## 2. Data Cleaning Summary

The following cleaning operations were performed in sequence:

1. Removed exact duplicate records, keeping the first occurrence.
2. Standardised text values by stripping whitespace, standardising city names, mapping Bangalore to Bengaluru, and converting the text value "NA" in weather into a missing value.
3. Converted order values into numeric values and parsed both supported date formats.
4. Removed records with zero items and records with negative delivery distance. Missing delivery distances were retained.

## 3. Cleaning Checkpoint Results

| Stage | Rows | Missing Cells |
|---|---:|---:|
| Raw dataset | 12,400 | 1,245 |
| After duplicate removal | 12,000 | 1,200 |
| After text standardisation | 12,000 | 1,440 |
| After type correction | 12,000 | 1,440 |
| After impossible-record removal | 11,960 | 1,437 |

## 4. Final Dataset Validation

- Final row count: 11,960
- Final column count: 16
- Exact duplicate rows removed: 400
- Impossible records removed: 40
- Standardised cities: Bengaluru, Delhi, Hyderabad, Mumbai and Pune
- Remaining missing cells in the four audited columns: 1,437

## 5. Output

The cleaned dataset is saved as `data/orders_cleaned.csv`.

The cleaning implementation is available in `src/cleaning.py` and is executed through `scripts/partA_clean_and_audit.py`.