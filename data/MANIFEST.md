# Empirical inputs

Verified against the staged files on 2026-12-31. Counts exclude the header. The exact inputs are the supplied extracts. The source links document the series and variables. Upstream download timestamps and the portfolio weighting convention could not be confirmed from the extracts.

| Committed file | Vintage | Rows | Columns | SHA-256 of committed bytes |
|---|---|---:|---:|---|
| `sipp1991_401k.csv` | 1991 | 9,915 | 14 | `d4d4a8a4a06f7ebf89b9b9b96139ef0c2ca31178be728770d6c747f8dc8f51c4` |
| `ff49_daily_2000_2026.csv.gz` | 2000-01-03 through 2026-10-30 | 6,748 | 50 | `4b5dd7b4c462be3d6f3131b9f1a3b4563fd28957fe627153d5fbd0730b926d33` |

## Survey of Income and Program Participation

The supplied `/tmp/sota-data/sipp1991_401k.csv` is copied byte for byte. The [hdm pension codebook](https://rdrr.io/cran/hdm/man/pension.html) describes the 1991 US household sample and variables. Both models compare 401(k) eligibility (`e401`) of one with zero.

- The income specification divides income (`inc`) and net financial assets (`net_tfa`) by 10,000. One outcome unit is USD 10,000.
- The binary specification uses IRA participation (`pira`) and home ownership (`hown`) as recorded. Both equations are linear probability models.

## Daily industry portfolios

The supplied `/tmp/sota-data/ff49_daily_2000_2026.csv` contains a date and 49 daily return series. See the [Kenneth R. French Data Library portfolio definitions](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/Data_Library/det_49_ind_port.html). Compression used `gzip -nc`. SHA-256 after decompression is `b33bf9a4eca813beae2462d85c132370d05588fb1cd495fec8c0e0e8a5021951`.

For each industry in file order, take consecutive triples of trading days. Treatment indicates a negative first return. The middle return is the mediator and the last return is the outcome. Preserve the decimal return units. Each series contributes 6,746 overlapping triples, giving 330,554 rows. No triple crosses an industry boundary. Adjacent windows share observations.

[workloads.py](../benchmarks/workloads.py) makes temporary CSV projections. [results.json](../benchmarks/results.json) records their hashes. All inputs are tracked here. The repository code license does not grant rights to third-party data.
