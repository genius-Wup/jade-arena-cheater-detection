# Data directory

The eight CSV files from the CISC7204 Project 02 release are **not** included in this
repository — they are course material, and publishing them would be a redistribution the
course does not permit.

To run the pipeline, place them here:

```
data/
└── Datasets/
    ├── players.csv
    ├── matches.csv
    ├── match_stats_part1.csv
    ├── match_stats_part2.csv
    ├── logins.csv
    ├── banned_players.csv
    ├── reports.csv
    └── labels.csv
```

`project_02_template.py` resolves `Datasets/` relative to its own location, so either keep the
folder next to the script (`Datasets/`) or adjust `DATA` at the top of the file.

Machine-readable summary of what the public repository can still show without the data:

| Table | Rows | Grain |
|---|---:|---|
| players | 4,160 | account |
| matches | 90,018 | match |
| match_stats_part1 + part2 | 208,000 | player × match |
| logins | 83,004 | session |
| reports | 1,303 | report |
| banned_players | 360 | banned account |
| labels | 4,160 | account |
