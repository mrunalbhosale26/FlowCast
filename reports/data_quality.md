# FlowCast Data Quality Report

## Pipeline
The FlowCast data preparation pipeline follows the ordered eight-stage process defined in the PRD.

1. Schema and type validation
2. Duplicate removal
3. Outlier detection
4. Missing-value handling
5. Categorical harmonisation
6. Temporal alignment and merge
7. Feature engineering
8. Final validation

The complete stage-by-stage audit is recorded in `reports/data_quality_stage_log.csv`.

## Dataset sizes
- Raw traffic rows: 178,468
- Rows participating in duplicate groups: 3,534
- Rows removed during deduplication: 1,767
- Cleaned observed rows: 176,701
- Analysis-ready rows: 162,606
- Rows excluded from analysis-ready dataset: 14,095
- Roads: 25

## Physically invalid values detected
- Negative traffic volume: 241
- Speed above 200 km/h: 237
- Occupancy above 100%: 234

## Statistical outlier policy
- IQR and z-score methods are used for diagnostic outlier detection.
- Statistical outliers are retained unless they also violate a physical validity rule.
- Physically invalid sensor values are repaired or handled during cleaning. Internal physical-validity flags are excluded from saved datasets, while imputation and derivation indicators are retained.
- This prevents genuine peak traffic observations from being removed solely because they are statistically extreme.

## Missing values after cleaning
- Traffic volume: 0
- Average speed: 99
- Occupancy: 96
- Total missing core sensor values: 195
- Temperature: 0
- Visibility: 0
- Congestion level: 0

## Feature-engineering policy
- Historical lag features use exact road_id and timestamp matches.
- Traffic-volume lags: t-1, t-2 and t-48 (30 minutes, 1 hour and 24 hours).
- Average-speed lags: t-1, t-2 and t-48 (30 minutes, 1 hour and 24 hours).
- Rolling statistics use exact historical timestamps within the previous 2-hour and 4-hour windows. The current observation is excluded.
- When timestamps are missing, rolling statistics use the available observations within the intended time window; older observations outside that window are not substituted.
- Rolling standard deviation is calculated only when at least two historical observations are available.
- These rolling features use prior observations only. Interpolation and other feature sources must still be checked separately for real-time data leakage.
- Short sensor and weather gaps use past-only forward filling within continuous timestamp sequences.
- Unresolved values remain missing in the cleaned-observed dataset. Rows requiring missing values in required modelling fields are excluded from the analysis-ready dataset.
- Capacity headroom is calculated from half-hour road capacity minus traffic volume.
- Temperature is grouped into Cold, Mild, Warm and Hot bands.
- Event proximity records the days to the nearest local event.
- Scaling is not performed here; scalers are fitted on the training split in the modelling notebook.

## Analysis-ready dataset policy
- The complete cleaned observed dataset is retained separately from the modelling dataset.
- The analysis-ready dataset contains rows with the required modelling fields and available historical features.
- Rows lacking required historical lag or rolling features are excluded rather than receiving fabricated historical values.
- Final analysis-ready dataset contains 162,606 rows and 75 columns.

## Final validation status
- Duplicate road_id + timestamp records after cleaning: 0
- Missing core sensor values after cleaning: 195
- Missing merged weather values after cleaning: 0
- Missing congestion labels after cleaning: 0
- Missing required modelling fields in analysis-ready data: 0
- Analysis-ready dataset exceeds the PRD minimum scale target of 150,000 rows.

## Output files
- `data/processed/flowcast_cleaned_observed.csv`
- `data/processed/flowcast_analysis_ready.csv`
- `reports/data_quality_summary.csv`
- `reports/data_quality_stage_log.csv`
- `reports/data_quality.md`