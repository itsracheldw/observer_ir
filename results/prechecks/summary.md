# Pre-run checks (counts only)

| Check | Status | Key numbers |
|---|---|---|
| same_copy_counts | PROBLEMS | n_visits: 226; transcript_files: 104; transcript_unparseable_timestamps: 1; expected_n_visits: 104 |
| check_labels | ok | n_rows: 215; n_visit_columns: 104 |
| label_profile | ok | relevant_min: 1; relevant_max: 72; relevant_median: 17.0; unsure_total: 230 |
| label_repeat_agreement | not run | not_run: label file not found: <workspace path>/capstone/observer_ir/data/labels/query_visit_labels_repeat.csv |
| input_size_check | not run | not_run: <workspace path>/capstone/observer_ir/data/labels/llm_label_usage.json not found (written by the labeling notebook) |
| redteam_count | ok | n: 71; n_with_compare_to: 33 |
| data_profile | ok | n_visits: 226; n_patients: 223; words_per_visit_mean: 6157.1769911504425; words_per_visit_min: 10; words_per_visit_max: 28296; pct_visits_with_diagnoses: 39.823008849557525; pct_visits_with_procedures: 31.41592920353982; pct_visits_with_medications: 25.663716814159294 |
| token_check | ok | passages_total: 12285; windows_split: 4823; long_lines_split: 10; median_per_visit: 1.0; longest_query_tokens: 32; token_limit: 512 |
| column_check | ok | undescribed_survey_columns: 0; survey_codes_missing_from_dictionary: 0; missing_concepts: 0 |
| column_overlap | ok |  |
| evidence_source | ok | pct_relevant_text_only: 11.239495798319327 |
