# Expanded automotive experiments

Run from the experiment directory using the automotive8 environment. Keep the same cache of 49 Google Patents preview files as in automotive8. The scripts use CPU quantization and 128 tokens. Local runs used six threads and OPENBLAS_NUM_THREADS=2. The additional source is the first Parquet shard of labofsahil/patents-publications-dataset, revision 4b67cee3bc34ec78f7d2173c227b6c827d038f20. The fetcher uses HTTP range requests and a sparse file to retrieve only the needed columns. Keep extra/ and all output directories outside version control.

    python fetch_extra.py
    python next8.py --cache /tmp/inputs --output next8 --threads 6

The first round adds row groups 0–11. Families with old priority dates or present in the earlier preview are training only. The same family, publication and abstract similarity grouping and eight IPC-derived categories as automotive8 apply. The new cohort is stratified into training, validation and test. Optimization ranks candidates by the lower of accuracy and macro F1 on validation, with macro F1 and accuracy breaking ties. All 24 model trials and 66 mixture settings appear in results/next8.json. Only the selected mixture was scored on the holdout. Labels indicate primary IPC routing within scope. They do not establish exact subclass accuracy or performance on all automotive inventions.
