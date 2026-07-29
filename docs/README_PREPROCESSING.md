# Separate-topic preprocessing

## Purpose

This phase prepares the three scientific corpora used by the 540-configuration topic-modeling experiment:

| Topic | Label | Final rows | Final unique articles |
| --- | --- | ---: | ---: |
| `T10211` | Drug Discovery | 227,758 | 167,125 |
| `T10320` | Neural Networks | 238,200 | 172,536 |
| `T11273` | Graph Neural Networks | 45,340 | 33,933 |

The three topics are processed independently. In particular, the Q99.5 upper word-count cutoff is computed separately for each topic.

## Filtering logic

The implementation intentionally preserves the exact rules used to produce the corpora consumed by topic modeling:

1. select the current topic;
2. keep `topic_distance < 0.1`;
3. keep `year >= 1980`;
4. require a DOI;
5. require a title;
6. require text;
7. keep English text;
8. build `concat_text = title + " " + text`;
9. keep `word_count(concat_text) > 20`;
10. remove rows above the topic-specific Q99.5 word-count threshold.

The observed Q99.5 thresholds are 1,168 words for Drug Discovery, 520 for Neural Networks, and 435 for GNN.

## Inputs

Large inputs are external to Git. Their required paths and schemas are recorded in `configs/preprocessing_input_manifest.csv`. The input root must contain:

```text
rapport_selection_work_ids_with_scores.csv
global_files_filtered/work2date_filtered.parquet
global_files_filtered/work2doi_filtered.parquet
topic_files_filtered/works2text_byTopic/*.parquet
```

The upstream generator of `rapport_selection_work_ids_with_scores.csv` was not included in the supplied archives.

## Outputs

```text
results/preprocessing/
├── by_topic/<topic_slug>/
│   ├── reports/
│   ├── figure_data/
│   ├── figures/png/
│   ├── figures/pdf/
│   ├── intermediate/     # generated; not committed
│   └── final/            # generated; not committed
├── comparison/
│   ├── *.csv
│   └── figures/{png,pdf}/
├── final_dataset_manifest.csv
└── provenance.json
```

The committed results contain 27 per-topic PNG/PDF pairs and eight comparison PNG/PDF pairs, with their corresponding CSV data.

## Environment

The recorded environment is Python 3.10.20 with:

```text
pandas 2.3.3
pyarrow 24.0.0
matplotlib 3.8.4
numpy 1.26.4
langdetect 1.0.9
```

Install with:

```bash
python3 -m pip install -r requirements_preprocessing.txt
```

## Local execution

```bash
cp configs/preprocessing.env.example configs/preprocessing.env
```

Edit only the paths in `configs/preprocessing.env`, then run:

```bash
bash scripts/preprocessing/run_preprocessing.sh all
```

To regenerate figures only from the committed figure data:

```bash
bash scripts/preprocessing/run_preprocessing.sh figures
```

## Compact validation

```bash
python3 scripts/preprocessing/validate_preprocessing_outputs.py
```

This validation checks the official counts and expected result inventory without reading the large final article datasets.
