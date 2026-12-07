# BanFakeNews: Bangla Fake News and Out-of-Context Detection

A 2,000-sample, multi-source Bangla fake news dataset. Each sample has a claim, evidence text and an image. The project includes a Google Colab training pipeline for three tasks: claim-only classification, evidence-aware fact verification, and out-of-context (OOC) image–text relevance. It also includes a live fact-checking demo.

> **Name note:** "BanFakeNews" is already the name of a published dataset (Hossain et al., LREC 2020). This dataset will be renamed before the paper is published.

> **Data audit warning:** the current train/test results (0.95–0.99 macro-F1) are inflated by source and genre shortcuts. See [Publish_Paper/notes/data_audit_and_fix_plan.md](Publish_Paper/notes/data_audit_and_fix_plan.md) before you use or cite these numbers.

## Project structure

- `src/`: data collection and dataset building
  - `scrape_fake.py`: collects claims, evidence and images from the fact-checking sites Rumor Scanner and Dismislab.
  - `scrape_real.py`: collects real news and images from Prothom Alo, The Daily Star Bangla, Dhaka Post and BBC Bangla.
  - `build_dataset.py`: cleans the text, removes duplicates, makes a stratified train/val/test split, and builds the `ooc_*` and `clean_ooc_*` image–text pairs.
  - `build_colab_notebook.py`: generates the Colab notebook.
  - `utils.py`: shared helpers (Bangla text normalisation and similar).
- `data/raw/`: the raw scraped records (`fake_raw.jsonl`, `real_raw.jsonl`).
- `data/processed/`: the final CSV files

  | File | Rows | Content |
  |---|---|---|
  | `dataset.csv` | 2,000 | all samples (1,000 fake, 1,000 real) |
  | `train.csv` / `val.csv` / `test.csv` | 1,400 / 300 / 300 | stratified split |
  | `ooc_train.csv` / `ooc_val.csv` / `ooc_test.csv` | 2,800 / 600 / 600 | matched and mismatched image–text pairs (all items) |
  | `clean_ooc_train.csv` / `clean_ooc_val.csv` / `clean_ooc_test.csv` | 1,400 / 298 / 302 | matched and mismatched pairs built from real news photos only |

  Columns in the main files: `id, headline, text, evidence, image_path, label (0 = fake, 1 = real), label_name, source, date, url`.
- `data/images/`: 2,000 verified RGB JPEG images, one per sample.
- `notebooks/banfakenews_colab.ipynb`: the full Colab pipeline: EDA, TF-IDF + Logistic Regression, BanglaBERT claim-only, BanglaBERT evidence-NLI, a cross-source test, SigLIP-2 zero-shot and fine-tuned OOC detection, 300-DPI paper figures and a live hybrid fact-checker GUI.
- `notebooks/With outport_banfakenews_colab.ipynb`: the same notebook after a run on a Colab T4, with all outputs.
- `data/raw_BanJachai-26/`, `data/processed_BanJachai-26/`, `data/images_BanJachai-26/`: the second, debiased dataset (BanJachai-26). Built with `src/scrape_BanJachai26.py` and `src/build_dataset_BanJachai26.py`.
- `experiments/`: model training and evaluation scripts, with their results in `Publish_Paper/results/`.
- `analysis/`: data audit scripts, with their outputs in `analysis/results/`.
- `Resorce/`: the research proposal.

## Results of the current notebook run (naive random split)

| Model | Task | Accuracy | Macro-F1 |
|---|---|---|---|
| TF-IDF + Logistic Regression (claim only) | Fake vs real | 0.953 | 0.953 |
| BanglaBERT (claim only) | Fake vs real | 0.983 | 0.983 |
| BanglaBERT NLI (claim + evidence) | Fake vs real | 0.993 | 0.993 |
| BanglaBERT NLI, unseen sources (Dismislab + Dhaka Post) | Fake vs real | 0.976 | 0.975 |
| SigLIP-2 zero-shot | Image–text match (clean OOC) | 0.652 | 0.650 |
| SigLIP-2 fine-tuned | Image–text match (clean OOC) | 0.722 | 0.722 |

These numbers come from a single seed (42). The audit shows they mostly reflect differences between the sources, not true/false detection. A debiased protocol is in progress.

## Running on Google Colab (no Google Drive needed)

1. Make `banfakenews_colab.zip` with `data/processed/`, `data/images/` and `notebooks/`, keeping those paths: `zip -r banfakenews_colab.zip data/processed data/images notebooks/banfakenews_colab.ipynb`.
2. Open [Google Colab](https://colab.research.google.com/) and upload `notebooks/banfakenews_colab.ipynb`.
3. Choose **Runtime → Change runtime type → L4 GPU** (or **T4 GPU**).
4. In the left file panel (📁), upload `banfakenews_colab.zip`, then run the cells in order.

## Running the data audit locally

```bash
pip install pandas scikit-learn pillow
python analysis/audit_1_cue_words.py data/processed
python analysis/audit_2_shortcuts.py data/processed
python analysis/audit_3_cross_source_and_masking.py data/processed
```

## Rebuilding the dataset

```bash
uv sync
python src/scrape_fake.py
python src/scrape_real.py
python src/build_dataset.py              # full rebuild
python src/build_dataset.py --only-clean-ooc   # rebuild only the clean OOC pairs
```

## Data sources and use

The text and images belong to their original publishers and fact-checkers. The dataset is for non-commercial research only. Check each site's terms before you share the data again.
