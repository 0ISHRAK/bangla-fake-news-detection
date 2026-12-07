# Data audit and fix plan

Date: 2026-12-05. Every number below comes from the scripts in `analysis/`, and their full outputs are in `analysis/results/`. Run them with:
`python -I analysis/audit_2_shortcuts.py data/processed` (needs pandas, scikit-learn and pillow).

## 1. Summary

The current results (TF-IDF+LR 0.95, BanglaBERT 0.98, Evidence-NLI 0.99, "cross-source" 0.98 macro-F1) do **not** show that the models detect false news. They show that the models can tell **which kind of website wrote the text**. All fake items are fact-check articles (Rumor Scanner, Dismislab), and all real items are ordinary news reports (Prothom Alo, Daily Star Bangla, Dhaka Post, BBC Bangla). The two groups differ in writing style, topic, date range and image shape, and each of these differences alone is enough to separate the classes.

## 2. Evidence

### 2.1 Text style gives the label away (`audit_2`)
Macro-F1 of TF-IDF + Logistic Regression on the test set, using only one part of each item:

| Input used | Macro-F1 |
|---|---|
| Headline only | 0.927 |
| Body text only | 0.950 |
| Evidence only | **0.980** |
| First 3 words of evidence | **0.953** |
| Last word of headline | 0.818 |
| 8 style numbers (lengths, punctuation, digit counts; no words at all) | 0.687 |
| A one-line rule: claim contains ভিডিও/ফেসবুক/ছবি/দাবি → fake | 0.856 |
| A one-line rule: evidence contains জানা যায়/অনুসন্ধান/প্রচারিত/প্রকৃতপক্ষে → fake | 0.903 |

A 6-way classifier that predicts the **source website** from the claim text gets 71% accuracy (chance is about 17%).

### 2.2 Cue words (`audit_1`, % of rows containing the word, Fake vs Real)
- Claim text: ভিডিও 51.4 vs 1.5, ফেসবুক 26.8 vs 1.9, ফ্যাক্টচেক 14.3 vs 0.0
- Evidence: অনুসন্ধানে 79.9 vs 0.1, দাবি 66.0 vs 7.0, প্রচারিত 61.3 vs 0.2, ভুয়া 8.6 vs 0.0
- The strongest "real" words are weekdays, ২০২৬, তিনি and জানিয়েছেন. These are features of news-report writing and of the publication date, not of truth.

### 2.3 Why this happens (`src/build_dataset.py`)
- `clean_headline` and `clean_claim_text` remove verdict and framing words **only from fake items**. This leaves fake headlines as broken fragments (for example "মতিঝিলে আ.লীগের সংঘাত ভিন্ন ঘটনার"), while real headlines stay complete. Cleaning only one class creates a new artifact.
- The fake headline is the fact-checker's **correction** title, not the false claim that circulated. Example: "পাকিস্তানে … পতাকা পোড়ানোর ভিডিও ইরানের".
- Fake "evidence" is the fact-checker's debunk paragraph ("জানা যায়, প্রচারিত ভিডিওটি … নয়। প্রকৃতপক্ষে …"). Real "evidence" is just the next paragraphs of the same news article. So the Evidence-NLI model never has to compare claim and evidence; it only has to recognise debunk wording.
- Dates: real news covers only **26–28 Nov 2026** (Prothom Alo; the other portals have no dates), while fakes cover **Jun–Nov 2026**.

### 2.4 The cross-source test was the easiest possible split (`audit_2`, `audit_3`)
Leave-sources-out with TF-IDF claim text (train on the other sources, test on the held-out pair):

| Held-out fake source + real source | Macro-F1 |
|---|---|
| Dismislab + Dhaka Post (the notebook's choice) | 0.963 |
| Dismislab + Prothom Alo | 0.794 |
| Dismislab + Daily Star | 0.941 |
| **Rumor Scanner + Dhaka Post** | **0.190** |
| Rumor Scanner + Prothom Alo | 0.272 |
| Rumor Scanner + Daily Star | 0.221 |

When Rumor Scanner is unseen, **817 of its 822 fake items are predicted "real"**. A model trained on Dismislab's style does not recognise Rumor Scanner's style. It learned the source, not whether the news is false.

### 2.5 Images (`audit_2`)
- Fake and real images have different shapes. Median width × height is 1024×827 for fake and 1200×675 (16:9) for real. A Random Forest using **only width and height** separates fake from real with **F1 = 0.970**, so any multimodal classifier would get this shortcut for free.
- There are 20 duplicate image files, and 12 of them appear in more than one split.
- The out-of-context (OOC) task uses random donor images, so most mismatches are obvious (for example a weather story paired with a court photo). This explains why SigLIP-2 reaches only 0.72, and the task is still easier than real OOC misinformation.

### 2.6 What masking cannot fix (`audit_3`)
Masking cue words in both classes (numbers, weekdays, months, ভিডিও, ছবি, ফেসবুক, দাবি, …) only lowers TF-IDF F1 from 0.953 to 0.947. The signal is the overall **genre** (fact-check narration vs news reporting), not a handful of words, so the fix has to happen in the **data**, not by deleting words.

### 2.7 What is fine
- Labels are balanced (1000/1000), and train/val/test are stratified (700/700, 151/149, 149/151).
- No text near-duplicates cross splits: 1 test claim has cosine > 0.8 with a train claim, and 0 have > 0.9. 10 evidence texts have cosine > 0.8.
- There are no broken images.

## 3. Fix plan for problem 2 (shortcuts)

| # | Fix | What changes | Needs |
|---|---|---|---|
| F1 | **Same genre for both classes.** Fake = the claim as it circulated: the quoted social-media text inside the fact-check, available for 648 of the 1,080 raw fakes (60%). Real = the news headline and lead. Apply exactly the same cleaning function to both classes. | `build_dataset.py` | nothing |
| F2 | **Time and topic matching.** Collect real news from the same window as the fakes (Jun–Nov 2026), and sample real items whose topics match the fakes (politics, religion, disasters, health, celebrities). | `scrape_real.py` rerun | your OK to scrape |
| F3 | **Fair evidence.** Retrieve evidence for **both** classes from one neutral pool of news articles (BM25 or embeddings). Keep the current debunk-paragraph evidence only as an "oracle evidence" upper bound, and mask fact-check discourse markers in it. | new retrieval step | F2 pool |
| F4 | **Images.** Resize and centre-crop every image to the same size, strip metadata, and remove the 20 duplicates. For OOC, add **hard negatives** (a donor image from a topically similar article) alongside the random ones, and report both. | `build_dataset.py` | nothing |
| F5 | **Honest evaluation.** (a) Leave-one-fact-checker-out: train on Rumor Scanner and test on Dismislab, and the reverse, each with a held-out real portal. (b) Report the shortcut baselines from §2.1 as floors that every model must beat. (c) Use 5 seeds and report mean ± std. (d) Run McNemar tests between models. | notebook | nothing |
| F6 | **Cross-dataset test.** Use the public BanFakeNews dataset (Hossain et al., LREC 2020) as an external test set, in both directions. | download | your OK |

**A finding, not just a bug.** "Near-perfect Bangla fake news scores come from source and genre shortcuts; here is how to measure and remove them" is a stronger and more publishable result than another 99% accuracy table. The current numbers stay in the paper as the "naive protocol" row.

## 4. Fix plan for problem 3 (the proposal and the code don't match)

Combine them into one study. The proposal's research questions stay, and the built system becomes the testbed:

- **RQ1 (models):** Do pretrained language models beat classic ML and DL for Bangla fake news? Compare LR, SVM, Naive Bayes, Random Forest (TF-IDF word and character n-grams), BiLSTM, CNN (FastText), BanglaBERT, mBERT and XLM-R under **both** the naive and the debiased protocol.
- **RQ2 (extra information):** Do handcrafted features (headline length, ! and ?, sensational words), evidence (retrieved vs oracle) and images (SigLIP-2 OOC) help, and by how much once the shortcuts are removed?
- **RQ3 (generalisation):** Do the models still work on an unseen fact-checker, unseen portals and an unseen dataset (BanFakeNews 2020)?
- **RQ4 (explainability):** What do the models rely on? Use LIME/SHAP, before and after debiasing, to show the shift from source cues (ভিডিও, ফেসবুক, weekdays) to content cues.

This covers everything the proposal promised (model comparison, extra features, cross-dataset testing, LIME/SHAP) and keeps everything already built (multi-source dataset, evidence-aware model, image-text model, GUI as a demo).

## 5. Compute
- Local GTX 1650 (4 GB): enough for all classic ML, BiLSTM/CNN and the audits. BanglaBERT, mBERT and XLM-R base may fit with fp16, batch 8 and max length 256, but slowly.
- Google Colab T4/L4: needed for 5-seed transformer runs and SigLIP-2 fine-tuning.
