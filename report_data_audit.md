# Experiment Audit — AI-Powered Fake News Detection Using Text Classification

**Audit date:** July 26, 2026
**Auditor scope:** Static inspection of uploaded project artifacts only.

## 0. Important scope note

Only four files were actually uploaded for this task:

- `README.md`
- `requirements.txt`
- `model_results.csv`
- `fake_news_detection.ipynb`

The raw data files (`Fake.csv`, `True.csv`, `cleaned_news.csv`), the standalone
`outputs/figures/*.png` files, and the `outputs/models/*.pkl` files described in
the task brief were **not** provided as separate files. However, the notebook
was executed with outputs saved in place, and 18 chart images were found
embedded as executed cell outputs inside `fake_news_detection.ipynb`. These
embedded images are genuine, machine-generated artifacts (not re-created or
fabricated), and they were extracted and used directly in the report in place
of the missing standalone `outputs/figures/` files. Where a number was only
visible inside an image (not printed as text), it was recovered by OCR and,
where possible, cross-checked analytically (see §7, §9). No image, table, or
number in the final report was invented; anything that could not be verified
this way is flagged in §16.

## 1. Project files discovered

| File | Status |
|---|---|
| `fake_news_detection.ipynb` | Present, 92 cells, executed with outputs retained |
| `model_results.csv` | Present, 4 rows (KNN, Logistic Regression, Random Forest, MLP Neural Network) |
| `README.md` | Present |
| `requirements.txt` | Present, pinned library versions |
| `data/Fake.csv`, `data/True.csv`, `data/cleaned_news.csv` | **Not provided** — existence/shape only known via notebook print statements |
| `outputs/figures/*.png` (14 named files) | **Not provided as standalone files** — 18 equivalent images recovered from embedded notebook cell outputs (see §11) |
| `outputs/models/*.pkl` (6 files) | **Not provided** — only the code that creates them is verifiable |

## 2. Dataset statistics verified (from notebook print output)

- `Fake.csv` shape: **(23,481, 4)** — matches expected ISOT count.
- `True.csv` shape: **(21,417, 4)** — matches expected ISOT count.
- Original columns confirmed: `title`, `text`, `subject`, `date`.
- Combined dataset after concatenation and manual labeling (`0=Fake`, `1=Real`): **(44,898, 5)**.
- Missing/empty values: `title` 0 empty, `text` 631 empty, `subject` 0 empty, `date` 0 empty.
- Exact duplicate rows: **209**. Duplicate titles: **6,169**. Duplicate article texts: **6,252** — all three match the brief's expected values exactly.
- Class balance on the raw combined set: Fake 23,481 (52.30%), Real 21,417 (47.70%).

## 3. Duplicate removal and final dataset size — **discrepancy found and resolved**

The notebook performs deduplication and cleaning in two separate stages, and the
brief's single expected figure of "38,641 articles" actually corresponds to the
**second** stage, not the first:

1. **Stage A — duplicate-text removal** (`df.drop_duplicates(subset=["text"])`): dataset goes from (44,898, 7) → **(38,646, 7)**.
2. **Stage B — removal of rows left empty after text preprocessing**: the cleaned dataset used for modeling is **(38,641, 8)** (Fake 17,450 / Real 21,191).

The difference between stage A (38,646) and stage B (38,641) is 5 rows. Notably,
cell 22 prints "Empty articles after preprocessing: 0" immediately before this
row count drops from 38,646 to 38,641, which is internally inconsistent — the
printed empty-count does not fully explain the row reduction. This is most
likely explained by out-of-order re-execution of cells during notebook
development (cell 26/27 redefine and re-run preprocessing after cell 22 already
ran once) rather than a real second empty-content filter. **This is flagged as
an unresolved minor inconsistency; it does not affect downstream results**
because the authoritative, final input to TF-IDF and the train/test split is
confirmed independently: training (30,912) + testing (7,729) = **38,641**,
matching stage B exactly.

The figure actually used throughout the rest of the pipeline, and reported in
this report, is **38,641 articles** (Fake 17,450 / Real 21,191), which matches
the brief's expected value.

## 4. Preprocessing pipeline verified — **two different pipelines exist; only the second is final**

The notebook defines `preprocess_text()` **twice**:

- **Version 1** (cell 19, used once in cell 21): lowercases, strips HTML tags, strips URLs, removes all non-letter characters, whitespace-tokenizes, and removes stopwords **plus** a custom stopword `"reuters"` **and** removes tokens with length ≤ 1.
- **Version 2** (cell 26, re-run in cell 27, and this is what produces the `clean_text` column that is saved to `cleaned_news.csv` and used for TF-IDF/training): same lowercase/HTML/URL/character-stripping steps, but uses the **plain NLTK English stopword list only** (no `"reuters"` addition) and does **not** filter out single-character tokens.

This is confirmed by the actual word-frequency output (cell 32): the word
**"reuters"** appears as the 5th most frequent term in the real-news class
(28,773 occurrences), and the single-character token **"u"** appears as the
3rd most frequent term in real news (48,673 occurrences). Neither could appear
if Version 1 were the final pipeline. **Conclusion: the custom "reuters"
stopword and the single-character-token filter were considered/prototyped but
were NOT part of the final pipeline that actually produced the modeling data.**
The report describes only the final (Version 2) pipeline as implemented, and
notes the abandoned Version 1 filter only as a documented but discarded step.

Confirmed preprocessing steps in the final pipeline:
1. Combine `title` + `text` into `content`.
2. Lowercase.
3. Remove HTML tags via regex `<.*?>`.
4. Remove URLs via regex `http\S+|www\S+`.
5. Remove punctuation/numbers/special characters via regex `[^a-z\s]`.
6. Manual whitespace tokenization via `str.split()`.
7. Remove standard NLTK English stopwords (198 stopwords confirmed by `len(stop_words)` print).
8. Rejoin tokens into a cleaned string.

No stemming or lemmatization is present anywhere in the notebook. No dedicated
emoji-handling stage exists; because the character-filtering regex `[^a-z\s]`
strips anything that is not a lowercase English letter or whitespace, emojis
and other non-ASCII symbols are removed only as a side effect of that general
regex, not by a purpose-built emoji processor.

## 5. Feature extraction configuration verified

- Manual Bag-of-Words demonstration confirmed (cell 43–44) on a 3-document toy example, followed by an equivalent `CountVectorizer` demonstration — used only for conceptual illustration, not for the final trained models.
- Final `TfidfVectorizer` configuration (cell 45), confirmed by executed output:
  - `max_features=10000`
  - `ngram_range=(1,2)`
  - `min_df=2`
  - `max_df=0.95`
- Printed shapes confirm feature count: "Number of features: 10000".
- No article-length, word-count, or other EDA-derived numeric features were concatenated into the TF-IDF matrix; the classifiers use TF-IDF text features only.

## 6. Train/test configuration verified

- `train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)` (cell 42).
- Printed output: Training samples **30,912**; Testing samples **7,729** (80.0% / 20.0% split of 38,641).
- Stratification confirmed by near-identical class proportions in train (54.84%/45.16%) and test (54.85%/45.15%).
- TF-IDF is fit only on `X_train` and only *applied* (`.transform`) to `X_test` (cell 45) — confirmed leakage-safe ordering: split → fit TF-IDF on train → transform train → transform test.
- Confirmed shapes: Training TF-IDF matrix **(30,912, 10,000)**; Testing TF-IDF matrix **(7,729, 10,000)** — exactly matches the brief's expected shapes.

## 7. Model hyperparameters verified

| Model | Verified hyperparameters (from executed code cells) |
|---|---|
| KNN | `n_neighbors=5`, `metric="cosine"` |
| Logistic Regression | `max_iter=1000`, `random_state=42` |
| Random Forest | `n_estimators=100`, `random_state=42`, `n_jobs=-1` |
| MLP | `hidden_layer_sizes=(100,)`, `activation="relu"`, `solver="adam"`, `max_iter=30`, `early_stopping=True`, `validation_fraction=0.1`, `n_iter_no_change=3`, `random_state=42` |

MLP training log (cell 71 output) confirms **early stopping actually triggered
at epoch 16** (of a configured maximum of 30), with validation score plateauing
around 0.988.

## 8. Model metrics verified

`outputs/model_results.csv` (uploaded separately) and the notebook's in-line
printed metrics agree exactly:

| Model | Accuracy | Precision | Recall | F1 | Train time (s) | Predict time (s) |
|---|---|---|---|---|---|---|
| KNN | 0.8865312459567861 | 0.8624407072013799 | 0.9436187780136824 | 0.901205362171905 | 0.59 | 17.66 |
| Logistic Regression | 0.9824039332384525 | 0.9760965421211418 | 0.9922151450813871 | 0.984089845577913 | 2.49 | 0.17 |
| Random Forest | 0.9838271445206366 | 0.9770408163265306 | 0.993866477942911 | 0.9853818266869372 | 32.76 | 0.90 |
| MLP Neural Network | 0.9882261612110235 | 0.9854868913857678 | 0.9931587638594008 | 0.9893079544119375 | 82.73 | 0.27 |

All four rows match the CSV to full floating-point precision. These are the
authoritative, verified values used throughout the report.

## 9. Confusion matrices verified

Test set support (from `classification_report`, cell 54/59): Fake (label 0) = 3,490; Real (label 1) = 4,239; total = 7,729.

- **KNN** and **Logistic Regression** cell matrices were partially legible via OCR of the embedded confusion-matrix images (KNN: 239, 4000 visible) and were fully cross-checked analytically (below).
- **Random Forest** and **MLP** cell values were not fully legible by OCR, so they were derived analytically: given the exact verified precision, recall, and known integer class supports (3,490 / 4,239), each matrix has a unique integer solution, and this solution independently reproduces the reported accuracy and F1 to full precision — providing strong internal verification without inventing numbers.

| Model | Predicted Fake / Actual Fake (TN) | Predicted Real / Actual Fake (FP) | Predicted Fake / Actual Real (FN) | Predicted Real / Actual Real (TP) |
|---|---|---|---|---|
| KNN | 2,852 | 638 | 239 | 4,000 |
| Logistic Regression | 3,387 | 103 | 33 | 4,206 |
| Random Forest | 3,391 | 99 | 26 | 4,213 |
| MLP Neural Network | 3,428 | 62 | 29 | 4,210 |

(Each row was checked to reproduce the exact accuracy value in §8 before being accepted.)

## 10. ROC/AUC values verified

`roc_auc_score` is computed and plotted (cell 81), but the AUC values were
printed only inside the legend of the plotted figure, not as separate text
output. OCR of the embedded ROC image recovered:

- KNN: AUC ≈ **0.950**
- Logistic Regression: AUC ≈ **0.998**
- Random Forest: AUC ≈ **0.999**
- MLP Neural Network: AUC ≈ **0.999**

These are reported as approximate (3 decimal places, as displayed) since they
were read from a rendered chart rather than a machine-readable value.

## 11. Figures available (recovered from embedded notebook outputs)

| Figure (per brief's naming) | Source cell | Status |
|---|---|---|
| class_distribution.png | Cell 11 | Recovered |
| article_length_distribution.png | Cell 24 (post-99th-percentile trim, matches `outputs/figures` save code) | Recovered |
| frequent_words_fake.png | Cell 34 | Recovered |
| frequent_words_real.png | Cell 35 | Recovered |
| wordcloud_fake.png | Cell 36 | Recovered |
| wordcloud_real.png | Cell 37 | Recovered |
| bigrams_fake.png | Cell 39 (chart 1) | Recovered |
| bigrams_real.png | Cell 39 (chart 2) | Recovered |
| knn_confusion_matrix.png | Cell 55 | Recovered |
| logistic_confusion_matrix.png | Cell 60 | Recovered |
| random_forest_confusion_matrix.png | Cell 66 | Recovered |
| mlp_confusion_matrix.png | Cell 74 | Recovered |
| feature_importance.png | Cell 69 | Recovered |
| model_comparison.png | Cell 78 | Recovered |
| roc_curves.png | Cell 81 | Recovered |
| (extra) article_length_distribution (pre-final-cleaning, unused) | Cell 13 | Recovered, not used (superseded by Cell 24 version) |
| (extra) article length boxplot by class | Cell 40 | Recovered, used as supplementary figure |
| (extra) training/prediction time comparison bar chart | Cell 79 | Recovered, used as supplementary figure |

## 12. Figures missing

None of the 14 figures named in the task brief are missing — all were
recoverable from the notebook's embedded outputs. No placeholder images were
required for the final report.

## 13. Prediction/demo outputs available

A single real sample prediction is available verbatim from notebook execution
(cells 84 and 88):

- Input: *"The government announced a new economic policy on Monday. Officials stated that further details would be released following discussions with lawmakers."*
- MLP output: Prediction = **FAKE NEWS**, Fake probability = **81.11%**, Real probability = **18.89%**.
- Cross-model comparison on the same input (cell 84): KNN → REAL, Logistic Regression → REAL, Random Forest → REAL, MLP → FAKE.

This is a genuine, notable disagreement across models on a single ambiguous
short sample and is used in the report to illustrate that the "confidence
score" is a model-internal quantity, not a factual-truth verification, and
that models can disagree even when their aggregate held-out metrics are close.
No screenshot exists; the report presents this as a table instead, per the
brief's instruction not to fabricate a screenshot.

## 14. Software/libraries verified (from `requirements.txt`)

scikit-learn 1.9.0, pandas 3.0.5, numpy 2.4.6, nltk 3.10.0, matplotlib 3.11.1,
seaborn 0.13.2, wordcloud 1.9.6, Jupyter notebook 7.6.1. No GPU/deep-learning
framework (e.g., TensorFlow, PyTorch) is present in `requirements.txt`,
consistent with the notebook's exclusive use of `scikit-learn` classifiers,
including for the MLP.

## 15. Inconsistencies between notebook, README, CSV outputs, and figures

1. **Row-count inconsistency** described in §3 (38,646 vs. 38,641) — resolved by using the downstream-confirmed 38,641 figure, with the discrepancy disclosed rather than silently smoothed over.
2. **Duplicate preprocessing definitions** described in §4 — resolved by reporting only the final (Version 2) pipeline as implemented, and explicitly noting the discarded custom-stopword/single-character filter.
3. Cells 5–6 and cells 8–9 are duplicated in the notebook (identical code re-run back to back) — cosmetic notebook redundancy, not a data-integrity issue, not discussed further in the report.
4. README.md's stated final dataset size ("approximately 38,000 articles") is consistent with, but less precise than, the notebook's verified 38,641.
5. Logistic Regression precision differs at the 6th decimal place between the CSV (`0.9760965421211418`) and the notebook's `results_df` printed table (`0.976097`) purely due to display rounding — not a real discrepancy; the CSV's full-precision value is used in the report.

## 16. Values that could not be verified

- Exact pixel-level confusion-matrix cell counts for Random Forest and MLP (analytically derived instead, see §9 — internally self-consistent, but not a direct OCR read).
- Exact AUC to more than 3 decimal places (only 3-decimal values are shown in the plotted legend).
- Any information about the author (student name, roll number, department, college, internship organization, academic year) — not present anywhere in the uploaded files. These fields are left as explicit placeholders in the final report, per instruction, and are not invented.
- Hardware/OS/compute environment used to run the notebook (CPU model, RAM, OS) — not printed anywhere in the notebook.
- Contents of `data/Fake.csv`, `data/True.csv`, `data/cleaned_news.csv`, and the six `.pkl` model files — not directly inspectable; only the code that reads/writes them, and the printed shapes/metrics that resulted, could be verified.

## 17. Citation/research status

No literature review, references, or citations exist in the uploaded project
materials. All literature will be sourced fresh via web search under the
Academic Research Writer skill and independently verified before use; none of
it may be fabricated or reused from memory without verification.

## Summary of implemented vs. explicitly NOT implemented

**Implemented (verified):** ISOT dataset loading and labeling, exact-duplicate
and duplicate-text analysis, duplicate-text removal, manual regex-based text
cleaning, manual whitespace tokenization, NLTK stopword removal, EDA (class
distribution, article length, frequent words, word clouds, bigrams,
length-vs-class boxplot), manual Bag-of-Words demo, TF-IDF feature extraction
(leakage-safe: fit on train only), 80/20 stratified train/test split, four
classifiers (KNN, Logistic Regression, Random Forest, MLP), full metric suite
(accuracy/precision/recall/F1), confusion matrices, ROC/AUC, Random Forest
feature importance, a single-input prediction function, and model persistence
via `joblib`.

**Explicitly NOT implemented (must not be described as implemented):** Naive
Bayes, lemmatization/stemming, a dedicated emoji-processing stage, a custom
"reuters" stopword or single-character-token filter in the final pipeline,
Word2Vec, GloVe, BERT/transformers, external fact-checking, evidence
retrieval, or NewsAPI integration.

## Final completion summary

- **Report files created:** `fake_news_detection_report.docx`, `fake_news_detection_report.pdf` (report/), `fake_news_detection_presentation.pptx` (presentation/), `report_data_audit.md` (this file).
- **Report length:** 34 pages (cover through references), including 18 embedded figures (17 recovered from the notebook's own executed outputs plus 1 newly drawn workflow diagram) and 10 tables.
- **References:** 17 verified sources, each located via live web search and cross-checked against at least two independent listings; 7 analyzed in detail in the Literature Review Comparison table (Table IX).
- **Tables:** 10 (Tables I-X, per the brief's required set; some optional sub-tables were folded into Table V rather than duplicated).
- **Figures:** 1 workflow diagram (newly created, verified against the actual pipeline) + 17 genuine, recovered chart images (class distribution, article-length distribution and box plot, frequent words x2, bigrams x2, word clouds x2, 4 confusion matrices, feature importance, model comparison, time comparison, ROC curves).
- **Verified best-performing model:** MLP Neural Network (98.82% accuracy, 98.93% F1, AUC ~0.999), narrowly ahead of Random Forest and Logistic Regression; KNN performed and scaled substantially worse.
- **PDF generation status:** Successful; visually spot-checked via rendered page images and `pdftotext` structural review (heading order, table content, reference numbering all confirmed consistent).
- **Unresolved placeholders:** Cover-page student name, roll number, department, college, internship organization, and academic year (no such information exists in the uploaded files — left as explicit placeholders per instruction, not fabricated).
- **Unresolved verification issues:** (1) the 38,646-vs-38,641 row-count step described in §3, disclosed rather than silently reconciled; (2) exact Random Forest/MLP confusion-matrix cell counts and ROC-AUC values were derived analytically / read via OCR rather than from a direct machine-readable text output, as described in §9-§10; (3) hardware/OS details for the original notebook run are not recorded anywhere and are not reported.
- **Citation integrity check:** an in-text citation renumbering bug (introduced when two placeholder reference slots were removed) was found and corrected before delivery; final in-text bracket numbers [1]-[17] now match the References section exactly.
