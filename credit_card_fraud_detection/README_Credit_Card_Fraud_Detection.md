# Credit Card Fraud Detection — Machine Learning & Anomaly Detection Study

## Project title

**Credit Card Fraud Detection: Comparative Machine Learning, Imbalanced Learning, and Unsupervised Anomaly Detection**

## Problem statement

Credit-card fraud is a rare-event classification problem. The Kaggle dataset contains **284,807 transactions**, of which **492 are fraudulent** (approximately **0.172% fraud**) and 284,315 are legitimate. Predicting every transaction as legitimate would yield about 99.83% accuracy while catching no fraud.

The project studies different ways to identify fraudulent transactions:

- Supervised binary classification with traditional ML, ensembles, and neural networks.
- Data balancing using random undersampling, random oversampling, SMOTE, and ADASYN.
- Feature selection using correlation, ANOVA, and model-based importance.
- Unsupervised/semi-supervised anomaly detection using density, reconstruction error, isolation, neighborhood, and boundary methods.
- Model evaluation using fraud-class precision, recall, F1, ROC-AUC, confusion matrices, and threshold experiments.

**Dataset:** [Kaggle — Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)

## Dataset fields

- `Time`: seconds elapsed since the first transaction in the dataset.
- `V1`–`V28`: anonymized numerical features resulting from PCA transformation.
- `Amount`: transaction amount.
- `Class`: target; `0` = legitimate, `1` = fraud.

The original features are anonymized, so domain-specific feature interpretation is limited.

---

## Project notebook catalog and architecture

Each notebook is an independent experiment with its own preprocessing, split, and evaluation choices. These results are **not automatically comparable as one benchmark**.

### 1. `IMBALANCED.ipynb` — Baseline imbalance and sampling comparison

**Architecture:** 

Load data → scale Time/Amount → preserve original train/test portions → explore class imbalance/correlation → undersampling → anomaly/outlier exploration and t-SNE → classifiers on sampled data → SMOTE/oversampling experiment → compare classifiers and neural networks.

**Algorithms:** 

Logistic Regression, KNN, SVC, Decision Tree; neural network experiments; SMOTE; Random Undersampling; outlier filtering; t-SNE.

**Saved result highlights:**

- Original dataset: 284,807 transactions; 99.83% legitimate / 0.17% fraud.
- Original-distribution SMOTE-trained model output: accuracy 0.97010, precision 0.06599, recall 0.91110, F1 0.12191; reported PR average 0.74.
- A small sampled test comparison shows Logistic Regression, KNN, and SVC around 0.95–0.96 F1, but this small balanced test does not reflect original prevalence.
- Keras SMOTE confusion matrix saved as `[[56851, 12], [28, 70]]`: fraud precision ≈ 85.37%, recall ≈ 71.43%, F1 ≈ 77.78%.

**Advantages:** 

Clearly demonstrates why sampling and minority recall matter; contrasts balanced miniature evaluation with full-distribution testing.

**Limitations:** 

Resampling experiments and test populations differ; oversampling before split or balanced test subsets can inflate estimates; outlier removal risks removing genuine fraud.

### 2. `ANOVA.ipynb` — Statistical feature selection and model comparison

**Architecture:**

Dataset exploration → correlation ranking and ANOVA F-test → build feature subsets → rebalance subsets → train/test and cross-validation → compare models using classification report and ROC-AUC.

**Algorithms:** 

Logistic Regression, SVC, Decision Tree, Random Forest, KNN; correlation feature selection; ANOVA feature selection; undersampling/oversampling/SMOTE.

**Saved best result:** 

KNN using ANOVA-selected features: CV score **99.41%**, ROC-AUC **98.43%**, fraud F1 **0.98** (classification report rounded). Correlation-based KNN: CV 99.22%, AUC 98.22%, fraud F1 about 0.97.

**Advantages:** 

Compares statistical feature-selection paths and multiple models in a shared experimental notebook.

**Limitations:** 

Very high results are on a resampled/selected-feature evaluation; check feature-selection and resampling timing relative to split before treating as unbiased generalization.

### 3. `F1SCORE.ipynb` — F1-oriented feature selection and classifiers

**Architecture:** 

Inspect/visualize data → correlation and ANOVA feature selection → build two feature subsets → rebalance → train multiple classifiers → compare F1, CV, and ROC-AUC.

**Algorithms:** 

Logistic Regression, SVC, Decision Tree, Random Forest, KNN; correlation and ANOVA selection; balancing techniques including SMOTE.

**Saved best result:** 

KNN + ANOVA: CV score 99.41%, ROC-AUC 98.43%, fraud F1 ≈ **0.98**. KNN + correlation: CV 99.22%, AUC 98.22%, F1 ≈ 0.97.

**Advantages:** 

Directly emphasizes F1 and minority-class precision/recall rather than accuracy alone.

**Limitations:** 

Sampled class ratio and feature-selection strategy affect score; scores should not be compared directly to untouched, natural-prevalence test metrics.

### 4. `CLASSIFICATION_WITH_MULTIPLE_MODELS.ipynb` — Supervised model benchmark

**Architecture:** 

Preprocessing and balancing → multiple model families → evaluate predictions with accuracy, fraud precision/recall/F1, ROC-AUC and confusion matrix → compare model behavior.

**Algorithms visible in the notebook family:** 

Logistic Regression, SVC, Decision Tree, Random Forest, KNN and additional model experiments depending on notebook section; compare feature-selection/balancing alternatives.

**Metrics:** 

This README does not claim one consolidated score for this notebook because the saved outputs contain separate experiments and score contexts. Use the notebook's individual printed classification reports as the authoritative result.

**Advantages:** 

Breadth of supervised model comparison; useful for understanding model trade-offs.

**Limitations:** 

Results are dependent on resampling, split, and threshold; accuracy may conceal fraud misses.

### 5. `TREE_ENSEMBLES.ipynb` — Tree models across class-balancing strategies

**Architecture:** 

Train tree and non-tree baselines → compare original imbalance, undersampling, oversampling, SMOTE, ADASYN → evaluate on original-distribution test → compare train/test metrics and confusion matrices.

**Algorithms:** 

Decision Tree, Random Forest, plus comparison models Logistic Regression, KNN, SVM, Naive Bayes; balancing strategies Random Undersampling, Random Oversampling, SMOTE, ADASYN; ensemble tree methods.

**Saved top result:** 

Random Forest on original imbalanced training data: test accuracy **0.999590**, ROC-AUC **0.902737**, fraud precision **0.943089**, recall **0.805556**, F1 **0.868914**. Random Forest + oversampling F1 0.863636; Random Forest + SMOTE F1 0.850000.

**Advantages:** 

Strong baseline under natural class distribution; direct strategy comparison and train/test overfit signals.

**Limitations:** 

Several resampled strategies show near-perfect training scores but weaker test precision/F1; high accuracy is not sufficient.

### 6. `SMOTE_AND_ADASYN.ipynb` — Resampling strategy and classifier matrix

**Architecture:** 

Baseline data → original, undersampled, oversampled, SMOTE, and ADASYN training variants → fit several classifiers → test on the original imbalanced distribution → compare metrics → GridSearchCV for selected algorithms.

**Algorithms:** 

Logistic Regression, Decision Tree, Random Forest, KNN, SVM/SVC, Naive Bayes; Random Undersampling, Random Oversampling, SMOTE, ADASYN; GridSearchCV.

**Saved top result:** 

Random Forest on imbalanced data: test F1 **0.868914**, precision 0.943089, recall 0.805556, ROC-AUC 0.902737, accuracy 0.999590.

- RF + oversampling F1 0.863636.
- RF + SMOTE F1 0.850000.
- RF + ADASYN F1 0.846975.
- Standalone Logistic Regression resampling F1 ranges from 0.03765 (ADASYN) to 0.12079 (random oversampling).
- GridSearchCV saved F1: Logistic Regression 0.13203; KNN 0.16192; SVC 0.09316; Decision Tree 0.08540.

**Advantages:** 

Extensive and practically useful comparison of resampling/model combinations; metrics include precision and recall.

**Limitations:** 

Resampling must be confined to training folds; very high training metrics can signal overfitting; resampling often improves recall while sharply reducing precision.

### 7. `SMOTE_+_RANDOM_FOREST.ipynb` — Focused Random Forest tuning

**Architecture:**

Preprocessing → SMOTE balancing → Random Forest baseline/tuning → evaluate fraud F1, recall, precision and compare settings.

**Algorithms:** 

Random Forest; SMOTE; parameter tuning and F2-oriented evaluation.

**Saved reported results:** 

SMOTE + Random Forest F2 **0.8412**, recall **84.52%**; tuned Random Forest F2 **0.7985**, recall **77.38%**; Logistic Regression recall **66.67%**, F2 **0.7000**. The notebook's narrative separately states F2≈0.8669, while the printed metric is 0.8412; the printed metric is the more directly reproducible saved result and the discrepancy should be resolved.

**Advantages:** 

Targeted experiment optimizes recall-weighted F2 for fraud discovery; SMOTE + RF gives a strong recall/F2 trade-off.

**Limitations:** 

Synthetic samples may overlap or distort the minority distribution; F2 alone does not reveal false-alert volume; resolve the saved metric discrepancy and ensure test data was not used for tuning.

### 8. `MANY_MODELS.ipynb` — Unsupervised anomaly detector comparison

**Architecture:** 

Transaction similarity exploration → PCA/t-SNE visualization → fit unsupervised detectors → flag anomalies → compare detector labels to known fraud labels for evaluation.

**Algorithms:** 

Cosine Similarity, PCA, t-SNE, Isolation Forest, Local Outlier Factor (LOF), Elliptic Envelope / Robust Covariance, One-Class SVM, Self-Organizing Map (SOM/MiniSom).

**Saved label-based comparison:**

- Isolation Forest: fraud precision/recall/F1 **0.33 / 0.33 / 0.33**, accuracy 0.997679; 661 flagged anomalies.
- LOF: precision/recall/F1 **0.04 / 0.04 / 0.04**, accuracy 0.996668; 949 errors/anomalies.
- Elliptic Envelope: precision/recall/F1 **0.19 / 0.19 / 0.19**, accuracy 0.997188; 801 errors/anomalies.
- One-Class SVM section reports a narrative count/accuracy but no complete saved classification report in that section; do not treat it as a comparable F1.
- SOM and similarity/PCA/t-SNE are exploratory visual or candidate-selection techniques, not standard trained fraud classifiers with comparable metrics.

**Advantages:** 

Demonstrates unsupervised anomaly detection when labels are unavailable; multiple algorithm families and visual exploration.

**Limitations:** 

Some notebook sections use labels to set contamination/nu or to inspect results; same-data evaluation and target leakage in some visual/cosine features make metrics exploratory. Cosine similarity includes the Class label in vectors in the relevant example.

### 9. `UNSUPERVISED_ANOMALY_DETECTION_MODELS.ipynb` — Density, reconstruction, and boundary anomaly models

**Architecture:** 

Prepare/scale data → Gaussian density estimation and threshold search → PCA/Gaussian experiments → train autoencoder on legitimate transactions → reconstruction-error threshold → compare LOF, robust covariance, Isolation Forest, One-Class SVM sweeps.

**Algorithms:** 

Multivariate Gaussian, PCA + Gaussian, Autoencoder, LOF, Robust Covariance / Elliptic Envelope, Isolation Forest, One-Class SVM; threshold and parameter sweeps.

**Saved best F1 values in the notebook:**

- Elliptic Envelope support-fraction sweep: **0.8028** (0.95–0.98 each report 0.8028).
- Multivariate Gaussian full-feature: 0.7140 (precision 0.675, recall 0.758; TP 373, FP 180, TN 74,820, FN 119).
- LOF sweep: 0.6138 (900 neighbors).
- Autoencoder: 0.5253 (threshold 8).
- Isolation Forest sweep: 0.4695 (1,000–1,100 trees).
- One-Class SVM sweep: 0.2695 (`nu=0.020`).
- PCA + Gaussian: 0.0217.

**Advantages:** 

Broad anomaly detection comparison; autoencoder learns legitimate transaction patterns; density and boundary methods offer alternatives to supervised classifiers.

**Limitations:** 

Anomaly score/threshold calibration is sensitive to data mix; supervised threshold tuning can leak labels; PCA reduction can lose fraud signal; these are experimental scores, not a production benchmark.

### 10. `AUTOENCODERS.ipynb` — Reconstruction-error anomaly detection

**Architecture:** 

Transform Amount (log) → preprocess/scale → train dense autoencoder only on legitimate transactions → reconstruct held-out transactions → calculate reconstruction errors → MAD modified-Z-score threshold → confusion matrix and latent-space exploration.

**Algorithm:** 

TensorFlow/Keras Dense Autoencoder, 29 → 16 → 8 bottleneck → 16 → 29 reconstruction, ELU/Adam/MSE (per notebook architecture); MAD modified-Z-score anomaly threshold; t-SNE latent visualization.

**Saved threshold result:** 

TN 83,027, FP 1,288, FN 133, TP 359. Precision **21.80%**, recall **72.97%**, F1 ≈ **0.339**; 1,647 transactions flagged. F1 is computed from saved TP/FP/FN.

**Advantages:** 

Learns normal behavior without needing fraud examples in model training; reconstruction error is interpretable as anomaly score.

**Limitations:** 

False-positive burden is high; threshold is heuristic; legitimate unusual transactions may reconstruct poorly; fraud patterns that resemble normal activity may be missed.

### 11. `LIGHTGBM.ipynb` — Gradient boosting and randomized search

**Architecture:** 

Load/prepare dataset → train LightGBM baseline → define evaluation → RandomizedSearchCV → compare saved baseline and tuned outputs.

**Algorithm:** 

LightGBM Gradient Boosted Decision Trees; baseline and tuned configurations; RandomizedSearchCV.

**Saved results:** 

Baseline test F1 **0.862**, CV F1 **0.821**. Randomized search best score **0.999337** with 2 candidate combinations and 5 folds (the notebook's search score uses accuracy, not fraud F1).

**Advantages:** 

Fast gradient boosting, strong tabular-data performance, efficient tuning.

**Limitations:** 

Accuracy-based search is misleading on a 0.17% fraud class; scaler is fitted before split and test data is used as an evaluation set in tuning, so the reported search score is not an unbiased test estimate.

### 12. `GAUSSIAN_DISTRIBUTION.ipynb` — Gaussian probability density detector

**Architecture:** 

Inspect/plot data → Random Forest importance ranking to select features → fit multivariate Gaussian on legitimate reference transactions → estimate density for CV/test → choose epsilon threshold by CV F1 → evaluate test.

**Algorithms:** 

Multivariate Gaussian anomaly detector; Random Forest feature importance for feature selection; threshold search.

**Saved result:** 

Selected epsilon `1.0527717316e-70`; CV F1 0.829474, precision 0.860262, recall 0.800813. Test F1 **0.767816**, precision **0.878947**, recall **0.681633**.

**Advantages:** 

Simple interpretable density-based anomaly score and adjustable alert threshold.

**Limitations:** 

Feature selection occurs before the later split, introducing possible leakage; covariance estimation can be unstable; data slicing and threshold tuning need careful validation.

### 13. `ISOLATION_FOREST.ipynb` — Isolation Forest and anomaly method comparison

**Architecture:** 

Build/run anomaly detector experiments → compare Isolation Forest and alternative unsupervised models → score anomaly candidates and evaluate with known labels.

**Algorithms:** 

Isolation Forest, K-Means-based anomaly exploration, LOF, One-Class SVM; a custom Isolation Forest implementation/path-length analysis; t-SNE visual exploration.

**Saved fraud F1:** 

Isolation Forest **0.0517**, K-Means **0.0054**, LOF **0.0027**, One-Class SVM **0.0034**.

**Advantages:** 

Explores unsupervised detection and tree isolation logic; useful when fraud labels are sparse.

**Limitations:** 

Low saved fraud F1 indicates poor threshold/contamination calibration in this experiment; anomaly labels are not necessarily fraud labels; unsupervised metrics depend on selected contamination and test composition.

### 14. `MODELS.ipynb` — Broad supervised model benchmark (additional notebook)

**Architecture:** 

Remove Time → standardize Amount → random undersampling → split → fit six classifiers → compare precision/recall/F1/AUC and curves.

**Algorithms:** 

Logistic Regression, SVC, Random Forest, XGBoost, sklearn MLP (100,100 hidden units), TensorFlow/Keras Dense NN (32→16→8→4→1 with dropout).

**Saved results:**

- sklearn MLP: accuracy 0.95946, precision 0.94444, recall 0.94444, F1 **0.94444**, ROC-AUC **0.98660**.
- Keras NN: accuracy 0.95608, precision 0.97980, recall 0.89815, F1 0.93720, AUC 0.97345.
- Logistic Regression F1 0.93204, AUC 0.96991.
- Random Forest F1 0.93204, AUC 0.96607.
- XGBoost F1 0.92381, AUC 0.97276.
- SVC F1 0.91626, AUC 0.97257.

**Advantages:** 

Broad, consistent model comparison with ROC and PR curves.

**Limitations:** 

Undersampling occurs before train/test split and test distribution is resampled; not representative of natural fraud prevalence. Amount scaler is fit on all data before splitting.

---

## Cross-notebook metric summary

| Notebook | Best saved result / metric | Notes |
|---|---:|---|
| `IMBALANCED.ipynb` | SMOTE/Keras confusion-derived F1 ≈ **0.778** | Full-distribution test; precision ≈0.854, recall ≈0.714 |
| `ANOVA.ipynb` | KNN + ANOVA F1 ≈ **0.98** | Resampled/specific evaluation; CV 99.41%, AUC 98.43% |
| `F1SCORE.ipynb` | KNN + ANOVA F1 ≈ **0.98** | Same experiment family as ANOVA |
| `CLASSIFICATION_WITH_MULTIPLE_MODELS.ipynb` | Notebook has separate reports; no single consolidated score stated here | Read its result cells per experiment |
| `TREE_ENSEMBLES.ipynb` | Random Forest on imbalanced data F1 **0.8689** | Precision 0.9431, recall 0.8056, AUC 0.9027 |
| `SMOTE_AND_ADASYN.ipynb` | RF on imbalanced data F1 **0.8689** | RF+oversampling 0.8636; RF+SMOTE 0.8500 |
| `SMOTE_+_RANDOM_FOREST.ipynb` | SMOTE + RF F2 **0.8412** | Recall 84.52%; F2 favors recall |
| `MANY_MODELS.ipynb` | Isolation Forest F1 **0.33** | label-guided/in-sample exploratory comparison |
| `UNSUPERVISED_ANOMALY_DETECTION_MODELS.ipynb` | Elliptic Envelope F1 **0.8028** | among this notebook's anomaly experiments |
| `AUTOENCODERS.ipynb` | Autoencoder F1 ≈ **0.339** | precision 0.2180, recall 0.7297 |
| `LIGHTGBM.ipynb` | LightGBM test F1 **0.862** | CV F1 0.821; search score 0.999337 is accuracy |
| `GAUSSIAN_DISTRIBUTION.ipynb` | Gaussian test F1 **0.7678** | precision 0.8789, recall 0.6816 |
| `ISOLATION_FOREST.ipynb` | Isolation Forest F1 **0.0517** | this notebook's chosen experiment performed poorly |
| `MODELS.ipynb` | sklearn MLP F1 **0.9444** | undersampled test set; AUC 0.9866 |

## Which notebook is best?

### Best saved supervised result: `MODELS.ipynb` (sklearn MLP)

It reports **F1 = 0.94444, recall = 0.94444, ROC-AUC = 0.98660** on its undersampled test set. It is a strong educational model-comparison result, but the resampled test split means it is **not the most trustworthy production-performance estimate**.

### Best result on a naturally imbalanced test set in this collection: `TREE_ENSEMBLES.ipynb` / `SMOTE_AND_ADASYN.ipynb` (Random Forest baseline)

The saved Random Forest baseline reports **F1 = 0.86891**, precision 0.94309, recall 0.80556, AUC 0.90274, and accuracy 0.99959. It evaluates against the rare-class original distribution, making its metrics more practically meaningful than scores from balanced test samples—subject to the notebook's own split/preprocessing details.

### Best unsupervised anomaly experiment: `UNSUPERVISED_ANOMALY_DETECTION_MODELS.ipynb` (Elliptic Envelope)

Its saved F1 is **0.8028**, the strongest among the anomaly approaches compared in that notebook. It is a promising exploratory result, not a validated deployment model.

---