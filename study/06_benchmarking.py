"""
Study Module 6: Benchmarking and Validation
============================================
Learn how to measure if the tool actually works: leave-one-out
validation, confusion matrices, recall vs precision, ROC curves.

Run: python study/06_benchmarking.py
"""

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_predict, StratifiedKFold
from sklearn.metrics import (
    confusion_matrix, classification_report,
    roc_auc_score, roc_curve
)

print("=" * 60)
print("MODULE 6: Benchmarking and Validation")
print("=" * 60)

# --- 6.1 Why benchmarking matters ---
print("\n--- 6.1 Why benchmarking matters ---")
print("""
  You need to answer: "Can I trust this tool's output?"

  Two things to validate:
  1. SPECTRAL MATCHING: does the right compound come back when I search?
     -> measure with leave-one-out, report top-1 and top-5 accuracy

  2. PSYCHOACTIVITY CLASSIFIER: does it correctly flag drugs?
     -> measure with cross-validation, report recall and precision

  For enforcement: RECALL is critical.
  - False positive (flagging caffeine as a drug): analyst wastes 5 min
  - False negative (missing a synthetic cannabinoid): drug goes undetected
""")


# --- 6.2 Simulated psychoactivity classifier ---
print("--- 6.2 Training and evaluating a psychoactivity classifier ---")

# Simulated feature data (normally from RDKit fingerprints)
# Each row = one compound's fingerprint (simplified to 20 features for demo)
np.random.seed(42)

n_drugs = 30
n_nondrugs = 40

# Drugs tend to have: higher logP, lower TPSA, aromatic rings
X_drugs = np.random.randn(n_drugs, 20) + 0.5
X_nondrugs = np.random.randn(n_nondrugs, 20) - 0.3

X = np.vstack([X_drugs, X_nondrugs])
y = np.array([1] * n_drugs + [0] * n_nondrugs)

print(f"  Dataset: {n_drugs} drugs + {n_nondrugs} non-drugs = {len(y)} total")
print(f"  Features: {X.shape[1]} per compound (simplified; real = 2048+)")


# --- 6.3 Cross-validation ---
print("\n--- 6.3 Cross-validation (5-fold) ---")
print("""
  5-fold CV:
  - Split data into 5 parts
  - Train on 4 parts, test on 1 part
  - Repeat 5 times (each part gets tested once)
  - Every compound gets a prediction WITHOUT being in the training set
""")

rf = RandomForestClassifier(n_estimators=100, random_state=42)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# Get predictions for every sample via cross-validation
y_pred = cross_val_predict(rf, X, y, cv=cv)
y_prob = cross_val_predict(rf, X, y, cv=cv, method="predict_proba")[:, 1]


# --- 6.4 Confusion matrix ---
print("\n--- 6.4 Confusion matrix ---")

cm = confusion_matrix(y, y_pred)
tn, fp, fn, tp = cm.ravel()

print(f"""
                    PREDICTED
                  Drug    Not Drug
  ACTUAL  Drug  |  {tp:3d}  |  {fn:3d}    |
      Not Drug  |  {fp:3d}  |  {tn:3d}    |

  True Positives  (TP) = {tp:3d}  -- correctly caught drugs
  False Positives (FP) = {fp:3d}  -- non-drugs wrongly flagged (false alarms)
  False Negatives (FN) = {fn:3d}  -- drugs MISSED (dangerous!)
  True Negatives  (TN) = {tn:3d}  -- correctly cleared non-drugs
""")


# --- 6.5 Metrics ---
print("--- 6.5 Key metrics ---")

recall = tp / (tp + fn) if (tp + fn) > 0 else 0
precision = tp / (tp + fp) if (tp + fp) > 0 else 0
f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
auc = roc_auc_score(y, y_prob)

print(f"  Recall (sensitivity): {recall:.1%}")
print(f"    = 'of all {n_drugs} real drugs, we caught {tp}'")
print(f"    TARGET: >90% -- missing drugs is unacceptable for enforcement")
print(f"")
print(f"  Precision:            {precision:.1%}")
print(f"    = 'of all compounds flagged as drugs, {tp} were actually drugs'")
print(f"    TARGET: >70% -- false alarms waste time but aren't dangerous")
print(f"")
print(f"  F1 score:             {f1:.3f}")
print(f"    = harmonic mean of precision and recall")
print(f"")
print(f"  AUC-ROC:              {auc:.3f}")
print(f"    = area under the ROC curve (1.0 = perfect, 0.5 = random)")
print(f"    TARGET: >0.90")

print(f"\n  Full classification report:")
print(classification_report(y, y_pred, target_names=["not_drug", "drug"]))


# --- 6.6 ROC curve explained ---
print("--- 6.6 ROC curve (conceptual) ---")

fpr, tpr, thresholds = roc_curve(y, y_prob)

print("""
  ROC curve plots recall (true positive rate) vs false positive rate
  at EVERY possible classification threshold.

  Threshold = 0.9: very strict, flag only if >90% confident
    -> catches fewer drugs BUT fewer false alarms
  Threshold = 0.5: moderate (default)
    -> balanced
  Threshold = 0.1: very loose, flag almost everything
    -> catches all drugs BUT many false alarms

  AUC = area under this curve. Higher = better model.
""")

print("  Sample points on the ROC curve:")
print(f"  {'Threshold':>10s} {'FPR':>8s} {'Recall':>8s}")
print("  " + "-" * 30)
for i in range(0, len(thresholds), max(1, len(thresholds) // 8)):
    print(f"  {thresholds[i]:10.3f} {fpr[i]:8.3f} {tpr[i]:8.3f}")


# --- 6.7 Leave-one-out for spectral matching ---
print("\n\n--- 6.7 Leave-one-out validation for spectral matching ---")
print("""
  Separate from the classifier -- this tests identification accuracy.

  Method:
  1. You have 50 compounds with BOTH predicted AND experimental spectra
  2. For each compound:
     a. Remove it from the predicted library
     b. Use its EXPERIMENTAL spectrum as "unknown"
     c. Search against the remaining 49 predicted spectra
     d. Check: does the correct compound appear in top N?

  Metrics:
    Top-1 accuracy = correct compound is ranked #1
    Top-5 accuracy = correct compound is in top 5
    Top-10 accuracy = correct compound is in top 10

  Example results:
    Top-1: 22/50 = 44%  -- "first guess is right 44% of the time"
    Top-5: 38/50 = 76%  -- "right answer in shortlist 76% of the time"

  76% top-5 means the analyst finds the correct compound in the top 5
  three out of four times. That's operationally useful.
""")

# Simulate leave-one-out results
simulated_ranks = np.array([1, 1, 3, 1, 2, 5, 1, 8, 1, 2,
                            1, 4, 1, 1, 12, 3, 1, 1, 6, 1,
                            2, 1, 7, 1, 1, 3, 1, 2, 1, 15,
                            1, 1, 4, 1, 1, 2, 9, 1, 1, 3,
                            1, 5, 1, 2, 1, 1, 11, 1, 3, 1])

top1 = np.sum(simulated_ranks == 1) / len(simulated_ranks)
top5 = np.sum(simulated_ranks <= 5) / len(simulated_ranks)
top10 = np.sum(simulated_ranks <= 10) / len(simulated_ranks)
mrr = np.mean(1.0 / simulated_ranks)

print(f"  Simulated results ({len(simulated_ranks)} compounds):")
print(f"    Top-1 accuracy:  {top1:.0%}")
print(f"    Top-5 accuracy:  {top5:.0%}")
print(f"    Top-10 accuracy: {top10:.0%}")
print(f"    Mean Reciprocal Rank: {mrr:.3f}")


# --- Exercise ---
print("\n" + "=" * 60)
print("EXERCISE:")
print("  1. Change the RF n_estimators from 100 to 10 and 500")
print("     How does AUC change?")
print("  2. Make the dataset harder: reduce the gap between drug/non-drug features")
print("     (change +0.5/-0.3 to +0.2/-0.1). What happens to recall?")
print("  3. In the leave-one-out simulation, what top-5 accuracy would you")
print("     consider 'good enough' for an enforcement tool? Why?")
print("=" * 60)
