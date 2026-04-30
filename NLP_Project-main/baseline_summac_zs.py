# ==============================
# Script 4: SummaC Zero-Shot Inference + Evaluation (DeBERTa-v3-BASE)
# Run AFTER calibrate_base.py
# Implements SummaC-ZS: max per column (doc support per summary sentence), then mean
# Document = premise, Summary = hypothesis (ALWAYS)
# RTX 4060 (8GB) optimized
# ==============================

import torch
import json
import numpy as np
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from nltk.tokenize import sent_tokenize
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
import nltk
nltk.download("punkt", quiet=True)
nltk.download("punkt_tab", quiet=True)

# ==============================
# CONFIG
# ==============================
MODEL_PATH        = "./nli_deberta_base_vitaminc"
CALIBRATION_PATH  = "./nli_deberta_base_vitaminc/calibration.json"
MAX_LENGTH        = 128     # matches training scripts
BATCH_SIZE        = 32      # inference only (no gradients) — base model handles 32 pairs fine on 8GB

# ==============================
# Load calibration + resolve entailment index
# ==============================
with open(CALIBRATION_PATH) as f:
    calibration = json.load(f)

T         = calibration["temperature"]
id2label  = calibration["model_label_mapping"]   # keys are strings

ENTAILMENT_INDEX = None
for idx, label in id2label.items():
    if label.lower() == "entailment":
        ENTAILMENT_INDEX = int(idx)
        break

if ENTAILMENT_INDEX is None:
    raise ValueError(
        f"Could not find 'entailment' in label mapping: {id2label}\n"
        "Open calibration.json, find the correct index, and set ENTAILMENT_INDEX manually."
    )

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

print(f"Model: {MODEL_PATH}")
print(f"Label mapping: {id2label}")
print(f"Entailment index: {ENTAILMENT_INDEX}")
print(f"Temperature T: {T:.4f}")
print(f"Device: {DEVICE}\n")

# ==============================
# Load model
# ==============================
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH).to(DEVICE)
model.eval()


# ==============================
# Build NLI Pair Matrix
# Rows = document sentences (premise)
# Cols = summary sentences (hypothesis)
# Entry [i,j] = P(entailment | doc_sent_i, sum_sent_j)
# ==============================
def build_nli_matrix(doc_sents, sum_sents):
    M = len(doc_sents)
    N = len(sum_sents)
    E = torch.zeros(M, N)

    # Flatten all (premise, hypothesis) pairs into one list for batched inference
    pairs = [(doc_sents[i], sum_sents[j]) for i in range(M) for j in range(N)]

    for batch_start in range(0, len(pairs), BATCH_SIZE):
        batch = pairs[batch_start: batch_start + BATCH_SIZE]
        premises    = [p[0] for p in batch]
        hypotheses  = [p[1] for p in batch]

        inputs = tokenizer(
            premises,
            hypotheses,
            truncation=True,
            padding=True,
            max_length=MAX_LENGTH,
            return_tensors="pt"
        ).to(DEVICE)

        with torch.no_grad():
            logits = model(**inputs).logits
            probs  = torch.softmax(logits / T, dim=-1).cpu()

        for k in range(len(batch)):
            flat_idx = batch_start + k
            i = flat_idx // N
            j = flat_idx % N
            E[i, j] = probs[k, ENTAILMENT_INDEX]

    return E   # [M, N]


# ==============================
# SummaC-ZS score
# For each summary sentence: max support from any document sentence
# Final score: mean across all summary sentences
# ==============================
def summac_zs_score(document, summary):
    doc_sents = sent_tokenize(document)
    sum_sents = sent_tokenize(summary)

    if not doc_sents or not sum_sents:
        return 0.5   # neutral fallback

    E = build_nli_matrix(doc_sents, sum_sents)

    col_max = E.max(dim=0).values    # [N] — best support per summary sentence
    score   = col_max.mean().item()  # scalar — document-level consistency score

    return score


# ==============================
# Threshold tuning on validation split
# ==============================
def tune_threshold(scores, labels):
    best_thresh, best_bacc = 0.5, 0.0
    for thresh in np.linspace(0.1, 0.9, 81):
        preds = [1 if s >= thresh else 0 for s in scores]
        bacc  = balanced_accuracy_score(labels, preds)
        if bacc > best_bacc:
            best_bacc  = bacc
            best_thresh = thresh
    return best_thresh, best_bacc


# ==============================
# Sanity check — always run before benchmark
# ==============================
def sanity_check():
    print("=" * 50)
    print("SANITY CHECK")
    print("=" * 50)

    document = (
        "The company reported a revenue of 5 billion dollars in Q3. "
        "The CEO announced plans to expand into Asian markets next year. "
        "Employee headcount grew by 12 percent compared to last quarter."
    )

    consistent_summary   = "The company's Q3 revenue reached 5 billion dollars."
    inconsistent_summary = "The company reported a revenue of 9 billion dollars in Q3."
    hallucinated_summary = "The company plans to lay off 30 percent of its workforce."

    s_consistent   = summac_zs_score(document, consistent_summary)
    s_inconsistent  = summac_zs_score(document, inconsistent_summary)
    s_hallucinated  = summac_zs_score(document, hallucinated_summary)

    print(f"Consistent summary score:    {s_consistent:.4f}  (should be HIGH)")
    print(f"Inconsistent summary score:  {s_inconsistent:.4f}  (should be LOW)")
    print(f"Hallucinated summary score:  {s_hallucinated:.4f}  (should be LOW)")

    passed = s_consistent > s_inconsistent and s_consistent > s_hallucinated

    if passed:
        print("\n✓ Sanity check passed")
    else:
        print("\n✗ Sanity check FAILED — do not run benchmark until fixed")
        print("  Possible causes:")
        print("  1. ENTAILMENT_INDEX is wrong — check calibration.json id2label")
        print("  2. Premise/hypothesis order is flipped inside build_nli_matrix")
        print("  3. Temperature T is extreme — check calibration.json")

    print("=" * 50 + "\n")
    return passed


# ==============================
# Full SummaC benchmark evaluation
# ==============================
def evaluate_summac_benchmark():
    try:
        from summac.benchmark import SummaCBenchmark
    except ImportError:
        print("SummaC not installed.")
        print("Run: pip install summac")
        return

    print("Loading SummaC benchmark...")
    benchmark = SummaCBenchmark(benchmark_folder="./summac_benchmark", cut="val")

    all_results  = {}
    overall_baccs = []
    overall_aucs  = []

    for dataset_info in benchmark.datasets:
        name = dataset_info["name"]
        data = dataset_info["data"]

        print(f"\n{'='*50}")
        print(f"Dataset: {name}  ({len(data)} samples)")

        scores = []
        labels = []

        for i, item in enumerate(data):
            score = summac_zs_score(item["document"], item["claim"])
            scores.append(score)
            labels.append(item["label"])

            if (i + 1) % 50 == 0:
                print(f"  Scored {i+1}/{len(data)}")

        # Tune threshold on this dataset's val split
        best_thresh, best_bacc = tune_threshold(scores, labels)

        try:
            auc = roc_auc_score(labels, scores)
        except Exception:
            auc = 0.0

        print(f"  Best threshold: {best_thresh:.2f}")
        print(f"  Balanced accuracy: {best_bacc:.4f}")
        print(f"  ROC-AUC: {auc:.4f}")

        if best_thresh <= 0.15 or best_thresh >= 0.85:
            print(f"  ⚠ Threshold {best_thresh:.2f} is extreme — check class balance in this dataset")

        all_results[name] = {
            "balanced_accuracy": best_bacc,
            "roc_auc": auc,
            "threshold": best_thresh,
            "n_samples": len(data)
        }
        overall_baccs.append(best_bacc)
        overall_aucs.append(auc)

    # ==============================
    # Summary
    # ==============================
    overall_bacc         = np.mean(overall_baccs)
    overall_auc          = np.mean(overall_aucs)
    auc_datasets_passing = sum(1 for a in overall_aucs if a >= 0.78)

    print(f"\n{'='*50}")
    print("OVERALL RESULTS")
    print(f"{'='*50}")
    for name, res in all_results.items():
        print(f"  {name:20s}  BAcc={res['balanced_accuracy']:.4f}  AUC={res['roc_auc']:.4f}  thresh={res['threshold']:.2f}")
    print(f"\n  Overall balanced accuracy:  {overall_bacc:.4f}  (target >= 0.72)")
    print(f"  Overall ROC-AUC:            {overall_auc:.4f}")
    print(f"  Datasets with AUC >= 0.78:  {auc_datasets_passing}/6  (target >= 4)")

    print("\n--- GATE CHECK ---")
    if overall_bacc >= 0.72:
        print(f"✓ Balanced accuracy {overall_bacc:.4f} — passed, ready for ConvHead training")
    else:
        print(f"✗ Balanced accuracy {overall_bacc:.4f} — below 0.72")
        print("  Check: entailment index, premise/hypothesis order, VitaminC contradiction recall")

    if auc_datasets_passing >= 4:
        print(f"✓ ROC-AUC gate passed ({auc_datasets_passing}/6 datasets >= 0.78)")
    else:
        print(f"✗ ROC-AUC gate failed ({auc_datasets_passing}/6 datasets >= 0.78)")

    # Save
    with open("summac_zs_results.json", "w") as f:
        json.dump({
            "model": MODEL_PATH,
            "temperature": T,
            "overall_balanced_accuracy": overall_bacc,
            "overall_roc_auc": overall_auc,
            "auc_datasets_passing": auc_datasets_passing,
            "per_dataset": all_results
        }, f, indent=2)

    print("\nResults saved to summac_zs_results.json")


# ==============================
# Entry point
# ==============================
if __name__ == "__main__":
    passed = sanity_check()

    if not passed:
        print("Fix sanity check before running benchmark.")
    else:
        print("Proceed to full SummaC benchmark? (y/n): ", end="")
        answer = input().strip().lower()
        if answer == "y":
            evaluate_summac_benchmark()
        else:
            print("Skipping benchmark. Run again and enter 'y' when ready.")
