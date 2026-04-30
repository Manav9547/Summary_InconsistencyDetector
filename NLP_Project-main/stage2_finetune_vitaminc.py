# ==============================
# Script 2: VitaminC Fine-tuning (DeBERTa-v3-BASE)
# Run AFTER train_base.py
# Loads ./nli_deberta_base, fine-tunes on VitaminC
# Saves to ./nli_deberta_base_vitaminc
# RTX 4060 (8GB) optimized
# ==============================

from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments, Trainer
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, recall_score
import numpy as np
import torch
import torch.nn as nn

# ==============================
# Label mapping
# VitaminC -> NLI label space
# Must match train_base.py: 0=entailment, 1=neutral, 2=contradiction
# ==============================
LABEL_MAP = {
    "SUPPORTS": 0,          # entailment
    "NOT ENOUGH INFO": 1,   # neutral
    "REFUTES": 2            # contradiction
}

# ==============================
# Weighted loss — 2x on contradiction
# Helps contradiction recall hit the >= 0.82 gate
# ==============================
class WeightedTrainer(Trainer):
    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.logits
        weights = torch.tensor([1.0, 1.0, 2.0], device=logits.device)
        loss_fn = nn.CrossEntropyLoss(weight=weights)
        loss = loss_fn(logits, labels)
        return (loss, outputs) if return_outputs else loss


# ==============================
# Metrics — contradiction recall is primary gate
# ==============================
def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)

    acc = accuracy_score(labels, predictions)
    f1 = precision_recall_fscore_support(labels, predictions, average='weighted')[2]
    contradiction_recall = recall_score(
        labels, predictions, labels=[2], average='macro', zero_division=0
    )

    return {
        "accuracy": acc,
        "f1": f1,
        "contradiction_recall": contradiction_recall,
    }


if __name__ == "__main__":

    print("CUDA Available:", torch.cuda.is_available())

    # ==============================
    # 1. Load VitaminC
    # ==============================
    print("Loading VitaminC...")
    dataset = load_dataset("tals/vitaminc")

    def map_labels(example):
        example["label"] = LABEL_MAP[example["label"]]
        return example

    dataset = dataset.map(map_labels)

    # ==============================
    # 2. Tokenize
    # evidence = premise (source fact), claim = hypothesis (claim to check)
    # ==============================
    tokenizer = AutoTokenizer.from_pretrained("./nli_deberta_base")

    def tokenize(example):
        return tokenizer(
            example["evidence"],   # premise
            example["claim"],      # hypothesis
            truncation=True,
            padding="max_length",
            max_length=128         # matches Script 1
        )

    print("Tokenizing...")
    dataset = dataset.map(tokenize, batched=True)

    train_dataset = dataset["train"]
    val_dataset = dataset["validation"]

    train_dataset.set_format(type="torch", columns=["input_ids", "attention_mask", "label"])
    val_dataset.set_format(type="torch", columns=["input_ids", "attention_mask", "label"])

    print(f"Train size: {len(train_dataset)}, Val size: {len(val_dataset)}")

    # ==============================
    # 3. Load base model checkpoint
    # ==============================
    model = AutoModelForSequenceClassification.from_pretrained("./nli_deberta_base")

    # ==============================
    # 4. Training args
    # Lower LR (1e-5) to preserve MNLI knowledge from Script 1
    # base model fits fine at batch=16 on 8GB
    # ==============================
    training_args = TrainingArguments(
        output_dir="./results_vitaminc_base",
        evaluation_strategy="epoch",im
        save_strategy="epoch",
        learning_rate=1e-5,             # lower than Script 1 — preserve MNLI knowledge
        per_device_train_batch_size=16, # safe for base model on 8GB
        gradient_accumulation_steps=2,  # effective batch = 32
        per_device_eval_batch_size=16,
        num_train_epochs=2,
        weight_decay=0.01,
        warmup_ratio=0.06,
        logging_dir="./logs_vitaminc_base",
        logging_steps=200,
        load_best_model_at_end=True,
        metric_for_best_model="contradiction_recall",
        greater_is_better=True,
        fp16=True,
        tf32=True,
        optim="adamw_torch_fused",
        dataloader_num_workers=4,
        report_to="none",
        label_smoothing_factor=0.05,
    )

    trainer = WeightedTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        tokenizer=tokenizer,
        compute_metrics=compute_metrics
    )

    # ==============================
    # 5. Train
    # ==============================
    trainer.train()

    results = trainer.evaluate()
    print("\nVitaminC Fine-tune Results:")
    print(results)

    # ==============================
    # 6. Gate check
    # ==============================
    contradiction_recall = results.get("eval_contradiction_recall", 0)
    acc = results.get("eval_accuracy", 0)

    print("\n--- GATE CHECK ---")
    if contradiction_recall >= 0.82:
        print(f"✓ Contradiction recall: {contradiction_recall:.4f} (target >= 0.82)")
    else:
        print(f"✗ Contradiction recall: {contradiction_recall:.4f} — below 0.82")
        print("  Try: increase num_train_epochs to 4, or increase contradiction weight to 3.0")

    if acc >= 0.85:
        print(f"✓ Accuracy: {acc:.4f} — MNLI knowledge preserved")
    else:
        print(f"✗ Accuracy: {acc:.4f} — VitaminC may be overwriting MNLI, reduce LR to 5e-6")

    # ==============================
    # 7. Save
    # ==============================
    trainer.save_model("./nli_deberta_base_vitaminc")
    tokenizer.save_pretrained("./nli_deberta_base_vitaminc")
    print("\nSaved to ./nli_deberta_base_vitaminc")
