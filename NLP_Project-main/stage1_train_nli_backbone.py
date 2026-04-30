# ==============================
# FIXED NLI TRAINING SCRIPT
# ==============================

from datasets import load_dataset, concatenate_datasets
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from transformers import TrainingArguments, Trainer
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, recall_score
import numpy as np
import torch

print("CUDA Available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("Device:", torch.cuda.get_device_name(0))


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)

    acc = accuracy_score(labels, predictions)
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, predictions, average='weighted', zero_division=0
    )
    contradiction_recall = recall_score(
        labels, predictions, labels=[2], average='macro', zero_division=0
    )

    return {
        "accuracy": acc,
        "f1": f1,
        "precision": precision,
        "recall": recall,
        "contradiction_recall": contradiction_recall,
    }


if __name__ == "__main__":

    MODEL_NAME = "./nli_deberta_base"

    print("Loading SNLI and MNLI...")
    snli = load_dataset("snli")
    mnli = load_dataset("multi_nli")

    # remove invalid labels
    snli = snli.filter(lambda x: x['label'] != -1)
    mnli = mnli.filter(lambda x: x['label'] != -1)

    # combine datasets
    train_dataset = concatenate_datasets([snli['train'], mnli['train']])
    val_dataset = concatenate_datasets([snli['validation'], mnli['validation_matched']])

    print(f"Train size: {len(train_dataset)}")
    print(f"Validation size: {len(val_dataset)}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    def tokenize(example):
        return tokenizer(
            example['premise'],
            example['hypothesis'],
            truncation=True,
            padding='max_length',
            max_length=128
        )

    print("Tokenizing...")
    train_dataset = train_dataset.map(tokenize, batched=True)
    val_dataset = val_dataset.map(tokenize, batched=True)

    # IMPORTANT FIX: rename label -> labels
    train_dataset = train_dataset.rename_column("label", "labels")
    val_dataset = val_dataset.rename_column("label", "labels")

    train_dataset.set_format(type='torch', columns=['input_ids', 'attention_mask', 'labels'])
    val_dataset.set_format(type='torch', columns=['input_ids', 'attention_mask', 'labels'])

    id2label = {0: "entailment", 1: "neutral", 2: "contradiction"}
    label2id = {"entailment": 0, "neutral": 1, "contradiction": 2}

    print("Loading model...")
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=3,
        id2label=id2label,
        label2id=label2id
    )

    training_args = TrainingArguments(
        output_dir="./results_base",
        evaluation_strategy="epoch",
        save_strategy="epoch",

        learning_rate=2e-5,
        per_device_train_batch_size=16,
        gradient_accumulation_steps=2,
        per_device_eval_batch_size=16,

        num_train_epochs=1,   # first test with 1

        weight_decay=0.01,
        warmup_steps=500,

        logging_steps=200,

        load_best_model_at_end=True,
        metric_for_best_model="accuracy",

        fp16=True,     # correct for RTX 4060
        bf16=False,

        tf32=True,
        optim="adamw_torch_fused",

        dataloader_num_workers=4,
        report_to="none",

        label_smoothing_factor=0.0   # IMPORTANT: disable
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        compute_metrics=compute_metrics
    )

    trainer.train()

    results = trainer.evaluate()
    print("\nFinal Results:")
    print(results)

    trainer.save_model("./nli_deberta_base_v2")
    tokenizer.save_pretrained("./nli_deberta_base_v2")

    print("\nModel saved to ./nli_deberta_base_v2")
