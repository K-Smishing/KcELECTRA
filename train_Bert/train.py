import pandas as pd
from sklearn.model_selection import train_test_split
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    ElectraForSequenceClassification,
    TrainingArguments,
    Trainer
)
import numpy as np
from sklearn.metrics import accuracy_score, f1_score


CSV_PATH = "/train.csv"

df = pd.read_csv(CSV_PATH)


if df["label"].dtype == object:

    df["label"] = df["label"].astype(str).str.strip()

    label_map = {"정상": 0, "스미싱": 1}
    df["label"] = df["label"].map(label_map)
else:

    df["label"] = df["label"].astype(int)


if df["label"].isnull().any():
    print("라벨 유니크 값:", df["label"].unique())
    raise ValueError("라벨 매핑 실패")

df["label"] = df["label"].astype(int)


train_df, valid_df = train_test_split(
    df,
    test_size=0.1,
    random_state=42,
    stratify=df["label"]
)

train_dataset = Dataset.from_pandas(train_df.reset_index(drop=True))
valid_dataset = Dataset.from_pandas(valid_df.reset_index(drop=True))


MODEL_NAME = "beomi/KcELECTRA-base-v2022"

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

model = ElectraForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=2 
)


MAX_LEN = 128

def tokenize_fn(examples):
    return tokenizer(
        examples["content"],
        padding="max_length",
        truncation=True,
        max_length=MAX_LEN
    )

tokenized_train = train_dataset.map(tokenize_fn, batched=True)
tokenized_valid = valid_dataset.map(tokenize_fn, batched=True)


cols_to_keep = ["input_ids", "attention_mask", "label"]

tokenized_train = tokenized_train.remove_columns(
    [col for col in tokenized_train.column_names if col not in cols_to_keep]
)
tokenized_valid = tokenized_valid.remove_columns(
    [col for col in tokenized_valid.column_names if col not in cols_to_keep]
)


tokenized_train = tokenized_train.rename_column("label", "labels")
tokenized_valid = tokenized_valid.rename_column("label", "labels")


tokenized_train.set_format("torch", columns=["input_ids", "attention_mask", "labels"])
tokenized_valid.set_format("torch", columns=["input_ids", "attention_mask", "labels"])


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)

    acc = accuracy_score(labels, preds)
    f1 = f1_score(labels, preds, average="binary")

    return {"accuracy": acc, "f1": f1}


training_args = TrainingArguments(
    output_dir="./kcElectra_ckpt",
    learning_rate=3e-5,            
    per_device_train_batch_size=16,
    per_device_eval_batch_size=32,
    num_train_epochs=3,
    weight_decay=0.01,
    logging_steps=50,
)


trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_train,
    eval_dataset=tokenized_valid,
    tokenizer=tokenizer,
    compute_metrics=compute_metrics,
)


trainer.train()


metrics = trainer.evaluate(tokenized_valid)
print("Validation metrics:", metrics)


SAVE_DIR = "./kcElectra_smishing_final"
trainer.save_model(SAVE_DIR)
tokenizer.save_pretrained(SAVE_DIR)

print("모델 저장 완료:", SAVE_DIR)
