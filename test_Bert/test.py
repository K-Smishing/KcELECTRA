import os
import pandas as pd
import torch
from transformers import AutoTokenizer, ElectraForSequenceClassification
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, precision_score, recall_score, f1_score
import numpy as np


TEST_DIR = "/test_Bert"
MODEL_DIR = "/checkpoint-2000"
TEST_CSV = os.path.join(TEST_DIR, "test.csv")


tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
model = ElectraForSequenceClassification.from_pretrained(MODEL_DIR)


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
model.eval()  
print(f" (device: {device})")


def read_with_fallback(path):
    for enc in ("utf-8-sig", "cp949", "utf-8", "euc-kr"):
        try:
            df = pd.read_csv(path, encoding=enc)
            return df
        except Exception:
            pass
    raise ValueError("CSV 인코딩을 읽을 수 없습니다.")

df = read_with_fallback(TEST_CSV)




if df["label"].dtype == object:
    df["label"] = df["label"].astype(str).str.strip()
    label_map = {"정상": 0, "스미싱": 1, "0": 0, "1": 1}
    df["label"] = df["label"].map(label_map)
else:
    df["label"] = df["label"].astype(int)


if df["label"].isnull().any():
    raise ValueError("라벨 매핑 실패")

df["label"] = df["label"].astype(int)

print(f"총 {len(df)}개 테스트 샘플")
print(f"   - 정상: {(df['label']==0).sum()}개")
print(f"   - 스미싱: {(df['label']==1).sum()}개")


MAX_LEN = 128
y_true = []
y_pred = []

for idx, row in df.iterrows():
    text = str(row["content"]).replace("\n", " ").strip()
    true_label = int(row["label"])
    

    inputs = tokenizer(
        text,
        padding="max_length",
        truncation=True,
        max_length=MAX_LEN,
        return_tensors="pt"
    )
    

    inputs = {k: v.to(device) for k, v in inputs.items()}
    

    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits
        pred_label = torch.argmax(logits, dim=-1).item()
    
    y_true.append(true_label)
    y_pred.append(pred_label)
    

    if (idx + 1) % 100 == 0:
        print(f"   진행: {idx + 1}/{len(df)}")

print(f"예측 완료: {len(y_pred)}개")


accuracy = accuracy_score(y_true, y_pred)


precision_smishing = precision_score(y_true, y_pred, pos_label=1)
recall_smishing = recall_score(y_true, y_pred, pos_label=1)
f1_smishing = f1_score(y_true, y_pred, pos_label=1)


f1_normal = f1_score(y_true, y_pred, pos_label=0)


macro_f1 = f1_score(y_true, y_pred, average='macro')

print("\n" + "="*40)
print(f" Accuracy:           {accuracy:.4f}")
print(f" Precision_Smishing:  {precision_smishing:.4f}")
print(f" Recall_Smishing:     {recall_smishing:.4f}")
print(f" F1_Smishing:         {f1_smishing:.4f}")
print(f" F1_Normal:           {f1_normal:.4f}")
print(f" Macro_F1:            {macro_f1:.4f}")
print("="*40)

print("\n[상세 Classification Report]")
print(classification_report(y_true, y_pred, target_names=["Normal", "Smishing"]))

print("\n[Confusion Matrix]")
cm = confusion_matrix(y_true, y_pred)
print(cm)
print("\n혼동 행렬 해석:")
print(f"  TN (정상→정상): {cm[0][0]}")
print(f"  FP (정상→스미싱): {cm[0][1]}")
print(f"  FN (스미싱→정상): {cm[1][0]}")
print(f"  TP (스미싱→스미싱): {cm[1][1]}")

df["pred"] = y_pred


df["pred_label"] = df["pred"].apply(lambda x: "스미싱" if x == 1 else "정상")
df["true_label"] = df["label"].apply(lambda x: "스미싱" if x == 1 else "정상")

OUT_CSV = os.path.join(TEST_DIR, "test_pred_results.csv")
df.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")

