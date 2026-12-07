"""Generate the final paper-grade Google Colab notebook (notebooks/banfakenews_colab.ipynb)."""

from __future__ import annotations

from pathlib import Path
import nbformat as nbf

ROOT = Path(__file__).resolve().parent.parent
NB_PATH = ROOT / "notebooks" / "banfakenews_colab.ipynb"


def md(text: str):
    return nbf.v4.new_markdown_cell(text.strip() + "\n")


def code(src: str):
    return nbf.v4.new_code_cell(src.strip() + "\n")


def build_notebook() -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    cells = [
        md(
            """
# BanFakeNews: বাংলা ফেক নিউজ ও Out-of-Context ডিটেকশন (Paper-Grade Pipeline)

এই চূড়ান্ত নোটবুকে সম্পূর্ণ রিসার্চ পাইপলাইন ও ইন্টারেক্টিভ লাইভ ভেরিফায়ার রয়েছে:
1. **Model 1 — Claim-Only Baseline:** `TF-IDF + Logistic Regression`
2. **Model 2 — Claim-Only Transformer:** `csebuetnlp/banglabert`
3. **Model 3 — Evidence-Aware Fact Verification (NLI):** `BanglaBERT` (`Claim + Evidence`)
4. **Ablation Study — Cross-Source Generalization:** অদেখা সোর্স (`dismislab` ও `dhakapost`)-এ জেনারেলিজেশন টেস্ট
5. **Model 4 — Out-of-Context Image-Text Relevance:** `google/siglip2-base-patch16-224` (Zero-Shot + Fine-Tuned on Clean News Photos)
6. **Paper Figures & Metrics Export:** ৩০০ DPI ফিগার ও JSON/CSV ডাউনলোড (`paper_results.zip`)
7. **Live Hybrid Fact-Checker GUI:** আপগ্রেডেড Live RAG (Rumor Scanner + Dismislab + Prothom Alo Live Search + Google News BD) + `SigLIP-2` + `BanglaBERT NLI`

> **Colab টিপস:** `Runtime -> Change runtime type -> L4 GPU` (বা `T4 GPU`) সিলেক্ট করে বাম পাশের ফোল্ডার (📁) থেকে `banfakenews_colab.zip` আপলোড করুন।
            """
        ),
        md("## ১. সেটআপ ও GPU চেক"),
        code(
            """
!nvidia-smi
!pip -q install -U transformers datasets accelerate scikit-learn matplotlib seaborn pillow beautifulsoup4 lxml ipywidgets
            """
        ),
        md("## ২. ডেটাসেট আনজিপ (সরাসরি আপলোড — Google Drive ছাড়াই)"),
        code(
            """
import shutil
import zipfile
from pathlib import Path

# সরাসরি আপলোডের জন্য USE_DRIVE = False রাখা হয়েছে (চাইলে True করে Drive ব্যবহার করা যাবে)
USE_DRIVE = False
ZIP_PATH = Path("/content/banfakenews_colab.zip")

if USE_DRIVE:
    from google.colab import drive
    drive.mount("/content/drive")
    ZIP_PATH = Path("/content/drive/MyDrive/banfakenews_colab.zip")

DATA_ROOT = Path("/content/banfakenews_data")
if not ZIP_PATH.exists():
    from google.colab import files
    print("অনুগ্রহ করে banfakenews_colab.zip আপলোড করুন:")
    uploaded = files.upload()
    ZIP_PATH = Path("/content") / next(iter(uploaded.keys()))

if DATA_ROOT.exists():
    shutil.rmtree(DATA_ROOT)
DATA_ROOT.mkdir(parents=True, exist_ok=True)

with zipfile.ZipFile(ZIP_PATH, "r") as zf:
    zf.extractall(DATA_ROOT)

print("Extracted contents:", [p.name for p in DATA_ROOT.iterdir()])
            """
        ),
        md("## ৩. ডেটা লোড ও EDA (Source Breakdown + Clean OOC Splits)"),
        code(
            """
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image

PROC_DIR = DATA_ROOT / "data" / "processed"
IMG_BASE = DATA_ROOT / "data"

train_df = pd.read_csv(PROC_DIR / "train.csv")
val_df = pd.read_csv(PROC_DIR / "val.csv")
test_df = pd.read_csv(PROC_DIR / "test.csv")

clean_ooc_train = pd.read_csv(PROC_DIR / "clean_ooc_train.csv")
clean_ooc_val = pd.read_csv(PROC_DIR / "clean_ooc_val.csv")
clean_ooc_test = pd.read_csv(PROC_DIR / "clean_ooc_test.csv")

for name, d in [("Train", train_df), ("Val", val_df), ("Test", test_df)]:
    print(f"{name}: {len(d)} rows | Fake={(d['label']==0).sum()} | Real={(d['label']==1).sum()}")

for name, d in [("Clean OOC Train", clean_ooc_train), ("Clean OOC Val", clean_ooc_val), ("Clean OOC Test", clean_ooc_test)]:
    print(f"{name}: {len(d)} pairs | Match={(d['image_match']==1).sum()} | Mismatch={(d['image_match']==0).sum()}")

for d in (train_df, val_df, test_df):
    d["claim_text"] = d["headline"].fillna("") + " । " + d["text"].fillna("")
    d["hl_len"] = d["headline"].fillna("").str.len()
    d["txt_len"] = d["text"].fillna("").str.len()
    d["ev_len"] = d["evidence"].fillna("").str.len()

print("\\nSource breakdown (Train):")
print(train_df.groupby(["label_name", "source"]).size())
print("\\nMean character lengths (Train):")
print(train_df.groupby("label_name")[["hl_len", "txt_len", "ev_len"]].mean().round(1))
            """
        ),
        md("## ৪. মডেল ১ — Claim-Only Baseline (`TF-IDF + Logistic Regression`)"),
        code(
            """
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, f1_score, classification_report, roc_auc_score, confusion_matrix, roc_curve

tfidf_clf = Pipeline([
    ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=25000, sublinear_tf=True, token_pattern=r"[\\u0980-\\u09FF]{2,}")),
    ("lr", LogisticRegression(max_iter=1000, C=1.0, random_state=42)),
])
tfidf_clf.fit(train_df["claim_text"], train_df["label"])
tfidf_preds = tfidf_clf.predict(test_df["claim_text"])

tfidf_acc = accuracy_score(test_df["label"], tfidf_preds)
tfidf_f1 = f1_score(test_df["label"], tfidf_preds, average="macro")
print(f"Model 1 (TF-IDF Claim-Only) -> Test Accuracy: {tfidf_acc:.4f} | Macro F1: {tfidf_f1:.4f}")
print(classification_report(test_df["label"], tfidf_preds, target_names=["Fake", "Real"]))
            """
        ),
        md("## ৫. মডেল ২ — Claim-Only Transformer (`csebuetnlp/banglabert`)"),
        code(
            """
import torch
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
)

MODEL_NAME = "csebuetnlp/banglabert"
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def tokenize_claim(batch):
    return tokenizer(batch["claim_text"], truncation=True, padding="max_length", max_length=256)

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {
        "accuracy": accuracy_score(labels, preds),
        "f1_macro": f1_score(labels, preds, average="macro"),
    }

c_train_ds = Dataset.from_pandas(train_df[["claim_text", "label"]]).map(tokenize_claim, batched=True)
c_val_ds = Dataset.from_pandas(val_df[["claim_text", "label"]]).map(tokenize_claim, batched=True)
c_test_ds = Dataset.from_pandas(test_df[["claim_text", "label"]]).map(tokenize_claim, batched=True)

claim_model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2)
claim_args = TrainingArguments(
    output_dir="./banglabert_claim_only",
    eval_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="f1_macro",
    learning_rate=2e-5,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=32,
    num_train_epochs=4,
    weight_decay=0.01,
    fp16=torch.cuda.is_available(),
    report_to="none",
    seed=42,
)

claim_trainer = Trainer(
    model=claim_model,
    args=claim_args,
    train_dataset=c_train_ds,
    eval_dataset=c_val_ds,
    compute_metrics=compute_metrics,
)
claim_trainer.train()

c_out = claim_trainer.predict(c_test_ds)
claim_preds = np.argmax(c_out.predictions, axis=-1)
claim_acc = accuracy_score(test_df["label"], claim_preds)
claim_f1 = f1_score(test_df["label"], claim_preds, average="macro")
print(f"Model 2 (BanglaBERT Claim-Only) -> Test Accuracy: {claim_acc:.4f} | Macro F1: {claim_f1:.4f}")
print(classification_report(test_df["label"], claim_preds, target_names=["Fake", "Real"]))

test_eval = test_df.copy()
test_eval["claim_pred"] = claim_preds
print("Per-source accuracy (Claim-Only BanglaBERT):")
print(test_eval.groupby("source").apply(lambda g: (g["label"] == g["claim_pred"]).mean(), include_groups=False).round(4))
            """
        ),
        md("## ৬. মডেল ৩ — Evidence-Aware Fact Verification (`BanglaBERT NLI`: Claim + Evidence)"),
        code(
            """
def tokenize_nli(batch):
    return tokenizer(
        batch["claim_text"],
        batch["evidence"],
        truncation=True,
        padding="max_length",
        max_length=384,
    )

e_train_ds = Dataset.from_pandas(train_df[["claim_text", "evidence", "label"]]).map(tokenize_nli, batched=True)
e_val_ds = Dataset.from_pandas(val_df[["claim_text", "evidence", "label"]]).map(tokenize_nli, batched=True)
e_test_ds = Dataset.from_pandas(test_df[["claim_text", "evidence", "label"]]).map(tokenize_nli, batched=True)

nli_model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2)
nli_args = TrainingArguments(
    output_dir="./banglabert_evidence_nli",
    eval_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="f1_macro",
    learning_rate=2e-5,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=32,
    num_train_epochs=4,
    weight_decay=0.01,
    fp16=torch.cuda.is_available(),
    report_to="none",
    seed=42,
)

nli_trainer = Trainer(
    model=nli_model,
    args=nli_args,
    train_dataset=e_train_ds,
    eval_dataset=e_val_ds,
    compute_metrics=compute_metrics,
)
nli_trainer.train()

nli_out = nli_trainer.predict(e_test_ds)
nli_preds = np.argmax(nli_out.predictions, axis=-1)
nli_acc = accuracy_score(test_df["label"], nli_preds)
nli_f1 = f1_score(test_df["label"], nli_preds, average="macro")
print(f"Model 3 (BanglaBERT Evidence-NLI) -> Test Accuracy: {nli_acc:.4f} | Macro F1: {nli_f1:.4f}")
print(classification_report(test_df["label"], nli_preds, target_names=["Refuted (Fake)", "Supported (Real)"]))

test_eval["nli_pred"] = nli_preds
print("Per-source accuracy (Evidence-NLI BanglaBERT):")
print(test_eval.groupby("source").apply(lambda g: (g["label"] == g["nli_pred"]).mean(), include_groups=False).round(4))
            """
        ),
        md("## ৭. পেপার অ্যাব্লেশন — Cross-Source Generalization Test (অদেখা পোর্টালে পরীক্ষা)"),
        code(
            """
from sklearn.model_selection import train_test_split

all_df = pd.concat([train_df, val_df, test_df], ignore_index=True)
train_sources = {"rumorscanner", "prothomalo", "dailystar_bangla", "bbc_bangla"}
unseen_sources = {"dismislab", "dhakapost"}

in_domain_df = all_df[all_df["source"].isin(train_sources)].reset_index(drop=True)
cs_test_df = all_df[all_df["source"].isin(unseen_sources)].reset_index(drop=True)
cs_train_df, cs_val_df = train_test_split(
    in_domain_df, test_size=0.10, stratify=in_domain_df["label"], random_state=42
)

print(f"Cross-Source Split -> Train: {len(cs_train_df)} | Val: {len(cs_val_df)} | Unseen Test (dismislab+dhakapost): {len(cs_test_df)}")

cs_train_ds = Dataset.from_pandas(cs_train_df[["claim_text", "evidence", "label"]]).map(tokenize_nli, batched=True)
cs_val_ds = Dataset.from_pandas(cs_val_df[["claim_text", "evidence", "label"]]).map(tokenize_nli, batched=True)
cs_test_ds = Dataset.from_pandas(cs_test_df[["claim_text", "evidence", "label"]]).map(tokenize_nli, batched=True)

cs_model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2)
cs_args = TrainingArguments(
    output_dir="./banglabert_cross_source",
    eval_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="f1_macro",
    learning_rate=2e-5,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=32,
    num_train_epochs=3,
    weight_decay=0.01,
    fp16=torch.cuda.is_available(),
    report_to="none",
    seed=42,
)

cs_trainer = Trainer(
    model=cs_model,
    args=cs_args,
    train_dataset=cs_train_ds,
    eval_dataset=cs_val_ds,
    compute_metrics=compute_metrics,
)
cs_trainer.train()

cs_out = cs_trainer.predict(cs_test_ds)
cs_preds = np.argmax(cs_out.predictions, axis=-1)
cs_acc = accuracy_score(cs_test_df["label"], cs_preds)
cs_f1 = f1_score(cs_test_df["label"], cs_preds, average="macro")
print(f"\\nCross-Source NLI (100% Unseen Portals) -> Test Accuracy: {cs_acc:.4f} | Macro F1: {cs_f1:.4f}")
print(classification_report(cs_test_df["label"], cs_preds, target_names=["Dismislab (Fake)", "DhakaPost (Real)"]))

cs_eval = cs_test_df.copy()
cs_eval["cs_pred"] = cs_preds
print("Unseen portal per-source accuracy:")
print(cs_eval.groupby("source").apply(lambda g: (g["label"] == g["cs_pred"]).mean(), include_groups=False).round(4))
            """
        ),
        md("## ৮. মডেল ৪ — Out-of-Context Image-Text Relevance (`SigLIP-2` Zero-Shot + Fine-Tuned)"),
        code(
            """
import torch.nn as nn
from torch.utils.data import Dataset as TorchDataset, DataLoader
from transformers import AutoProcessor, AutoModel

SIGLIP_NAME = "google/siglip2-base-patch16-224"
siglip_proc = AutoProcessor.from_pretrained(SIGLIP_NAME)
siglip_model = AutoModel.from_pretrained(SIGLIP_NAME).to(device)

class CleanOOCDataset(TorchDataset):
    def __init__(self, df):
        self.df = df.reset_index(drop=True)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img = Image.open(IMG_BASE / row["image_path"]).convert("RGB")
        return {
            "text": str(row["headline"]),
            "image": img,
            "label": int(row["image_match"]),
        }

def siglip_collate(batch):
    texts = [b["text"] for b in batch]
    images = [b["image"] for b in batch]
    labels = torch.tensor([b["label"] for b in batch], dtype=torch.float32)
    enc = siglip_proc(
        text=texts,
        images=images,
        padding="max_length",
        truncation=True,
        return_tensors="pt",
    )
    enc["labels"] = labels
    return enc

ooc_train_loader = DataLoader(CleanOOCDataset(clean_ooc_train), batch_size=16, shuffle=True, collate_fn=siglip_collate)
ooc_val_loader = DataLoader(CleanOOCDataset(clean_ooc_val), batch_size=32, shuffle=False, collate_fn=siglip_collate)
ooc_test_loader = DataLoader(CleanOOCDataset(clean_ooc_test), batch_size=32, shuffle=False, collate_fn=siglip_collate)

amp_dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16

def predict_siglip_logits(model, loader):
    model.eval()
    logits_all, labels_all = [], []
    with torch.no_grad():
        for batch in loader:
            labels = batch.pop("labels").numpy()
            inputs = {k: v.to(device) for k, v in batch.items()}
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=torch.cuda.is_available()):
                out = model(**inputs)
                diag_logits = out.logits_per_image.diagonal().float().cpu().numpy()
            logits_all.extend(diag_logits)
            labels_all.extend(labels)
    return np.array(logits_all), np.array(labels_all, dtype=int)

def tune_threshold_and_eval(val_logits, val_labels, test_logits, test_labels):
    val_probs = 1.0 / (1.0 + np.exp(-val_logits))
    test_probs = 1.0 / (1.0 + np.exp(-test_logits))
    best_th, best_vf1 = 0.0, -1.0
    for th in np.linspace(val_logits.min(), val_logits.max(), 120):
        f1 = f1_score(val_labels, (val_logits >= th).astype(int), average="macro")
        if f1 > best_vf1:
            best_vf1, best_th = f1, float(th)
    preds = (test_logits >= best_th).astype(int)
    return {
        "best_logit_th": best_th,
        "val_auc": float(roc_auc_score(val_labels, val_probs)),
        "acc": float(accuracy_score(test_labels, preds)),
        "f1": float(f1_score(test_labels, preds, average="macro")),
        "auc": float(roc_auc_score(test_labels, test_probs)),
        "preds": preds,
        "test_probs": test_probs,
    }

# 1. Zero-Shot Evaluation on Clean News Photos
zs_val_logits, ooc_val_y = predict_siglip_logits(siglip_model, ooc_val_loader)
zs_test_logits, ooc_test_y = predict_siglip_logits(siglip_model, ooc_test_loader)
zs_res = tune_threshold_and_eval(zs_val_logits, ooc_val_y, zs_test_logits, ooc_test_y)
print(f"SigLIP-2 Zero-Shot (Clean OOC) -> Val AUC: {zs_res['val_auc']:.4f} | Test Acc: {zs_res['acc']:.4f} | Macro F1: {zs_res['f1']:.4f} | Test AUC: {zs_res['auc']:.4f}")

# 2. Fine-Tune SigLIP-2 (last 2 vision + last 2 text layers + layernorms + logit scale/bias)
for name, param in siglip_model.named_parameters():
    if any(k in name for k in ("layers.10.", "layers.11.", "post_layernorm", "final_layer_norm", "head", "logit_scale", "logit_bias")):
        param.requires_grad = True
    else:
        param.requires_grad = False

trainable_params = [p for p in siglip_model.parameters() if p.requires_grad]
print(f"Fine-tuning SigLIP-2 trainable tensors: {len(trainable_params)}")
opt = torch.optim.AdamW(trainable_params, lr=1e-5, weight_decay=0.01)
bce_loss = nn.BCEWithLogitsLoss()
scaler = torch.amp.GradScaler("cuda", enabled=(torch.cuda.is_available() and amp_dtype == torch.float16))

best_ft_val_auc = -1.0
for epoch in range(1, 4):
    siglip_model.train()
    tot_loss = 0.0
    for batch in ooc_train_loader:
        labels = batch.pop("labels").to(device)
        inputs = {k: v.to(device) for k, v in batch.items()}
        opt.zero_grad()
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=torch.cuda.is_available()):
            out = siglip_model(**inputs)
            loss = bce_loss(out.logits_per_image.diagonal(), labels)
        if scaler.is_enabled():
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        else:
            loss.backward()
            opt.step()
        tot_loss += float(loss.item())

    ft_val_logits, _ = predict_siglip_logits(siglip_model, ooc_val_loader)
    ft_val_auc = roc_auc_score(ooc_val_y, 1.0 / (1.0 + np.exp(-ft_val_logits)))
    print(f"SigLIP-2 Epoch {epoch} | Loss: {tot_loss/len(ooc_train_loader):.4f} | Val ROC-AUC: {ft_val_auc:.4f}")
    if ft_val_auc > best_ft_val_auc:
        best_ft_val_auc = ft_val_auc
        torch.save(siglip_model.state_dict(), "best_siglip2_ooc.pt")

siglip_model.load_state_dict(torch.load("best_siglip2_ooc.pt", map_location=device))
ft_val_logits, _ = predict_siglip_logits(siglip_model, ooc_val_loader)
ft_test_logits, _ = predict_siglip_logits(siglip_model, ooc_test_loader)
ft_res = tune_threshold_and_eval(ft_val_logits, ooc_val_y, ft_test_logits, ooc_test_y)
print(f"\\nSigLIP-2 Fine-Tuned (Clean OOC) -> Val AUC: {ft_res['val_auc']:.4f} | Test Acc: {ft_res['acc']:.4f} | Macro F1: {ft_res['f1']:.4f} | Test AUC: {ft_res['auc']:.4f}")
print(classification_report(ooc_test_y, ft_res["preds"], target_names=["Out-of-Context (0)", "Matched News Photo (1)"]))

# Select active OOC detector for GUI based strictly on validation AUC (no test peeking)
if ft_res["val_auc"] >= zs_res["val_auc"]:
    active_logit_th = ft_res["best_logit_th"]
    print(f"Active GUI OOC Model: Fine-Tuned SigLIP-2 (calibrated logit threshold={active_logit_th:.4f})")
else:
    siglip_model = AutoModel.from_pretrained(SIGLIP_NAME).to(device).eval()
    active_logit_th = zs_res["best_logit_th"]
    print(f"Active GUI OOC Model: Zero-Shot SigLIP-2 (calibrated logit threshold={active_logit_th:.4f})")
            """
        ),
        md("## ৯. পেপার-রেডি রেজাল্ট, ৩০০ DPI ফিগার ও ডাউনলোড (`paper_results.zip`)"),
        code(
            """
import json
import seaborn as sns
from google.colab import files

OUT = Path("/content/paper_results")
OUT.mkdir(exist_ok=True)

summary_df = pd.DataFrame([
    {"Model": "TF-IDF + LR (Claim-Only)", "Task": "Fake vs Real", "Test Accuracy": tfidf_acc, "Macro F1": tfidf_f1},
    {"Model": "BanglaBERT (Claim-Only)", "Task": "Fake vs Real", "Test Accuracy": claim_acc, "Macro F1": claim_f1},
    {"Model": "BanglaBERT NLI (Evidence-Aware)", "Task": "Fake vs Real", "Test Accuracy": nli_acc, "Macro F1": nli_f1},
    {"Model": "BanglaBERT NLI (Cross-Source Unseen)", "Task": "Unseen Portals", "Test Accuracy": cs_acc, "Macro F1": cs_f1},
    {"Model": "SigLIP-2 Zero-Shot (Clean OOC)", "Task": "Image-Text Match", "Test Accuracy": zs_res["acc"], "Macro F1": zs_res["f1"]},
    {"Model": "SigLIP-2 Fine-Tuned (Clean OOC)", "Task": "Image-Text Match", "Test Accuracy": ft_res["acc"], "Macro F1": ft_res["f1"]},
])
display(summary_df)
summary_df.to_csv(OUT / "model_comparison.csv", index=False)

metrics = {
    "dataset": {"train": len(train_df), "val": len(val_df), "test": len(test_df)},
    "clean_ooc": {"train": len(clean_ooc_train), "val": len(clean_ooc_val), "test": len(clean_ooc_test)},
    "cross_source_unseen_test": {"total": len(cs_test_df), "sources": sorted(list(unseen_sources))},
    "models": {
        "tfidf_claim_only": {"accuracy": float(tfidf_acc), "macro_f1": float(tfidf_f1)},
        "banglabert_claim_only": {"accuracy": float(claim_acc), "macro_f1": float(claim_f1)},
        "banglabert_evidence_nli": {"accuracy": float(nli_acc), "macro_f1": float(nli_f1)},
        "banglabert_cross_source_nli": {"accuracy": float(cs_acc), "macro_f1": float(cs_f1)},
        "siglip2_zero_shot_clean_ooc": {"accuracy": zs_res["acc"], "macro_f1": zs_res["f1"], "roc_auc": zs_res["auc"]},
        "siglip2_finetuned_clean_ooc": {"accuracy": ft_res["acc"], "macro_f1": ft_res["f1"], "roc_auc": ft_res["auc"]},
    },
    "per_source_accuracy_claim_only": test_eval.groupby("source").apply(
        lambda g: float((g["label"] == g["claim_pred"]).mean()), include_groups=False
    ).to_dict(),
    "per_source_accuracy_evidence_nli": test_eval.groupby("source").apply(
        lambda g: float((g["label"] == g["nli_pred"]).mean()), include_groups=False
    ).to_dict(),
    "per_source_accuracy_cross_source_unseen": cs_eval.groupby("source").apply(
        lambda g: float((g["label"] == g["cs_pred"]).mean()), include_groups=False
    ).to_dict(),
}
(OUT / "paper_metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False))

# Figure 1: Benchmark Bar Chart (300 DPI)
ax = summary_df.set_index("Model")[["Test Accuracy", "Macro F1"]].plot(kind="bar", figsize=(10, 4.8), ylim=(0, 1.08))
plt.title("BanFakeNews Benchmark: Claim-Only vs Evidence-NLI vs Cross-Source vs SigLIP-2 OOC")
plt.ylabel("Score")
plt.xticks(rotation=20, ha="right")
plt.grid(axis="y", linestyle="--", alpha=0.5)
plt.tight_layout()
plt.savefig(OUT / "fig1_benchmark.png", dpi=300)
plt.show()
plt.close()

# Figure 2: Confusion Matrices (300 DPI)
fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0))
cms = [
    ("BanglaBERT Claim-Only", confusion_matrix(test_df["label"], claim_preds), ["Fake", "Real"]),
    ("BanglaBERT Evidence-NLI", confusion_matrix(test_df["label"], nli_preds), ["Refuted", "Supported"]),
    ("Cross-Source Unseen NLI", confusion_matrix(cs_test_df["label"], cs_preds), ["Dismislab", "DhakaPost"]),
]
for ax_i, (title, cm, lbls) in zip(axes, cms):
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=lbls, yticklabels=lbls, ax=ax_i, cbar=False)
    ax_i.set_title(title)
    ax_i.set_xlabel("Predicted")
    ax_i.set_ylabel("Actual")
plt.tight_layout()
plt.savefig(OUT / "fig2_confusion_matrices.png", dpi=300)
plt.show()
plt.close()

# Figure 3: SigLIP-2 Clean OOC ROC Curve (300 DPI)
fpr_zs, tpr_zs, _ = roc_curve(ooc_test_y, zs_res["test_probs"])
fpr_ft, tpr_ft, _ = roc_curve(ooc_test_y, ft_res["test_probs"])
plt.figure(figsize=(6.2, 5.0))
plt.plot(fpr_zs, tpr_zs, label=f"SigLIP-2 Zero-Shot (AUC = {zs_res['auc']:.3f})", linewidth=2)
plt.plot(fpr_ft, tpr_ft, label=f"SigLIP-2 Fine-Tuned (AUC = {ft_res['auc']:.3f})", linewidth=2)
plt.plot([0, 1], [0, 1], "k--", alpha=0.5, label="Random Baseline (AUC = 0.500)")
plt.title("Clean News Photos Out-of-Context ROC Curve")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend(loc="lower right")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(OUT / "fig3_siglip2_roc.png", dpi=300)
plt.show()
plt.close()

zip_out = Path("/content/paper_results.zip")
with zipfile.ZipFile(zip_out, "w") as zf:
    for f in OUT.iterdir():
        zf.write(f, arcname=f.name)
files.download(str(zip_out))
            """
        ),
        md("## ১০. আপগ্রেডেড লাইভ হাইব্রিড ফ্যাক্ট-চেকার GUI (`SigLIP-2` + `Prothom Alo Search` + `NLI`)"),
        code(
            """
import io
import re
import base64
import urllib.parse
import xml.etree.ElementTree as ET
import requests
from bs4 import BeautifulSoup
import torch.nn.functional as F
import ipywidgets as widgets
from IPython.display import display, HTML, clear_output

TRUSTED_NEWS_KEYWORDS = (
    "prothomalo", "প্রথম আলো", "bbc", "বিবিসি", "dailystar", "ডেইলি স্টার",
    "dhakapost", "ঢাকা পোস্ট", "jugantor", "যুগান্তর", "samakal", "সমকাল",
    "ittefaq", "ইত্তেফাক", "bdnews24", "বিডিনিউজ", "kalerkantho", "কালের কণ্ঠ",
    "banglatribune", "বাংলা ট্রিবিউন", "somoynews", "সময়", "channelionline",
)

BN_STOPWORDS = {
    "এবং", "ও", "এই", "যে", "থেকে", "করে", "করা", "হয়েছে", "হয়েছে", "হবে",
    "জন্য", "বলে", "নিয়ে", "নিয়ে", "আজ", "আগামী", "থাকবে", "সব", "কোনো", "একটি",
    "বলেন", "জানান", "হয়", "হয়", "দাবি", "খবর", "প্রকাশ", "করেছে",
}

def extract_bn_keywords(text):
    tokens = re.findall(r"[\\u0980-\\u09FF]{2,}", text)
    return [t for t in tokens if t not in BN_STOPWORDS]

def keyword_overlap(claim_kw, candidate_text):
    if not claim_kw:
        return 0.0
    cand_tokens = set(re.findall(r"[\\u0980-\\u09FF]{2,}", candidate_text))
    uniq = set(claim_kw)
    hits = sum(1 for k in uniq if k in cand_tokens)
    return hits / max(1, min(len(uniq), 8))

def build_search_queries(headline, kw):
    queries = []
    if kw:
        queries.append(" ".join(kw[:10]))
        specific = sorted(set(kw), key=len, reverse=True)[:3]
        if specific:
            queries.append(" ".join(specific))
    if not queries and headline:
        queries.append(headline[:80])
    return list(dict.fromkeys(queries))

def search_fact_checks(queries, claim_kw):
    hits = []
    seen = set()
    headers = {"User-Agent": "Mozilla/5.0"}
    for q in queries:
        q_enc = urllib.parse.quote(q)
        for src, base in [
            ("Rumor Scanner", f"https://rumorscanner.com/wp-json/wp/v2/posts?search={q_enc}&per_page=3"),
            ("Dismislab", f"https://dismislab.com/wp-json/wp/v2/posts?search={q_enc}&per_page=3"),
        ]:
            try:
                r = requests.get(base, headers=headers, timeout=8)
                if r.ok:
                    for p in r.json():
                        if p["link"] in seen:
                            continue
                        title = BeautifulSoup(p["title"]["rendered"], "lxml").get_text(" ", strip=True)
                        body = BeautifulSoup(p["content"]["rendered"], "lxml").get_text(" ", strip=True)
                        ov = keyword_overlap(claim_kw, title + " " + body[:500])
                        if ov >= 0.30:
                            seen.add(p["link"])
                            hits.append({"source": src, "title": title, "snippet": body[:600], "url": p["link"], "overlap": ov})
            except Exception:
                pass
        if hits:
            break
    return sorted(hits, key=lambda x: x["overlap"], reverse=True)

def search_live_news(queries, claim_kw):
    hits = []
    seen = set()
    headers = {"User-Agent": "Mozilla/5.0"}
    for q in queries:
        q_enc = urllib.parse.quote(q)
        # 1. Prothom Alo Live Search API (fast & captures breaking news immediately)
        try:
            pa_url = f"https://www.prothomalo.com/api/v1/search?q={q_enc}&limit=5"
            r_pa = requests.get(pa_url, headers=headers, timeout=8)
            if r_pa.ok:
                for st in r_pa.json().get("results", {}).get("stories", []):
                    title = (st.get("headline") or "").strip()
                    url = (st.get("url") or "").strip()
                    if not url or url in seen:
                        continue
                    ov = keyword_overlap(claim_kw, title)
                    if ov >= 0.30:
                        seen.add(url)
                        hits.append({"source": "প্রথম আলো", "title": title, "url": url, "overlap": ov})
        except Exception:
            pass

        # 2. Google News Bengali RSS
        try:
            rss_url = f"https://news.google.com/rss/search?q={q_enc}&hl=bn&gl=BD&ceid=BD:bn"
            r = requests.get(rss_url, headers=headers, timeout=8)
            if r.ok:
                root = ET.fromstring(r.content)
                for item in root.findall(".//item")[:8]:
                    title = item.findtext("title") or ""
                    src_name = (item.findtext("source") or "").lower()
                    link = item.findtext("link") or ""
                    if link in seen:
                        continue
                    is_trusted = any(t in src_name or t in title.lower() for t in TRUSTED_NEWS_KEYWORDS)
                    ov = keyword_overlap(claim_kw, title)
                    if is_trusted and ov >= 0.30:
                        seen.add(link)
                        hits.append({"source": item.findtext("source") or "Trusted News", "title": title, "url": link, "overlap": ov})
        except Exception:
            pass

        if hits:
            break
    return sorted(hits, key=lambda x: x["overlap"], reverse=True)

title_html = widgets.HTML(
    "<div style='background:linear-gradient(90deg,#1e3a8a,#2563eb);color:white;padding:14px 18px;"
    "border-radius:10px;font-family:sans-serif;margin-bottom:10px;'>"
    "<h3 style='margin:0;'>BanFakeNews — Live Hybrid Fact-Checker (SigLIP-2 + RAG + BanglaBERT NLI)</h3>"
    "<p style='margin:4px 0 0;font-size:13px;opacity:0.9;'>Out-of-Context Image Detection + Live Web Retrieval + Evidence-Aware Verification</p>"
    "</div>"
)

headline_in = widgets.Text(
    placeholder="এখানে বাংলা খবরের শিরোনাম লিখুন বা পেস্ট করুন...",
    description="শিরোনাম:",
    layout=widgets.Layout(width="98%"),
    style={"description_width": "85px"},
)

body_in = widgets.Textarea(
    placeholder="খবরের মূল লেখা লিখুন বা পেস্ট করুন (ঐচ্ছিক)...",
    description="মূল লেখা:",
    layout=widgets.Layout(width="98%", height="110px"),
    style={"description_width": "85px"},
)

img_upload = widgets.FileUpload(
    accept="image/*",
    multiple=False,
    description="ছবি আপলোড",
    layout=widgets.Layout(width="220px"),
)

verify_btn = widgets.Button(description="যাচাই করুন (Verify)", button_style="success", icon="check", layout=widgets.Layout(width="200px", height="38px"))
clear_btn = widgets.Button(description="রিসেট (Clear)", button_style="warning", icon="refresh", layout=widgets.Layout(width="140px", height="38px"))
out_box = widgets.Output()

def get_uploaded_image(upload_widget):
    val = upload_widget.value
    if not val:
        return None
    content = next(iter(val.values()))["content"] if isinstance(val, dict) else val[0]["content"]
    return Image.open(io.BytesIO(bytes(content))).convert("RGB")

def pil_to_base64(img):
    buf = io.BytesIO()
    w = min(320, img.width)
    h = max(1, int(img.height * w / max(1, img.width)))
    img.copy().resize((w, h)).save(buf, format="JPEG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")

def on_verify_clicked(_):
    with out_box:
        clear_output()
        headline = headline_in.value.strip()
        body = body_in.value.strip()
        if not headline:
            display(HTML("<div style='color:#dc2626;font-weight:bold;padding:10px;'>অনুগ্রহ করে অন্তত একটি খবরের শিরোনাম লিখুন।</div>"))
            return

        display(HTML("<div style='padding:8px;color:#2563eb;'>যাচাই করা হচ্ছে (SigLIP-2 + Live Web RAG + BanglaBERT NLI)...</div>"))
        claim = f"{headline} । {body}".strip(" ।")
        img = get_uploaded_image(img_upload)

        # 1. SigLIP-2 Calibrated Image-Text Relevance
        img_rel = None
        if img is not None:
            enc_sig = siglip_proc(
                text=[headline], images=img, padding="max_length", truncation=True, return_tensors="pt"
            )
            enc_sig = {k: v.to(device) for k, v in enc_sig.items()}
            siglip_model.eval()
            with torch.no_grad():
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=torch.cuda.is_available()):
                    raw_logit = float(siglip_model(**enc_sig).logits_per_image[0, 0].float().cpu().item())
                img_rel = float(torch.sigmoid(torch.tensor(raw_logit - active_logit_th)).item())

        # 2. Claim-Only Style Score (Model 2)
        enc_c = tokenizer(claim, truncation=True, padding="max_length", max_length=256, return_tensors="pt")
        claim_model.eval()
        with torch.no_grad():
            c_probs = F.softmax(
                claim_model(input_ids=enc_c["input_ids"].to(device), attention_mask=enc_c["attention_mask"].to(device)).logits,
                dim=-1,
            )[0].cpu().numpy()

        # 3. Live Web Evidence Retrieval (RAG)
        kw = extract_bn_keywords(headline)
        queries = build_search_queries(headline, kw)
        fc_hits = search_fact_checks(queries, kw)
        news_hits = search_live_news(queries, kw)

        evidence_html = ""
        if fc_hits:
            ev_text = fc_hits[0]["title"] + " । " + fc_hits[0]["snippet"]
            enc_nli = tokenizer(claim, ev_text, truncation=True, padding="max_length", max_length=384, return_tensors="pt")
            nli_model.eval()
            with torch.no_grad():
                n_probs = F.softmax(
                    nli_model(input_ids=enc_nli["input_ids"].to(device), attention_mask=enc_nli["attention_mask"].to(device)).logits,
                    dim=-1,
                )[0].cpu().numpy()
            if n_probs[0] >= n_probs[1]:
                verdict_text, badge_bg = "FAKE (ভুয়া / গুজব — ফ্যাক্ট-চেক প্রমাণিত)", "#dc2626"
            else:
                verdict_text, badge_bg = "REAL (সত্য খবর)", "#16a34a"
            evidence_html = (
                f"<p><b>Evidence-Aware NLI:</b> Fake {n_probs[0]*100:.1f}% | Real {n_probs[1]*100:.1f}%</p>"
                f"<p><b>ফ্যাক্ট-চেক সূত্র ({fc_hits[0]['source']}):</b> "
                f"<a href='{fc_hits[0]['url']}' target='_blank'>{fc_hits[0]['title']}</a></p>"
            )
        elif news_hits:
            ev_text = " । ".join(h["title"] for h in news_hits[:3])
            enc_nli = tokenizer(claim, ev_text, truncation=True, padding="max_length", max_length=384, return_tensors="pt")
            nli_model.eval()
            with torch.no_grad():
                n_probs = F.softmax(
                    nli_model(input_ids=enc_nli["input_ids"].to(device), attention_mask=enc_nli["attention_mask"].to(device)).logits,
                    dim=-1,
                )[0].cpu().numpy()
            if n_probs[1] >= n_probs[0]:
                verdict_text, badge_bg = "REAL (বিশ্বস্ত সংবাদমাধ্যমে নিশ্চিত)", "#16a34a"
            else:
                verdict_text, badge_bg = "SUSPICIOUS (প্রমাণ যাচাই করুন)", "#d97706"
            links = "".join(
                f"<li><b>{h['source']}:</b> <a href='{h['url']}' target='_blank'>{h['title']}</a></li>"
                for h in news_hits[:3]
            )
            evidence_html = (
                f"<p><b>Evidence-Aware NLI:</b> Fake {n_probs[0]*100:.1f}% | Real {n_probs[1]*100:.1f}%</p>"
                f"<p><b>পাওয়া সংবাদ সূত্র:</b><ul>{links}</ul></p>"
            )
        else:
            verdict_text, badge_bg = "UNVERIFIED (অনলাইনে নির্ভরযোগ্য প্রমাণ পাওয়া যায়নি)", "#6b7280"
            evidence_html = "<p><b>লাইভ ওয়েব যাচাই:</b> প্রথম আলো/বিবিসি/ফ্যাক্ট-চেক সাইটে এই দাবির কোনো প্রমাণ পাওয়া যায়নি।</p>"

        if img_rel is not None and img_rel < 0.50 and badge_bg == "#16a34a":
            verdict_text = "WARNING: খবর পাওয়া গেছে, কিন্তু ছবিটি অপ্রাসঙ্গিক (Out-of-Context)!"
            badge_bg = "#d97706"

        img_section = ""
        if img is not None:
            rel_pct = img_rel * 100
            bar_color = "#16a34a" if img_rel >= 0.50 else "#dc2626"
            rel_status = "প্রাসঙ্গিক ছবি (Matched Image)" if img_rel >= 0.50 else "অপ্রাসঙ্গিক ছবি (Out-of-Context!)"
            b64 = pil_to_base64(img)
            img_section = (
                f"<div style='margin-top:10px;'>"
                f"<b>Image-Text Relevance (SigLIP-2):</b> {rel_pct:.1f}% — "
                f"<span style='color:{bar_color};font-weight:bold;'>{rel_status}</span>"
                f"<div style='background:#e5e7eb;border-radius:6px;height:10px;width:100%;margin:6px 0;'>"
                f"<div style='background:{bar_color};height:10px;border-radius:6px;width:{rel_pct:.1f}%;'></div></div>"
                f"<img src='data:image/jpeg;base64,{b64}' style='max-height:220px;border-radius:8px;border:1px solid #d1d5db;margin-top:6px;'/>"
                f"</div>"
            )

        clear_output()
        card = (
            f"<div style='border:1px solid #d1d5db;border-radius:10px;padding:16px;background:#ffffff;color:#111827;font-family:sans-serif;margin-top:10px;'>"
            f"<div style='background:{badge_bg};color:white;padding:10px 14px;border-radius:8px;font-size:16px;font-weight:bold;'>"
            f"চূড়ান্ত সিদ্ধান্ত: {verdict_text}</div>"
            f"<div style='margin-top:12px;font-size:14px;'>"
            f"<p><b>Claim-Only Style Score (BanglaBERT):</b> Fake {c_probs[0]*100:.1f}% | Real {c_probs[1]*100:.1f}%</p>"
            f"{evidence_html}{img_section}"
            f"</div></div>"
        )
        display(HTML(card))

def on_clear_clicked(_):
    headline_in.value = ""
    body_in.value = ""
    img_upload.value = () if isinstance(img_upload.value, tuple) else {}
    with out_box:
        clear_output()

verify_btn.on_click(on_verify_clicked)
clear_btn.on_click(on_clear_clicked)

display(
    widgets.VBox([
        title_html,
        headline_in,
        body_in,
        widgets.HBox([img_upload, verify_btn, clear_btn], layout=widgets.Layout(gap="12px", margin="8px 0")),
        out_box,
    ])
)
            """
        ),
    ]
    nb["cells"] = cells
    nb["metadata"] = {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {"name": "python", "version": "3.10.0"},
    }
    NB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with NB_PATH.open("w", encoding="utf-8") as f:
        nbf.write(nb, f)
    print(f"Generated final Colab notebook at {NB_PATH} ({len(cells)} cells)")


if __name__ == "__main__":
    build_notebook()
