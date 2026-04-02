import torch
import numpy as np
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.metrics import accuracy_score, log_loss
from metrics import compute_ece
from plot import plot_reliability_diagram

# ===== 1. load dataset =====
dataset = load_dataset("glue", "sst2")
texts = dataset["validation"]["sentence"]
labels = dataset["validation"]["label"]

# ===== 2. load model =====
model_name = "distilbert-base-uncased-finetuned-sst-2-english"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSequenceClassification.from_pretrained(model_name)

model.eval()

# ===== 3. inference =====
probs_list = []
preds_list = []

for text in texts:
    inputs = tokenizer(text, return_tensors="pt", truncation=True)
    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits
        probs = torch.softmax(logits, dim=-1).numpy()[0]

    probs_list.append(probs)
    preds_list.append(np.argmax(probs))

probs = np.array(probs_list)
preds = np.array(preds_list)
labels = np.array(labels)

# ===== 4. metrics =====
accuracy = accuracy_score(labels, preds)
nll = log_loss(labels, probs)
ece = compute_ece(probs, labels, n_bins=10)

print(f"Accuracy: {accuracy:.4f}")
print(f"NLL: {nll:.4f}")
print(f"ECE: {ece:.4f}")

# ===== 5. plot =====
plot_reliability_diagram(probs, labels)