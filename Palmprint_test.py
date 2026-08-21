#!/usr/bin/env python3
import os
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as transforms
from sklearn import metrics
from PIL import Image

# ============================================================
# 1. CONFIGURATION
# ============================================================
DATASET_DIR = "biometric_dataset"  # Same root as your training script
PALMPRINT_MODEL_PATH = "embedding_palmprint.pth" # Ensure this matches your training save name
EMBED_DIM_PALM = 128
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
IMG_EXTS = ('.jpg', '.jpeg', '.png', '.bmp', '.tiff')

# Must match training normalization exactly, minus random augmentations
EVAL_TRANSFORM = transforms.Compose([
    transforms.Resize((171, 128)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5], std=[0.5])
])

# ============================================================
# 2. ARCHITECTURE (Mirroring Training)
# ============================================================
class ResNetEmbedding(nn.Module):
    def __init__(self, embedding_dim=128, pretrained=False):
        super().__init__()
        import torchvision.models as models
        resnet = models.resnet18(pretrained=False)
        resnet.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.features = nn.Sequential(
            resnet.conv1, resnet.bn1, resnet.relu, resnet.maxpool,
            resnet.layer1, resnet.layer2, resnet.layer3, resnet.layer4,
            resnet.avgpool
        )
        self.fc = nn.Linear(resnet.fc.in_features, embedding_dim)

    def forward(self, x):
        x = self.features(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return x # Returns raw embeddings for L2 normalization later

# ============================================================
# 3. HELPER FUNCTIONS
# ============================================================
def load_state_dict_safe(model, path, device):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Weights file not found at: {path}")
    st = torch.load(path, map_location=device)
    # Strip 'module.' prefix if it exists from DDP training
    if isinstance(st, dict) and any(k.startswith('module.') for k in st.keys()):
        st = {k.replace('module.', ''): v for k, v in st.items()}
    model.load_state_dict(st)

def gather_palmprint_files(dataset_root):
    subs = [d for d in os.listdir(dataset_root) if os.path.isdir(os.path.join(dataset_root, d)) and d.startswith("person_")]
    items = []
    for s in sorted(subs):
        try: subject_id = int(s.split('_')[-1])
        except ValueError: subject_id = s
        
        # Look specifically for palmprint folder
        pp_path = os.path.join(dataset_root, s, "palmprint")
        if os.path.isdir(pp_path):
            for f in sorted(os.listdir(pp_path)):
                if f.lower().endswith(IMG_EXTS):
                    items.append({'subject': subject_id, 'path': os.path.join(pp_path, f)})
    return items

def extract_embeddings(items, model):
    model.eval()
    results = []
    print(f"Extracting features from {len(items)} images...")
    with torch.no_grad():
        for it in items:
            try:
                img = Image.open(it['path']).convert('L')
                tensor = EVAL_TRANSFORM(img).unsqueeze(0).to(DEVICE)
                emb = model(tensor)
                # L2 normalize the embedding
                emb = F.normalize(emb, p=2, dim=1).cpu().numpy().ravel()
                results.append({'subject': it['subject'], 'embedding': emb})
            except Exception as e:
                print(f"Error processing {it['path']}: {e}")
    return results

def compute_similarity_matrix(embs):
    X = np.vstack([e['embedding'] for e in embs])
    subs = [e['subject'] for e in embs]
    sims = np.dot(X, X.T)
    
    scores, labels = [], []
    n = len(embs)
    for i in range(n):
        for j in range(i+1, n):
            scores.append(float(sims[i,j]))
            labels.append(int(subs[i] == subs[j]))
    return np.array(scores), np.array(labels)

def compute_eer(scores, labels):
    fpr, tpr, ths = metrics.roc_curve(labels, scores)
    fnr = 1.0 - tpr
    idx = int(np.argmin(np.abs(fpr - fnr)))
    return float((fpr[idx] + fnr[idx]) / 2.0), float(ths[idx])

# ============================================================
# 4. MAIN EVALUATION
# ============================================================
def main():
    files = gather_palmprint_files(DATASET_DIR)
    if not files: 
        print("No palmprint files found. Check dataset structure."); return

    model = ResNetEmbedding(embedding_dim=EMBED_DIM_PALM).to(DEVICE)
    load_state_dict_safe(model, PALMPRINT_MODEL_PATH, DEVICE)

    embs = extract_embeddings(files, model)
    scores, labels = compute_similarity_matrix(embs)
    
    auc_val = float(metrics.roc_auc_score(labels, scores))
    eer, thr = compute_eer(scores, labels)
    
    # Calculate Metrics
    preds = (scores >= thr).astype(int)
    cm = metrics.confusion_matrix(labels, preds)
    tn, fp, fn, tp = cm.ravel()
    
    # Biometric Rates
    far = fp / (fp + tn) if (fp + tn) > 0 else 0
    frr = fn / (fn + tp) if (fn + tp) > 0 else 0
    tar = tp / (tp + fn) if (tp + fn) > 0 else 0

    print(f"\n{'='*50}\nPALMPRINT EVALUATION METRICS\n{'='*50}")
    print(f"EER: {eer*100:.2f}% | AUC: {auc_val:.4f} | Thr: {thr:.4f}")
    print(f"FAR: {far:.4f} | FRR: {frr:.4f} | TAR: {tar:.4f}")
    print(f"\nConfusion Matrix:\nTN: {tn:,} | FP: {fp:,}\nFN: {fn:,} | TP: {tp:,}")
    print(f"{'='*50}")

if __name__ == "__main__":
    main()