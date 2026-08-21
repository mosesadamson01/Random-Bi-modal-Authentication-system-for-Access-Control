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
import matplotlib.pyplot as plt
import seaborn as sns

# ============================================================
# 1. CONFIGURATION
# ============================================================
DATASET_DIR = "biometric_dataset"
PALMVEIN_MODEL_PATH = "arcface_palmvein_model.pth"
EMBED_DIM_PALM = 128
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
IMG_EXTS = ('.jpg', '.jpeg', '.png', '.bmp', '.tiff')

EVAL_TRANSFORM = transforms.Compose([
    transforms.Resize((171, 128)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5], std=[0.5])
])

# ============================================================
# 2. ARCHITECTURE
# ============================================================
class MultiScalePalmVeinNet(nn.Module):
    def __init__(self, embedding_dim=128):
        super(MultiScalePalmVeinNet, self).__init__()
        self.structure_branch = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.MaxPool2d(2), nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2)
        )
        self.texture_branch = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=7, padding=3), nn.BatchNorm2d(32), nn.ReLU(),
            nn.MaxPool2d(2), nn.Conv2d(32, 64, kernel_size=5, padding=2),
            nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2)
        )
        self.fusion_conv = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, padding=1), nn.BatchNorm2d(256), nn.ReLU()
        )
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc_embedding = nn.Linear(256, embedding_dim)
        
    def forward(self, x):
        feat_structure = self.structure_branch(x)
        feat_texture = self.texture_branch(x)
        fused = torch.cat((feat_structure, feat_texture), dim=1)
        fused = self.fusion_conv(fused)
        fused = self.global_pool(fused)
        return self.fc_embedding(torch.flatten(fused, start_dim=1))

# ============================================================
# 3. VISUALIZATION FUNCTION
# ============================================================
def plot_results(fpr, tpr, auc_val, eer, thr, cm, scores, labels):
    # Set professional style
    plt.style.use('seaborn-v0_8-whitegrid')
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    plt.rcParams.update({'font.size': 12})

    # 1. ROC Curve
    axes[0].plot(fpr, tpr, color='darkblue', lw=2, label=f'AUC = {auc_val:.4f}')
    axes[0].plot([0, 1], [0, 1], color='gray', lw=1, linestyle='--')
    axes[0].set_xlabel('False Positive Rate (FAR)')
    axes[0].set_ylabel('True Positive Rate (TAR)')
    axes[0].set_title('ROC Curve')
    axes[0].legend(loc="lower right")

    # 2. Score Distributions
    sns.histplot(scores[labels == 1], color="forestgreen", label="Genuine", kde=True, stat="density", alpha=0.4, ax=axes[1])
    sns.histplot(scores[labels == 0], color="firebrick", label="Impostor", kde=True, stat="density", alpha=0.4, ax=axes[1])
    axes[1].axvline(thr, color='black', linestyle='--', linewidth=1.5, label=f'EER Thr: {thr:.3f}')
    axes[1].set_title('Score Distribution')
    axes[1].legend()

    # 3. Confusion Matrix
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', annot_kws={"size": 14}, 
                xticklabels=['Impostor', 'Genuine'], yticklabels=['Impostor', 'Genuine'], ax=axes[2])
    axes[2].set_title('Confusion Matrix @ EER')
    axes[2].set_ylabel('Actual Identity')
    axes[2].set_xlabel('Predicted Identity')

    plt.tight_layout()

    # Save to report-ready formats
    plt.savefig('Palmvein_model_results.pdf', dpi=300)
    plt.savefig('Palmvein_model_results.png', dpi=300)
    print("\nReport files saved: 'Palmvein_model_results.pdf' and 'Palmvein_model_results.png'")
    
    plt.show()

# ============================================================
# 4. UTILITIES
# ============================================================
def load_state_dict_safe(model, path, device):
    st = torch.load(path, map_location=device)
    if isinstance(st, dict) and any(k in st for k in ("state_dict", "model_state_dict", "model", "checkpoint")):
        for key in ("state_dict", "model_state_dict", "model", "checkpoint"):
            if key in st and isinstance(st[key], dict): st = st[key]; break
    if isinstance(st, dict) and any(k.startswith('module.') for k in st.keys()):
        st = {k.replace('module.', ''): v for k, v in st.items()}
    model.load_state_dict(st)

def gather_palmvein_files(dataset_root):
    items = []
    subs = [d for d in os.listdir(dataset_root) if os.path.isdir(os.path.join(dataset_root, d)) and d.startswith("person_")]
    for s in sorted(subs):
        subject_id = int(s.split('_')[-1]) if s.split('_')[-1].isdigit() else s
        pp_path = os.path.join(dataset_root, s, "palmvein")
        if os.path.isdir(pp_path):
            for f in sorted(os.listdir(pp_path)):
                if f.lower().endswith(IMG_EXTS):
                    items.append({'subject': subject_id, 'path': os.path.join(pp_path, f)})
    return items

def extract_embeddings(items, model):
    model.eval()
    results = []
    print(f"Processing {len(items)} images...")
    
    with torch.no_grad():
        for it in items:
            try:
                img = Image.open(it['path']).convert('L')
                tensor = EVAL_TRANSFORM(img).unsqueeze(0).to(DEVICE)
                emb = F.normalize(model(tensor), p=2, dim=1).cpu().numpy().ravel()
                results.append({'subject': it['subject'], 'embedding': emb})
            except Exception as e:
                print(f"\n[!] SKIPPING CORRUPT FILE: {it['path']}\n    Error: {e}")
                continue 
    return results

# ============================================================
# 5. MAIN EXECUTION
# ============================================================
def main():
    files = gather_palmvein_files(DATASET_DIR)
    model = MultiScalePalmVeinNet().to(DEVICE)
    load_state_dict_safe(model, PALMVEIN_MODEL_PATH, DEVICE)

    embs = extract_embeddings(files, model)
    X = np.vstack([e['embedding'] for e in embs])
    subs = [e['subject'] for e in embs]
    sims = np.dot(X, X.T)
    
    scores, labels = [], []
    n = len(embs)
    for i in range(n):
        for j in range(i+1, n):
            scores.append(float(sims[i,j]))
            labels.append(int(subs[i] == subs[j]))
    scores, labels = np.array(scores), np.array(labels)
    
    fpr, tpr, ths = metrics.roc_curve(labels, scores)
    idx = int(np.argmin(np.abs(fpr - (1.0 - tpr))))
    eer, thr_eer = float((fpr[idx] + (1.0 - tpr[idx])) / 2.0), float(ths[idx])
    
    cm = metrics.confusion_matrix(labels, (scores >= thr_eer).astype(int))
    
    print(f"\nEER: {eer*100:.2f}% | AUC: {metrics.roc_auc_score(labels, scores):.4f}")
    
    # Plot results
    plot_results(fpr, tpr, metrics.roc_auc_score(labels, scores), eer, thr_eer, cm, scores, labels)

if __name__ == "__main__":
    main()