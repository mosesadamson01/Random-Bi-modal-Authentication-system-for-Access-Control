#!/usr/bin/env python3
import os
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
DATASET_DIR = "biometric_dataset"
PALMVEIN_MODEL_PATH = "embedding_palmvein.pth" # Ensure this matches your Palmvein training save
EMBED_DIM_PALMVEIN = 128
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
IMG_EXTS = ('.jpg', '.jpeg', '.png', '.bmp', '.tiff')

EVAL_TRANSFORM = transforms.Compose([
    transforms.Resize((171, 128)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5], std=[0.5])
])

# ============================================================
# 2. ARCHITECTURE
# IMPORTANT: This MUST match the class used to train your 
# palmvein model. If you used MultiBranchModel before, 
# copy/paste that class here.
# ============================================================
class PalmveinModel(nn.Module):
    def __init__(self, embedding_dim=128):
        super().__init__()
        # REPLACE WITH YOUR ACTUAL TRAINING ARCHITECTURE
        # For now, using a placeholder/standard structure
        import torchvision.models as models
        resnet = models.resnet18(pretrained=False)
        resnet.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.features = nn.Sequential(*list(resnet.children())[:-1])
        self.fc = nn.Linear(resnet.fc.in_features, embedding_dim)

    def forward(self, x):
        x = self.features(x)
        x = torch.flatten(x, 1)
        return self.fc(x)

# ============================================================
# 3. HELPER FUNCTIONS
# ============================================================
def load_state_dict_safe(model, path, device):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Weights file not found at: {path}")
    st = torch.load(path, map_location=device)
    if isinstance(st, dict) and any(k.startswith('module.') for k in st.keys()):
        st = {k.replace('module.', ''): v for k, v in st.items()}
    model.load_state_dict(st, strict=True)
    print("Palmvein model weights loaded.")

def gather_palmvein_files(dataset_root):
    subs = [d for d in os.listdir(dataset_root) if os.path.isdir(os.path.join(dataset_root, d)) and d.startswith("person_")]
    items = []
    for s in sorted(subs):
        try: subject_id = int(s.split('_')[-1])
        except ValueError: subject_id = s
        
        # NOTE: Targeting 'palmvein' folder
        pv_path = os.path.join(dataset_root, s, "palmvein")
        if os.path.isdir(pv_path):
            for f in sorted(os.listdir(pv_path)):
                if f.lower().endswith(IMG_EXTS):
                    items.append({'subject': subject_id, 'path': os.path.join(pv_path, f)})
    return items

def extract_embeddings(items, model):
    model.eval()
    results = []
    print(f"Extracting Palmvein features from {len(items)} images...")
    with torch.no_grad():
        for it in items:
            try:
                img = Image.open(it['path']).convert('L')
                tensor = EVAL_TRANSFORM(img).unsqueeze(0).to(DEVICE)
                emb = model(tensor)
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
    files = gather_palmvein_files(DATASET_DIR)
    if not files: 
        print("No palmvein files found in dataset."); return

    model = PalmveinModel(embedding_dim=EMBED_DIM_PALMVEIN).to(DEVICE)
    load_state_dict_safe(model, PALMVEIN_MODEL_PATH, DEVICE)

    embs = extract_embeddings(files, model)
    scores, labels = compute_similarity_matrix(embs)
    
    # Metrics
    auc_val = float(metrics.roc_auc_score(labels, scores))
    eer, thr = compute_eer(scores, labels)
    preds = (scores >= thr).astype(int)
    accuracy = metrics.accuracy_score(labels, preds)
    cm = metrics.confusion_matrix(labels, preds)
    tn, fp, fn, tp = cm.ravel()
    
    far = fp / (fp + tn) if (fp + tn) > 0 else 0
    frr = fn / (fn + tp) if (fn + tp) > 0 else 0
    tar = tp / (tp + fn) if (tp + fn) > 0 else 0

    print(f"\n{'='*50}\nPALMVEIN EVALUATION METRICS\n{'='*50}")
    print(f"EER:                 {eer*100:.2f}%")
    print(f"AUC:                 {auc_val:.4f}")
    print(f"Optimal Threshold:   {thr:.4f}")
    print(f"Verification Acc:    {accuracy*100:.2f}%")
    print('-'*50)
    print(f"FAR: {far:.4f} | FRR: {frr:.4f} | TAR: {tar:.4f}")
    print(f"\nConfusion Matrix:\nTN: {tn:,} | FP: {fp:,}\nFN: {fn:,} | TP: {tp:,}")
    print(f"{'='*50}")

if __name__ == "__main__":
    main()