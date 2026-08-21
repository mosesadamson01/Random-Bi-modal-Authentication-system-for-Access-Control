#!/usr/bin/env python3
"""
evaluate_models_and_pairs.py

Compute verification security metrics (FAR, FRR, TAR, EER) for each modality
(face, fingerprint, palmprint, palmvein) and for every pair (team) of modalities.

Outputs per-modality verification (sample-level), and per-team fusion metrics
(avg_scaled fusion and decision-level AND/OR) with CSVs, plots and a Word report.

Edit the USER CONFIG section below, then run:
    python evaluate_models_and_pairs.py
"""
import os, sys, math, time, warnings
from collections import defaultdict
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
from sklearn import metrics
from scipy import stats

try:
    from docx import Document
    from docx.shared import Inches
except Exception:
    Document = None

# ---------------- USER CONFIG ----------------
DATASET_DIR = "biometric_dataset"   # root dataset (person_XXX folders)
OUTPUT_DIR = "evaluation_results_models_pairs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# model checkpoints (if you want embeddings computed from images)
FACE_BACKBONE_PATH = "embedding_backbone_arcface.pt"   # leave None to skip face model loading (if using precomputed embeddings)
PALMVEIN_MODEL_PATH = "embedding_palmvein.pth"
PALMPRINT_MODEL_PATH = "embedding_palmprint.pth"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# thresholds at which to report FAR/FRR/TAR (these are in [0,1] and apply to scaled scores)
THRESHOLDS = [0.1,0.2,0.3,0.4,0.5,0.56,0.7,0.8,0.9,1.0]

# image sizes / embedding dims
FACE_IMG_SIZE = (224,224)
EMBED_DIM_FACE = 128
EMBED_DIM_PALM = 128

MODALITIES = ["face","fingerprint","palmprint","palmvein"]
# ------------------------------------------------

# ---------------- Models (same as earlier) ----------------
class BackboneEncoder(nn.Module):
    def __init__(self, embedding_dim=128):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 64, kernel_size=10, padding='same')
        self.bn1 = nn.BatchNorm2d(64); self.relu1 = nn.ReLU(); self.pool1 = nn.MaxPool2d(2,2); self.dropout1 = nn.Dropout(0.2)
        self.conv2 = nn.Conv2d(64, 128, kernel_size=7, padding='same')
        self.bn2 = nn.BatchNorm2d(128); self.relu2 = nn.ReLU(); self.pool2 = nn.MaxPool2d(2,2); self.dropout2 = nn.Dropout(0.2)
        self.conv3 = nn.Conv2d(128, 128, kernel_size=4, padding='same')
        self.bn3 = nn.BatchNorm2d(128); self.relu3 = nn.ReLU(); self.pool3 = nn.MaxPool2d(2,2); self.dropout3 = nn.Dropout(0.2)
        self.conv4 = nn.Conv2d(128, 256, kernel_size=4, padding='same'); self.bn4 = nn.BatchNorm2d(256); self.relu4 = nn.ReLU()
        self.global_avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(256, embedding_dim); self.bn_fc = nn.BatchNorm1d(embedding_dim)
    def forward(self,x):
        x = self.dropout1(self.pool1(self.relu1(self.bn1(self.conv1(x)))))
        x = self.dropout2(self.pool2(self.relu2(self.bn2(self.conv2(x)))))
        x = self.dropout3(self.pool3(self.relu3(self.bn3(self.conv3(x)))))
        x = self.relu4(self.bn4(self.conv4(x))); x = self.global_avg_pool(x); x = x.view(x.size(0), -1)
        x = self.fc(x); x = self.bn_fc(x); return F.normalize(x, p=2, dim=1)

class ResNetEmbedding(nn.Module):
    def __init__(self, embedding_dim=128, weights=None):
        super().__init__()
        resnet = models.resnet18(weights=weights)
        resnet.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.features = nn.Sequential(
            resnet.conv1, resnet.bn1, resnet.relu, resnet.maxpool,
            resnet.layer1, resnet.layer2, resnet.layer3, resnet.layer4,
            resnet.avgpool
        )
        self.fc = nn.Linear(resnet.fc.in_features, embedding_dim)
    def forward(self,x):
        x = self.features(x)
        x = torch.flatten(x,1)
        x = self.fc(x)
        return F.normalize(x, p=2, dim=1)

# ---------------- Helpers ----------------
def ensure_dir(d): os.makedirs(d, exist_ok=True); return d

def load_state_dict_safe(model, path, device):
    st = torch.load(path, map_location=device)
    if isinstance(st, dict) and any(k in st for k in ("state_dict","model_state_dict","model","checkpoint")):
        for key in ("state_dict","model_state_dict","model","checkpoint"):
            if key in st and isinstance(st[key], dict):
                st = st[key]; break
    if isinstance(st, dict) and any(k.startswith('module.') for k in st.keys()):
        st = {k.replace('module.',''):v for k,v in st.items()}
    try:
        model.load_state_dict(st)
    except Exception:
        # try stripping common prefixes
        stripped = {}
        if isinstance(st, dict):
            for k,v in st.items():
                new_k = k
                for p in ("backbone.","embedding_network.","encoder."):
                    if new_k.startswith(p): new_k = new_k[len(p):]
                if new_k.startswith("module."): new_k = new_k[len("module."):]
                stripped[new_k] = v
            model.load_state_dict(stripped)

IMG_EXTS = ('.jpg','.jpeg','.png','.bmp','.tiff')
def list_images(folder):
    if not os.path.isdir(folder): return []
    return sorted([os.path.join(folder,f) for f in os.listdir(folder) if f.lower().endswith(IMG_EXTS)])

def discover_subject_dirs(dataset_root):
    subs = [d for d in os.listdir(dataset_root) if os.path.isdir(os.path.join(dataset_root,d)) and d.startswith("person_")]
    return sorted([os.path.join(dataset_root,s) for s in subs])

def extract_subject_id(folder):
    base = os.path.basename(folder)
    try: return int(base.split('_')[-1])
    except: return base

def compute_palmprint_from_gray(gray, P_CONTRAST=5.0, P_SHARP=10.0):
    clahe_p_local = cv2.createCLAHE(clipLimit=P_CONTRAST, tileGridSize=(8, 8))
    p_local = clahe_p_local.apply(gray.copy())
    clahe_p_broad = cv2.createCLAHE(clipLimit=float(P_CONTRAST/1.5), tileGridSize=(16,16))
    palm_enhanced = clahe_p_broad.apply(p_local)
    p_blurred = cv2.GaussianBlur(palm_enhanced, (0,0), P_SHARP)
    final = cv2.addWeighted(palm_enhanced, 1.8, p_blurred, -0.8, 0)
    return final

def compute_vein_from_gray(gray, V_BLUR_KERNEL=(3,3), V_CONTRAST=15.0, V_SHARP=10.0):
    gray_vein = cv2.GaussianBlur(gray, V_BLUR_KERNEL, 0)
    clahe_v_local = cv2.createCLAHE(clipLimit=V_CONTRAST, tileGridSize=(16,16))
    v_local = clahe_v_local.apply(gray_vein)
    clahe_v_broad = cv2.createCLAHE(clipLimit=float(V_CONTRAST/1.5), tileGridSize=(32,32))
    vein_enhanced = clahe_v_broad.apply(v_local)
    v_blurred = cv2.GaussianBlur(vein_enhanced, (0,0), V_SHARP)
    final = cv2.addWeighted(vein_enhanced, 1.5, v_blurred, -0.5, 0)
    return final

# ---------------- Embedding extraction ----------------
def gather_files(dataset_root):
    subjects = discover_subject_dirs(dataset_root)
    out = {m: [] for m in MODALITIES}
    for s in subjects:
        sid = extract_subject_id(s)
        for m in MODALITIES:
            folder = os.path.join(s, m)
            if m == "fingerprint":
                # fingerprints are .npy files
                if os.path.isdir(folder):
                    for f in sorted(os.listdir(folder)):
                        if f.lower().endswith('.npy'):
                            out[m].append({'subject': sid, 'path': os.path.join(folder,f)})
            else:
                imgs = list_images(folder)
                for p in imgs:
                    out[m].append({'subject': sid, 'path': p})
    return out

def compute_embeddings(items, modality, models):
    results = []
    if modality == "fingerprint":
        for it in items:
            p = it['path']
            try:
                arr = np.load(p, allow_pickle=True)
            except Exception as e:
                warnings.warn(f"Fingerprint load failed {p}: {e}"); continue
            # try to extract numeric vector
            if isinstance(arr, np.ndarray) and arr.dtype == object:
                if arr.size==1 and isinstance(arr.item(), (np.ndarray, list)):
                    vec = np.asarray(arr.item(), dtype=np.float32).ravel()
                else:
                    warnings.warn(f"Fingerprint file {p} contains non-numeric object array; skipping.")
                    continue
            else:
                vec = np.asarray(arr, dtype=np.float32).ravel()
            if vec.size==0:
                warnings.warn(f"Fingerprint {p} empty; skipping"); continue
            vec = vec / (np.linalg.norm(vec)+1e-10)
            results.append({'subject': it['subject'], 'path': p, 'embedding': vec})
        return results

    if modality == "face":
        backbone = models.get('face')
        if backbone is None:
            raise RuntimeError("Face model not loaded")
        backbone.eval()
        with torch.no_grad():
            for it in items:
                p = it['path']
                img = cv2.imread(p)
                if img is None:
                    warnings.warn(f"Could not read {p}"); continue
                rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                resized = cv2.resize(rgb, (FACE_IMG_SIZE[1], FACE_IMG_SIZE[0]))
                arr = resized.astype('float32')/255.0
                t = torch.from_numpy(arr).permute(2,0,1).unsqueeze(0).float().to(DEVICE)
                emb = backbone(t).cpu().numpy().ravel()
                emb = emb/(np.linalg.norm(emb)+1e-10)
                results.append({'subject': it['subject'], 'path': p, 'embedding': emb})
        return results

    if modality in ("palmprint","palmvein"):
        model = models.get(modality)
        if model is None:
            raise RuntimeError(f"{modality} model not loaded")
        model.eval()
        with torch.no_grad():
            for it in items:
                p = it['path']
                gray = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
                if gray is None:
                    warnings.warn(f"Could not read {p}"); continue
                proc = compute_palmprint_from_gray(gray) if modality=="palmprint" else compute_vein_from_gray(gray)
                pil = Image.fromarray(proc.astype('uint8'), mode='L')
                pil = pil.resize((128,171), Image.BILINEAR)
                arr = np.array(pil).astype('float32')/255.0
                arr = (arr - 0.5)/0.5
                t = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0).float().to(DEVICE)
                emb = model(t).cpu().numpy().ravel()
                emb = emb/(np.linalg.norm(emb)+1e-10)
                results.append({'subject': it['subject'], 'path': p, 'embedding': emb})
        return results

    raise RuntimeError("Unknown modality")

# ---------------- Single-modality verification metrics ----------------
def compute_similarity_matrix(emb_list):
    if len(emb_list) == 0: return np.array([]), np.array([]), []
    X = np.vstack([e['embedding'] for e in emb_list])
    names = [e['path'] for e in emb_list]
    subs = [e['subject'] for e in emb_list]
    sims = np.dot(X, X.T)
    scores = []
    labels = []
    meta = []
    n = len(emb_list)
    for i in range(n):
        for j in range(i+1, n):
            scores.append(float(sims[i,j]))
            labels.append(int(subs[i] == subs[j]))
            meta.append((subs[i], names[i], subs[j], names[j]))
    return np.array(scores), np.array(labels), meta

def compute_rates_at_threshold(scores, labels, thr):
    accepts = scores >= thr
    genuine = labels==1
    impostor = labels==0
    ng = genuine.sum(); ni = impostor.sum()
    FAR = ((accepts & impostor).sum() / ni) if ni>0 else float('nan')
    FRR = ((~accepts & genuine).sum() / ng) if ng>0 else float('nan')
    TAR = 1.0 - FRR if not math.isnan(FRR) else float('nan')
    return FAR, FRR, TAR

def compute_eer_from_scores(scores, labels):
    """
    Robust EER computation using sklearn's roc_curve.
    Returns:
      eer (float or nan),
      threshold_at_eer (float or nan),
      FARs (np.array) = fpr from roc_curve,
      FRRs (np.array) = fnr = 1 - tpr,
      thresholds (np.array) = thresholds from roc_curve
    """
    scores = np.asarray(scores)
    labels = np.asarray(labels).astype(int)

    # Need both positive (1) and negative (0) labels
    if labels.size == 0 or len(np.unique(labels)) < 2:
        return float('nan'), float('nan'), np.array([]), np.array([]), np.array([])

    # Compute ROC curve (fpr = FAR, tpr = 1 - FRR)
    fpr, tpr, ths = metrics.roc_curve(labels, scores)
    fnr = 1.0 - tpr

    # Find threshold where |FPR - FNR| is minimal
    abs_diffs = np.abs(fpr - fnr)
    idx = int(np.argmin(abs_diffs))

    eer = float((fpr[idx] + fnr[idx]) / 2.0)
    thr_at_eer = float(ths[idx])

    return eer, thr_at_eer, fpr, fnr, ths

# ---------------- Team fusion evaluation (per-pair) ----------------
def make_templates_mean(emb_list):
    by_sub = defaultdict(list)
    for e in emb_list:
        by_sub[e['subject']].append(e['embedding'])
    templates = {}
    for sid, mats in by_sub.items():
        mat = np.vstack(mats)
        v = mat.mean(axis=0)
        templates[sid] = v / (np.linalg.norm(v)+1e-10)
    return templates

def generate_trials_team(listA, listB, templatesA, templatesB):
    # genuine: probes both from claimed subject
    # impostor: probes both from same impostor subject T != claimed
    trials = []
    samplesA_by_sub = defaultdict(list)
    for a in listA: samplesA_by_sub[a['subject']].append(a)
    samplesB_by_sub = defaultdict(list)
    for b in listB: samplesB_by_sub[b['subject']].append(b)
    subjects = sorted(set(templatesA.keys()) & set(templatesB.keys()))
    for claimed in subjects:
        tmplA = templatesA[claimed]; tmplB = templatesB[claimed]
        # genuine pairs
        for a in samplesA_by_sub.get(claimed,[]):
            for b in samplesB_by_sub.get(claimed,[]):
                sA = float(np.dot(a['embedding'], tmplA))
                sB = float(np.dot(b['embedding'], tmplB))
                trials.append({'claimed':claimed, 'probeA_sub':a['subject'], 'probeA_path':a['path'],
                               'probeB_sub':b['subject'], 'probeB_path':b['path'],
                               'scoreA':sA, 'scoreB':sB, 'label':1})
        # impostor pairs: pick all T != claimed
        for impostor in subjects:
            if impostor == claimed: continue
            for a in samplesA_by_sub.get(impostor,[]):
                for b in samplesB_by_sub.get(impostor,[]):
                    sA = float(np.dot(a['embedding'], tmplA))
                    sB = float(np.dot(b['embedding'], tmplB))
                    trials.append({'claimed':claimed, 'probeA_sub':a['subject'], 'probeA_path':a['path'],
                                   'probeB_sub':b['subject'], 'probeB_path':b['path'],
                                   'scoreA':sA, 'scoreB':sB, 'label':0})
    df = pd.DataFrame(trials)
    return df

def evaluate_team_trials(df, thresholds):
    out = {}
    df = df.copy()
    df['scoreA_scaled'] = (df['scoreA'] + 1.0)/2.0
    df['scoreB_scaled'] = (df['scoreB'] + 1.0)/2.0
    df['avg_raw'] = (df['scoreA'] + df['scoreB'])/2.0
    df['avg_scaled'] = (df['scoreA_scaled'] + df['scoreB_scaled'])/2.0
    # metrics for avg_scaled
    scores = df['avg_scaled'].values; labels = df['label'].values.astype(int)
    try:
        auc = float(metrics.roc_auc_score(labels, scores))
    except Exception:
        auc = float('nan')
    # Guard: ensure both classes present
    if len(np.unique(labels)) < 2:
        eer, thr_eer, FARs, FRRs, ths = float('nan'), float('nan'), np.array([]), np.array([]), np.array([])
    else:
        eer, thr_eer, FARs, FRRs, ths = compute_eer_from_scores(scores, labels)
    out['avg_scaled'] = {'AUC':auc, 'EER':eer, 'EER_thr':thr_eer, 'FARs':FARs, 'FRRs':FRRs, 'ths':ths}
    # create per-threshold rates for avg_scaled
    records = []
    for thr in thresholds:
        FAR, FRR, TAR = compute_rates_at_threshold(scores, labels, thr)
        records.append({'threshold':thr, 'FAR':FAR, 'FRR':FRR, 'TAR':TAR})
    out['avg_scaled_rates'] = pd.DataFrame(records)
    # decision-level AND/OR using per-modality scaled scores
    and_rows=[]; or_rows=[]
    for thr in thresholds:
        accepts_and = (df['scoreA_scaled'] >= thr) & (df['scoreB_scaled'] >= thr)
        accepts_or = (df['scoreA_scaled'] >= thr) | (df['scoreB_scaled'] >= thr)
        ng = int((df['label']==1).sum()); ni = int((df['label']==0).sum())
        fa_and = int(((accepts_and) & (df['label']==0)).sum())
        fr_and = int((~accepts_and & (df['label']==1)).sum())
        FAR_and = fa_and/ni if ni>0 else float('nan'); FRR_and = fr_and/ng if ng>0 else float('nan'); TAR_and = 1.0 - FRR_and if not math.isnan(FRR_and) else float('nan')
        and_rows.append({'threshold':thr,'FAR':FAR_and,'FRR':FRR_and,'TAR':TAR_and})
        fa_or = int(((accepts_or) & (df['label']==0)).sum())
        fr_or = int((~accepts_or & (df['label']==1)).sum())
        FAR_or = fa_or/ni if ni>0 else float('nan'); FRR_or = fr_or/ng if ng>0 else float('nan'); TAR_or = 1.0 - FRR_or if not math.isnan(FRR_or) else float('nan')
        or_rows.append({'threshold':thr,'FAR':FAR_or,'FRR':FRR_or,'TAR':TAR_or})
    out['AND_rates'] = pd.DataFrame(and_rows)
    out['OR_rates'] = pd.DataFrame(or_rows)
    out['trials'] = df
    return out

# ---------------- plotting ----------------
def plot_hist(scores_g, scores_i, outp, title):
    plt.figure(figsize=(6,4))
    plt.hist(scores_g, bins=60, alpha=0.7, label=f'genuine (n={len(scores_g)})')
    plt.hist(scores_i, bins=60, alpha=0.6, label=f'impostor (n={len(scores_i)})')
    plt.legend(); plt.title(title); plt.xlabel("Score"); plt.ylabel("Count"); plt.tight_layout(); plt.savefig(outp, dpi=150); plt.close()

def plot_roc(scores, labels, outp, title):
    try:
        fpr, tpr, _ = metrics.roc_curve(labels.astype(int), scores)
        auc = metrics.roc_auc_score(labels.astype(int), scores)
    except Exception:
        fpr = tpr = []; auc = float('nan')
    plt.figure(figsize=(6,6))
    if len(fpr)>0:
        plt.plot(fpr,tpr,'-b',label=f"AUC={auc:.4f}")
    plt.plot([0,1],[0,1],'--',color='gray')
    plt.title(title); plt.xlabel("FPR"); plt.ylabel("TPR"); plt.legend(); plt.grid(True); plt.tight_layout(); plt.savefig(outp, dpi=150); plt.close()

def plot_det(labels, scores, outp, title):
    try:
        fpr, tpr, _ = metrics.roc_curve(labels.astype(int), scores)
        fnr = 1 - tpr
        eps = 1e-9
        fpr = np.clip(fpr, eps, 1-eps); fnr = np.clip(fnr, eps, 1-eps)
        norm_fpr = stats.norm.ppf(fpr); norm_fnr = stats.norm.ppf(fnr)
        plt.figure(figsize=(6,6)); plt.plot(norm_fpr, norm_fnr, '-b'); plt.title(title)
        plt.xlabel('False Alarm (normal deviate)'); plt.ylabel('Miss (normal deviate)'); plt.grid(True); plt.tight_layout(); plt.savefig(outp, dpi=150); plt.close()
    except Exception:
        pass

# ---------------- Main ----------------
def main():
    print("Device:", DEVICE)
    files_by_mod = gather_files_by_modality_fn(DATASET_DIR)
    for m in MODALITIES:
        print(f"Found {len(files_by_mod.get(m,[]))} files for modality {m}")

    # load models if available
    models = {}
    if FACE_BACKBONE_PATH and os.path.exists(FACE_BACKBONE_PATH):
        print("Loading face backbone..."); face_model = BackboneEncoder(embedding_dim=EMBED_DIM_FACE).to(DEVICE)
        try: load_state_dict_safe(face_model, FACE_BACKBONE_PATH, DEVICE); models['face'] = face_model; print("Loaded face model")
        except Exception as e: print("Face load failed:", e)
    if PALMVEIN_MODEL_PATH and os.path.exists(PALMVEIN_MODEL_PATH):
        print("Loading palmvein model..."); pv = ResNetEmbedding(embedding_dim=EMBED_DIM_PALM).to(DEVICE)
        try: load_state_dict_safe(pv, PALMVEIN_MODEL_PATH, DEVICE); models['palmvein']=pv; print("Loaded palmvein")
        except Exception as e: print("Palmvein load failed:", e)
    if PALMPRINT_MODEL_PATH and os.path.exists(PALMPRINT_MODEL_PATH):
        print("Loading palmprint model..."); pp = ResNetEmbedding(embedding_dim=EMBED_DIM_PALM).to(DEVICE)
        try: load_state_dict_safe(pp, PALMPRINT_MODEL_PATH, DEVICE); models['palmprint']=pp; print("Loaded palmprint")
        except Exception as e: print("Palmprint load failed:", e)

    # compute embeddings for each modality
    embeddings = {}
    for m in MODALITIES:
        print(f"\nExtracting embeddings for modality: {m}")
        try:
            embs = compute_embeddings(files_by_mod.get(m,[]), m, models)
            embeddings[m] = embs
            print(f" -> {len(embs)} embeddings for {m}")
            # save cached embeddings (optional)
            np.savez_compressed(os.path.join(OUTPUT_DIR, f"embeddings_{m}.npz"), *[e['embedding'] for e in embs])
        except Exception as e:
            print(f"Error extracting {m}: {e}")
            embeddings[m] = []

    # ---------------- single-modality verification ----------------
    doc = Document() if Document else None
    if doc:
        doc.add_heading("Per-modality verification results", level=1)
        doc.add_paragraph(f"Generated: {time.ctime()}")

    single_summary = []
    for m in MODALITIES:
        embs = embeddings.get(m, [])
        print(f"\nComputing single-modality verification for: {m} (n={len(embs)})")
        if len(embs) < 2:
            print("Not enough samples, skip"); continue
        scores, labels, meta = compute_similarity_matrix(embs)
        if scores.size == 0:
            print("No pair scores"); continue
        # AUC
        try:
            auc = float(metrics.roc_auc_score(labels.astype(int), scores))
        except Exception:
            auc = float('nan')
        # EER with guard
        n_genuine = int((labels==1).sum()); n_impostor = int((labels==0).sum())
        print(f"  Pairs: genuine={n_genuine}, impostor={n_impostor}")
        if n_genuine == 0 or n_impostor == 0:
            print("  Cannot compute EER (missing genuine or impostor pairs). Setting EER to NaN.")
            eer = float('nan'); thr_eer = float('nan'); FARs = np.array([]); FRRs = np.array([]); ths = np.array([])
        else:
            eer, thr_eer, FARs, FRRs, ths = compute_eer_from_scores(scores, labels)
        # rates at requested thresholds (apply thresholds to raw cosine in [-1,1] -> user threshold expected in [0,1];
        # here we map threshold t in [0,1] to raw threshold raw_t = t*2 - 1)
        recs = []
        for t in THRESHOLDS:
            raw_t = t*2.0 - 1.0
            FAR, FRR, TAR = compute_rates_at_threshold(scores, labels, raw_t)
            recs.append({'threshold':t, 'FAR':FAR, 'FRR':FRR, 'TAR':TAR})
        df_rates = pd.DataFrame(recs)
        # save
        mod_dir = ensure_dir(os.path.join(OUTPUT_DIR, "single_modal", m))
        pd.DataFrame(meta, columns=['subA','pathA','subB','pathB']).assign(similarity=scores).to_csv(os.path.join(mod_dir,"pairwise_scores.csv"), index=False)
        df_rates.to_csv(os.path.join(mod_dir,"rates_at_thresholds.csv"), index=False)
        plot_hist(scores[labels==1], scores[labels==0], os.path.join(mod_dir,"hist.png"), f"{m} score histogram (single)")
        plot_roc(scores, labels, os.path.join(mod_dir,"roc.png"), f"{m} ROC (single)")
        plot_det(labels, scores, os.path.join(mod_dir,"det.png"), f"{m} DET (single)")
        single_summary.append({'modality':m, 'n_pairs':len(scores), 'AUC':auc, 'EER':eer, 'EER_thr':thr_eer,
                               'rates_csv': os.path.join(mod_dir,"rates_at_thresholds.csv"),
                               'pairwise_csv': os.path.join(mod_dir,"pairwise_scores.csv"),
                               'hist': os.path.join(mod_dir,"hist.png"),
                               'roc': os.path.join(mod_dir,"roc.png"),
                               'det': os.path.join(mod_dir,"det.png")})
        if doc:
            doc.add_heading(f"Modality: {m}", level=2)
            doc.add_paragraph(f"Pairs: {len(scores)}, AUC={auc:.4f}, EER={eer if not math.isnan(eer) else 'NaN'} (thr={thr_eer if not math.isnan(thr_eer) else 'NaN'})")
            try:
                doc.add_paragraph("ROC:"); doc.add_picture(os.path.join(mod_dir,"roc.png"), width=Inches(4.5))
                doc.add_paragraph("DET:"); doc.add_picture(os.path.join(mod_dir,"det.png"), width=Inches(4.5))
            except Exception as e:
                doc.add_paragraph(f"(Could not include plots: {e})")

    # ---------------- team fusion for pairs ----------------
    pair_summary = []
    pairs = []
    for i in range(len(MODALITIES)):
        for j in range(i+1, len(MODALITIES)):
            pairs.append((MODALITIES[i], MODALITIES[j]))
    if doc:
        doc.add_heading("Team fusion results (pairs)", level=1)
    for (A,B) in pairs:
        listA = embeddings.get(A,[]); listB = embeddings.get(B,[])
        print(f"\nEvaluating team {A} + {B}  (nA={len(listA)}, nB={len(listB)})")
        if len(listA)==0 or len(listB)==0:
            print("Skipping pair due to missing embeddings."); continue
        templatesA = make_templates_mean(listA)
        templatesB = make_templates_mean(listB)
        df_trials = generate_trials_team(listA, listB, templatesA, templatesB)
        if df_trials.shape[0] == 0:
            print("No trials generated, skip"); continue
        pair_dir = ensure_dir(os.path.join(OUTPUT_DIR, "team_pairs", f"{A}_plus_{B}"))
        df_trials.to_csv(os.path.join(pair_dir, "team_trials.csv"), index=False)
        res = evaluate_team_trials(df_trials, THRESHOLDS)
        # save avg_scaled rates and AND/OR CSVs and plots
        res['avg_scaled_rates'].to_csv(os.path.join(pair_dir,"avg_scaled_rates.csv"), index=False)
        res['AND_rates'].to_csv(os.path.join(pair_dir,"AND_rates.csv"), index=False)
        res['OR_rates'].to_csv(os.path.join(pair_dir,"OR_rates.csv"), index=False)
        # plots
        scores = res['trials']['avg_scaled'].values; labels = res['trials']['label'].values
        plot_hist(scores[labels==1], scores[labels==0], os.path.join(pair_dir,"hist_avg_scaled.png"), f"{A}+{B} avg_scaled hist")
        plot_roc(scores, labels, os.path.join(pair_dir,"roc_avg_scaled.png"), f"{A}+{B} avg_scaled ROC")
        plot_det(labels, scores, os.path.join(pair_dir,"det_avg_scaled.png"), f"{A}+{B} avg_scaled DET")
        # compute summary metrics with guard
        ng = int((labels==1).sum()); ni = int((labels==0).sum())
        if ng == 0 or ni == 0:
            print(f"  Cannot compute team EER for {A}+{B} (missing genuine or impostor trials).")
            auc = float('nan'); eer = float('nan'); thr_eer = float('nan')
        else:
            try:
                auc = float(metrics.roc_auc_score(labels.astype(int), scores))
            except Exception:
                auc = float('nan')
            eer, thr_eer, FARs, FRRs, ths = compute_eer_from_scores(scores, labels)
        pair_summary.append({'team':f"{A}+{B}", 'n_trials': len(df_trials), 'AUC':auc, 'EER':eer, 'EER_thr':thr_eer,
                             'avg_scaled_rates': os.path.join(pair_dir,"avg_scaled_rates.csv"),
                             'AND_csv': os.path.join(pair_dir,"AND_rates.csv"),
                             'OR_csv': os.path.join(pair_dir,"OR_rates.csv"),
                             'hist': os.path.join(pair_dir,"hist_avg_scaled.png"),
                             'roc': os.path.join(pair_dir,"roc_avg_scaled.png"),
                             'det': os.path.join(pair_dir,"det_avg_scaled.png"),
                             'trials_csv': os.path.join(pair_dir,"team_trials.csv")})
        if doc:
            doc.add_heading(f"Team: {A} + {B}", level=2)
            doc.add_paragraph(f"Trials: {len(df_trials)}, AUC={auc if not math.isnan(auc) else 'NaN'}, EER={eer if not math.isnan(eer) else 'NaN'} (thr={thr_eer if not math.isnan(thr_eer) else 'NaN'})")
            try:
                doc.add_paragraph("ROC:"); doc.add_picture(os.path.join(pair_dir,"roc_avg_scaled.png"), width=Inches(4.5))
            except Exception as e:
                doc.add_paragraph(f"(Could not include images: {e})")

    # Save overall summaries
    pd.DataFrame(single_summary).to_csv(os.path.join(OUTPUT_DIR,"single_modality_summary.csv"), index=False)
    pd.DataFrame(pair_summary).to_csv(os.path.join(OUTPUT_DIR,"team_pair_summary.csv"), index=False)

    # finalize Word report
    if doc:
        doc.add_heading("Notes", level=1)
        doc.add_paragraph(
            "This report contains per-modality verification (sample-level pairwise comparisons) and per-team "
            "fusion evaluations. Single-modality thresholds in the rates CSV are produced by mapping user thresholds "
            "in [0,1] to raw cosine thresholds via raw = t*2 - 1. Team fusion uses avg_scaled fusion and decision-level AND/OR."
        )
        doc.save(os.path.join(OUTPUT_DIR,"results_models_and_pairs.docx"))

    print("\nDone. Results saved in", os.path.abspath(OUTPUT_DIR))

# ---------- small utility wrappers ----------
def gather_files_by_modality_fn(dataset_root):
    subs = discover_subject_dirs(dataset_root)
    out = {m: [] for m in MODALITIES}
    for s in subs:
        sid = extract_subject_id(s)
        for m in MODALITIES:
            folder = os.path.join(s, m)
            if m == "fingerprint":
                if os.path.isdir(folder):
                    for f in sorted(os.listdir(folder)):
                        if f.lower().endswith('.npy'):
                            out[m].append({'subject': sid, 'path': os.path.join(folder,f)})
            else:
                imgs = list_images(folder)
                for p in imgs:
                    out[m].append({'subject': sid, 'path': p})
    return out

# reuse earlier functions names
gather_files_by_modality_fn = gather_files_by_modality_fn
compute_embeddings_for_list = compute_embeddings

if __name__ == "__main__":
    main()