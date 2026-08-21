#!/usr/bin/env python3
"""
evaluate_team_fusion_fixed.py

Fixed team-fusion evaluator with OPTIMAL WEIGHT FINDING:
 - includes palm enhancement helpers
 - finds fingerprint .npy files
 - extracts numeric fingerprint vectors from object .npy containers
 - performs a grid-search to find optimal score fusion weights minimizing EER
 - computes team-level FAR/FRR/EER/TAR for weighted fusion strategies
Save as evaluate_team_fusion_fixed.py and run: python evaluate_team_fusion_fixed.py
"""
import os, sys, math, time, warnings
from collections import defaultdict
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
import cv2
import torch
import torch.nn.functional as F
import torchvision.models as models
import torch.nn as nn
from sklearn import metrics
from scipy import stats

try:
    from docx import Document
    from docx.shared import Inches
except Exception:
    Document = None

# ---------------- USER CONFIG ----------------
DATASET_DIR = "biometric_dataset"
FACE_BACKBONE_PATH = "embedding_backbone_arcface.pt"
PALMVEIN_MODEL_PATH = "embedding_palmvein.pth"
PALMPRINT_MODEL_PATH = "embedding_palmprint.pth"

OUTPUT_DIR = "evaluation_results/team_fusion_results_fixed"
os.makedirs(OUTPUT_DIR, exist_ok=True)

THRESHOLDS_TO_REPORT = [0.1,0.2,0.3,0.4,0.5,0.56,0.7,0.8,0.9,1.0]

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
FACE_IMG_SIZE = (224,224)
EMBED_DIM_FACE = 128
EMBED_DIM_PALM = 128

MODALITIES = {"face":"face","palmprint":"palmprint","palmvein":"palmvein","fingerprint":"fingerprint"}
# ------------------------------------------------

# ---------------- model classes ----------------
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
        x = self.fc(x); x = self.bn_fc(x); return torch.nn.functional.normalize(x, p=2, dim=1)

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

# ---------- utilities ----------
def load_state_dict_safe(model, path, device):
    state = torch.load(path, map_location=device)
    if isinstance(state, dict) and any(k in state for k in ("state_dict","model_state_dict","model","checkpoint")):
        for key in ("state_dict","model_state_dict","model","checkpoint"):
            if key in state and isinstance(state[key], dict):
                state = state[key]; break
    if isinstance(state, dict) and any(k.startswith('module.') for k in state.keys()):
        state = {k.replace('module.',''):v for k,v in state.items()}
    try:
        model.load_state_dict(state)
    except Exception:
        stripped={}
        if isinstance(state, dict):
            for k,v in state.items():
                new_k=k
                for p in ("backbone.","embedding_network.","encoder."):
                    if new_k.startswith(p): new_k=new_k[len(p):]
                if new_k.startswith("module."): new_k=new_k[len("module."):]
                stripped[new_k]=v
            model.load_state_dict(stripped)

IMG_EXTS = ('.jpg','.jpeg','.png','.bmp','.tiff')
def list_image_files(folder):
    if not os.path.isdir(folder): return []
    return sorted([os.path.join(folder,f) for f in os.listdir(folder) if f.lower().endswith(IMG_EXTS)])

def list_fingerprint_files(folder):
    if not os.path.isdir(folder): return []
    return sorted([os.path.join(folder,f) for f in os.listdir(folder) if f.lower().endswith('.npy')])

def discover_subject_dirs(dataset_root):
    subs = [d for d in os.listdir(dataset_root) if os.path.isdir(os.path.join(dataset_root,d)) and d.startswith("person_")]
    return sorted([os.path.join(dataset_root,s) for s in subs])

def extract_subject_id_from_folder(folder):
    try: return int(os.path.basename(folder).split('_')[-1])
    except: return os.path.basename(folder)

# ---------- palm/vein enhancement (copied) ----------
def compute_palmprint_from_gray(gray, P_CONTRAST=5.0, P_SHARP=10.0):
    clahe_p_local = cv2.createCLAHE(clipLimit=P_CONTRAST, tileGridSize=(8, 8))
    p_local = clahe_p_local.apply(gray.copy())
    clahe_p_broad = cv2.createCLAHE(clipLimit=float(P_CONTRAST / 1.5), tileGridSize=(16, 16))
    palm_enhanced = clahe_p_broad.apply(p_local)
    p_blurred = cv2.GaussianBlur(palm_enhanced, (0, 0), P_SHARP)
    final_palmprint = cv2.addWeighted(palm_enhanced, 1.8, p_blurred, -0.8, 0)
    return final_palmprint

def compute_vein_from_gray(gray, V_BLUR_KERNEL=(3,3), V_CONTRAST=15.0, V_SHARP=10.0):
    gray_vein = cv2.GaussianBlur(gray, V_BLUR_KERNEL, 0)
    clahe_v_local = cv2.createCLAHE(clipLimit=V_CONTRAST, tileGridSize=(16, 16))
    v_local = clahe_v_local.apply(gray_vein)
    clahe_v_broad = cv2.createCLAHE(clipLimit=float(V_CONTRAST / 1.5), tileGridSize=(32, 32))
    vein_enhanced = clahe_v_broad.apply(v_local)
    v_blurred = cv2.GaussianBlur(vein_enhanced, (0, 0), V_SHARP)
    final_vein = cv2.addWeighted(vein_enhanced, 1.5, v_blurred, -0.5, 0)
    return final_vein

# ---------- numeric extractor for fingerprint .npy ----------
def try_extract_numeric_from_numpy(obj):
    import numpy as np
    if obj is None:
        raise ValueError("None")
    if isinstance(obj, np.ndarray):
        if obj.dtype != object:
            return np.asarray(obj, dtype=np.float32).ravel()
        if obj.size == 1:
            return try_extract_numeric_from_numpy(obj.item())
        for el in obj.flat:
            try:
                return try_extract_numeric_from_numpy(el)
            except Exception:
                continue
        raise ValueError("No numeric in object ndarray")
    if isinstance(obj, (list, tuple)):
        try:
            arr = np.asarray(obj, dtype=np.float32)
            if arr.dtype.kind in 'fiu':
                return arr.ravel()
        except Exception:
            pass
        for el in obj:
            try:
                return try_extract_numeric_from_numpy(el)
            except Exception:
                continue
        raise ValueError("No numeric in list/tuple")
    if isinstance(obj, dict):
        for k in ('embedding','vector','template','features','data','arr','vec'):
            if k in obj:
                return try_extract_numeric_from_numpy(obj[k])
        for v in obj.values():
            try:
                return try_extract_numeric_from_numpy(v)
            except Exception:
                continue
        raise ValueError("No numeric in dict")
    if isinstance(obj, (int, float, np.floating, np.integer)):
        return np.array([float(obj)], dtype=np.float32)
    if isinstance(obj, bytes):
        if len(obj) % 4 == 0:
            try:
                return np.frombuffer(obj, dtype=np.float32)
            except Exception:
                pass
        raise ValueError("bytes could not be interpreted as float32")
    raise ValueError(f"Unsupported type: {type(obj)}")

# ---------- gather files ----------
def gather_files_by_modality(dataset_root):
    subs = discover_subject_dirs(dataset_root)
    out = {m: [] for m in MODALITIES.keys()}
    for s in subs:
        sid = extract_subject_id_from_folder(s)
        for mod, subfolder in MODALITIES.items():
            folder = os.path.join(s, subfolder)
            if mod == 'fingerprint':
                files = list_fingerprint_files(folder)
            else:
                files = list_image_files(folder)
            for f in files:
                out[mod].append({'subject': sid, 'path': f})
    return out

# ---------- compute embeddings ----------
def compute_embeddings_for_list(items, modality, models_dict, device):
    results = []
    if modality == "fingerprint":
        for it in items:
            p = it['path']
            try:
                data = np.load(p, allow_pickle=True)
                if isinstance(data, dict):
                    vec = next(iter(data.values())) if len(data) > 0 else None
                else:
                    vec = data
                vec = np.asarray(vec, dtype=np.float32).flatten()
                if vec.size <= 1:
                    warnings.warn(f"Skipping {p}: Loaded vector size is {vec.size}. Check file format.")
                    continue
                vec = vec / (np.linalg.norm(vec) + 1e-10)
                results.append({'subject': it['subject'], 'path': p, 'embedding': vec})
            except Exception as e:
                warnings.warn(f"Failed to load fingerprint file {p}: {e}")
        return results
    
    if modality == "face":
        backbone = models_dict.get('face')
        if backbone is None: raise RuntimeError("Face model missing")
        backbone.eval()
        with torch.no_grad():
            for it in items:
                p = it['path']; img = cv2.imread(p)
                if img is None: warnings.warn(f"Failed to read {p}"); continue
                rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB); resized = cv2.resize(rgb, (FACE_IMG_SIZE[1], FACE_IMG_SIZE[0]))
                arr = resized.astype('float32')/255.0; t = torch.from_numpy(arr).permute(2,0,1).unsqueeze(0).float().to(device)
                emb = backbone(t).cpu().numpy().ravel(); emb = emb / (np.linalg.norm(emb)+1e-10)
                results.append({'subject': it['subject'], 'path': p, 'embedding': emb})
        return results

    if modality in ("palmprint","palmvein"):
        model = models_dict.get(modality)
        if model is None: raise RuntimeError(f"{modality} model missing")
        model.eval()
        with torch.no_grad():
            for it in items:
                p = it['path']; gray = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
                if gray is None: warnings.warn(f"Failed to read {p}"); continue
                proc = compute_palmprint_from_gray(gray) if modality=="palmprint" else compute_vein_from_gray(gray)
                pil = Image.fromarray(proc.astype('uint8'), mode='L'); pil = pil.resize((128,171), Image.BILINEAR)
                arr = np.array(pil).astype('float32')/255.0; arr = (arr - 0.5)/0.5
                t = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0).float().to(device)
                emb = model(t).cpu().numpy().ravel(); emb = emb / (np.linalg.norm(emb)+1e-10)
                results.append({'subject': it['subject'], 'path': p, 'embedding': emb})
        return results

    raise RuntimeError("Unknown modality")

# ---------- team trial generation & evaluation ----------
def cosine(a,b):
    return float(np.dot(a,b) / ((np.linalg.norm(a)+1e-10)*(np.linalg.norm(b)+1e-10)))

def make_templates(emb_list):
    by_sub = defaultdict(list)
    for e in emb_list:
        by_sub[e['subject']].append(e['embedding'])
    templates = {}
    for sid, mats in by_sub.items():
        mat = np.vstack(mats)
        mean = mat.mean(axis=0)
        templates[sid] = mean / (np.linalg.norm(mean)+1e-10)
    return templates

def generate_team_trials(listA, listB, templatesA, templatesB):
    trials=[]
    sampA = defaultdict(list); sampB = defaultdict(list)
    for a in listA: sampA[a['subject']].append(a)
    for b in listB: sampB[b['subject']].append(b)
    subjects = sorted(set(templatesA.keys()) & set(templatesB.keys()))
    for claimed in subjects:
        tmplA = templatesA[claimed]; tmplB = templatesB[claimed]
        for a in sampA.get(claimed,[]):
            for b in sampB.get(claimed,[]):
                trials.append({'claimed':claimed,'probeA_sub':a['subject'],'probeA_path':a['path'],
                               'probeB_sub':b['subject'],'probeB_path':b['path'],
                               'scoreA':cosine(a['embedding'],tmplA),'scoreB':cosine(b['embedding'],tmplB),'label':1})
        for impostor in subjects:
            if impostor == claimed: continue
            for a in sampA.get(impostor,[]):
                for b in sampB.get(impostor,[]):
                    trials.append({'claimed':claimed,'probeA_sub':a['subject'],'probeA_path':a['path'],
                                   'probeB_sub':b['subject'],'probeB_path':b['path'],
                                   'scoreA':cosine(a['embedding'],tmplA),'scoreB':cosine(b['embedding'],tmplB),'label':0})
    return pd.DataFrame(trials)

def evaluate_fusion(df_trials, thresholds_list):
    out = {}
    df = df_trials.copy()
    df['scoreA_scaled'] = (df['scoreA'].values + 1.0) / 2.0
    df['scoreB_scaled'] = (df['scoreB'].values + 1.0) / 2.0
    df['avg_raw'] = (df['scoreA'].values + df['scoreB'].values) / 2.0
    df['sum_raw'] = (df['scoreA'].values + df['scoreB'].values)

    labels = df['label'].values.astype(int)
    
    # Grid Search Optimization loop to identify weights minimizing Equal Error Rate (EER)
    best_eer = 1.0
    best_w = 0.5
    best_thr_eer = 0.5
    
    try:
        # Sweep weights from 0.0 to 1.0 in steps of 0.01
        for w in np.linspace(0.0, 1.0, 101):
            fused_scores = w * df['scoreA_scaled'].values + (1.0 - w) * df['scoreB_scaled'].values
            fpr, tpr, ths = metrics.roc_curve(labels, fused_scores)
            fnr = 1 - tpr
            idx = np.nanargmin(np.abs(fpr - fnr))
            current_eer = float((fpr[idx] + fnr[idx]) / 2.0)
            
            if current_eer < best_eer:
                best_eer = current_eer
                best_w = w
                best_thr_eer = float(ths[idx])
                
        # Apply the identified optimal weights to establish final evaluation configurations
        df['weighted_scaled'] = best_w * df['scoreA_scaled'].values + (1.0 - best_w) * df['scoreB_scaled'].values
        auc = float(metrics.roc_auc_score(labels, df['weighted_scaled'].values))
    except Exception:
        best_w = 0.5
        df['weighted_scaled'] = 0.5 * df['scoreA_scaled'].values + 0.5 * df['scoreB_scaled'].values
        auc = float('nan'); best_eer = float('nan'); best_thr_eer = float('nan')

    out['weighted_scaled_metrics'] = {'AUC': auc, 'EER': best_eer, 'EER_thr': best_thr_eer, 'weightA': best_w}
    
    # compute rates at requested thresholds for optimized weighted scores
    rates = []
    for thr in thresholds_list:
        accepts = df['weighted_scaled'].values >= thr
        ng = int((df['label']==1).sum()); ni = int((df['label']==0).sum())
        fa = int(((accepts & (df['label']==0)).sum()))
        fr = int(((~accepts & (df['label']==1)).sum()))
        FAR = fa/ni if ni>0 else float('nan'); FRR = fr/ng if ng>0 else float('nan'); TAR = 1.0 - FRR if not math.isnan(FRR) else float('nan')
        rates.append({'threshold':thr,'FAR':FAR,'FRR':FRR,'TAR':TAR})
    out['weighted_scaled_rates'] = pd.DataFrame(rates)

    # decision fusion AND/OR on scaled per-modality thresholds
    and_rows=[]; or_rows=[]
    for thr in thresholds_list:
        accepts_and = (df['scoreA_scaled'] >= thr) & (df['scoreB_scaled'] >= thr)
        accepts_or = (df['scoreA_scaled'] >= thr) | (df['scoreB_scaled'] >= thr)
        ng = int((df['label']==1).sum()); ni = int((df['label']==0).sum())
        fa_and = int(((accepts_and & (df['label']==0)).sum())); fr_and = int(((~accepts_and & (df['label']==1)).sum()))
        fa_or = int(((accepts_or & (df['label']==0)).sum())); fr_or = int(((~accepts_or & (df['label']==1)).sum()))
        FAR_and = fa_and/ni if ni>0 else float('nan'); FRR_and = fr_and/ng if ng>0 else float('nan'); TAR_and = 1.0 - FRR_and if not math.isnan(FRR_and) else float('nan')
        FAR_or = fa_or/ni if ni>0 else float('nan'); FRR_or = fr_or/ng if ng>0 else float('nan'); TAR_or = 1.0 - FRR_or if not math.isnan(FRR_or) else float('nan')
        and_rows.append({'threshold':thr,'FAR':FAR_and,'FRR':FRR_and,'TAR':TAR_and})
        or_rows.append({'threshold':thr,'FAR':FAR_or,'FRR':FRR_or,'TAR':TAR_or})
    out['AND_at_thresholds'] = pd.DataFrame(and_rows)
    out['OR_at_thresholds'] = pd.DataFrame(or_rows)
    out['trials_df'] = df
    return out

# ---------- plotting ----------
def plot_histogram(scores_pos, scores_neg, out_png, title):
    plt.figure(figsize=(6,4)); plt.hist(scores_pos, bins=50, alpha=0.7, label=f'genuine (n={len(scores_pos)})')
    plt.hist(scores_neg, bins=50, alpha=0.6, label=f'impostor (n={len(scores_neg)})'); plt.legend(); plt.xlabel('Score'); plt.ylabel('Count')
    plt.title(title); plt.tight_layout(); plt.savefig(out_png, dpi=150); plt.close()

def plot_roc(scores, labels, out_png, title):
    try:
        fpr, tpr, _ = metrics.roc_curve(labels.astype(int), scores)
        auc = metrics.roc_auc_score(labels.astype(int), scores)
        plt.figure(figsize=(6,6)); plt.plot(fpr, tpr, '-b', label=f'AUC={auc:.4f}'); plt.plot([0,1],[0,1],'--',color='gray')
        plt.xlabel('FPR'); plt.ylabel('TPR'); plt.title(title); plt.legend(); plt.grid(True); plt.tight_layout(); plt.savefig(out_png, dpi=150); plt.close()
    except Exception as e:
        warnings.warn(f"ROC plot failed: {e}")

def plot_det(labels, scores, out_png, title):
    try:
        fpr, tpr, _ = metrics.roc_curve(labels.astype(int), scores)
        fnr = 1 - tpr
        eps = 1e-9
        fpr = np.clip(fpr, eps, 1-eps); fnr = np.clip(fnr, eps, 1-eps)
        norm_fpr = stats.norm.ppf(fpr); norm_fnr = stats.norm.ppf(fnr)
        plt.figure(figsize=(6,6)); plt.plot(norm_fpr, norm_fnr, '-b'); plt.xlabel('False Alarm (nd)'); plt.ylabel('Miss (nd)'); plt.title(title); plt.grid(True); plt.tight_layout(); plt.savefig(out_png, dpi=150); plt.close()
    except Exception as e:
        warnings.warn(f"DET plot failed: {e}")

# ---------- main ----------
def main():
    print("Device:", DEVICE)
    files_by_mod = gather_files_by_modality(DATASET_DIR)
    for m, lst in files_by_mod.items(): print(f"Found {len(lst)} files for modality {m}")

    models_dict = {}
    if os.path.exists(FACE_BACKBONE_PATH):
        print("Loading face backbone..."); backbone = BackboneEncoder(embedding_dim=EMBED_DIM_FACE).to(DEVICE)
        try: load_state_dict_safe(backbone, FACE_BACKBONE_PATH, DEVICE); models_dict['face']=backbone; print("Face model loaded")
        except Exception as e: print("Face load failed:", e)
    if os.path.exists(PALMVEIN_MODEL_PATH):
        print("Loading palmvein model..."); pv = ResNetEmbedding(embedding_dim=EMBED_DIM_PALM).to(DEVICE)
        try: load_state_dict_safe(pv, PALMVEIN_MODEL_PATH, DEVICE); models_dict['palmvein']=pv; print("Palmvein loaded")
        except Exception as e: print("Palmvein load failed:", e)
    if os.path.exists(PALMPRINT_MODEL_PATH):
        print("Loading palmprint model..."); pp = ResNetEmbedding(embedding_dim=EMBED_DIM_PALM).to(DEVICE)
        try: load_state_dict_safe(pp, PALMPRINT_MODEL_PATH, DEVICE); models_dict['palmprint']=pp; print("Palmprint loaded")
        except Exception as e: print("Palmprint load failed:", e)

    embeddings = {}
    for mod in MODALITIES.keys():
        print(f"\nComputing embeddings for modality: {mod}")
        try:
            embs = compute_embeddings_for_list(files_by_mod.get(mod,[]), mod, models_dict, DEVICE)
            embeddings[mod] = embs
            print(f" -> {len(embs)} embeddings for {mod}")
        except Exception as e:
            print(f" -> Error computing {mod}: {e}"); embeddings[mod] = []

    teams = [
        ("face","fingerprint"),
        ("face","palmprint"),
        ("face","palmvein"),
        ("palmprint","palmvein"),
        ("palmprint","fingerprint"),
        ("palmvein","fingerprint"),
    ]

    doc = Document() if Document else None
    if doc:
        doc.add_heading("Multimodal Team Evaluation (Optimized Weights)", level=1)
        doc.add_paragraph(f"Dataset: {os.path.abspath(DATASET_DIR)}")
        doc.add_paragraph(f"Generated: {time.ctime()}")

    summary_rows=[]
    for (A,B) in teams:
        listA = embeddings.get(A,[]); listB = embeddings.get(B,[])
        print(f"\nEvaluating TEAM {A} + {B}  (nA={len(listA)}, nB={len(listB)})")
        if len(listA)==0 or len(listB)==0:
            print(f"Skipping {A}+{B} because one modality has no embeddings.")
            continue
        templatesA = make_templates(listA); templatesB = make_templates(listB)
        df_trials = generate_team_trials(listA, listB, templatesA, templatesB)
        if df_trials.shape[0]==0:
            print("No trials generated; skipping"); continue
        pair_dir = os.path.join(OUTPUT_DIR, f"{A}_plus_{B}"); os.makedirs(pair_dir, exist_ok=True)
        df_trials.to_csv(os.path.join(pair_dir,"team_trials.csv"), index=False)

        results = evaluate_fusion(df_trials, THRESHOLDS_TO_REPORT)
        
        df_trials_out = results['trials_df']
        scores = df_trials_out['weighted_scaled'].values; labs = df_trials_out['label'].values
        
        auc = results['weighted_scaled_metrics']['AUC']
        eer = results['weighted_scaled_metrics']['EER']
        thr_eer = results['weighted_scaled_metrics']['EER_thr']
        wA = results['weighted_scaled_metrics']['weightA']
        wB = 1.0 - wA
        
        plot_histogram(scores[labs==1], scores[labs==0], os.path.join(pair_dir,"hist_weighted_scaled.png"), f"{A}({wA:.2f})+{B}({wB:.2f}) weighted histogram")
        plot_roc(scores, labs, os.path.join(pair_dir,"roc_weighted_scaled.png"), f"{A}+{B} weighted ROC (AUC={auc:.4f})")
        plot_det(labs, scores, os.path.join(pair_dir,"det_weighted_scaled.png"), f"{A}+{B} weighted DET")
        
        results['weighted_scaled_rates'].to_csv(os.path.join(pair_dir,"weighted_scaled_rates.csv"), index=False)
        results['AND_at_thresholds'].to_csv(os.path.join(pair_dir,"AND_rates.csv"), index=False)
        results['OR_at_thresholds'].to_csv(os.path.join(pair_dir,"OR_rates.csv"), index=False)

        summary_rows.append({'team':f"{A}+{B}", 'n_genuine':int(df_trials['label'].sum()), 'n_impostor':int((df_trials['label']==0).sum()),
                             'opt_weightA':wA, 'opt_weightB':wB,
                             'weighted_AUC':auc, 'weighted_EER':eer, 'weighted_EER_thr':thr_eer,
                             'pair_dir':pair_dir})
        if doc:
            doc.add_heading(f"Team: {A} + {B}", level=2)
            doc.add_paragraph(f"Trials: genuine={int(df_trials['label'].sum())}, impostor={int((df_trials['label']==0).sum())}")
            doc.add_paragraph(f"Optimal Allocation: Weight {A} = {wA:.2f} | Weight {B} = {wB:.2f}")
            doc.add_paragraph(f"Weighted AUC={auc:.4f} | Weighted EER={eer:.4f} (thr={thr_eer:.4f})")
            try:
                doc.add_paragraph("ROC (weighted_scaled):"); doc.add_picture(os.path.join(pair_dir,"roc_weighted_scaled.png"), width=Inches(4.5))
                doc.add_paragraph("DET (weighted_scaled):"); doc.add_picture(os.path.join(pair_dir,"det_weighted_scaled.png"), width=Inches(4.5))
                doc.add_paragraph("Histogram (weighted_scaled):"); doc.add_picture(os.path.join(pair_dir,"hist_weighted_scaled.png"), width=Inches(4.5))
            except Exception as e:
                doc.add_paragraph(f"(Could not include images: {e})")
            doc.add_paragraph("AND fusion rates (sample):"); doc.add_paragraph(str(results['AND_at_thresholds'].to_string(index=False)))
            doc.add_paragraph("OR fusion rates (sample):"); doc.add_paragraph(str(results['OR_at_thresholds'].to_string(index=False)))

    df_sum = pd.DataFrame(summary_rows)
    df_sum.to_csv(os.path.join(OUTPUT_DIR,"team_summary_fixed.csv"), index=False)
    if doc:
        doc.add_heading("Overall Summary", level=2)
        doc.add_paragraph(df_sum.to_string(index=False))
        doc.save(os.path.join(OUTPUT_DIR,"results_team_report_fixed.docx"))
    print("Done. Results in", os.path.abspath(OUTPUT_DIR))

if __name__ == "__main__":
    main()