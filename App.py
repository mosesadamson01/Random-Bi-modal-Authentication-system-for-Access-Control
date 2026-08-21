#!/usr/bin/env python3
"""
multimodal_hub_full.py

Single-file multimodal biometric management app (Tkinter).

Features:
- Face model (PyTorch backbone), palmprint & palmvein MultiScale nets
- Fingerprint sensor (adafruit_fingerprint) support (enroll & verify)
- In-page live previews (face camera index=0; palm camera index=1)
- Biometric enrollment & verification workflows
- Scanner connectivity checks with "Continue without scanner" option
- Threshold calibration (EER) and persistence in thresholds.json
- Report export and basic admin/user management
"""

import os
import sys
import time
import json
import math
import random
import threading
import hashlib
import sqlite3
import shutil
from datetime import datetime, timezone
from collections import namedtuple, defaultdict

import numpy as np
import cv2
from PIL import Image, ImageTk, ImageDraw, ImageFont
import tkinter as tk
from tkinter import ttk, messagebox, filedialog, simpledialog

# ML libs
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as transforms

from sklearn import metrics
import matplotlib.pyplot as plt
import seaborn as sns
import docx
from docx.shared import Inches

# ---------------- FINGERPRINT SENSOR SETUP ----------------
# Update this serial port to match your hardware (e.g., "COM4" or "/dev/ttyUSB0")
FINGERPRINT_SERIAL_PORT = "COM3"

finger_sensor = None
adafruit_fingerprint = None
try:
    import serial
    import adafruit_fingerprint
    try:
        uart = serial.Serial(FINGERPRINT_SERIAL_PORT, baudrate=57600, timeout=3)
        try:
            finger_sensor = adafruit_fingerprint.Adafruit_Fingerprint(uart)
            # try a basic call (not guaranteed on all library versions)
            try:
                rt = finger_sensor.read_templates()
                # read_templates may or may not be implemented; proceed anyway
            except Exception:
                pass
            print("Fingerprint sensor initialized (if connected).")
        except Exception as e:
            print("Failed to initialize fingerprint sensor object:", e)
            finger_sensor = None
    except Exception as e:
        print("Could not open serial port for fingerprint sensor:", e)
        finger_sensor = None
except Exception:
    # adafruit lib or pyserial not installed
    finger_sensor = None
    adafruit_fingerprint = None
    print("adafruit_fingerprint or pyserial not available; fingerprint sensor disabled.")

# ---------------- CONFIGURATION ----------------
APP_DIR = os.path.abspath(os.path.dirname(__file__))
DATASET_DIR = os.path.join(APP_DIR, "biometric_dataset")
DB_PATH = os.path.join(APP_DIR, "hub.db")
INTRUDER_DIR = os.path.join(APP_DIR, "intruders")
THRESHOLDS_PATH = os.path.join(APP_DIR, "thresholds.json")

# model files (place them in same folder or update paths)
FACE_BACKBONE_PYTORCH = os.path.join(APP_DIR, "embedding_backbone_arcface.pt")
PALMPRINT_CHECKPOINT = os.path.join(APP_DIR, "arcface_palmprint_model.pth")
PALMVEIN_CHECKPOINT = os.path.join(APP_DIR, "arcface_palmvein_model.pth")

# image sizes
# IMPORTANT: FACE_SAVE_SIZE is kept for UI/display, but captured full images are saved at camera resolution.
FACE_SAVE_SIZE = (250, 250)
PALM_SAVE_SIZE = (640, 480)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# UI appearance
BG_COLOR = "#0f1110"
CARD_COLOR = "#1b1c1c"
ACCENT_COLOR = "#b7f18d"
TEXT_COLOR = "#dcdcdc"
SUBTEXT_COLOR = "#9aa0a6"
RED_COLOR = "#7b1d1d"
FONT_NAME = "Segoe UI"

# Defaults from provided report
COSINE_THRESHOLD_DEFAULTS = {
    "face": 0.7790,
    "palmvein": 0.9905,
    "palmprint": 0.9890,
    "fingerprint": 0.56
}

# verification parameters
MAX_RANDOMIZATIONS = 3
ATTEMPTS_PER_RANDOMIZATION = 3

# ensure directories exist
os.makedirs(DATASET_DIR, exist_ok=True)
os.makedirs(INTRUDER_DIR, exist_ok=True)

# ---------------- DATABASE HELPERS ----------------
def init_db():
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.executescript("""
    CREATE TABLE IF NOT EXISTS admin (id INTEGER PRIMARY KEY, username TEXT UNIQUE, password_hash TEXT, enrolled INTEGER DEFAULT 0);
    CREATE TABLE IF NOT EXISTS users (id INTEGER PRIMARY KEY, username TEXT UNIQUE, activities TEXT, enrolled INTEGER DEFAULT 0);
    CREATE TABLE IF NOT EXISTS biometrics (id INTEGER PRIMARY KEY, username TEXT, modality TEXT, path TEXT, UNIQUE(username, modality));
    CREATE TABLE IF NOT EXISTS classes (id INTEGER PRIMARY KEY, level TEXT, department TEXT);
    CREATE TABLE IF NOT EXISTS students (id INTEGER PRIMARY KEY, class_id INTEGER, name TEXT, matric TEXT UNIQUE, enrolled INTEGER DEFAULT 0);
    CREATE TABLE IF NOT EXISTS courses (id INTEGER PRIMARY KEY, name TEXT UNIQUE);
    CREATE TABLE IF NOT EXISTS course_classes (id INTEGER PRIMARY KEY, course_id INTEGER, class_id INTEGER);
    CREATE TABLE IF NOT EXISTS attendance (id INTEGER PRIMARY KEY, course_id INTEGER, matric TEXT, date TEXT, present INTEGER);
    CREATE TABLE IF NOT EXISTS intruders (id INTEGER PRIMARY KEY, img_path TEXT, action TEXT, timestamp TEXT, notes TEXT);
    CREATE TABLE IF NOT EXISTS syslog (id INTEGER PRIMARY KEY, timestamp TEXT, user TEXT, action TEXT, details TEXT);
    """)
    conn.commit()
    conn.close()

def db_execute(query, params=(), fetch=False, many=False):
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    if many:
        cur.executemany(query, params)
        conn.commit()
        conn.close()
        return None
    cur.execute(query, params)
    if fetch:
        rows = cur.fetchall()
        conn.close()
        return rows
    conn.commit()
    conn.close()
    return None

def log_event(user, action, details=""):
    ts = datetime.now(timezone.utc).isoformat()
    db_execute("INSERT INTO syslog (timestamp,user,action,details) VALUES (?,?,?,?)", (ts, user, action, details))

def save_intruder_image(frame_bgr, action):
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    fname = f"intruder_{ts}.jpg"
    path = os.path.join(INTRUDER_DIR, fname)
    cv2.imwrite(path, frame_bgr)
    db_execute("INSERT INTO intruders (img_path,action,timestamp,notes) VALUES (?,?,?,?)", (path, action, datetime.now(timezone.utc).isoformat(), ""))
    return path

def create_default_admin():
    rows = db_execute("SELECT COUNT(*) FROM admin", fetch=True)
    if rows and rows[0][0] == 0:
        pw_hash = hashlib.sha256("admin123".encode("utf-8")).hexdigest()
        db_execute("INSERT INTO admin (id, username, password_hash, enrolled) VALUES (1,?,?,0)", ("admin", pw_hash))

# ---------------- MODELS ----------------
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
    def forward(self, x):
        x = self.dropout1(self.pool1(self.relu1(self.bn1(self.conv1(x)))))
        x = self.dropout2(self.pool2(self.relu2(self.bn2(self.conv2(x)))))
        x = self.dropout3(self.pool3(self.relu3(self.bn3(self.conv3(x)))))
        x = self.relu4(self.bn4(self.conv4(x))); x = self.global_avg_pool(x); x = x.view(x.size(0), -1)
        x = self.fc(x); x = self.bn_fc(x); return F.normalize(x, p=2, dim=1)

class MultiScalePalmPrintNet(nn.Module):
    def __init__(self, embedding_dim=128):
        super().__init__()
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
        self.global_pool = nn.AdaptiveAvgPool2d((1,1))
        self.fc_embedding = nn.Linear(256, embedding_dim)
    def forward(self, x):
        feat_structure = self.structure_branch(x)
        feat_texture = self.texture_branch(x)
        fused = torch.cat((feat_structure, feat_texture), dim=1)
        fused = self.fusion_conv(fused)
        fused = self.global_pool(fused)
        out = self.fc_embedding(torch.flatten(fused, start_dim=1))
        return F.normalize(out, p=2, dim=1)

class MultiScalePalmVeinNet(nn.Module):
    def __init__(self, embedding_dim=128):
        super().__init__()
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
        self.global_pool = nn.AdaptiveAvgPool2d((1,1))
        self.fc_embedding = nn.Linear(256, embedding_dim)
    def forward(self, x):
        feat_structure = self.structure_branch(x)
        feat_texture = self.texture_branch(x)
        fused = torch.cat((feat_structure, feat_texture), dim=1)
        fused = self.fusion_conv(fused)
        fused = self.global_pool(fused)
        out = self.fc_embedding(torch.flatten(fused, start_dim=1))
        return F.normalize(out, p=2, dim=1)

def load_state_dict_safe(model, path, device=DEVICE):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Weights file not found at: {path}")
    st = torch.load(path, map_location=device)
    if isinstance(st, dict) and any(k in st for k in ("state_dict", "model_state_dict", "model", "checkpoint")):
        for key in ("state_dict", "model_state_dict", "model", "checkpoint"):
            if key in st and isinstance(st[key], dict):
                st = st[key]; break
    if isinstance(st, dict) and any(k.startswith("module.") for k in st.keys()):
        st = {k.replace("module.", ""): v for k,v in st.items()}
    try:
        model.load_state_dict(st)
    except Exception:
        ms = model.state_dict()
        filtered = {k: v for k, v in st.items() if k in ms and ms[k].shape == v.shape}
        ms.update(filtered)
        model.load_state_dict(ms, strict=False)

MODELS = {"face": None, "palmprint": None, "palmvein": None}

def load_models():
    # face model required
    if os.path.exists(FACE_BACKBONE_PYTORCH):
        try:
            m = BackboneEncoder(embedding_dim=128).to(DEVICE)
            load_state_dict_safe(m, FACE_BACKBONE_PYTORCH, DEVICE)
            m.eval(); MODELS["face"] = m; print("Loaded face backbone.")
        except Exception as e:
            raise RuntimeError(f"Failed to load face backbone: {e}")
    else:
        raise FileNotFoundError(f"Face model missing at {FACE_BACKBONE_PYTORCH}")
    # palmprint
    if os.path.exists(PALMPRINT_CHECKPOINT):
        try:
            mp = MultiScalePalmPrintNet(embedding_dim=128).to(DEVICE)
            load_state_dict_safe(mp, PALMPRINT_CHECKPOINT, DEVICE); mp.eval(); MODELS["palmprint"] = mp; print("Loaded palmprint model.")
        except Exception as e:
            print("Palmprint load failed:", e)
    else:
        print("Palmprint checkpoint missing:", PALMPRINT_CHECKPOINT)
    # palmvein
    if os.path.exists(PALMVEIN_CHECKPOINT):
        try:
            mv = MultiScalePalmVeinNet(embedding_dim=128).to(DEVICE)
            load_state_dict_safe(mv, PALMVEIN_CHECKPOINT, DEVICE); mv.eval(); MODELS["palmvein"] = mv; print("Loaded palmvein model.")
        except Exception as e:
            print("Palmvein load failed:", e)
    else:
        print("Palmvein checkpoint missing:", PALMVEIN_CHECKPOINT)

# ---------------- EMBEDDING HELPERS ----------------
def embed_face_from_bgr(bgr_img):
    if MODELS.get("face") is not None:
        rgb = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)
        inp = cv2.resize(rgb, (224,224)).astype(np.float32) / 255.0
        t = torch.from_numpy(inp).permute(2,0,1).unsqueeze(0).float().to(DEVICE)
        with torch.no_grad():
            emb = MODELS["face"](t).cpu().numpy().ravel()
        return emb / (np.linalg.norm(emb) + 1e-10)
    gray = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (32,32)).ravel().astype(np.float32) / 255.0
    return small / (np.linalg.norm(small) + 1e-10)

PALM_PREPROCESS = transforms.Compose([transforms.ToPILImage(), transforms.Resize((171,128)), transforms.ToTensor(), transforms.Normalize(mean=[0.5], std=[0.5])])

def embed_palm_from_bgr(bgr_img, modality):
    gray = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY)
    model = MODELS.get(modality)
    if model is None:
        small = cv2.resize(gray, (64,48)).ravel().astype(np.float32) / 255.0
        return small / (np.linalg.norm(small) + 1e-10)
    pil = Image.fromarray(gray.astype('uint8'), mode='L')
    t = PALM_PREPROCESS(np.array(pil)).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        emb = model(t).cpu().numpy().ravel()
    return emb / (np.linalg.norm(emb) + 1e-10)

def load_fingerprint_vector(path):
    try:
        arr = np.load(path, allow_pickle=True)
    except Exception:
        return None
    if isinstance(arr, np.ndarray) and arr.dtype == object:
        if arr.size == 1 and isinstance(arr.item(), (list, np.ndarray)):
            vec = np.asarray(arr.item(), dtype=np.float32).ravel()
        else:
            vec = np.asarray(arr, dtype=np.float32).ravel()
    else:
        vec = np.asarray(arr, dtype=np.float32).ravel()
    if vec.size == 0:
        return None
    return vec / (np.linalg.norm(vec) + 1e-10)

def cosine_similarity(a, b):
    a = np.asarray(a, dtype=np.float32); b = np.asarray(b, dtype=np.float32)
    denom = (np.linalg.norm(a) * np.linalg.norm(b)) + 1e-10
    return float(np.dot(a, b) / denom)

# ---------------- FINGERPRINT SENSOR READ & ENROLL ----------------
def sensor_read_fingerprint(finger, timeout=12):
    """Attempt to read fingerprint from sensor and return numpy float vector or None."""
    if finger is None:
        return None
    start = time.time()
    while time.time() - start < timeout:
        try:
            result = finger.get_image()
        except Exception:
            # If get_image not implemented or fails, abort
            return None
        if result == adafruit_fingerprint.OK:
            break
        elif result == adafruit_fingerprint.NOFINGER:
            time.sleep(0.1)
            continue
        else:
            time.sleep(0.2)
    else:
        return None
    if finger.image_2_tz(1) != adafruit_fingerprint.OK:
        return None
    # try multiple download methods based on library capabilities
    try:
        if hasattr(finger, "get_fpdata"):
            data = finger.get_fpdata("char")
            if isinstance(data, list) and len(data) > 0:
                arr = np.asarray(data, dtype=np.float32) / 255.0
                return arr / (np.linalg.norm(arr) + 1e-10)
    except Exception:
        pass
    try:
        if hasattr(finger, "fpdata") and finger.fpdata:
            arr = np.asarray(finger.fpdata, dtype=np.float32) / 255.0
            return arr / (np.linalg.norm(arr) + 1e-10)
    except Exception:
        pass
    try:
        if hasattr(finger, "get_model"):
            model_data = finger.get_model()
            if isinstance(model_data, list) and len(model_data) > 0:
                arr = np.asarray(model_data, dtype=np.float32) / 255.0
                return arr / (np.linalg.norm(arr) + 1e-10)
    except Exception:
        pass
    try:
        if hasattr(finger, "model") and finger.model:
            b = bytes(finger.model)
            arr = np.frombuffer(b, dtype=np.uint8).astype(np.float32) / 255.0
            return arr / (np.linalg.norm(arr) + 1e-10)
    except Exception:
        pass
    return None

def enroll_finger_from_sensor(destination_dir, finger_obj, slot=1, timeout=30):
    """
    Enroll fingerprint using the sensor with a two-scan flow.
    Stores template into sensor at 'slot' and saves a .npy vector under destination_dir.
    Returns (True, saved_path) or (False, error_message).
    """
    if finger_obj is None:
        return False, "Fingerprint sensor not available."

    window_name = "Fingerprint Enrollment (sensor)"
    print("[ENROLL] Prompting user to place finger for two scans.")
    # SCAN 1
    start = time.time()
    print("Place finger for scan 1...")
    while time.time() - start < timeout:
        result = finger_obj.get_image()
        if result == adafruit_fingerprint.OK:
            print("Image taken (scan 1).")
            break
        elif result == adafruit_fingerprint.NOFINGER:
            time.sleep(0.1)
            continue
        else:
            time.sleep(0.2)
    else:
        return False, "Timeout waiting for finger (scan 1)."

    if finger_obj.image_2_tz(1) != adafruit_fingerprint.OK:
        return False, "Failed to convert image to template (scan 1)."

    # Wait for finger removal
    print("Remove finger...")
    while True:
        r = finger_obj.get_image()
        if r == adafruit_fingerprint.NOFINGER:
            break
        time.sleep(0.1)

    # SCAN 2
    start = time.time()
    print("Place same finger for scan 2...")
    while time.time() - start < timeout:
        result = finger_obj.get_image()
        if result == adafruit_fingerprint.OK:
            print("Image taken (scan 2).")
            break
        elif result == adafruit_fingerprint.NOFINGER:
            time.sleep(0.1)
            continue
        else:
            time.sleep(0.2)
    else:
        return False, "Timeout waiting for finger (scan 2)."

    if finger_obj.image_2_tz(2) != adafruit_fingerprint.OK:
        return False, "Failed to convert image to template (scan 2)."

    # create model
    if finger_obj.create_model() != adafruit_fingerprint.OK:
        return False, "Failed to create model from scans."

    # store model to slot
    if finger_obj.store_model(slot) != adafruit_fingerprint.OK:
        return False, "Failed to store model into sensor memory."

    # attempt to load model and extract template
    try:
        if finger_obj.load_model(slot) != adafruit_fingerprint.OK:
            # template saved, but couldn't load for export
            return True, None
        # try to extract model data via get_model or similar
        template_array = None
        try:
            if hasattr(finger_obj, "get_model"):
                m = finger_obj.get_model()
                if isinstance(m, list) and len(m) > 0:
                    template_array = np.asarray(m, dtype=np.float32) / 255.0
        except Exception:
            pass
        try:
            if template_array is None and hasattr(finger_obj, "fpdata") and finger_obj.fpdata:
                template_array = np.asarray(finger_obj.fpdata, dtype=np.float32) / 255.0
        except Exception:
            pass
        if template_array is None and hasattr(finger_obj, "model") and finger_obj.model:
            try:
                b = bytes(finger_obj.model)
                template_array = np.frombuffer(b, dtype=np.uint8).astype(np.float32) / 255.0
            except Exception:
                template_array = None
        # Save template array if we have it
        if template_array is not None:
            os.makedirs(destination_dir, exist_ok=True)
            fname = os.path.join(destination_dir, f"fingerprint_slot{slot:03d}.npy")
            np.save(fname, template_array)
            return True, fname
        else:
            return True, None
    except Exception as e:
        return False, f"Enrollment succeeded but exporting template failed: {e}"

# ---------------- VERIFICATION ENGINE ----------------
VerificationResult = namedtuple("VerificationResult", ["success", "reason", "matched_modalities"])

class Verifier:
    def __init__(self, username, mode="bimodal"):
        self.username = username
        self.mode = mode
        rows = db_execute("SELECT modality, path FROM biometrics WHERE username = ?", (username,), fetch=True)
        self.user_biometrics = {r[0]: r[1] for r in rows} if rows else {}
        self.randomization_count = 0
        self.max_randomizations = MAX_RANDOMIZATIONS
        self.attempts_per_randomization = ATTEMPTS_PER_RANDOMIZATION
        self.attempts_left = self.attempts_per_randomization
        self.current_modalities = []
        self.matched_modalities = []
        self.action = None

    def _available_modalities(self):
        return [m for m in ["face","fingerprint","palmprint","palmvein"] if m in self.user_biometrics]

    def _pick_modalities(self):
        avail = self._available_modalities()
        if not avail:
            return []
        if self.mode == "unimodal":
            return [random.choice(avail)]
        if len(avail) <= 2:
            return avail.copy()
        return random.sample(avail, 2)

    def start_new_randomization(self):
        self.randomization_count += 1
        self.attempts_left = self.attempts_per_randomization
        self.current_modalities = self._pick_modalities()
        self.matched_modalities = []
        return self.current_modalities

    def attempt_match(self, provided_features):
        matched = []
        reasons = []
        if not self.current_modalities:
            return VerificationResult(False, "No enrolled biometrics", [])

        for mod in self.current_modalities:
            stored_path = self.user_biometrics.get(mod)
            if stored_path is None:
                reasons.append(f"{mod} not enrolled")
                continue

            # load stored embedding/template
            if mod == "fingerprint" and stored_path.lower().endswith(".npy"):
                stored_vec = load_fingerprint_vector(stored_path)
                if stored_vec is None:
                    reasons.append(f"{mod} stored template invalid")
                    continue
            else:
                img = cv2.imread(stored_path)
                if img is None:
                    reasons.append(f"{mod} stored file missing")
                    continue
                stored_vec = embed_face_from_bgr(img) if mod == "face" else embed_palm_from_bgr(img, mod)

            prov = provided_features.get(mod)
            if prov is None:
                reasons.append(f"{mod} not provided")
                continue

            prov_vec = None
            if mod == "fingerprint":
                if isinstance(prov, np.ndarray):
                    prov_vec = prov
                elif isinstance(prov, str) and prov.lower().endswith(".npy"):
                    prov_vec = load_fingerprint_vector(prov)
                else:
                    prov_vec = None
            else:
                if isinstance(prov, np.ndarray):
                    prov_vec = embed_face_from_bgr(prov) if mod == "face" else embed_palm_from_bgr(prov, mod)
                elif isinstance(prov, str) and os.path.exists(prov):
                    img = cv2.imread(prov)
                    if img is not None:
                        prov_vec = embed_face_from_bgr(img) if mod == "face" else embed_palm_from_bgr(img, mod)

            if prov_vec is None:
                reasons.append(f"{mod} provided invalid")
                continue

            sim = cosine_similarity(stored_vec, prov_vec)
            thr = THRESHOLDS.get(mod, COSINE_THRESHOLD_DEFAULTS.get(mod, 0.56))
            if sim >= thr:
                matched.append(mod)
            else:
                reasons.append(f"{mod} mismatch(sim={sim:.3f} thr={thr:.3f})")

        self.attempts_left -= 1
        if self.mode == "unimodal":
            success = len(matched) >= 1
        else:
            success = len(matched) >= len(self.current_modalities) and len(self.current_modalities) >= 1
        return VerificationResult(success, "; ".join(reasons) if reasons else "Matched", matched)

    def register_attempt_and_check_intruder(self):
        if self.attempts_left > 0:
            return True, False, None
        if self.randomization_count >= self.max_randomizations:
            return False, True, None
        mods = self.start_new_randomization()
        return True, False, mods

# ---------------- THRESHOLDS & CALIBRATION ----------------
THRESHOLDS = dict(COSINE_THRESHOLD_DEFAULTS)

def save_thresholds_file():
    try:
        with open(THRESHOLDS_PATH, "w") as f:
            json.dump(THRESHOLDS, f, indent=2)
        print("Saved thresholds.json")
    except Exception as e:
        print("Failed to save thresholds.json:", e)

def load_thresholds_file():
    global THRESHOLDS
    if os.path.exists(THRESHOLDS_PATH):
        try:
            with open(THRESHOLDS_PATH, "r") as f:
                THRESHOLDS = json.load(f)
            print("Loaded thresholds:", THRESHOLDS)
            return True
        except Exception as e:
            print("Failed to load thresholds.json:", e)
    return False

def compute_eer_threshold(scores, labels):
    if len(np.unique(labels)) < 2:
        return None, None
    fpr, tpr, ths = metrics.roc_curve(labels, scores)
    fnr = 1.0 - tpr
    idx = int(np.argmin(np.abs(fpr - fnr)))
    eer = float((fpr[idx] + fnr[idx]) / 2.0)
    thr = float(ths[idx])
    return eer, thr

def calibrate_thresholds_from_enrolled(progress_callback=None):
    rows = db_execute("SELECT username, modality, path FROM biometrics", fetch=True)
    if not rows:
        print("No enrolled biometric records; using defaults.")
        save_thresholds_file()
        return THRESHOLDS

    samples_by_mod = defaultdict(list)
    for username, mod, path in rows:
        if mod == "fingerprint" and path.lower().endswith(".npy"):
            vec = load_fingerprint_vector(path)
            if vec is None:
                continue
            samples_by_mod[mod].append({'username': username, 'embedding': vec})
        else:
            img = cv2.imread(path)
            if img is None:
                continue
            emb = embed_face_from_bgr(img) if mod == "face" else embed_palm_from_bgr(img, mod)
            samples_by_mod[mod].append({'username': username, 'embedding': emb})

    for mod, samples in samples_by_mod.items():
        if progress_callback:
            progress_callback(f"Calibrating {mod} with {len(samples)} samples")
        if len(samples) < 2:
            continue
        X = np.vstack([s['embedding'] for s in samples])
        sims = np.dot(X, X.T)
        scores = []
        labels = []
        n = len(samples)
        for i in range(n):
            for j in range(i+1, n):
                scores.append(float(sims[i, j]))
                labels.append(1 if samples[i]['username'] == samples[j]['username'] else 0)
        scores = np.array(scores); labels = np.array(labels)
        eer, thr = compute_eer_threshold(scores, labels)
        if thr is not None:
            THRESHOLDS[mod] = float(thr)
            print(f"Calibrated {mod}: EER={eer:.4f} thr={thr:.4f}")

    save_thresholds_file()
    return THRESHOLDS

load_thresholds_file()

# ---------------- ICON UTILS (Pillow compatibility) ----------------
def gen_tile_icon(text_char, bg, fg, size=(90,90), font_size=36):
    img = Image.new("RGBA", size, bg)
    draw = ImageDraw.Draw(img)
    font = None
    for fnt in ("seguiemj.ttf", "Segoe UI Emoji.ttf", "Segoe UI.ttf", "Arial.ttf"):
        try:
            font = ImageFont.truetype(fnt, font_size)
            break
        except Exception:
            continue
    if font is None:
        font = ImageFont.load_default()

    # robust bounding box
    try:
        bbox = draw.textbbox((0,0), text_char, font=font)
        w = bbox[2] - bbox[0]
        h = bbox[3] - bbox[1]
    except Exception:
        try:
            w, h = font.getsize(text_char)
        except Exception:
            w, h = font.getmask(text_char).size

    draw.text(((size[0]-w)/2, (size[1]-h)/2), text_char, font=font, fill=fg)
    return ImageTk.PhotoImage(img)

# ---------------- APPLICATION & PAGES ----------------
class MultiModalHubApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Central Management Hub")
        self.geometry("1100x700")
        self.configure(bg=BG_COLOR)
        init_db(); create_default_admin()
        # load models (may raise)
        try:
            load_models()
        except Exception as e:
            messagebox.showerror("Model Load Error", f"Failed to load required models: {e}")
            raise

        self.auth_mode = "bimodal"
        self.current_admin = None
        self.cap = None
        self.cap_index = None

        self.icons = {
            "user": gen_tile_icon("👥", CARD_COLOR, ACCENT_COLOR),
            "student": gen_tile_icon("🎓", CARD_COLOR, ACCENT_COLOR),
            "attendance": gen_tile_icon("📅", CARD_COLOR, ACCENT_COLOR),
            "db": gen_tile_icon("🗄", CARD_COLOR, ACCENT_COLOR),
            "activity": gen_tile_icon("⚡", CARD_COLOR, ACCENT_COLOR),
            "logs": gen_tile_icon("📜", CARD_COLOR, ACCENT_COLOR),
            "settings": gen_tile_icon("⚙", CARD_COLOR, ACCENT_COLOR),
            "logout": gen_tile_icon("⏻", "#552222", "#ffbbbb")
        }

        self.frames = {}
        for PageClass in (LoginPage, RegistrationPage, DashboardPage, UserManagementPage, UserEnrollPage,
                          VerificationPage, StudentManagementPage, ClassEditPage, AttendancePage,
                          ActivityManagerPage, AdminSettingsPage, SystemLogsPage, IntruderViewPage, ReportsPage):
            page = PageClass(self)
            self.frames[PageClass] = page
            page.place(relwidth=1, relheight=1, x=0, y=0)

        # scanner check dialog at startup (non-blocking)
        self.after(200, self._scanner_check_dialog_at_start)

        self.show_frame(LoginPage)

    def show_frame(self, cls, **kwargs):
        frame = self.frames[cls]
        if hasattr(frame, "on_show"):
            frame.on_show(**kwargs)
        frame.tkraise()

    def open_camera(self, index=0):
        """
        Open camera for index and keep single global capture.
        """
        try:
            if self.cap and self.cap.isOpened() and self.cap_index == index:
                return self.cap
            if self.cap:
                try:
                    self.cap.release()
                except Exception:
                    pass
            # cv2.CAP_DSHOW avoids device locking issues on Windows
            cap = cv2.VideoCapture(index, cv2.CAP_DSHOW if os.name == 'nt' else 0)
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            if not cap.isOpened():
                print(f"Camera {index} not available.")
                return None
            self.cap = cap
            self.cap_index = index
            return cap
        except Exception as e:
            print("open_camera error:", e)
            return None

    def close_camera(self):
        if self.cap:
            try:
                self.cap.release()
            except Exception:
                pass
        self.cap = None
        self.cap_index = None

    def check_scanners(self):
        """Return dictionary with scanner connectivity statuses."""
        fp_ok = finger_sensor is not None
        # check palm camera (index 1) quickly
        palm_ok = False
        try:
            test_cap = cv2.VideoCapture(1, cv2.CAP_DSHOW if os.name == 'nt' else 0)
            palm_ok = test_cap.isOpened()
            if palm_ok:
                test_cap.release()
        except Exception:
            palm_ok = False
        return {"fingerprint": fp_ok, "palm_camera": palm_ok}

    def _scanner_check_dialog_at_start(self):
        status = self.check_scanners()
        missing = []
        if not status["palm_camera"]:
            missing.append("Palm scanner (camera index 1)")
        if not status["fingerprint"]:
            missing.append("Fingerprint sensor")
        if missing:
            msg = "The following scanners appear unavailable:\n\n" + "\n".join(f"- {m}" for m in missing) + "\n\nConnect them now or continue without them."
            dlg = tk.Toplevel(self)
            dlg.title("Scanner Check")
            dlg.geometry("540x220")
            tk.Label(dlg, text=msg, wraplength=520, justify="left").pack(padx=12, pady=12)
            def retry():
                s = self.check_scanners()
                if s["palm_camera"] and s["fingerprint"]:
                    messagebox.showinfo("Scanners OK", "All scanners detected.")
                    dlg.destroy()
                else:
                    messagebox.showwarning("Still missing", "Scanners still not detected. Check connections and retry.")
            def cont():
                dlg.destroy()
            btnf = tk.Frame(dlg)
            btnf.pack(pady=10)
            tk.Button(btnf, text="Retry", command=retry).pack(side="left", padx=8)
            tk.Button(btnf, text="Continue without scanners", command=cont).pack(side="left", padx=8)

# ---------------- Page base class ----------------
class Page(tk.Frame):
    def __init__(self, master):
        super().__init__(master, bg=BG_COLOR)
        self.master = master
    def on_show(self, **kwargs):
        pass

# ---------------- Login Page ----------------
class LoginPage(Page):
    def __init__(self, master):
        super().__init__(master)
        self.pw_var = tk.StringVar()
        self._build()

    def _build(self):
        tk.Label(self, text="CENTRAL MANAGEMENT HUB", bg=BG_COLOR, fg=TEXT_COLOR, font=(FONT_NAME, 26, "bold")).pack(anchor="w", padx=36, pady=(18,6))
        tk.Label(self, text="Comprehensive control over security protocols and enterprise data.", bg=BG_COLOR, fg=SUBTEXT_COLOR).pack(anchor="w", padx=36)
        card = tk.Frame(self, bg=CARD_COLOR)
        card.place(relx=0.5, rely=0.5, anchor="c", width=520, height=300)
        tk.Label(card, text="Admin Login", bg=CARD_COLOR, fg=TEXT_COLOR, font=(FONT_NAME, 16, "bold")).pack(pady=(18,6))
        tk.Label(card, text="Password:", bg=CARD_COLOR, fg=TEXT_COLOR).pack()
        self.pw_entry = tk.Entry(card, textvariable=self.pw_var, show="*", width=30)
        self.pw_entry.pack(pady=8)
        btn_frame = tk.Frame(card, bg=CARD_COLOR)
        btn_frame.pack(pady=18)
        tk.Button(btn_frame, text="Login", bg=ACCENT_COLOR, command=self.on_login).pack(side="left", padx=6)
        tk.Button(btn_frame, text="Quit", bg=RED_COLOR, fg="#fff", command=self.master.quit).pack(side="left", padx=6)
        tk.Label(card, text="First time? use default password 'admin123'", bg=CARD_COLOR, fg=SUBTEXT_COLOR).pack(side="bottom", pady=6)

    def on_login(self):
        pw = self.pw_var.get().strip()
        row = db_execute("SELECT username, password_hash, enrolled FROM admin LIMIT 1", fetch=True)
        if not row:
            messagebox.showerror("Error", "No admin configured")
            return
        username, stored_hash, enrolled = row[0]
        if enrolled == 0:
            if pw == "admin123":
                self.pw_var.set("")
                messagebox.showinfo("First time", "Default accepted. Proceed to admin registration.")
                self.master.show_frame(RegistrationPage)
                return
            else:
                messagebox.showerror("Auth", "Invalid default password.")
                self.pw_var.set("")
                return
        if hashlib.sha256(pw.encode("utf-8")).hexdigest() != stored_hash:
            messagebox.showerror("Auth", "Invalid password")
            self.pw_var.set("")
            return

        # password correct -> require biometric verification
        self.pw_var.set("")
        verifier = Verifier(username, mode=self.master.auth_mode)
        verifier.start_new_randomization()
        vpage = self.master.frames[VerificationPage]

        def cb(result, intr=None):
            if result.success:
                self.master.current_admin = username
                log_event(username, "login_verified", "admin biometric verification succeeded")
                self.master.show_frame(DashboardPage)
            else:
                messagebox.showerror("Verification Failed", "Biometric verification failed. Access denied.")
                log_event(username, "login_failed_biometrics", "admin biometric verification failed")
                # remain on login page

        vpage.start_verification(verifier, cb, action="admin_login")
        self.master.show_frame(VerificationPage)

# ---------------- Registration Page ----------------
class RegistrationPage(Page):
    def __init__(self, master):
        super().__init__(master)
        self.username_var = tk.StringVar(value="admin")
        self.pw_var = tk.StringVar()
        self._build()

    def _build(self):
        tk.Label(self, text="Admin Registration", bg=BG_COLOR, fg=TEXT_COLOR, font=(FONT_NAME,18,"bold")).pack(pady=20)
        card = tk.Frame(self, bg=CARD_COLOR)
        card.pack(pady=10, padx=20, fill="x")
        row1 = tk.Frame(card, bg=CARD_COLOR); row1.pack(fill="x", pady=6)
        tk.Label(row1, text="Username:", bg=CARD_COLOR, fg=TEXT_COLOR).pack(side="left", padx=(6,10))
        tk.Entry(row1, textvariable=self.username_var, width=30).pack(side="left")
        row2 = tk.Frame(card, bg=CARD_COLOR); row2.pack(fill="x", pady=6)
        tk.Label(row2, text="New Password:", bg=CARD_COLOR, fg=TEXT_COLOR).pack(side="left", padx=(6,10))
        tk.Entry(row2, textvariable=self.pw_var, show="*", width=30).pack(side="left")
        btn_frame = tk.Frame(card, bg=CARD_COLOR); btn_frame.pack(pady=14)
        tk.Button(btn_frame, text="Register & Enroll Biometrics", bg=ACCENT_COLOR, command=self.on_register).pack(side="left", padx=6)
        tk.Button(btn_frame, text="Back to Login", command=lambda: self.master.show_frame(LoginPage)).pack(side="left", padx=6)

    def on_register(self):
        username = self.username_var.get().strip()
        pw = self.pw_var.get().strip()
        if not username or not pw:
            messagebox.showwarning("Input", "Please enter username and password.")
            return
        db_execute("INSERT OR REPLACE INTO admin (id, username, password_hash, enrolled) VALUES (1,?,?,0)", (username, hashlib.sha256(pw.encode("utf-8")).hexdigest()))
        log_event(username, "admin_registered", "created admin account")
        messagebox.showinfo("Proceed", "Now enroll admin biometrics.")
        enroll_page = self.master.frames[UserEnrollPage]
        enroll_page.set_target(username, is_admin=True)
        self.master.show_frame(UserEnrollPage)

# ---------------- Dashboard ----------------
class DashboardPage(Page):
    def __init__(self, master):
        super().__init__(master)
        self._build()

    def _build(self):
        tk.Label(self, text="CENTRAL MANAGEMENT HUB", bg=BG_COLOR, fg=TEXT_COLOR, font=(FONT_NAME,26,"bold")).pack(anchor="w", padx=30, pady=(18,6))
        tk.Label(self, text="Comprehensive control over security protocols and enterprise data.", bg=BG_COLOR, fg=SUBTEXT_COLOR).pack(anchor="w", padx=30)
        tile_frame = tk.Frame(self, bg=BG_COLOR)
        tile_frame.pack(pady=24)
        tiles = [
            ("User Management", "user", lambda: self.master.show_frame(UserManagementPage)),
            ("Student Management", "student", lambda: self.master.show_frame(StudentManagementPage)),
            ("Attendance System", "attendance", lambda: self.master.show_frame(AttendancePage)),
            ("Database Manager", "db", lambda: messagebox.showinfo("DB", "DB Manager placeholder")),
            ("Activity Manager", "activity", lambda: self.master.show_frame(ActivityManagerPage)),
            ("System Logs", "logs", lambda: self.master.show_frame(SystemLogsPage)),
            ("Admin Settings", "settings", lambda: self.master.show_frame(AdminSettingsPage)),
            ("Logout", "logout", self._logout)
        ]
        for idx, (label, icon_key, cmd) in enumerate(tiles):
            r = idx // 4; c = idx % 4
            frame = tk.Frame(tile_frame, bg=CARD_COLOR, width=230, height=110)
            frame.grid(row=r, column=c, padx=18, pady=18)
            frame.grid_propagate(False)
            icon = self.master.icons.get(icon_key)
            lbl = tk.Label(frame, image=icon, bg=CARD_COLOR); lbl.image = icon; lbl.pack(pady=(10,2))
            btn = tk.Button(frame, text=label, bg=CARD_COLOR, fg=TEXT_COLOR, bd=0, command=cmd)
            btn.pack(expand=True, fill="both")
        tk.Label(self, text="Comprehensive control over security protocols and enterprise data.", bg=BG_COLOR, fg=SUBTEXT_COLOR).pack(side="bottom", pady=12)

    def _logout(self):
        if messagebox.askyesno("Logout", "Confirm logout?"):
            log_event(self.master.current_admin or "admin", "logout", "admin logged out")
            self.master.current_admin = None
            self.master.show_frame(LoginPage)

# ---------------- User Management ----------------
class UserManagementPage(Page):
    def __init__(self, master):
        super().__init__(master)
        self.users_listbox = None
        self._build()

    def _build(self):
        top = tk.Frame(self, bg=BG_COLOR); top.pack(fill="x", padx=20, pady=12)
        tk.Button(top, text="Back", command=lambda: self.master.show_frame(DashboardPage)).pack(side="left")
        tk.Label(top, text="User Management", bg=BG_COLOR, fg=TEXT_COLOR, font=(FONT_NAME,18,"bold")).pack(side="left", padx=12)
        body = tk.Frame(self, bg=BG_COLOR); body.pack(fill="both", expand=True, padx=20, pady=10)
        rows = db_execute("SELECT COUNT(*) FROM users", fetch=True)
        count = rows[0][0] if rows else 0
        if count == 0:
            tk.Button(body, text="Enroll New User", bg=ACCENT_COLOR, command=self.enroll_user).pack(pady=20)
        else:
            btn_frame = tk.Frame(body, bg=BG_COLOR); btn_frame.pack(pady=10)
            tk.Button(btn_frame, text="Enroll New User", bg=ACCENT_COLOR, command=self.enroll_user).pack(side="left", padx=8)
            tk.Button(btn_frame, text="Export CSV", command=self.export_csv).pack(side="left", padx=8)
            tk.Button(btn_frame, text="Delete User", command=self.delete_user).pack(side="left", padx=8)
            tk.Button(btn_frame, text="Update User Activity", command=self.update_user_activity).pack(side="left", padx=8)
            self.users_listbox = tk.Listbox(body, width=60, height=12); self.users_listbox.pack(pady=10)
            self.refresh_users_list()

    def refresh_users_list(self):
        if self.users_listbox is None: return
        self.users_listbox.delete(0, tk.END)
        rows = db_execute("SELECT username, activities, enrolled FROM users", fetch=True)
        for r in rows:
            username, activities_json, enrolled = r
            acts = ", ".join(json.loads(activities_json)) if activities_json else ""
            self.users_listbox.insert(tk.END, f"{username} | Activities: {acts} | Enrolled: {bool(enrolled)}")

    def enroll_user(self):
        page = self.master.frames[UserEnrollPage]; page.set_target(None, is_admin=False); self.master.show_frame(UserEnrollPage)

    def export_csv(self):
        rows = db_execute("SELECT username, activities FROM users", fetch=True)
        if not rows:
            messagebox.showinfo("No users", "No users to export"); return
        fname = filedialog.asksaveasfilename(defaultextension=".csv", filetypes=[("CSV","*.csv")])
        if not fname: return
        import csv
        with open(fname, "w", newline="") as f:
            w = csv.writer(f); w.writerow(["username","activities"])
            for username, activities in rows:
                acts = ",".join(json.loads(activities)) if activities else ""
                w.writerow([username, acts])
        messagebox.showinfo("Exported", f"CSV exported to {fname}")

    def delete_user(self):
        sel = self.users_listbox.curselection()
        if not sel:
            messagebox.showwarning("Select user", "Please select a user to delete"); return
        text = self.users_listbox.get(sel[0]); username = text.split("|")[0].strip()
        if not self._admin_verify(action=f"delete_user:{username}"):
            return
        db_execute("DELETE FROM users WHERE username = ?", (username,))
        db_execute("DELETE FROM biometrics WHERE username = ?", (username,))
        log_event(self.master.current_admin or "admin", "delete_user", username)
        messagebox.showinfo("Deleted", f"User {username} deleted")
        self.refresh_users_list()

    def update_user_activity(self):
        sel = self.users_listbox.curselection()
        if not sel:
            messagebox.showwarning("Select user", "Please select a user to update"); return
        text = self.users_listbox.get(sel[0]); username = text.split("|")[0].strip()
        if not self._admin_verify(action=f"update_activity:{username}"):
            return
        top = tk.Toplevel(self); top.title("Update Activities"); tk.Label(top, text=f"Update activities for {username} (comma separated):").pack(padx=8, pady=8)
        entry = tk.Entry(top, width=50); entry.pack(padx=8, pady=6)
        def do_update():
            arr = [a.strip() for a in entry.get().split(",") if a.strip()]
            db_execute("UPDATE users SET activities = ?, enrolled = 1 WHERE username = ?", (json.dumps(arr), username))
            log_event(self.master.current_admin or username, "update_user_activity", f"{username} -> {arr}")
            top.destroy(); messagebox.showinfo("Updated", f"{username} activities updated"); self.refresh_users_list()
        tk.Button(top, text="Save", command=do_update).pack(pady=8)

    def _admin_verify(self, action="operation"):
        rows = db_execute("SELECT username FROM admin LIMIT 1", fetch=True)
        if not rows:
            messagebox.showerror("Admin missing", "No admin configured"); return False
        admin_username = rows[0][0]
        verifier = Verifier(admin_username, mode=self.master.auth_mode); verifier.start_new_randomization()
        vpage = self.master.frames[VerificationPage]
        result_flag = {"ok": None}
        def cb(result, intr=None):
            result_flag["ok"] = result.success
        vpage.start_verification(verifier, cb, action=action)
        self.master.show_frame(VerificationPage)
        if messagebox.askyesno("Continue", "After completing verification in the opened window click YES to continue."):
            return result_flag["ok"] is True
        return False

# ---------------- User Enrollment Page (in-page preview) ----------------
class UserEnrollPage(Page):
    def __init__(self, master):
        super().__init__(master)
        self.target_username = None
        self.is_admin = False
        self.captures = {}  # modality -> dict { 'full': path, 'crop': path, 'array': ndarray }
        self.preview_job = None
        self.preview_running = False
        self.preview_mode = None  # 'face' or 'palmprint' or 'palmvein'
        # new UI variables
        self.door_var = tk.BooleanVar(value=True)
        self.safe_var = tk.BooleanVar(value=True)
        self._build()

    def _build(self):
        top = tk.Frame(self, bg=BG_COLOR); top.pack(fill="x", padx=12, pady=8)
        tk.Button(top, text="Back", command=self._back).pack(side="left")
        self.title_lbl = tk.Label(top, text="Enroll User", bg=BG_COLOR, fg=TEXT_COLOR, font=(FONT_NAME,16,"bold"))
        self.title_lbl.pack(side="left", padx=16)

        body = tk.Frame(self, bg=BG_COLOR); body.pack(fill="both", expand=True, padx=16, pady=8)
        form = tk.Frame(body, bg=BG_COLOR); form.pack(side="left", padx=8, pady=8)
        tk.Label(form, text="Username:", bg=BG_COLOR, fg=TEXT_COLOR).grid(row=0, column=0, sticky="e")
        self.username_entry = tk.Entry(form, width=30); self.username_entry.grid(row=0, column=1, pady=6)

        # door & safe lock checkboxes default selected
        tk.Checkbutton(form, text="Door Lock", variable=self.door_var, bg=BG_COLOR, fg=TEXT_COLOR).grid(row=1, column=0, columnspan=2, sticky="w", pady=2)
        tk.Checkbutton(form, text="Safe Lock", variable=self.safe_var, bg=BG_COLOR, fg=TEXT_COLOR).grid(row=2, column=0, columnspan=2, sticky="w", pady=2)

        self.enroll_frame = tk.Frame(body, bg=BG_COLOR); self.enroll_frame.pack(side="left", padx=20, pady=6, fill="both", expand=False)
        tk.Button(self.enroll_frame, text="Start Face Preview", command=lambda: self.start_preview("face")).pack(fill="x", pady=6)
        tk.Button(self.enroll_frame, text="Start Palm Print Preview", command=lambda: self.start_preview("palmprint")).pack(fill="x", pady=6)
        tk.Button(self.enroll_frame, text="Start Palm Vein Preview", command=lambda: self.start_preview("palmvein")).pack(fill="x", pady=6)
        tk.Button(self.enroll_frame, text="Stop Preview", command=self.stop_preview).pack(fill="x", pady=6)
        tk.Button(self.enroll_frame, text="Upload Fingerprint (.npy or image)", command=self.upload_fingerprint).pack(fill="x", pady=6)
        tk.Button(self.enroll_frame, text="Enroll Finger via Sensor", command=self.enroll_finger_via_sensor).pack(fill="x", pady=6)

        # New capture/sequence controls
        ctrlf = tk.Frame(self.enroll_frame, bg=BG_COLOR); ctrlf.pack(fill="x", pady=(8,0))
        self.capture_btn = tk.Button(ctrlf, text="Capture Current", command=self.capture_current)
        self.capture_btn.pack(side="left", expand=True, fill="x", padx=2)
        self.next_btn = tk.Button(ctrlf, text="Next Modality", command=self.next_modality, state="disabled")
        self.next_btn.pack(side="left", expand=True, fill="x", padx=2)
        tk.Button(self.enroll_frame, text="Save Enrollment", bg=ACCENT_COLOR, command=self.save_enrollment).pack(fill="x", pady=12)

        # preview canvas and small thumbnails for captured items
        right = tk.Frame(body, bg=BG_COLOR)
        right.pack(side="right", padx=8, fill="both", expand=True)
        self.preview_canvas = tk.Canvas(right, bg="#111", width=520, height=360); self.preview_canvas.pack(padx=8, pady=6)
        thumb_frame = tk.Frame(right, bg=BG_COLOR); thumb_frame.pack(pady=6)
        tk.Label(thumb_frame, text="Face crop", bg=BG_COLOR, fg=TEXT_COLOR).grid(row=0, column=0)
        tk.Label(thumb_frame, text="Palm crop", bg=BG_COLOR, fg=TEXT_COLOR).grid(row=0, column=1)
        self.face_thumb = tk.Canvas(thumb_frame, bg="#222", width=100, height=100); self.face_thumb.grid(row=1, column=0, padx=6)
        self.palm_thumb = tk.Canvas(thumb_frame, bg="#222", width=100, height=100); self.palm_thumb.grid(row=1, column=1, padx=6)

    def set_target(self, username=None, is_admin=False):
        self.target_username = username
        self.is_admin = is_admin
        if username:
            self.username_entry.delete(0, tk.END); self.username_entry.insert(0, username)
            self.title_lbl.config(text=f"Enroll: {username}")
        else:
            self.title_lbl.config(text="Enroll New User")
        # reset captures
        self.captures = {}
        self.update_thumbs()

    def _back(self):
        self.stop_preview(); self.master.close_camera()
        # go back to whichever management page makes sense
        self.master.show_frame(UserManagementPage)

    def start_preview(self, mode):
        """Start in-page preview. 'face' uses camera 0 -> overlay frame 250x250; palms use camera 1 scaled to canvas."""
        self.stop_preview()
        self.preview_mode = mode
        if mode == "face":
            cap = self.master.open_camera(0)
            if cap is None:
                messagebox.showerror("Camera", "Unable to open face camera at index 0")
                return
        else:
            cap = self.master.open_camera(1)
            if cap is None:
                messagebox.showerror("Camera", "Unable to open palm camera at index 1")
                return
        self.preview_running = True
        # enable capture and disable next until capture is done
        self.capture_btn.config(state="normal")
        self.next_btn.config(state="disabled")
        self._preview_loop()

    def _preview_loop(self):
        if not self.preview_running:
            return
        cap = self.master.cap
        if cap is None:
            self.preview_running = False
            return
        ret, frame = cap.read()
        if ret and frame is not None:
            canvas_w = int(self.preview_canvas['width']); canvas_h = int(self.preview_canvas['height'])
            # compute center 250x250 crop in frame coordinates for overlay and future crop
            h, w = frame.shape[:2]
            crop_w, crop_h = 250, 250
            cx = w // 2; cy = h // 2
            left = max(0, cx - crop_w//2); top = max(0, cy - crop_h//2)
            right = min(w, left + crop_w); bottom = min(h, top + crop_h)
            # For preview: scale full frame to preview canvas
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(rgb)
            img.thumbnail((canvas_w, canvas_h))
            imgtk = ImageTk.PhotoImage(img)
            self.preview_canvas.delete("all")
            self.preview_canvas.create_image(0, 0, anchor="nw", image=imgtk)
            # draw centered overlay rectangle representing 250x250 - map coordinates from frame->display
            # compute scale from frame to thumbnail display:
            scale_x = img.width / w
            scale_y = img.height / h
            disp_left = int(left * scale_x)
            disp_top = int(top * scale_y)
            disp_right = int(right * scale_x)
            disp_bottom = int(bottom * scale_y)
            self.preview_canvas.create_rectangle(disp_left, disp_top, disp_right, disp_bottom, outline="#ffcc33", width=2)
            self.preview_canvas.imgtk = imgtk
        self.preview_job = self.after(30, self._preview_loop)

    def stop_preview(self):
        self.preview_running = False
        if getattr(self, "preview_job", None):
            try:
                self.after_cancel(self.preview_job)
            except Exception:
                pass
            self.preview_job = None
        try:
            self.preview_canvas.delete("all")
        except Exception:
            pass

    def upload_fingerprint(self):
        path = filedialog.askopenfilename(title="Select fingerprint (.npy or image)", filetypes=[("All files","*.*")])
        if not path:
            return
        uname = self.username_entry.get().strip() or f"user_{int(time.time())}"
        fdir = os.path.join(DATASET_DIR, f"person_{uname}", "fingerprint"); os.makedirs(fdir, exist_ok=True)
        if path.lower().endswith(".npy"):
            dst = os.path.join(fdir, os.path.basename(path)); shutil.copy(path, dst)
            self.captures["fingerprint"] = {"full": dst, "crop": None, "array": None}
            messagebox.showinfo("Saved", f"Copied fingerprint vector to {dst}")
        else:
            img = cv2.imread(path)
            if img is None:
                messagebox.showerror("Error", "Cannot read file"); return
            vec = embed_palm_from_bgr(img, "palmprint")
            dst = os.path.join(fdir, f"fingerprint_{int(time.time())}.npy"); np.save(dst, vec)
            self.captures["fingerprint"] = {"full": dst, "crop": None, "array": None}
            messagebox.showinfo("Saved", f"Fingerprint vector saved to {dst}")

    def enroll_finger_via_sensor(self):
        if finger_sensor is None:
            messagebox.showerror("Fingerprint", "Fingerprint sensor not available")
            return
        uname = self.username_entry.get().strip()
        if not uname:
            messagebox.showwarning("Input", "Provide username before enrolling fingerprint"); return
        # create storage dir
        fdir = os.path.join(DATASET_DIR, f"person_{uname}", "fingerprint"); os.makedirs(fdir, exist_ok=True)
        # ask for slot number to store in sensor memory
        slot = simpledialog.askinteger("Template Slot", "Enter sensor slot number (1-255) to store template (optional):", minvalue=1, maxvalue=255)
        if slot is None:
            slot = 1
        # run enrollment in thread to avoid blocking UI
        def worker():
            ok, info = enroll_finger_from_sensor(fdir, finger_sensor, slot, timeout=30)
            if ok:
                saved_path = info
                if saved_path:
                    self.captures["fingerprint"] = {"full": saved_path, "crop": None, "array": None}
                    messagebox.showinfo("Fingerprint Enrolled", f"Fingerprint enrolled and saved to {saved_path}")
                else:
                    # enrolled but export not available
                    self.captures["fingerprint"] = {"full": None, "crop": None, "array": None}
                    messagebox.showinfo("Fingerprint Enrolled", "Fingerprint enrolled into sensor memory (export not available).")
            else:
                messagebox.showerror("Enrollment Failed", f"Enrollment failed: {info}")
        threading.Thread(target=worker, daemon=True).start()

    def update_thumbs(self):
        # draw small thumbnails if captures exist
        try:
            self.face_thumb.delete("all"); self.palm_thumb.delete("all")
            if "face" in self.captures and self.captures["face"].get("crop"):
                img = Image.open(self.captures["face"]["crop"]).convert("RGB")
                img.thumbnail((100,100))
                imgtk = ImageTk.PhotoImage(img)
                self.face_thumb.create_image(0,0,anchor="nw", image=imgtk)
                self.face_thumb.img = imgtk
            if "palmprint" in self.captures and self.captures["palmprint"].get("crop"):
                img = Image.open(self.captures["palmprint"]["crop"]).convert("RGB")
                img.thumbnail((100,100))
                imgtk = ImageTk.PhotoImage(img)
                self.palm_thumb.create_image(0,0,anchor="nw", image=imgtk)
                self.palm_thumb.img = imgtk
        except Exception:
            pass

    def capture_current(self):
        """Capture from the active preview_mode. For face: save full-resolution image and a center 250x250 crop (cutout)."""
        if not self.preview_mode:
            messagebox.showwarning("Preview", "Start preview for a modality first.")
            return
        cap = self.master.cap
        if cap is None:
            messagebox.showerror("Camera", "Camera not available")
            return
        r, frame = cap.read()
        if not r or frame is None:
            messagebox.showerror("Camera", "Failed to read from camera")
            return
        uname = self.username_entry.get().strip() or f"user_{int(time.time())}"
        # directories
        folder = os.path.join(DATASET_DIR, f"person_{uname}", self.preview_mode); os.makedirs(folder, exist_ok=True)
        ts = int(time.time())
        if self.preview_mode == "face":
            # save full-resolution
            full_path = os.path.join(folder, f"face_full_{ts}.jpg")
            cv2.imwrite(full_path, frame)
            # compute centered 250x250 crop at native resolution (cutout)
            h, w = frame.shape[:2]
            crop_w, crop_h = 250, 250
            cx = w // 2; cy = h // 2
            left = max(0, cx - crop_w//2); top = max(0, cy - crop_h//2)
            right = min(w, left + crop_w); bottom = min(h, top + crop_h)
            crop = frame[top:bottom, left:right]
            # If frame smaller than 250x250 in either dimension, pad/rescale to 250x250 to ensure consistent crop size
            if crop.shape[0] != 250 or crop.shape[1] != 250:
                crop = cv2.copyMakeBorder(crop, 0, max(0, 250 - crop.shape[0]), 0, max(0, 250 - crop.shape[1]), cv2.BORDER_CONSTANT, value=(0,0,0))
                crop = cv2.resize(crop, (250,250))
            crop_path = os.path.join(folder, f"face_crop_{ts}_250x250.jpg")
            cv2.imwrite(crop_path, crop)
            self.captures["face"] = {"full": full_path, "crop": crop_path, "array": crop}
            messagebox.showinfo("Captured", f"Face captured (full saved to {full_path}, crop saved to {crop_path})")
        else:
            # palm modalities: process/enhance like earlier for better template.
            h, w = frame.shape[:2]
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            if self.preview_mode == "palmprint":
                clahe = cv2.createCLAHE(clipLimit=5.0, tileGridSize=(8,8)); p_local = clahe.apply(gray)
                broad = cv2.createCLAHE(clipLimit=5.0/1.5, tileGridSize=(16,16)).apply(p_local)
                p_blur = cv2.GaussianBlur(broad, (0,0), 10); final = cv2.addWeighted(broad, 1.8, p_blur, -0.8, 0)
            else:
                gray_vein = cv2.GaussianBlur(gray, (3,3), 0)
                v_local = cv2.createCLAHE(clipLimit=15.0, tileGridSize=(16,16)).apply(gray_vein)
                vein_enh = cv2.createCLAHE(clipLimit=15.0/1.5, tileGridSize=(32,32)).apply(v_local)
                v_blur = cv2.GaussianBlur(vein_enh, (0,0), 10); final = cv2.addWeighted(vein_enh, 1.5, v_blur, -0.5, 0)
            img = Image.fromarray(final).convert("L").resize(PALM_SAVE_SIZE)
            full_path = os.path.join(folder, f"{self.preview_mode}_{ts}.jpg")
            img.save(full_path)
            # create a crop (center 250x250) for thumbnail/consistency
            # convert final to BGR for crop
            final_bgr = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR) if isinstance(img, Image.Image) else frame
            fh, fw = final_bgr.shape[:2]
            crop_w, crop_h = 250, 250
            cx = fw // 2; cy = fh // 2
            left = max(0, cx - crop_w//2); top = max(0, cy - crop_h//2)
            right = min(fw, left + crop_w); bottom = min(fh, top + crop_h)
            crop = final_bgr[top:bottom, left:right]
            if crop.shape[0] != 250 or crop.shape[1] != 250:
                crop = cv2.copyMakeBorder(crop, 0, max(0, 250 - crop.shape[0]), 0, max(0, 250 - crop.shape[1]), cv2.BORDER_CONSTANT, value=(0,0,0))
                crop = cv2.resize(crop, (250,250))
            crop_path = os.path.join(folder, f"{self.preview_mode}_crop_{ts}_250x250.jpg")
            cv2.imwrite(crop_path, crop)
            self.captures[self.preview_mode] = {"full": full_path, "crop": crop_path, "array": crop}
            messagebox.showinfo("Captured", f"{self.preview_mode} captured and saved to {full_path}")
        # after capture, enable Next button
        self.next_btn.config(state="normal")
        self.update_thumbs()

    def next_modality(self):
        """If preview_mode was face, move to palm; if palm, move to palmvein or finish."""
        order = ["face", "palmprint", "palmvein"]
        if self.preview_mode not in order:
            return
        idx = order.index(self.preview_mode)
        # pick next available
        for i in range(idx+1, len(order)):
            try_mode = order[i]
            # start preview for next mode
            self.start_preview(try_mode)
            return
        # if none next, disable next button
        self.next_btn.config(state="disabled")
        self.capture_btn.config(state="normal")
        messagebox.showinfo("Sequence", "No further preview steps. You can save enrollment.")

    def save_enrollment(self):
        username = self.username_entry.get().strip()
        if not username:
            messagebox.showwarning("Input", "Please provide username"); return

        # If preview-based captures exist, they are already saved in self.captures by capture_current.
        # If not captured yet but preview active, ask user whether to capture now.
        if not self.captures:
            if messagebox.askyesno("No captures", "No captures were taken. Capture current preview now?"):
                self.capture_current()
            else:
                messagebox.showwarning("No data", "Enrollment requires at least one biometric capture.")
                return

        # Write users table
        db_execute("INSERT OR IGNORE INTO users (username, activities, enrolled) VALUES (?,?,?)", (username, json.dumps([]), 1))
        # Save each captured modality
        for mod, info in self.captures.items():
            path_to_store = info.get("full") if info else None
            if path_to_store:
                db_execute("INSERT OR REPLACE INTO biometrics (username, modality, path) VALUES (?,?,?)", (username, mod, path_to_store))
        # Record door & safe lock selections as special biometrics (modality names)
        if self.door_var.get():
            db_execute("INSERT OR REPLACE INTO biometrics (username, modality, path) VALUES (?,?,?)", (username, "door_lock", "enabled"))
        if self.safe_var.get():
            db_execute("INSERT OR REPLACE INTO biometrics (username, modality, path) VALUES (?,?,?)", (username, "safe_lock", "enabled"))

        log_event(self.master.current_admin or username, "enroll_user", username)
        if self.is_admin:
            db_execute("UPDATE admin SET enrolled = 1 WHERE username = ?", (username,))
            messagebox.showinfo("Admin enrolled", "Admin biometric enrollment complete. Please login with new password.")
            self.stop_preview()
            self.master.show_frame(LoginPage)
        else:
            messagebox.showinfo("Enrolled", f"User {username} enrolled.")
            self.stop_preview()
            self.master.show_frame(UserManagementPage)

# ---------------- Verification Page ----------------
class VerificationPage(Page):
    def __init__(self, master):
        super().__init__(master)
        self.verifier = None
        self.callback = None
        self.action = None
        self.running = False
        self.preview_job = None

        # New sequential capture state
        self.modalities = []
        self.current_index = 0
        self.provided = {}
        self._build()

    def _build(self):
        top = tk.Frame(self, bg=BG_COLOR); top.pack(fill="x", pady=6)
        tk.Button(top, text="Back", command=lambda: self.master.show_frame(DashboardPage)).pack(side="left")
        self.title_lbl = tk.Label(top, text="Verification", bg=BG_COLOR, fg=TEXT_COLOR, font=(FONT_NAME,16,"bold"))
        self.title_lbl.pack(side="left", padx=12)
        self.info_lbl = tk.Label(self, text="", bg=BG_COLOR, fg=SUBTEXT_COLOR); self.info_lbl.pack(pady=6)
        body = tk.Frame(self, bg=BG_COLOR); body.pack(fill="both", expand=True)
        # We'll use left_canvas to show the current modality preview
        self.left_canvas = tk.Canvas(body, bg="#111", width=640, height=480); self.left_canvas.pack(side="left", padx=10, pady=10)
        # right canvas can show a small thumbnail of last capture or next expected modality
        self.right_canvas = tk.Canvas(body, bg="#111", width=320, height=240); self.right_canvas.pack(side="left", padx=10, pady=10)
        ctrls = tk.Frame(self, bg=BG_COLOR); ctrls.pack(pady=10)
        # Buttons: Capture (for current modality), Next (move to next modality after capture), Verify (run verifier when all captured), Skip Attempt
        self.capture_btn = tk.Button(ctrls, text="Capture", bg=ACCENT_COLOR, command=self.capture_current_modality)
        self.capture_btn.pack(side="left", padx=8)
        self.next_btn = tk.Button(ctrls, text="Next", command=self.next_modality, state="disabled")
        self.next_btn.pack(side="left", padx=8)
        self.verify_btn = tk.Button(ctrls, text="Verify", command=self.verify_all, state="disabled")
        self.verify_btn.pack(side="left", padx=8)
        tk.Button(ctrls, text="Skip Attempt", command=self.skip_attempt).pack(side="left", padx=8)
        self.msg = tk.Label(self, text="", bg=BG_COLOR, fg=TEXT_COLOR); self.msg.pack(pady=6)

    def start_verification(self, verifier, callback, action=None):
        self.verifier = verifier
        self.callback = callback
        self.action = action
        self.verifier.start_new_randomization()
        self.modalities = list(self.verifier.current_modalities)
        self.current_index = 0
        self.provided = {}
        self.info_lbl.config(text=f"Verifying {self.verifier.username} - Mode: {self.verifier.mode}\nSequence: {', '.join(self.modalities)}")
        self.msg.config(text="Follow instructions: capture each modality in order.")
        self.running = True
        # Enable initial buttons
        self.capture_btn.config(state="normal")
        self.next_btn.config(state="disabled")
        self.verify_btn.config(state="disabled")
        self._preview_loop()

    def _preview_loop(self):
        if not self.running:
            return
        # show preview of the current modality in the left canvas
        current_mod = None
        if self.current_index < len(self.modalities):
            current_mod = self.modalities[self.current_index]
        else:
            current_mod = None
        # Try to open appropriate camera depending on current_mod
        frame = None
        if current_mod == "face":
            cap = self.master.open_camera(0)
            if cap and cap.isOpened():
                r,f = cap.read()
                if r and f is not None:
                    # Show centered crop region scaled to left canvas to indicate where capture will be taken
                    h,w = f.shape[:2]
                    crop_w, crop_h = 250, 250
                    cx = w // 2; cy = h // 2
                    left = max(0, cx - crop_w//2); top = max(0, cy - crop_h//2)
                    right = min(w, left + crop_w); bottom = min(h, top + crop_h)
                    crop = f[top:bottom, left:right]
                    display_img = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
                    display_img = cv2.resize(display_img, (640,480)) if (display_img.shape[1] > 0 and display_img.shape[0] > 0) else np.zeros((480,640,3), dtype=np.uint8)
                    frame = display_img
        elif current_mod in ("palmprint", "palmvein"):
            cap = self.master.open_camera(1)
            if cap and cap.isOpened():
                r,f = cap.read()
                if r and f is not None:
                    gray = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
                    if current_mod == "palmprint":
                        clahe = cv2.createCLAHE(clipLimit=5.0, tileGridSize=(8,8)); p_local = clahe.apply(gray)
                        broad = cv2.createCLAHE(clipLimit=5.0/1.5, tileGridSize=(16,16)).apply(p_local)
                        p_blur = cv2.GaussianBlur(broad, (0,0), 10); final = cv2.addWeighted(broad, 1.8, p_blur, -0.8, 0)
                    else:
                        gray_vein = cv2.GaussianBlur(gray, (3,3), 0)
                        v_local = cv2.createCLAHE(clipLimit=15.0, tileGridSize=(16,16)).apply(gray_vein)
                        vein_enh = cv2.createCLAHE(clipLimit=15.0/1.5, tileGridSize=(32,32)).apply(v_local)
                        v_blur = cv2.GaussianBlur(vein_enh, (0,0), 10); final = cv2.addWeighted(vein_enh, 1.5, v_blur, -0.5, 0)
                    display_img = cv2.cvtColor(final, cv2.COLOR_GRAY2RGB)
                    display_img = cv2.resize(display_img, (640,480))
                    frame = display_img
        else:
            # show a blank frame or instruction
            frame = np.zeros((480,640,3), dtype=np.uint8)

        if frame is not None:
            try:
                im = Image.fromarray(frame)
                imgtk = ImageTk.PhotoImage(im)
                self.left_canvas.delete("all")
                self.left_canvas.create_image(0,0,anchor="nw", image=imgtk)
                self.left_canvas.imgtk = imgtk
            except Exception:
                pass

        self.preview_job = self.after(60, self._preview_loop)

    def stop_preview(self):
        self.running = False
        if getattr(self, "preview_job", None):
            try:
                self.after_cancel(self.preview_job)
            except Exception:
                pass
            self.preview_job = None
        self.left_canvas.delete("all"); self.right_canvas.delete("all")

    def capture_current_modality(self):
        """Capture only the current required modality and store into self.provided; sequential flow."""
        if self.current_index >= len(self.modalities):
            messagebox.showinfo("Done", "All modalities already captured.")
            return
        mod = self.modalities[self.current_index]
        # fingerprint handled via sensor
        if mod == "fingerprint":
            if finger_sensor is None:
                messagebox.showerror("Fingerprint", "Fingerprint sensor not available")
                return
            prov_vec = sensor_read_fingerprint(finger_sensor, timeout=12)
            if prov_vec is None:
                messagebox.showerror("Fingerprint", "Failed to read fingerprint. Try again.")
                return
            self.provided["fingerprint"] = prov_vec
            # update thumbnail/right canvas
            self.right_canvas.delete("all"); self.right_canvas.create_text(10,10,anchor="nw", text="Fingerprint read", fill=TEXT_COLOR)
        elif mod == "face":
            cap = self.master.open_camera(0)
            if cap is None:
                messagebox.showerror("Camera", "Face camera not available at index 0"); return
            r,f = cap.read()
            if not r or f is None:
                messagebox.showerror("Camera", "Could not read frame from face camera"); return
            h,w = f.shape[:2]
            crop_w, crop_h = 250,250
            cx = w // 2; cy = h // 2
            left = max(0, cx - crop_w//2); top = max(0, cy - crop_h//2)
            right = min(w, left + crop_w); bottom = min(h, top + crop_h)
            crop = f[top:bottom, left:right]
            if crop.shape[0] != 250 or crop.shape[1] != 250:
                crop = cv2.copyMakeBorder(crop, 0, max(0, 250 - crop.shape[0]), 0, max(0, 250 - crop.shape[1]), cv2.BORDER_CONSTANT, value=(0,0,0))
                crop = cv2.resize(crop, (250,250))
            self.provided["face"] = crop
            # show captured small preview on right canvas
            try:
                rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB); im = Image.fromarray(rgb).resize((320,240)); imgtk = ImageTk.PhotoImage(im)
                self.right_canvas.delete("all"); self.right_canvas.create_image(0,0,anchor="nw", image=imgtk); self.right_canvas.imgtk = imgtk
            except Exception:
                pass
        elif mod in ("palmprint","palmvein"):
            cap = self.master.open_camera(1)
            if cap is None:
                messagebox.showerror("Camera", "Palm camera not available at index 1"); return
            r,f = cap.read()
            if not r or f is None:
                messagebox.showerror("Camera", "Could not read frame from palm camera"); return
            gray = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
            if mod == "palmprint":
                clahe = cv2.createCLAHE(clipLimit=5.0, tileGridSize=(8,8)); p_local = clahe.apply(gray)
                broad = cv2.createCLAHE(clipLimit=5.0/1.5, tileGridSize=(16,16)).apply(p_local)
                p_blur = cv2.GaussianBlur(broad, (0,0), 10); final = cv2.addWeighted(broad, 1.8, p_blur, -0.8, 0)
            else:
                gray_vein = cv2.GaussianBlur(gray, (3,3), 0)
                v_local = cv2.createCLAHE(clipLimit=15.0, tileGridSize=(16,16)).apply(gray_vein)
                vein_enh = cv2.createCLAHE(clipLimit=15.0/1.5, tileGridSize=(32,32)).apply(v_local)
                v_blur = cv2.GaussianBlur(vein_enh, (0,0), 10); final = cv2.addWeighted(vein_enh, 1.5, v_blur, -0.5, 0)
            # convert final to BGR for embedding
            final_bgr = cv2.cvtColor(final, cv2.COLOR_GRAY2BGR)
            self.provided[mod] = final_bgr
            try:
                rgb = cv2.cvtColor(final_bgr, cv2.COLOR_BGR2RGB); im = Image.fromarray(rgb).resize((320,240)); imgtk = ImageTk.PhotoImage(im)
                self.right_canvas.delete("all"); self.right_canvas.create_image(0,0,anchor="nw", image=imgtk); self.right_canvas.imgtk = imgtk
            except Exception:
                pass
        # After capture, enable next button (or verify if last)
        self.next_btn.config(state="normal")
        if self.current_index >= len(self.modalities)-1:
            self.verify_btn.config(state="normal")
            self.capture_btn.config(state="disabled")
        else:
            self.capture_btn.config(state="disabled")

    def next_modality(self):
        # Move to next modality in sequence
        if self.current_index < len(self.modalities)-1:
            self.current_index += 1
            self.msg.config(text=f"Now capture: {self.modalities[self.current_index]}")
            # update preview loop will show next modality automatically
            self.capture_btn.config(state="normal")
            self.next_btn.config(state="disabled")
            self.verify_btn.config(state="disabled")
        else:
            self.msg.config(text="No more modalities. Click Verify.")
            self.next_btn.config(state="disabled")

    def verify_all(self):
        # Run verifier.attempt_match with provided dict
        if not self.provided:
            messagebox.showwarning("No captures", "No modalities captured for verification.")
            return
        res = self.verifier.attempt_match(self.provided)
        if res.success:
            messagebox.showinfo("Verified", "Verification succeeded")
            log_event(self.master.current_admin or self.verifier.username, "verified", f"{self.action or 'operation'}")
            if self.callback:
                try:
                    self.callback(res)
                except Exception:
                    pass
            self.stop_preview(); self.master.close_camera()
            return
        else:
            self.msg.config(text=f"Attempt failed: {res.reason}", fg="#ff9999")
            cont, intruder, newmods = self.verifier.register_attempt_and_check_intruder()
            if intruder:
                cap = self.master.open_camera(0); r,f = (cap.read() if cap else (False, None))
                imgp = None
                if r and f is not None:
                    imgp = save_intruder_image(f, self.action or "intruder")
                messagebox.showerror("Intruder", "Marked as intruder")
                log_event(self.master.current_admin or "unknown", "intruder", f"action={self.action} img={imgp}")
                if self.callback:
                    try:
                        self.callback(VerificationResult(False, "intruder", []), imgp)
                    except Exception:
                        pass
                self.stop_preview(); self.master.close_camera()
                return
            else:
                if newmods:
                    self.msg.config(text=f"New modalities: {', '.join(newmods)}. Attempts reset.", fg=TEXT_COLOR)
                else:
                    self.msg.config(text=f"Attempts left: {self.verifier.attempts_left}", fg=TEXT_COLOR)
            # reset UI for another attempt
            self.capture_btn.config(state="normal")
            self.next_btn.config(state="disabled")
            self.verify_btn.config(state="disabled")
            self.provided = {}
            self.current_index = 0

    def skip_attempt(self):
        cont, intruder, newmods = self.verifier.register_attempt_and_check_intruder()
        if intruder:
            cap = self.master.open_camera(0); r,f = (cap.read() if cap else (False, None))
            imgp = None
            if r and f is not None:
                imgp = save_intruder_image(f, "skip_intruder")
            messagebox.showerror("Intruder", "Marked as intruder")
            log_event(self.master.current_admin or "unknown", "intruder", f"skip image={imgp}")
            if self.callback:
                try:
                    self.callback(VerificationResult(False, "intruder", []), imgp)
                except Exception:
                    pass
            self.stop_preview(); self.master.close_camera()
        else:
            if newmods:
                self.msg.config(text=f"New modalities: {', '.join(newmods)}")
            else:
                self.msg.config(text=f"Attempts left: {self.verifier.attempts_left}")

# ---------------- Student & Class & Attendance Pages ----------------
class StudentManagementPage(Page):
    def __init__(self, master):
        super().__init__(master)
        self.class_listbox = None
        self._build()

    def _build(self):
        top = tk.Frame(self, bg=BG_COLOR); top.pack(fill="x", padx=12, pady=8)
        tk.Button(top, text="Back", command=lambda: self.master.show_frame(DashboardPage)).pack(side="left")
        tk.Label(top, text="Student Management", bg=BG_COLOR, fg=TEXT_COLOR, font=(FONT_NAME,16,"bold")).pack(side="left", padx=12)
        body = tk.Frame(self, bg=BG_COLOR); body.pack(fill="both", expand=True)
        tk.Button(body, text="Create New Class", bg=ACCENT_COLOR, command=self.create_class).pack(pady=8)
        self.class_listbox = tk.Listbox(body, width=80, height=12); self.class_listbox.pack(pady=8)
        btn_frame = tk.Frame(body, bg=BG_COLOR); btn_frame.pack(pady=6)
        tk.Button(btn_frame, text="Open Class", command=self.open_class).pack(side="left", padx=6)
        tk.Button(btn_frame, text="Delete Class", command=self.delete_class).pack(side="left", padx=6)
        tk.Button(btn_frame, text="Refresh", command=self.refresh_classes).pack(side="left", padx=6)
        self.refresh_classes()

    def refresh_classes(self):
        self.class_listbox.delete(0, tk.END)
        rows = db_execute("SELECT id, level, department FROM classes", fetch=True)
        for r in rows:
            cid, level, dept = r
            self.class_listbox.insert(tk.END, f"{cid} | {level} | {dept}")

    def create_class(self):
        top = tk.Toplevel(self); top.title("Create Class")
        tk.Label(top, text="Class Level:").grid(row=0, column=0); lev = tk.Entry(top); lev.grid(row=0, column=1)
        tk.Label(top, text="Department:").grid(row=1, column=0); dep = tk.Entry(top); dep.grid(row=1, column=1)
        def do_create():
            l = lev.get().strip(); d = dep.get().strip()
            if not l or not d:
                messagebox.showwarning("Input", "Provide both level and department"); return
            db_execute("INSERT INTO classes (level, department) VALUES (?,?)", (l, d))
            top.destroy(); self.refresh_classes()
        tk.Button(top, text="Create", command=do_create).grid(row=2, column=0, columnspan=2, pady=8)

    def open_class(self):
        sel = self.class_listbox.curselection()
        if not sel:
            messagebox.showwarning("Select", "Choose a class"); return
        text = self.class_listbox.get(sel[0])
        cid = int(text.split("|")[0].strip())
        page = self.master.frames[ClassEditPage]; page.set_class(cid); self.master.show_frame(ClassEditPage)

    def delete_class(self):
        sel = self.class_listbox.curselection()
        if not sel:
            messagebox.showwarning("Select", "Choose a class to delete"); return
        text = self.class_listbox.get(sel[0]); cid = int(text.split("|")[0].strip())
        verifier = Verifier(self.master.current_admin or "admin", mode=self.master.auth_mode); verifier.start_new_randomization()
        vpage = self.master.frames[VerificationPage]
        vpage.start_verification(verifier, lambda r, i=None: None, action=f"delete_class:{cid}")
        self.master.show_frame(VerificationPage)
        if messagebox.askyesno("Confirm", "After verification window, click YES to confirm deletion"):
            db_execute("DELETE FROM classes WHERE id = ?", (cid,))
            db_execute("DELETE FROM students WHERE class_id = ?", (cid,))
            messagebox.showinfo("Deleted", f"Class {cid} deleted"); self.refresh_classes()

class ClassEditPage(Page):
    def __init__(self, master):
        super().__init__(master)
        self.class_id = None
        self.table = None
        self._build()

    def _build(self):
        top = tk.Frame(self, bg=BG_COLOR); top.pack(fill="x")
        tk.Button(top, text="Back", command=lambda: self.master.show_frame(StudentManagementPage)).pack(side="left")
        self.title_lbl = tk.Label(top, text="Edit Class", bg=BG_COLOR, fg=TEXT_COLOR, font=(FONT_NAME,16,"bold")); self.title_lbl.pack(side="left", padx=12)
        body = tk.Frame(self, bg=BG_COLOR); body.pack(fill="both", expand=True)
        toolbar = tk.Frame(body, bg=BG_COLOR); toolbar.pack(pady=8)
        tk.Button(toolbar, text="Add Student", command=self.add_student).pack(side="left", padx=6)
        tk.Button(toolbar, text="Delete Selected Students", command=self.delete_students).pack(side="left", padx=6)
        tk.Button(toolbar, text="Export", command=self.export_students).pack(side="left", padx=6)
        self.table = ttk.Treeview(body, columns=("matric","name","enrolled"), show="headings")
        self.table.heading("matric", text="Matric Number"); self.table.heading("name", text="Name"); self.table.heading("enrolled", text="Enrolled")
        self.table.pack(fill="both", expand=True, pady=8)

    def set_class(self, cid):
        self.class_id = cid
        row = db_execute("SELECT level, department FROM classes WHERE id = ?", (cid,), fetch=True)
        if row:
            lvl, dept = row[0]; self.title_lbl.config(text=f"Class: {lvl} - {dept}")
        self.refresh_students()

    def refresh_students(self):
        for i in self.table.get_children(): self.table.delete(i)
        rows = db_execute("SELECT id, name, matric, enrolled FROM students WHERE class_id = ?", (self.class_id,), fetch=True)
        for r in rows:
            sid, name, matric, enrolled = r; self.table.insert("", "end", iid=str(sid), values=(matric, name, bool(enrolled)))

    def add_student(self):
        top = tk.Toplevel(self); top.title("Add Student")
        tk.Label(top, text="Name:").grid(row=0, column=0); name_e = tk.Entry(top); name_e.grid(row=0, column=1)
        tk.Label(top, text="Matric No:").grid(row=1, column=0); mat_e = tk.Entry(top); mat_e.grid(row=1, column=1)
        def do_add():
            name = name_e.get().strip(); matric = mat_e.get().strip()
            if not name or not matric: messagebox.showwarning("Input", "Provide both name and matric"); return
            db_execute("INSERT INTO students (class_id, name, matric, enrolled) VALUES (?,?,?,?)", (self.class_id, name, matric, 0))
            top.destroy(); self.refresh_students()
            if messagebox.askyesno("Enroll", "Enroll biometrics for this student now?"):
                page = self.master.frames[UserEnrollPage]; page.set_target(matric, is_admin=False); self.master.show_frame(UserEnrollPage)
        tk.Button(top, text="Add", command=do_add).grid(row=2, column=0, columnspan=2)

    def delete_students(self):
        selected = self.table.selection()
        if not selected: messagebox.showwarning("Select", "Select students to delete"); return
        for sid in selected: db_execute("DELETE FROM students WHERE id = ?", (int(sid),))
        self.refresh_students()

    def export_students(self):
        rows = db_execute("SELECT name, matric FROM students WHERE class_id = ?", (self.class_id,), fetch=True)
        if not rows: messagebox.showinfo("No students", "No students to export"); return
        fname = filedialog.asksaveasfilename(defaultextension=".csv")
        if not fname: return
        import csv
        with open(fname, "w", newline="") as f:
            w = csv.writer(f); w.writerow(["Name","Matric"])
            for name, matric in rows: w.writerow([name, matric])
        messagebox.showinfo("Exported", f"Students exported to {fname}")

class AttendancePage(Page):
    def __init__(self, master):
        super().__init__(master)
        self.course_list = None
        self._build()

    def _build(self):
        top = tk.Frame(self, bg=BG_COLOR); top.pack(fill="x")
        tk.Button(top, text="Back", command=lambda: self.master.show_frame(DashboardPage)).pack(side="left")
        tk.Label(top, text="Attendance System", bg=BG_COLOR, fg=TEXT_COLOR, font=(FONT_NAME,16,"bold")).pack(side="left", padx=12)
        body = tk.Frame(self, bg=BG_COLOR); body.pack(fill="both", expand=True, padx=10, pady=10)
        tk.Button(body, text="Add New Course", bg=ACCENT_COLOR, command=self.add_course).pack(pady=6)
        tk.Button(body, text="Export Attendance", command=self.export_attendance).pack(pady=6)
        self.course_list = tk.Listbox(body, width=60, height=12); self.course_list.pack(pady=8)
        tk.Button(body, text="Open Course", command=self.open_course).pack()
        self.refresh_courses()

    def refresh_courses(self):
        self.course_list.delete(0, tk.END)
        rows = db_execute("SELECT id, name FROM courses", fetch=True)
        for r in rows: cid, name = r; self.course_list.insert(tk.END, f"{cid} | {name}")

    def add_course(self):
        top = tk.Toplevel(self); tk.Label(top, text="Course name:").grid(row=0, column=0); name_e = tk.Entry(top); name_e.grid(row=0, column=1)
        classes = db_execute("SELECT id, level, department FROM classes", fetch=True)
        lb = tk.Listbox(top, selectmode="multiple", width=40)
        for c in classes: lb.insert(tk.END, f"{c[0]}|{c[1]}|{c[2]}")
        lb.grid(row=1, column=0, columnspan=2, pady=6)
        def do_create():
            cname = name_e.get().strip()
            if not cname: messagebox.showwarning("Input", "Provide course name"); return
            db_execute("INSERT INTO courses (name) VALUES (?)", (cname,))
            cid = db_execute("SELECT id FROM courses WHERE name = ?", (cname,), fetch=True)[0][0]
            sels = lb.curselection()
            for s in sels:
                class_id = int(lb.get(s).split("|")[0]); db_execute("INSERT INTO course_classes (course_id, class_id) VALUES (?,?)", (cid, class_id))
            top.destroy(); self.refresh_courses()
        tk.Button(top, text="Create Course", command=do_create).grid(row=2, column=0, columnspan=2, pady=8)

    def open_course(self):
        sel = self.course_list.curselection()
        if not sel: messagebox.showwarning("Select", "Select a course"); return
        cid = int(self.course_list.get(sel[0]).split("|")[0].strip())
        top = tk.Toplevel(self); top.title("Attendance Session"); tk.Label(top, text="Course Attendance Session").pack()
        tk.Button(top, text="End Session & Save", command=top.destroy).pack()
        tk.Label(top, text="Matric No:").pack(); matric_e = tk.Entry(top); matric_e.pack()
        def mark():
            matric = matric_e.get().strip()
            if not matric: messagebox.showwarning("Input", "Enter matric number"); return
            rows = db_execute("SELECT class_id FROM course_classes WHERE course_id = ?", (cid,), fetch=True)
            class_ids = [r[0] for r in rows]
            if not class_ids:
                messagebox.showerror("No classes", "No classes attached to this course"); return
            rows2 = db_execute(f"SELECT matric FROM students WHERE class_id IN ({','.join(['?']*len(class_ids))})", tuple(class_ids), fetch=True)
            student_mat = [r[0] for r in rows2]
            if matric not in student_mat:
                cap = self.master.open_camera(0); ret, frame = (cap.read() if cap else (False, None))
                if ret and frame is not None:
                    imgp = save_intruder_image(frame, f"attendance_attempt_course_{cid}")
                    messagebox.showerror("Intruder", f"User not enrolled in course. Intruder saved to {imgp}")
                return
            verifier = Verifier(matric, mode=self.master.auth_mode); verifier.start_new_randomization()
            vpage = self.master.frames[VerificationPage]
            def cb(result, intr=None):
                if result.success:
                    db_execute("INSERT INTO attendance (course_id, matric, date, present) VALUES (?,?,?,?)", (cid, matric, datetime.now(timezone.utc).date().isoformat(), 1))
                    messagebox.showinfo("Marked", f"{matric} attendance marked present")
                else:
                    messagebox.showerror("Failed", "Verification failed; attendance not marked")
            vpage.start_verification(verifier, cb, action=f"attendance:{cid}")
            self.master.show_frame(VerificationPage)
        tk.Button(top, text="Verify & Mark Attendance", command=mark).pack(pady=6)

    def export_attendance(self):
        sel = self.course_list.curselection()
        if not sel: messagebox.showwarning("Select", "Select a course to export"); return
        cid = int(self.course_list.get(sel[0]).split("|")[0].strip())
        rows = db_execute("SELECT matric, date, present FROM attendance WHERE course_id = ?", (cid,), fetch=True)
        if not rows:
            messagebox.showinfo("No attendance", "No attendance records found"); return
        data = {}
        dates = sorted({r[1] for r in rows})
        for matric, date, present in rows:
            if matric not in data: data[matric] = {d: "Absent" for d in dates}
            data[matric][date] = "Present" if present == 1 else "Absent"
        fname = filedialog.asksaveasfilename(defaultextension=".csv")
        if not fname: return
        import csv
        with open(fname, "w", newline="") as f:
            writer = csv.writer(f); writer.writerow(["Matric"] + dates)
            for matric, row in data.items():
                writer.writerow([matric] + [row[d] for d in dates])
        messagebox.showinfo("Exported", f"Attendance exported to {fname}")

# ---------------- Activity Manager ----------------
class ActivityManagerPage(Page):
    def __init__(self, master):
        super().__init__(master)
        self._build()
    def _build(self):
        top = tk.Frame(self, bg=BG_COLOR); top.pack(fill="x")
        tk.Button(top, text="Back", command=lambda: self.master.show_frame(DashboardPage)).pack(side="left")
        tk.Label(top, text="Activity Manager", bg=BG_COLOR, fg=TEXT_COLOR, font=(FONT_NAME,16,"bold")).pack(side="left", padx=12)
        body = tk.Frame(self, bg=BG_COLOR); body.pack(fill="both", expand=True)
        tk.Label(body, text="Enter username to manage activities:", bg=BG_COLOR, fg=TEXT_COLOR).pack(pady=6)
        self.uname_e = tk.Entry(body); self.uname_e.pack(pady=6)
        tk.Button(body, text="Load Activities", command=self.load_activities).pack(pady=4)
        self.act_listbox = tk.Listbox(body, width=60); self.act_listbox.pack(pady=8)
        tk.Button(body, text="Perform Activity (verify first)", command=self.perform_activity).pack(pady=6)
    def load_activities(self):
        uname = self.uname_e.get().strip()
        if not uname: messagebox.showwarning("Input", "Enter username"); return
        rows = db_execute("SELECT activities FROM users WHERE username = ?", (uname,), fetch=True)
        if not rows: messagebox.showerror("Not found", "User not found"); return
        acts = json.loads(rows[0][0]) if rows and rows[0][0] else []
        self.act_listbox.delete(0, tk.END)
        for a in acts: self.act_listbox.insert(tk.END, a)
    def perform_activity(self):
        sel = self.act_listbox.curselection()
        if not sel: messagebox.showwarning("Select", "Select an activity"); return
        activity = self.act_listbox.get(sel[0]); uname = self.uname_e.get().strip()
        verifier_admin = Verifier(self.master.current_admin or "admin", mode=self.master.auth_mode); verifier_admin.start_new_randomization()
        vpage = self.master.frames[VerificationPage]
        def cb_admin(result, intr=None):
            if result.success:
                verifier_user = Verifier(uname, mode=self.master.auth_mode); verifier_user.start_new_randomization()
                vpage2 = self.master.frames[VerificationPage]
                def cb_user(res2, intr2=None):
                    if res2.success:
                        messagebox.showinfo("Activity", f"Performed activity {activity} for user {uname}")
                    else:
                        messagebox.showerror("Denied", "User verification failed")
                vpage2.start_verification(verifier_user, cb_user, action=f"activity:{activity}:{uname}")
                self.master.show_frame(VerificationPage)
            else:
                messagebox.showerror("Denied", "Admin verification failed")
        vpage.start_verification(verifier_admin, cb_admin, action=f"authorize_activity:{activity}")
        self.master.show_frame(VerificationPage)

# ---------------- Admin Settings ----------------
class AdminSettingsPage(Page):
    def __init__(self, master):
        super().__init__(master)
        self.mode_var = tk.StringVar(value=master.auth_mode)
        self._build()
    def _build(self):
        top = tk.Frame(self, bg=BG_COLOR); top.pack(fill="x")
        tk.Button(top, text="Back", command=lambda: self.master.show_frame(DashboardPage)).pack(side="left")
        tk.Label(top, text="Admin Settings", bg=BG_COLOR, fg=TEXT_COLOR, font=(FONT_NAME,16,"bold")).pack(side="left", padx=12)
        body = tk.Frame(self, bg=BG_COLOR); body.pack(fill="both", expand=True)
        tk.Button(body, text="Re-enroll Admin", command=self.reenroll_admin).pack(pady=6)
        tk.Button(body, text="Scanner Check", command=self.scanner_check_dialog).pack(pady=6)
        tk.Label(body, text="Authentication Mode:", bg=BG_COLOR, fg=TEXT_COLOR).pack(pady=6)
        tk.Radiobutton(body, text="Bimodal (default)", variable=self.mode_var, value="bimodal", bg=BG_COLOR, fg=TEXT_COLOR).pack()
        tk.Radiobutton(body, text="Unimodal", variable=self.mode_var, value="unimodal", bg=BG_COLOR, fg=TEXT_COLOR).pack()
        tk.Button(body, text="Apply Mode Change (Verify Admin)", command=self.apply_mode_change).pack(pady=8)
        tk.Button(body, text="Calibrate Thresholds from Enrolled", command=self.calibrate_and_save).pack(pady=8)
        tk.Button(body, text="Export thresholds.json", command=lambda: save_thresholds_file()).pack(pady=4)
    def reenroll_admin(self):
        rows = db_execute("SELECT username FROM admin LIMIT 1", fetch=True)
        username = rows[0][0] if rows else None
        if not username: messagebox.showerror("No admin", "No admin account found"); return
        pw = simpledialog.askstring("Password", "Enter admin password", show="*")
        if not pw: return
        rows = db_execute("SELECT password_hash FROM admin WHERE username = ?", (username,), fetch=True)
        if not rows or hashlib.sha256(pw.encode("utf-8")).hexdigest() != rows[0][0]:
            messagebox.showerror("Auth failed", "Invalid password"); return
        page = self.master.frames[UserEnrollPage]; page.set_target(username, is_admin=True); self.master.show_frame(UserEnrollPage)
    def apply_mode_change(self):
        rows = db_execute("SELECT username FROM admin LIMIT 1", fetch=True)
        username = rows[0][0] if rows else None
        if not username: messagebox.showerror("Admin missing", "No admin configured"); return
        pw = simpledialog.askstring("Password", "Confirm admin password to apply mode change", show="*")
        if not pw: return
        rows = db_execute("SELECT password_hash FROM admin WHERE username = ?", (username,), fetch=True)
        if not rows or hashlib.sha256(pw.encode("utf-8")).hexdigest() != rows[0][0]:
            messagebox.showerror("Auth failed", "Invalid password"); return
        newmode = self.mode_var.get(); self.master.auth_mode = newmode
        messagebox.showinfo("Mode changed", f"Authentication mode changed to {newmode}. Please login again.")
        self.master.current_admin = None; self.master.show_frame(LoginPage)
    def scanner_check_dialog(self):
        status = self.master.check_scanners()
        missing = []
        if not status["palm_camera"]: missing.append("Palm scanner (camera index 1)")
        if not status["fingerprint"]: missing.append("Fingerprint sensor")
        if not missing:
            messagebox.showinfo("Scanners", "All scanners detected.")
            return
        msg = "The following scanners appear unavailable:\n\n" + "\n".join(f"- {m}" for m in missing) + "\n\nYou may connect them now or continue without them."
        dlg = tk.Toplevel(self); dlg.title("Scanner Check"); tk.Label(dlg, text=msg, wraplength=400, justify="left").pack(padx=12, pady=12)
        def retry():
            s = self.master.check_scanners()
            if s["palm_camera"] and s["fingerprint"]:
                messagebox.showinfo("Scanners OK", "All scanners detected."); dlg.destroy()
            else:
                messagebox.showwarning("Still missing", "Scanners still not detected.")
        def cont(): dlg.destroy()
        btnf = tk.Frame(dlg); btnf.pack(pady=8)
        tk.Button(btnf, text="Retry", command=retry).pack(side="left", padx=8)
        tk.Button(btnf, text="Continue without scanners", command=cont).pack(side="left", padx=8)
    def calibrate_and_save(self):
        if not messagebox.askyesno("Calibrate", "Computing EER thresholds may take time. Continue?"):
            return
        progress = tk.Toplevel(self); progress.title("Calibrating")
        lbl = tk.Label(progress, text="Starting calibration..."); lbl.pack(padx=12, pady=12)
        def update_msg(m): lbl.config(text=m)
        def worker():
            calibrate_thresholds_from_enrolled(progress_callback=update_msg)
            messagebox.showinfo("Calibrated", "Thresholds calibrated and saved.")
            progress.destroy()
        threading.Thread(target=worker, daemon=True).start()

# ---------------- System Logs ----------------
class SystemLogsPage(Page):
    def __init__(self, master):
        super().__init__(master); self._build()
    def _build(self):
        top = tk.Frame(self, bg=BG_COLOR); top.pack(fill="x")
        tk.Button(top, text="Back", command=lambda: self.master.show_frame(DashboardPage)).pack(side="left")
        tk.Label(top, text="System Logs", bg=BG_COLOR, fg=TEXT_COLOR, font=(FONT_NAME,16,"bold")).pack(side="left", padx=12)
        body = tk.Frame(self, bg=BG_COLOR); body.pack(fill="both", expand=True)
        self.log_text = tk.Text(body, width=120, height=30, bg="#111", fg=TEXT_COLOR); self.log_text.pack(padx=8, pady=8)
        tk.Button(body, text="Refresh", command=self.refresh).pack()
        self.refresh()
    def refresh(self):
        self.log_text.delete("1.0", tk.END)
        rows = db_execute("SELECT timestamp,user,action,details FROM syslog ORDER BY id DESC LIMIT 500", fetch=True)
        for r in rows:
            ts, user, action, details = r
            self.log_text.insert(tk.END, f"{ts} | {user} | {action} | {details}\n")

# ---------------- Intruder Viewer ----------------
class IntruderViewPage(Page):
    def __init__(self, master):
        super().__init__(master); self.listbox = None; self._build()
    def _build(self):
        top = tk.Frame(self, bg=BG_COLOR); top.pack(fill="x")
        tk.Button(top, text="Back", command=lambda: self.master.show_frame(AdminSettingsPage)).pack(side="left")
        tk.Label(top, text="Intruder Log", bg=BG_COLOR, fg=TEXT_COLOR, font=(FONT_NAME,16,"bold")).pack(side="left", padx=12)
        body = tk.Frame(self, bg=BG_COLOR); body.pack(fill="both", expand=True)
        self.listbox = tk.Listbox(body, width=100, height=20); self.listbox.pack(padx=8, pady=8)
        tk.Button(body, text="Refresh", command=self.refresh).pack()
        tk.Button(body, text="View Image", command=self.view_image).pack(pady=6)
        self.refresh()
    def refresh(self):
        self.listbox.delete(0, tk.END)
        rows = db_execute("SELECT id, img_path, action, timestamp FROM intruders ORDER BY id DESC", fetch=True)
        for r in rows:
            iid, path, action, ts = r
            self.listbox.insert(tk.END, f"{iid} | {ts} | {action} | {os.path.basename(path)}")
    def view_image(self):
        sel = self.listbox.curselection()
        if not sel: messagebox.showwarning("Select", "Select an intruder entry"); return
        text = self.listbox.get(sel[0]); parts = text.split("|"); id_str = parts[0].strip()
        rows = db_execute("SELECT img_path FROM intruders WHERE id = ?", (int(id_str),), fetch=True)
        fullpath = rows[0][0] if rows else None
        if not fullpath or not os.path.exists(fullpath):
            messagebox.showerror("Missing", "Image file not found"); return
        top = tk.Toplevel(self); top.title("Intruder Image")
        img = Image.open(fullpath); img.thumbnail((900,700)); imgtk = ImageTk.PhotoImage(img)
        lbl = tk.Label(top, image=imgtk); lbl.image = imgtk; lbl.pack()

# ---------------- Reports Page ----------------
class ReportsPage(Page):
    def __init__(self, master):
        super().__init__(master); self._build()
    def _build(self):
        top = tk.Frame(self, bg=BG_COLOR); top.pack(fill="x")
        tk.Button(top, text="Back", command=lambda: self.master.show_frame(DashboardPage)).pack(side="left")
        tk.Label(top, text="Reports", bg=BG_COLOR, fg=TEXT_COLOR, font=(FONT_NAME,16,"bold")).pack(side="left", padx=12)
        body = tk.Frame(self, bg=BG_COLOR); body.pack(fill="both", expand=True)
        tk.Label(body, text="Generate subject-level verification report (AUC / EER)", bg=BG_COLOR, fg=TEXT_COLOR).pack(pady=6)
        self.uname_e = tk.Entry(body); self.uname_e.pack(pady=6)
        tk.Button(body, text="Generate Report", command=self.generate_report).pack(pady=6)
    def generate_report(self):
        uname = self.uname_e.get().strip()
        if not uname:
            messagebox.showwarning("Input", "Enter username"); return
        try:
            report_path, reports, centroid_reports = self._subject_report(uname)
            messagebox.showinfo("Report", f"Report saved to {report_path}")
        except Exception as e:
            messagebox.showerror("Error", f"Report generation failed: {e}")
    def _subject_report(self, username):
        out_dir = os.path.join(APP_DIR, "reports"); os.makedirs(out_dir, exist_ok=True)
        rows = db_execute("SELECT username, modality, path FROM biometrics", fetch=True)
        per_user = defaultdict(lambda: defaultdict(list))
        for uname, mod, path in rows:
            per_user[uname][mod].append(path)
        all_samples = []
        for uname, mods in per_user.items():
            for mod, paths in mods.items():
                for p in paths:
                    if mod == "fingerprint" and p.lower().endswith(".npy"):
                        emb = load_fingerprint_vector(p)
                        if emb is None: continue
                    else:
                        img = cv2.imread(p)
                        if img is None: continue
                        emb = embed_face_from_bgr(img) if mod == "face" else embed_palm_from_bgr(img, mod)
                    all_samples.append({'username': uname, 'modality': mod, 'path': p, 'embedding': emb})
        if not all_samples:
            raise RuntimeError("No embeddings found.")
        reports = {}
        for mod in ("face","palmprint","palmvein","fingerprint"):
            mod_samples = [s for s in all_samples if s['modality'] == mod]
            if len(mod_samples) < 2: continue
            X = np.vstack([s['embedding'] for s in mod_samples])
            sims = np.dot(X, X.T)
            scores=[]; labels=[]
            n = len(mod_samples)
            for i in range(n):
                for j in range(i+1, n):
                    scores.append(float(sims[i,j])); labels.append(1 if mod_samples[i]['username'] == mod_samples[j]['username'] else 0)
            scores = np.array(scores); labels = np.array(labels)
            eer, thr = compute_eer_threshold(scores, labels)
            auc = float(metrics.roc_auc_score(labels, scores)) if len(np.unique(labels))>1 else float('nan')
            reports[mod] = {'eer': eer, 'thr': thr, 'auc': auc, 'scores': scores, 'labels': labels}
        doc = docx.Document()
        doc.add_heading(f"Enrollment & Verification Report for {username}", 0)
        doc.add_paragraph(f"Generated: {time.ctime()}")
        doc.add_heading("Per-modality results", level=1)
        for mod, r in reports.items():
            doc.add_paragraph(f"{mod}: AUC={r['auc']:.4f} EER={r['eer']:.4f} Thr={r['thr']:.4f}")
        report_path = os.path.join(out_dir, f"subject_report_{username}_{int(time.time())}.docx")
        doc.save(report_path)
        return report_path, reports, {}

# ---------------- Packaging helper ----------------
def packaging_instructions():
    print("PyInstaller example:")
    print("pip install pyinstaller")
    print("pyinstaller --noconfirm --onefile --windowed multimodal_hub_full.py")
    print("Use --add-data to include model files if needed, e.g.:")
    print("pyinstaller -F multimodal_hub_full.py --add-data 'arcface_palmprint_model.pth;.' --add-data 'arcface_palmvein_model.pth;.' --add-data 'embedding_backbone_arcface.pt;.'")

# ---------------- Main ----------------
def main():
    init_db(); create_default_admin()
    try:
        load_models()
    except Exception as e:
        print("Model error:", e)
        messagebox.showerror("Model Load Error", f"Failed to load models: {e}")
        return
    if not load_thresholds_file():
        save_thresholds_file()
    app = MultiModalHubApp()
    app.mainloop()

if __name__ == "__main__":
    main()