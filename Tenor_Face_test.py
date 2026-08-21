import os
import cv2
import math
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers
from sklearn import metrics
import matplotlib.pyplot as plt
import seaborn as sns

# ============================================================
# 1. CONFIGURATION
# ============================================================
DATASET_DIR = "biometric_dataset"
MODEL_PATH = "embedding_network_arcface.keras"
IMAGE_SIZE = (224, 224)
IMG_EXTS = ('.jpg', '.jpeg', '.png', '.bmp', '.tiff')
BATCH_SIZE = 32

# ============================================================
# 2. ARC-FACE CUSTOM LAYER DEFINITION
# ============================================================
class ArcFaceDenseHead(layers.Layer):
    def __init__(self, num_classes=201, s=64.0, m=0.50, **kwargs):
        super(ArcFaceDenseHead, self).__init__(**kwargs)
        self.num_classes = num_classes
        self.s = s
        self.m = m

    def build(self, input_shape):
        feat_dim = input_shape[0][-1] if isinstance(input_shape, list) else input_shape[-1]
        self.W = self.add_weight(
            name='arcface_weights',
            shape=(feat_dim, self.num_classes),
            initializer='glorot_uniform',
            trainable=True
        )
        super(ArcFaceDenseHead, self).build(input_shape)

    def call(self, inputs):
        if not isinstance(inputs, (list, tuple)):
            return inputs * 0.0  
            
        embeddings, labels = inputs
        x_norm = tf.nn.l2_normalize(embeddings, axis=1)
        w_norm = tf.nn.l2_normalize(self.W, axis=0)
        cos_theta = tf.matmul(x_norm, w_norm)
        cos_theta = tf.clip_by_value(cos_theta, -1.0 + 1e-7, 1.0 - 1e-7)
        theta = tf.acos(cos_theta)
        target_cos_theta = tf.cos(theta + self.m)
        labels_one_hot = tf.cast(labels, dtype=cos_theta.dtype)
        output_logits = (labels_one_hot * target_cos_theta) + ((1.0 - labels_one_hot) * cos_theta)
        return output_logits * self.s

    def get_config(self):
        config = super(ArcFaceDenseHead, self).get_config()
        config.update({"num_classes": self.num_classes, "s": self.s, "m": self.m})
        return config

# ============================================================
# 3. HELPER FUNCTIONS
# ============================================================
def plot_results(fpr, tpr, auc_val, eer, thr, cm, scores, labels):
    # Set style for professional look
    plt.style.use('seaborn-v0_8-whitegrid')
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    plt.rcParams.update({'font.size': 12})

    # 1. ROC Curve
    axes[0].plot(fpr, tpr, color='darkblue', lw=2, label=f'AUC = {auc_val:.4f}')
    axes[0].plot([0, 1], [0, 1], color='gray', lw=1, linestyle='--')
    axes[0].set_xlabel('False Positive Rate (FPR)')
    axes[0].set_ylabel('True Positive Rate (TPR)')
    axes[0].set_title('Receiver Operating Characteristic')
    axes[0].legend(loc="lower right")

    # 2. Score Distributions
    sns.histplot(scores[labels == 1], color="forestgreen", label="Genuine", kde=True, stat="density", alpha=0.4, ax=axes[1])
    sns.histplot(scores[labels == 0], color="firebrick", label="Impostor", kde=True, stat="density", alpha=0.4, ax=axes[1])
    axes[1].axvline(thr, color='black', linestyle='--', linewidth=1.5, label=f'Threshold: {thr:.3f}')
    axes[1].set_title('Score Distribution (Genuine vs. Impostor)')
    axes[1].legend()

    # 3. Confusion Matrix
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', annot_kws={"size": 14}, 
                xticklabels=['Impostor', 'Genuine'], yticklabels=['Impostor', 'Genuine'], ax=axes[2])
    axes[2].set_title('Confusion Matrix @ EER')
    axes[2].set_ylabel('Actual Identity')
    axes[2].set_xlabel('Predicted Identity')

    plt.tight_layout()
    
    # Save as PDF (Best for documents) and PNG
    plt.savefig('biometric_evaluation_report.pdf', dpi=300)
    plt.savefig('biometric_evaluation_report.png', dpi=300)
    print("Report figures saved as 'biometric_evaluation_report.pdf' and '.png'")
    
    plt.show()


def gather_face_files(dataset_root):
    if not os.path.exists(dataset_root):
        raise FileNotFoundError(f"Dataset root directory '{dataset_root}' does not exist.")
    
    subs = [d for d in os.listdir(dataset_root) if os.path.isdir(os.path.join(dataset_root, d)) and d.startswith("person_")]
    items = []
    for s in sorted(subs):
        try:
            subject_id = int(s.split('_')[-1])
        except ValueError:
            subject_id = s
            
        face_folder = os.path.join(dataset_root, s, "face")
        if os.path.isdir(face_folder):
            for f in sorted(os.listdir(face_folder)):
                if f.lower().endswith(IMG_EXTS):
                    items.append({'subject': subject_id, 'path': os.path.join(face_folder, f)})
    return items

def preprocess_image(image_path):
    raw_img = cv2.imread(image_path)
    if raw_img is None: return None
    rgb_img = cv2.cvtColor(raw_img, cv2.COLOR_BGR2RGB)
    resized_img = cv2.resize(rgb_img, IMAGE_SIZE)
    return resized_img.astype('float32') / 255.0

def compute_similarity_matrix(emb_list):
    if len(emb_list) < 2: return np.array([]), np.array([])
    X = np.vstack([e['embedding'] for e in emb_list])
    subs = [e['subject'] for e in emb_list]
    sims = np.dot(X, X.T)
    scores, labels = [], []
    n = len(emb_list)
    for i in range(n):
        for j in range(i+1, n):
            scores.append(float(sims[i,j]))
            labels.append(int(subs[i] == subs[j]))
    return np.array(scores), np.array(labels)

def compute_eer_from_scores(scores, labels):
    scores, labels = np.asarray(scores), np.asarray(labels).astype(int)
    if labels.size == 0 or len(np.unique(labels)) < 2: return float('nan'), float('nan')
    fpr, tpr, ths = metrics.roc_curve(labels, scores)
    fnr = 1.0 - tpr
    idx = int(np.argmin(np.abs(fpr - fnr)))
    return float((fpr[idx] + fnr[idx]) / 2.0), float(ths[idx])

# ============================================================
# 4. MAIN EXECUTION
# ============================================================
def main():
    files = gather_face_files(DATASET_DIR)
    if not files: return

    custom_objects = {"ArcFaceDenseHead": ArcFaceDenseHead}
    with tf.keras.utils.custom_object_scope(custom_objects):
        full_model = tf.keras.models.load_model(MODEL_PATH, compile=False, safe_mode=False)
    
    embedding_backbone = tf.keras.Model(inputs=full_model.inputs[0], 
                                        outputs=full_model.get_layer("l2_normalization").output)

    extracted_data = []
    for i in range(0, len(files), BATCH_SIZE):
        batch = [preprocess_image(item['path']) for item in files[i:i + BATCH_SIZE] if preprocess_image(item['path']) is not None]
        if not batch: continue
        embeddings = embedding_backbone.predict(np.array(batch), verbose=0)
        for idx, item in enumerate(files[i:i + BATCH_SIZE]):
            extracted_data.append({'subject': item['subject'], 'embedding': embeddings[idx]})

    scores, labels = compute_similarity_matrix(extracted_data)
    fpr, tpr, ths = metrics.roc_curve(labels, scores)
    auc = float(metrics.roc_auc_score(labels, scores))
    eer, thr_eer = compute_eer_from_scores(scores, labels)
    
    cm = metrics.confusion_matrix(labels, (scores >= thr_eer).astype(int))

    # Visualization
    plot_results(fpr, tpr, auc, eer, thr_eer, cm, scores, labels)

if __name__ == "__main__":
    main()