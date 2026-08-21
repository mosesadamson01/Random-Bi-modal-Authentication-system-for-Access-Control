import os
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers
import matplotlib.pyplot as plt

# ============================================================
# CONFIGURATION
# ============================================================
MODEL_PATH = r"C:\Users\USER\Desktop\Tri_Modal_Biometric_Project\models\embedding_network_arcface.keras"
IMAGES_FOLDER = r"C:\Users\USER\Desktop\Tri_Modal_Biometric_Project\test_images" # Update to your test images folder
IMAGE_SIZE = (224, 224)
MATCH_THRESHOLD = 0.85  # Pairs with a cosine similarity above this are considered a MATCH

# Create results directory for visual plots
RESULTS_DIR = "./arcface_verification_results"
os.makedirs(RESULTS_DIR, exist_ok=True)

# # ============================================================
# # 1. ARC-FACE CUSTOM LAYER DEFINITION
# # ============================================================
# class ArcFaceDenseHead(layers.Layer):
#     def __init__(self, num_classes=201, s=64.0, m=0.50, **kwargs):
#         super(ArcFaceDenseHead, self).__init__(**kwargs)
#         self.num_classes = num_classes
#         self.s = s
#         self.m = m

#     def build(self, input_shape):
#         feat_dim = input_shape[0][-1] if isinstance(input_shape, list) else input_shape[-1]
#         self.W = self.add_weight(
#             name='arcface_weights',
#             shape=(feat_dim, self.num_classes),
#             initializer='glorot_uniform',
#             trainable=True
#         )
#         super(ArcFaceDenseHead, self).build(input_shape)

#     def call(self, inputs):
#         embeddings, labels = inputs
#         x_norm = tf.nn.l2_normalize(embeddings, axis=1)
#         w_norm = tf.nn.l2_normalize(self.W, axis=0)
#         cos_theta = tf.matmul(x_norm, w_norm)
#         cos_theta = tf.clip_by_value(cos_theta, -1.0 + 1e-7, 1.0 - 1e-7)
#         theta = tf.acos(cos_theta)
#         target_cos_theta = tf.cos(theta + self.m)
#         labels_one_hot = tf.cast(labels, dtype=cos_theta.dtype)
#         output_logits = (labels_one_hot * target_cos_theta) + ((1.0 - labels_one_hot) * cos_theta)
#         return output_logits * self.s

#     def get_config(self):
#         config = super(ArcFaceDenseHead, self).get_config()
#         config.update({"num_classes": self.num_classes, "s": self.s, "m": self.m})
#         return config

class ArcFaceDenseHead(layers.Layer):
    def __init__(self, num_classes=201, s=64.0, m=0.50, **kwargs):
        super(ArcFaceDenseHead, self).__init__(**kwargs)
        self.num_classes = num_classes
        self.s = s
        self.m = m

    def build(self, input_shape):
        # We handle both single tensors and lists gracefully
        feat_dim = input_shape[0][-1] if isinstance(input_shape, list) else input_shape[-1]
        self.W = self.add_weight(
            name='arcface_weights',
            shape=(feat_dim, self.num_classes),
            initializer='glorot_uniform',
            trainable=True
        )
        super(ArcFaceDenseHead, self).build(input_shape)

    def call(self, inputs):
        # --- THE FIX BLOCK ---
        # If Keras passes a single tensor during loading, bypass unpacking entirely!
        if not isinstance(inputs, (list, tuple)):
            return inputs * 0.0  # Safe symbolic return placeholder to satisfy Keras loading
            
        # Normal fallback logic for regular training/inference execution lists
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
# 2. HELPER FUNCTIONS
# ============================================================
def preprocess_image(image_path):
    """Load, convert to RGB, resize, and normalize a face image"""
    try:
        raw_img = cv2.imread(image_path)
        if raw_img is None:
            return None
        rgb_img = cv2.cvtColor(raw_img, cv2.COLOR_BGR2RGB)
        resized_img = cv2.resize(rgb_img, IMAGE_SIZE)
        normalized_img = resized_img.astype('float32') / 255.0
        return normalized_img
    except Exception as e:
        print(f"❌ Error preprocessing image {image_path}: {e}")
        return None

def compute_cosine_similarity(vector1, vector2):
    """Calculate the cosine similarity between two feature maps"""
    dot_product = np.sum(vector1 * vector2)
    norm_v1 = np.linalg.norm(vector1)
    norm_v2 = np.linalg.norm(vector2)
    return dot_product / (norm_v1 * norm_v2)

# # ============================================================
# # 3. LOAD MODEL & EXTRACT BACKBONE
# # ============================================================
# print("⏳ Loading full ArcFace model structure...")
# custom_objects = {"ArcFaceDenseHead": ArcFaceDenseHead}

# with tf.keras.utils.custom_object_scope(custom_objects):
#     full_model = tf.keras.models.load_model(MODEL_PATH, compile=False, safe_mode=False)

# # Extract the entire pre-packaged embedding network directly
# # Change "bce_siamese" to "embedding_network_arcface"
# embedding_backbone = full_model.get_layer("embedding_network_arcface")
# print("✓ Feature extraction embedding backbone isolated successfully!")

# ============================================================
# SAFE LOAD AND BACKBONE EXTRACTION
# ============================================================
custom_objects = {"ArcFaceDenseHead": ArcFaceDenseHead}

with tf.keras.utils.custom_object_scope(custom_objects):
    full_model = tf.keras.models.load_model(
        MODEL_PATH, 
        compile=False, 
        safe_mode=False
    )

# # Extract your feature embedding sub-network directly
# # Change "embedding_network_arcface" to "resnet_backbone_extractor"
# embedding_backbone = full_model.get_layer("resnet_backbone_extractor")

# ============================================================
# EXPLICIT GRAPH SLICE AT THE L2 EMBEDDING BOUNDARY
# ============================================================
print("⏳ Slicing flat functional graph at the embedding boundary...")

# Grab the absolute initial input tensor of the model
graph_input = full_model.inputs[0]

# Grab the output tensor of your true L2 boundary layer
graph_output = full_model.get_layer("l2_normalization").output

# Build the final, pristine feature extraction model
embedding_backbone = tf.keras.Model(inputs=graph_input, outputs=graph_output)

print("✓ Biometric feature backbone sliced successfully!")
print(f"Embedding Vector Output Shape: {embedding_backbone.output_shape}")

# ============================================================
# 4. LOAD IMAGES FROM THE FOLDER
# ============================================================
print(f"\n📂 Scanning directory: {IMAGES_FOLDER}")
if not os.path.exists(IMAGES_FOLDER):
    print(f"❌ Target directory not found! Creating an empty template folder at {IMAGES_FOLDER}")
    os.makedirs(IMAGES_FOLDER, exist_ok=True)
    print("Please drop your 10 verification images into that folder and restart the script.")
    exit()

valid_extensions = ('.jpg', '.jpeg', '.png')
image_paths = [os.path.join(IMAGES_FOLDER, f) for f in os.listdir(IMAGES_FOLDER) if f.lower().endswith(valid_extensions)]
image_paths = image_paths[:10]  # Take up to the first 10 images found

if len(image_paths) < 2:
    print(f"❌ Need at least 2 images to build comparison pairs. Found: {len(image_paths)}")
    exit()

print(f"✓ Successfully preprocessed {len(image_paths)} target verification images.")

# Extract embeddings for all loaded images
loaded_images = []
embeddings = []
file_names = []

for path in image_paths:
    img = preprocess_image(path)
    if img is not None:
        # Run image through backbone to get the 128-D footprint vector
        img_batch = np.expand_dims(img, axis=0)
        vector = embedding_backbone.predict(img_batch, verbose=0)[0]
        
        loaded_images.append(img)
        embeddings.append(vector)
        file_names.append(os.path.basename(path))

# ============================================================
# 5. EXECUTE PAIRWISE BIOMETRIC COMPARISONS (45 Combinations)
# ============================================================
print(f"\n🔗 Running verification cross-analysis on {len(embeddings)} images...")
pair_count = 0

for i in range(len(embeddings)):
    for j in range(i + 1, len(embeddings)):
        pair_count += 1
        
        # Calculate similarity score
        similarity = compute_cosine_similarity(embeddings[i], embeddings[j])
        is_match = similarity >= MATCH_THRESHOLD
        result_label = "MATCH (Same Person)" if is_match else "MISMATCH (Different People)"
        
        print(f"[Pair {pair_count}] '{file_names[i]}' vs '{file_names[j]}' -> Similarity: {similarity:.4f} -> {result_label}")
        
        # Save validation plot to your desktop folder
        fig, axes = plt.subplots(1, 2, figsize=(8, 4))
        fig.suptitle(f"Pair {pair_count}: Cosine Similarity = {similarity:.4f}\nResult: {result_label}", 
                     fontsize=12, color='green' if is_match else 'red', weight='bold')
        
        axes[0].imshow(loaded_images[i])
        axes[0].set_title(file_names[i], fontsize=9)
        axes[0].axis('off')
        
        axes[1].imshow(loaded_images[j])
        axes[1].set_title(file_names[j], fontsize=9)
        axes[1].axis('off')
        
        plt.tight_layout()
        plt.savefig(os.path.join(RESULTS_DIR, f"pair_{pair_count}_{file_names[i]}_vs_{file_names[j]}.png"))
        plt.close()

print(f"\n✓ Analysis Complete! Side-by-side comparison graphics saved to: {RESULTS_DIR}")