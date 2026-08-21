"""
ArcFace Model Evaluation on Labeled Faces in the Wild (LFW)
============================================================
Comprehensive evaluation of ArcFace model using LFW dataset
- Face verification (1:1 matching)
- Face identification (1:N matching)
- ROC curves and performance metrics
- Detailed accuracy analysis
- GRAYSCALE IMAGE SUPPORT
"""

import os
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import cv2
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, auc, confusion_matrix
)
from scipy.spatial.distance import cdist
import seaborn as sns
from tqdm import tqdm
import json
from datetime import datetime

# ============================================================
# CONFIGURATION
# ============================================================

CONFIG = {
    'image_size': 224,
    'embedding_dim': 128,
    'lfw_path': 'archive/lfw-deepfunneled',
    'model_path': 'models/gray_arcface_best.h5',
    'results_path': './arcface_evaluation_results',
    'batch_size': 32,
    'use_grayscale': True,  # ✅ Enable grayscale mode
}

os.makedirs(CONFIG['results_path'], exist_ok=True)

# ============================================================
# REBUILD MODEL ARCHITECTURE (to avoid Lambda deserialization)
# ============================================================

def build_grayscale_arcface_model(image_size=224, embedding_dim=128, num_classes=200):
    """
    Rebuild the ArcFace model architecture from scratch.
    This avoids Lambda layer deserialization issues.
    """
    model = keras.Sequential([
        layers.Input(shape=(image_size, image_size, 1)),  # Grayscale input
        
        # Conv Block 1
        layers.Conv2D(64, (3, 3), padding='same', activation='relu'),
        layers.Conv2D(64, (3, 3), padding='same', activation='relu'),
        layers.MaxPooling2D((2, 2)),
        layers.BatchNormalization(),
        
        # Conv Block 2
        layers.Conv2D(128, (3, 3), padding='same', activation='relu'),
        layers.Conv2D(128, (3, 3), padding='same', activation='relu'),
        layers.MaxPooling2D((2, 2)),
        layers.BatchNormalization(),
        
        # Conv Block 3
        layers.Conv2D(256, (3, 3), padding='same', activation='relu'),
        layers.Conv2D(256, (3, 3), padding='same', activation='relu'),
        layers.MaxPooling2D((2, 2)),
        layers.BatchNormalization(),
        
        # Conv Block 4
        layers.Conv2D(512, (3, 3), padding='same', activation='relu'),
        layers.Conv2D(512, (3, 3), padding='same', activation='relu'),
        layers.GlobalAveragePooling2D(),
        layers.BatchNormalization(),
        
        # Dense layers
        layers.Dense(1024, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(512, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(embedding_dim),
        layers.Lambda(lambda x: tf.math.l2_normalize(x, axis=1), name='l2_normalization'),
    ], name='arcface_embedding_model')
    
    return model

# ============================================================
# LFW DATASET LOADER (GRAYSCALE)
# ============================================================

class LFWDataset:
    """Load and prepare LFW (Labeled Faces in the Wild) dataset - GRAYSCALE VERSION"""
    
    def __init__(self, lfw_path, image_size=224, use_grayscale=True):
        self.lfw_path = lfw_path
        self.image_size = image_size
        self.use_grayscale = use_grayscale
        self.test_pairs = []
        self.test_labels = []
        self.identities = {}
        
    def load_image(self, image_path):
        """Load and preprocess image - GRAYSCALE"""
        try:
            if self.use_grayscale:
                # ✅ Load as grayscale
                image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
                if image is None:
                    return None
                
                image = cv2.resize(image, (self.image_size, self.image_size))
                image = image.astype('float32') / 255.0
                
                # ✅ Add channel dimension: (H, W) -> (H, W, 1)
                image = np.expand_dims(image, axis=-1)
            else:
                # RGB version (original)
                image = cv2.imread(image_path)
                if image is None:
                    return None
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                image = cv2.resize(image, (self.image_size, self.image_size))
                image = image.astype('float32') / 255.0
                image = (image - np.array([0.485, 0.456, 0.406])) / np.array([0.229, 0.224, 0.225])
            
            return image
        except:
            return None
    
    def load_lfw_dataset(self):
        """Load all images from LFW organized by person"""
        print(f"Loading LFW dataset (Mode: {'GRAYSCALE' if self.use_grayscale else 'RGB'})...")
        
        if not os.path.exists(self.lfw_path):
            print(f"❌ LFW path not found: {self.lfw_path}")
            print("\nDownload LFW dataset:")
            print("  1. Download from: http://vis-www.cs.umass.edu/lfw/")
            print("  2. Extract to: ./lfw/")
            print("  3. Structure should be: ./lfw/person_name/image.jpg")
            return False
        
        # Load all images organized by person
        person_names = sorted(os.listdir(self.lfw_path))
        
        for person_name in tqdm(person_names, desc="Loading identities"):
            person_path = os.path.join(self.lfw_path, person_name)
            
            if not os.path.isdir(person_path):
                continue
            
            image_files = [f for f in os.listdir(person_path) 
                          if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
            
            if len(image_files) > 0:
                self.identities[person_name] = [
                    os.path.join(person_path, img) for img in image_files
                ]
        
        print(f"✓ Loaded {len(self.identities)} identities")
        return len(self.identities) > 0
    
    def create_verification_pairs(self, num_positive=300, num_negative=300):
        """Create verification pairs for 1:1 matching"""
        print("\nCreating verification pairs...")
        
        person_names = list(self.identities.keys())
        
        # Positive pairs (same person)
        positive_count = 0
        for person_name in tqdm(person_names, desc="Creating positive pairs"):
            images = self.identities[person_name]
            
            if len(images) < 2:
                continue
            
            # Create pairs from same person
            for i in range(len(images) - 1):
                if positive_count >= num_positive:
                    break
                
                self.test_pairs.append((images[i], images[i + 1]))
                self.test_labels.append(1)
                positive_count += 1
            
            if positive_count >= num_positive:
                break
        
        print(f"✓ Created {positive_count} positive pairs")
        
        # Negative pairs (different people)
        negative_count = 0
        for _ in tqdm(range(num_negative), desc="Creating negative pairs"):
            person1, person2 = np.random.choice(person_names, 2, replace=False)
            
            image1 = np.random.choice(self.identities[person1])
            image2 = np.random.choice(self.identities[person2])
            
            self.test_pairs.append((image1, image2))
            self.test_labels.append(0)
            negative_count += 1
        
        print(f"✓ Created {negative_count} negative pairs")
        print(f"✓ Total verification pairs: {len(self.test_pairs)}")
        
        return np.array(self.test_pairs), np.array(self.test_labels)
    
    def create_identification_dataset(self, num_people=50, images_per_person=5):
        """Create dataset for 1:N identification"""
        print("\nCreating identification dataset...")
        
        person_names = list(self.identities.keys())[:num_people]
        
        gallery_embeddings = []
        gallery_labels = []
        probe_images = []
        probe_labels = []
        
        for person_idx, person_name in enumerate(tqdm(person_names, desc="Creating gallery and probe")):
            images = self.identities[person_name]
            
            if len(images) < 2:
                continue
            
            # First image as gallery
            gallery_embeddings.append(images[0])
            gallery_labels.append(person_idx)
            
            # Rest as probe
            for probe_img in images[1:images_per_person]:
                probe_images.append(probe_img)
                probe_labels.append(person_idx)
        
        return gallery_embeddings, gallery_labels, probe_images, probe_labels

# ============================================================
# MODEL EVALUATION (GRAYSCALE)
# ============================================================

class ArcFaceEvaluator:
    """Evaluate ArcFace model on LFW - GRAYSCALE VERSION"""
    
    def __init__(self, model_path, config):
        self.config = config
        
        print("\n🏗️  Rebuilding model architecture...")
        # Rebuild model to avoid Lambda deserialization issues
        self.model = build_grayscale_arcface_model(
            image_size=config['image_size'],
            embedding_dim=config['embedding_dim']
        )
        
        print("📦 Loading model weights...")
        try:
            # Load only the weights from the .h5 file
            self.model.load_weights(model_path, skip_mismatch=True)
            print("✓ Model weights loaded successfully")
        except Exception as e:
            print(f"⚠️  Warning: Could not load weights from {model_path}")
            print(f"   Error: {e}")
            print("   Proceeding with randomly initialized model for architecture testing")
        
    def extract_embedding(self, image_path):
        """Extract embedding for a single image - GRAYSCALE"""
        try:
            if self.config['use_grayscale']:
                # ✅ Load as grayscale
                image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
                if image is None:
                    return None
                
                image = cv2.resize(image, (self.config['image_size'], self.config['image_size']))
                image = image.astype('float32') / 255.0
                
                # ✅ Add channel dimension: (H, W) -> (H, W, 1)
                image = np.expand_dims(image, axis=-1)
            else:
                # RGB version (original)
                image = cv2.imread(image_path)
                if image is None:
                    return None
                
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                image = cv2.resize(image, (self.config['image_size'], self.config['image_size']))
                image = image.astype('float32') / 255.0
                image = (image - np.array([0.485, 0.456, 0.406])) / np.array([0.229, 0.224, 0.225])
            
            image = np.expand_dims(image, axis=0)
            embedding = self.model.predict(image, verbose=0)
            return embedding[0]
        except Exception as e:
            print(f"Error extracting embedding from {image_path}: {e}")
            return None
    
    def extract_embeddings_batch(self, image_paths):
        """Extract embeddings for multiple images"""
        embeddings = []
        
        for image_path in tqdm(image_paths, desc="Extracting embeddings"):
            embedding = self.extract_embedding(image_path)
            if embedding is not None:
                embeddings.append(embedding)
            else:
                embeddings.append(np.zeros(self.config['embedding_dim']))
        
        return np.array(embeddings)
    
    def compute_cosine_similarity(self, embeddings1, embeddings2):
        """Compute cosine similarity between embeddings"""
        similarities = []
        
        for emb1, emb2 in zip(embeddings1, embeddings2):
            similarity = np.dot(emb1, emb2)
            similarities.append(similarity)
        
        return np.array(similarities)
    
    def compute_cosine_distance(self, embeddings1, embeddings2):
        """Compute cosine distance (1 - cosine_similarity)"""
        similarities = self.compute_cosine_similarity(embeddings1, embeddings2)
        distances = 1 - similarities
        return distances
    
    def evaluate_verification(self, test_pairs, test_labels):
        """Evaluate face verification (1:1 matching)"""
        print("\n" + "="*70)
        print("FACE VERIFICATION EVALUATION (1:1 Matching)")
        print("="*70)
        print("Using: Cosine Distance (for L2-normalized ArcFace embeddings)")
        print("Input: GRAYSCALE Images")
        print("="*70)
        
        # Extract embeddings
        embeddings_1 = self.extract_embeddings_batch([pair[0] for pair in test_pairs])
        embeddings_2 = self.extract_embeddings_batch([pair[1] for pair in test_pairs])
        
        # Compute cosine distance
        distances = self.compute_cosine_distance(embeddings_1, embeddings_2)
        
        # Find optimal threshold
        thresholds = np.linspace(0, 2, 100)
        best_accuracy = 0
        best_threshold = 0.5
        best_f1 = 0
        
        accuracies = []
        f1_scores = []
        
        for threshold in thresholds:
            predictions = (distances < threshold).astype(int)
            accuracy = accuracy_score(test_labels, predictions)
            f1 = f1_score(test_labels, predictions, zero_division=0)
            
            accuracies.append(accuracy)
            f1_scores.append(f1)
            
            if accuracy > best_accuracy:
                best_accuracy = accuracy
                best_threshold = threshold
            
            if f1 > best_f1:
                best_f1 = f1
        
        # Metrics at best threshold
        predictions = (distances < best_threshold).astype(int)
        
        accuracy = accuracy_score(test_labels, predictions)
        precision = precision_score(test_labels, predictions, zero_division=0)
        recall = recall_score(test_labels, predictions, zero_division=0)
        f1 = f1_score(test_labels, predictions, zero_division=0)
        
        scores = 1 - distances
        roc_auc = roc_auc_score(test_labels, scores)
        
        results = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'roc_auc': roc_auc,
            'best_threshold': best_threshold,
            'distances': distances,
            'labels': test_labels,
            'scores': scores,
            'thresholds': thresholds,
            'accuracies': accuracies,
            'f1_scores': f1_scores,
        }
        
        print(f"\n✓ Accuracy:  {accuracy:.4f}")
        print(f"✓ Precision: {precision:.4f}")
        print(f"✓ Recall:    {recall:.4f}")
        print(f"✓ F1-Score:  {f1:.4f}")
        print(f"✓ ROC-AUC:   {roc_auc:.4f}")
        print(f"✓ Best Threshold (Cosine Distance): {best_threshold:.4f}")
        
        return results
    
    def evaluate_identification(self, gallery_embeddings, gallery_labels, 
                               probe_embeddings, probe_labels):
        """Evaluate face identification (1:N matching)"""
        print("\n" + "="*70)
        print("FACE IDENTIFICATION EVALUATION (1:N Matching)")
        print("="*70)
        print("Using: Cosine Similarity (highest similarity = best match)")
        print("="*70)
        
        correct = 0
        total = len(probe_labels)
        
        for probe_emb, probe_label in tqdm(zip(probe_embeddings, probe_labels), 
                                           total=len(probe_labels),
                                           desc="Evaluating identification"):
            similarities = []
            for gallery_emb in gallery_embeddings:
                sim = np.dot(probe_emb, gallery_emb)
                similarities.append(sim)
            
            predicted_label = gallery_labels[np.argmax(similarities)]
            
            if predicted_label == probe_label:
                correct += 1
        
        identification_accuracy = correct / total
        
        print(f"\n✓ Identification Accuracy: {identification_accuracy:.4f}")
        print(f"✓ Correct matches: {correct}/{total}")
        
        return {'accuracy': identification_accuracy, 'correct': correct, 'total': total}
    
    def evaluate_distance_distribution(self, distances, labels):
        """Analyze distance distribution"""
        positive_distances = distances[labels == 1]
        negative_distances = distances[labels == 0]
        
        return {
            'positive_mean': np.mean(positive_distances),
            'positive_std': np.std(positive_distances),
            'negative_mean': np.mean(negative_distances),
            'negative_std': np.std(negative_distances),
            'positive_distances': positive_distances,
            'negative_distances': negative_distances,
        }

# ============================================================
# VISUALIZATION
# ============================================================

def plot_verification_results(results, save_path):
    """Plot verification results"""
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # Distance distribution
    ax = axes[0, 0]
    distances = results['distances']
    labels = results['labels']
    
    ax.hist(distances[labels == 0], bins=50, alpha=0.6, label='Different Person', color='red')
    ax.hist(distances[labels == 1], bins=50, alpha=0.6, label='Same Person', color='green')
    ax.axvline(results['best_threshold'], color='blue', linestyle='--', 
              label=f"Threshold: {results['best_threshold']:.3f}")
    ax.set_xlabel('Cosine Distance (1 - similarity)')
    ax.set_ylabel('Frequency')
    ax.set_title('Cosine Distance Distribution\n(Lower = More Similar)')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # ROC curve
    ax = axes[0, 1]
    fpr, tpr, _ = roc_curve(labels, results['scores'])
    roc_auc = auc(fpr, tpr)
    
    ax.plot(fpr, tpr, label=f'ROC (AUC = {roc_auc:.4f})', linewidth=2, color='blue')
    ax.plot([0, 1], [0, 1], 'k--', label='Random', linewidth=2)
    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    ax.set_title('ROC Curve')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Accuracy vs Threshold
    ax = axes[1, 0]
    ax.plot(results['thresholds'], results['accuracies'], label='Accuracy', linewidth=2)
    ax.plot(results['thresholds'], results['f1_scores'], label='F1-Score', linewidth=2)
    ax.axvline(results['best_threshold'], color='red', linestyle='--', 
              label=f"Best: {results['best_threshold']:.3f}")
    ax.set_xlabel('Cosine Distance Threshold')
    ax.set_ylabel('Score')
    ax.set_title('Accuracy vs Cosine Distance Threshold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Metrics summary
    ax = axes[1, 1]
    metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC']
    values = [
        results['accuracy'],
        results['precision'],
        results['recall'],
        results['f1'],
        results['roc_auc']
    ]
    
    bars = ax.bar(metrics, values, color=['green', 'blue', 'orange', 'red', 'purple'])
    ax.set_ylim([0, 1])
    ax.set_ylabel('Score')
    ax.set_title('Verification Metrics Summary')
    ax.grid(True, alpha=0.3, axis='y')
    
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
               f'{height:.3f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✓ Plot saved: {save_path}")

def plot_distance_distribution(dist_analysis, save_path):
    """Plot detailed distance distribution"""
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    
    # Histogram
    ax = axes[0]
    ax.hist(dist_analysis['negative_distances'], bins=50, alpha=0.7, 
           label=f"Different (μ={dist_analysis['negative_mean']:.3f})", color='red')
    ax.hist(dist_analysis['positive_distances'], bins=50, alpha=0.7, 
           label=f"Same (μ={dist_analysis['positive_mean']:.3f})", color='green')
    ax.set_xlabel('Cosine Distance (1 - Similarity)')
    ax.set_ylabel('Frequency')
    ax.set_title('Cosine Distance Distribution\nArcFace L2-Normalized Embeddings (Grayscale)')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Box plot
    ax = axes[1]
    data = [dist_analysis['positive_distances'], dist_analysis['negative_distances']]
    bp = ax.boxplot(data, labels=['Same Person', 'Different Person'], patch_artist=True)
    bp['boxes'][0].set_facecolor('green')
    bp['boxes'][1].set_facecolor('red')
    ax.set_ylabel('Cosine Distance')
    ax.set_title('Cosine Distance Distribution (Box Plot)')
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✓ Plot saved: {save_path}")

# ============================================================
# MAIN EVALUATION
# ============================================================

def main():
    """Main evaluation pipeline"""
    
    print("\n" + "="*70)
    print("ARCFACE MODEL EVALUATION ON LFW (LABELED FACES IN THE WILD)")
    print("="*70)
    print(f"Mode: {'GRAYSCALE' if CONFIG['use_grayscale'] else 'RGB'}")
    print(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    
    # Load LFW dataset
    lfw = LFWDataset(CONFIG['lfw_path'], CONFIG['image_size'], CONFIG['use_grayscale'])
    
    if not lfw.load_lfw_dataset():
        print("\n❌ Failed to load LFW dataset!")
        return
    
    # Create verification pairs
    test_pairs, test_labels = lfw.create_verification_pairs(num_positive=300, num_negative=300)
    
    # Initialize evaluator
    evaluator = ArcFaceEvaluator(CONFIG['model_path'], CONFIG)
    
    # Verification evaluation
    print("\n" + "="*70)
    verification_results = evaluator.evaluate_verification(test_pairs, test_labels)
    
    # Distance distribution analysis
    dist_analysis = evaluator.evaluate_distance_distribution(
        verification_results['distances'], 
        verification_results['labels']
    )
    
    print(f"\n✓ Same Person - Mean: {dist_analysis['positive_mean']:.4f}, Std: {dist_analysis['positive_std']:.4f}")
    print(f"✓ Different Person - Mean: {dist_analysis['negative_mean']:.4f}, Std: {dist_analysis['negative_std']:.4f}")
    
    # Identification evaluation
    gallery_embeddings, gallery_labels, probe_images, probe_labels = lfw.create_identification_dataset(
        num_people=50, images_per_person=5
    )
    
    gallery_embeddings_extracted = evaluator.extract_embeddings_batch(gallery_embeddings)
    probe_embeddings_extracted = evaluator.extract_embeddings_batch(probe_images)
    
    identification_results = evaluator.evaluate_identification(
        gallery_embeddings_extracted, gallery_labels,
        probe_embeddings_extracted, probe_labels
    )
    
    # Generate report
    print("\n" + "="*70)
    print("GENERATING REPORT")
    print("="*70)
    
    report = {
        'timestamp': datetime.now().isoformat(),
        'model_path': CONFIG['model_path'],
        'mode': 'GRAYSCALE' if CONFIG['use_grayscale'] else 'RGB',
        'verification': {
            'accuracy': float(verification_results['accuracy']),
            'precision': float(verification_results['precision']),
            'recall': float(verification_results['recall']),
            'f1': float(verification_results['f1']),
            'roc_auc': float(verification_results['roc_auc']),
            'best_threshold': float(verification_results['best_threshold']),
        },
        'identification': {
            'accuracy': float(identification_results['accuracy']),
        },
        'distance_distribution': {
            'same_person_mean': float(dist_analysis['positive_mean']),
            'same_person_std': float(dist_analysis['positive_std']),
            'different_person_mean': float(dist_analysis['negative_mean']),
            'different_person_std': float(dist_analysis['negative_std']),
        }
    }
    
    report_path = os.path.join(CONFIG['results_path'], 'evaluation_report.json')
    with open(report_path, 'w') as f:
        json.dump(report, f, indent=2)
    
    print(f"✓ Report saved: {report_path}")
    
    # Generate visualizations
    plot_verification_results(
        verification_results,
        os.path.join(CONFIG['results_path'], 'verification_results.png')
    )
    
    plot_distance_distribution(
        dist_analysis,
        os.path.join(CONFIG['results_path'], 'distance_distribution.png')
    )
    
    print("\n" + "="*70)
    print("EVALUATION COMPLETE")
    print("="*70)
    print(f"Results saved to: {CONFIG['results_path']}")

if __name__ == '__main__':
    main()
