"""
Face Recognition Model Training - Triplet Loss
============================================================
Training a face recognition model using:
- 100 images per person from 200+ people
- 100,000+ negative images
- Triplet loss (anchor, positive, negative)
- Optimized batch size for large datasets
"""

import os
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import (
    ModelCheckpoint, EarlyStopping, ReduceLROnPlateau, TensorBoard
)
import cv2
import matplotlib.pyplot as plt
from datetime import datetime
import json

# ============================================================
# CONFIGURATION
# ============================================================

CONFIG = {
    'image_size': 224,
    'batch_size': 128,  # Triplet loss needs more memory per batch
    'epochs': 50,
    'learning_rate': 0.001,
    'embedding_dim': 128,
    'num_people': 200,
    'images_per_person': 100,
    'negative_images': 100000,
    'validation_split': 0.2,
    'margin': 1.0,  # Margin for triplet loss
    'seed': 42,
}

# ============================================================
# TRIPLET LOSS FUNCTION
# ============================================================

class TripletLoss(keras.losses.Loss):
    """Custom Triplet Loss implementation with hard triplet mining"""
    
    def __init__(self, margin=1.0, name='triplet_loss'):
        super().__init__(name=name)
        self.margin = margin
    
    def call(self, embeddings, labels):
        """
        Calculate triplet loss with hard negative mining
        
        Args:
            embeddings: Tensor of shape (batch_size, embedding_dim)
            labels: Tensor of shape (batch_size,) with person IDs
        
        Returns:
            loss: Scalar triplet loss value
        """
        # Compute pairwise Euclidean distances
        pdist_matrix = self._pairwise_distances(embeddings)
        
        # Get adjacency matrix (1 if same person, 0 otherwise)
        adjacency = tf.cast(tf.equal(tf.expand_dims(labels, 0), 
                                      tf.expand_dims(labels, 1)), 
                           tf.float32)
        
        # Remove diagonal (don't compare with self)
        adjacency = adjacency - tf.eye(tf.shape(labels)[0])
        
        # Compute positive distances (hardest positive)
        positive_dist = tf.expand_dims(pdist_matrix, 2)
        positive_dist = tf.tile(positive_dist, [1, 1, tf.shape(labels)[0]])
        
        positive_mask = tf.expand_dims(adjacency, 2)
        positive_mask = tf.tile(positive_mask, [1, 1, tf.shape(labels)[0]])
        
        positive_dist = tf.where(
            tf.cast(positive_mask, tf.bool),
            positive_dist,
            tf.fill(tf.shape(positive_dist), float('inf'))
        )
        
        hardest_positive_dist = tf.reduce_min(positive_dist, axis=2)
        hardest_positive_dist = tf.where(
            tf.math.is_finite(hardest_positive_dist),
            hardest_positive_dist,
            tf.zeros_like(hardest_positive_dist)
        )
        
        # Compute negative distances (hardest negative)
        negative_dist = tf.expand_dims(pdist_matrix, 1)
        negative_dist = tf.tile(negative_dist, [1, tf.shape(labels)[0], 1])
        
        negative_mask = 1.0 - tf.expand_dims(adjacency, 1)
        negative_mask = tf.tile(negative_mask, [1, tf.shape(labels)[0], 1])
        
        negative_dist = tf.where(
            tf.cast(negative_mask, tf.bool),
            negative_dist,
            tf.fill(tf.shape(negative_dist), -float('inf'))
        )
        
        hardest_negative_dist = tf.reduce_max(negative_dist, axis=2)
        hardest_negative_dist = tf.where(
            tf.math.is_finite(hardest_negative_dist),
            hardest_negative_dist,
            tf.fill(tf.shape(hardest_negative_dist), float('inf'))
        )
        
        # Compute triplet loss
        triplet_loss = tf.maximum(
            hardest_positive_dist - hardest_negative_dist + self.margin,
            0.0
        )
        
        return tf.reduce_mean(triplet_loss)
    
    @staticmethod
    def _pairwise_distances(embeddings):
        """Compute pairwise Euclidean distances"""
        dot_product = tf.matmul(embeddings, embeddings, transpose_b=True)
        square_norm = tf.linalg.diag_part(dot_product)
        distances = tf.expand_dims(square_norm, 1) - 2.0 * dot_product + tf.expand_dims(square_norm, 0)
        distances = tf.maximum(distances, 0.0)
        distances = tf.sqrt(distances + 1e-16)
        return distances

# ============================================================
# DATA LOADING AND PREPROCESSING
# ============================================================

class TripletDataGenerator:
    """Custom data generator for triplet loss training"""
    
    def __init__(self, positive_dir, negative_dir, image_size, batch_size, 
                 num_people, images_per_person, negative_images):
        self.positive_dir = positive_dir
        self.negative_dir = negative_dir
        self.image_size = image_size
        self.batch_size = batch_size
        self.num_people = num_people
        self.images_per_person = images_per_person
        self.negative_images = negative_images
        self.seed = CONFIG['seed']
        
        np.random.seed(self.seed)
        tf.random.set_seed(self.seed)
        
    def load_image(self, image_path):
        """Load and preprocess a single image"""
        try:
            image = cv2.imread(image_path)
            if image is None:
                return None
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            image = cv2.resize(image, (self.image_size, self.image_size))
            image = image.astype('float32') / 255.0
            return image
        except Exception as e:
            print(f"Error loading image {image_path}: {e}")
            return None
    
    def load_person_images(self):
        """Load all images for each person"""
        person_images = {}
        
        for person_idx in range(self.num_people):
            person_dir = os.path.join(self.positive_dir, f'person_{person_idx}')
            if not os.path.exists(person_dir):
                continue
            
            image_files = [f for f in os.listdir(person_dir) 
                          if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
            
            person_images[person_idx] = []
            for img_file in image_files[:self.images_per_person]:
                img_path = os.path.join(person_dir, img_file)
                img = self.load_image(img_path)
                if img is not None:
                    person_images[person_idx].append(img)
        
        return person_images
    
    def load_negative_images(self):
        """Load negative images"""
        negative_images = []
        
        negative_files = [f for f in os.listdir(self.negative_dir) 
                         if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        
        sampled_negatives = np.random.choice(
            negative_files,
            size=min(self.negative_images, len(negative_files)),
            replace=False
        )
        
        for neg_file in sampled_negatives:
            neg_path = os.path.join(self.negative_dir, neg_file)
            img = self.load_image(neg_path)
            if img is not None:
                negative_images.append(img)
        
        return negative_images
    
    def create_dataset(self):
        """Create triplet dataset"""
        print("Loading person images...")
        person_images = self.load_person_images()
        
        print("Loading negative images...")
        negative_images = self.load_negative_images()
        
        triplets = []
        labels = []
        
        # Create triplets: (anchor, positive, negative)
        for person_idx, images in person_images.items():
            if len(images) < 2:
                continue
            
            num_triplets = len(images) // 2
            
            for _ in range(num_triplets):
                anchor_idx = np.random.randint(0, len(images))
                positive_idx = np.random.randint(0, len(images))
                
                while positive_idx == anchor_idx:
                    positive_idx = np.random.randint(0, len(images))
                
                negative_idx = np.random.randint(0, len(negative_images))
                
                anchor = images[anchor_idx]
                positive = images[positive_idx]
                negative = negative_images[negative_idx]
                
                triplets.append((anchor, positive, negative))
                labels.append(person_idx)
        
        triplets_array = np.array(triplets)
        labels_array = np.array(labels)
        
        shuffle_idx = np.random.permutation(len(labels_array))
        triplets_array = triplets_array[shuffle_idx]
        labels_array = labels_array[shuffle_idx]
        
        print(f"Total triplets: {len(labels_array)}")
        print(f"Unique people: {len(np.unique(labels_array))}")
        
        return triplets_array, labels_array

# ============================================================
# MODEL ARCHITECTURE
# ============================================================

def build_embedding_network(image_size, embedding_dim):
    """Build embedding network for triplet loss"""
    
    model = models.Sequential([
        layers.Input(shape=(image_size, image_size, 3)),
        
        # Block 1
        layers.Conv2D(64, (3, 3), padding='same', activation='relu'),
        layers.Conv2D(64, (3, 3), padding='same', activation='relu'),
        layers.MaxPooling2D((2, 2)),
        layers.BatchNormalization(),
        
        # Block 2
        layers.Conv2D(128, (3, 3), padding='same', activation='relu'),
        layers.Conv2D(128, (3, 3), padding='same', activation='relu'),
        layers.MaxPooling2D((2, 2)),
        layers.BatchNormalization(),
        
        # Block 3
        layers.Conv2D(256, (3, 3), padding='same', activation='relu'),
        layers.Conv2D(256, (3, 3), padding='same', activation='relu'),
        layers.MaxPooling2D((2, 2)),
        layers.BatchNormalization(),
        
        # Block 4
        layers.Conv2D(512, (3, 3), padding='same', activation='relu'),
        layers.Conv2D(512, (3, 3), padding='same', activation='relu'),
        layers.GlobalAveragePooling2D(),
        layers.BatchNormalization(),
        
        # Dense layers
        layers.Dense(1024, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(512, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(embedding_dim),  # No activation for embeddings
        layers.Lambda(lambda x: tf.math.l2_normalize(x, axis=1), name='l2_normalization'),
    ], name='embedding_network_triplet')
    
    return model

def build_triplet_model(image_size, embedding_dim):
    """Build triplet model"""
    
    embedding_network = build_embedding_network(image_size, embedding_dim)
    
    anchor_input = layers.Input(shape=(image_size, image_size, 3), name='anchor')
    positive_input = layers.Input(shape=(image_size, image_size, 3), name='positive')
    negative_input = layers.Input(shape=(image_size, image_size, 3), name='negative')
    
    anchor_embedding = embedding_network(anchor_input)
    positive_embedding = embedding_network(positive_input)
    negative_embedding = embedding_network(negative_input)
    
    output = layers.Concatenate(name='concatenated_embeddings')(
        [anchor_embedding, positive_embedding, negative_embedding]
    )
    
    triplet_model = models.Model(
        inputs=[anchor_input, positive_input, negative_input],
        outputs=output,
        name='triplet_network'
    )
    
    return triplet_model, embedding_network

# ============================================================
# TRAINING
# ============================================================

def create_callbacks(model_name):
    """Create training callbacks"""
    
    log_dir = f'logs/{model_name}_{datetime.now().strftime("%Y%m%d_%H%M%S")}'
    
    callbacks = [
        ModelCheckpoint(
            filepath=f'models/{model_name}_best.keras',
            monitor='val_loss',
            save_best_only=True,
            mode='min',
            verbose=1
        ),
        EarlyStopping(
            monitor='val_loss',
            patience=10,
            restore_best_weights=True,
            verbose=1
        ),
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=1e-7,
            verbose=1
        ),
        TensorBoard(
            log_dir=log_dir,
            histogram_freq=1,
            update_freq='epoch'
        ),
    ]
    
    return callbacks

def train_triplet_model(model, embedding_model, triplets, labels, config, model_name='triplet_loss'):
    """Train the triplet network"""
    
    callbacks = create_callbacks(model_name)
    
    model.compile(
        optimizer=Adam(learning_rate=config['learning_rate']),
        loss=TripletLoss(margin=config['margin']),
        metrics=['accuracy']
    )
    
    print("\n" + "="*70)
    print("TRIPLET MODEL SUMMARY")
    print("="*70)
    model.summary()
    
    print("\n" + "="*70)
    print("STARTING TRIPLET LOSS TRAINING")
    print("="*70)
    
    anchors = triplets[:, 0]
    positives = triplets[:, 1]
    negatives = triplets[:, 2]
    
    history = model.fit(
        x=[anchors, positives, negatives],
        y=labels,
        batch_size=config['batch_size'],
        epochs=config['epochs'],
        validation_split=config['validation_split'],
        callbacks=callbacks,
        verbose=1
    )
    
    return history

# ============================================================
# MAIN EXECUTION
# ============================================================

def main():
    """Main training pipeline"""
    
    os.makedirs('models', exist_ok=True)
    os.makedirs('logs', exist_ok=True)
    
    print("\n" + "="*70)
    print("FACE RECOGNITION - TRIPLET LOSS")
    print("="*70)
    print(f"Configuration: {json.dumps(CONFIG, indent=2)}")
    print("="*70)
    
    positive_dir = '/home/biometric_training_data/face/positive'
    negative_dir = '/home/biometric_training_data/face/negative'
    
    if not os.path.exists(positive_dir) or not os.path.exists(negative_dir):
        print("\n⚠️  ERROR: Data directories not found!")
        print(f"Expected structure:")
        print(f"  {positive_dir}/person_0/*.jpg")
        print(f"  {positive_dir}/person_1/*.jpg")
        print(f"  ... (200+ people)")
        print(f"  {negative_dir}/*.jpg (100k+ images)")
        return
    
    print("\n📂 Loading dataset...")
    data_gen = TripletDataGenerator(
        positive_dir=positive_dir,
        negative_dir=negative_dir,
        image_size=CONFIG['image_size'],
        batch_size=CONFIG['batch_size'],
        num_people=CONFIG['num_people'],
        images_per_person=CONFIG['images_per_person'],
        negative_images=CONFIG['negative_images']
    )
    
    triplets, labels = data_gen.create_dataset()
    
    print("\n🏗️  Building model...")
    triplet_model, embedding_model = build_triplet_model(
        image_size=CONFIG['image_size'],
        embedding_dim=CONFIG['embedding_dim']
    )
    
    print("\n🚀 Training model...")
    history = train_triplet_model(
        model=triplet_model,
        embedding_model=embedding_model,
        triplets=triplets,
        labels=labels,
        config=CONFIG,
        model_name='triplet_loss'
    )
    
    triplet_model.save('models/triplet_loss_final.keras')
    embedding_model.save('models/embedding_network_triplet.keras')
    
    print("\n✅ Training completed!")
    print(f"Models saved to: ./models/")
    
    plot_training_history(history)

def plot_training_history(history):
    """Plot training history"""
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    
    axes[0].plot(history.history['loss'], label='Training Loss')
    axes[0].plot(history.history['val_loss'], label='Validation Loss')
    axes[0].set_title('Triplet Loss')
    axes[0].set_ylabel('Loss')
    axes[0].set_xlabel('Epoch')
    axes[0].legend()
    axes[0].grid(True)
    
    axes[1].plot(history.history['accuracy'], label='Training Accuracy')
    axes[1].plot(history.history['val_accuracy'], label='Validation Accuracy')
    axes[1].set_title('Model Accuracy')
    axes[1].set_ylabel('Accuracy')
    axes[1].set_xlabel('Epoch')
    axes[1].legend()
    axes[1].grid(True)
    
    plt.tight_layout()
    plt.savefig('training_history_triplet.png', dpi=300, bbox_inches='tight')
    print("📊 Training history plot saved to: training_history_triplet.png")

if __name__ == '__main__':
    main()