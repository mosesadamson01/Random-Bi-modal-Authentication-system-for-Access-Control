"""
ArcFace Verification Model with Direct Similarity Output
=========================================================
A model that outputs similarity scores (0-1) directly for face verification
Trained on:
- POSITIVE: 200 people with 100 images each (FACIAL images)
- NEGATIVE: 100,000 non-facial images (backgrounds, objects, scenes)

KEY FEATURES:
- Outputs similarity score directly (0-1) - NOT embeddings
- Works with UNLIMITED new people without retraining
- Perfect for real-world face verification applications
- Template-based verification (store reference face, compare with test face)

Architecture:
Input Image 1 ──┐
                ├→ Embedding Network → Cosine Similarity → Sigmoid → [0-1]
Input Image 2 ──┘

After training:
- Save the embedding network (for encoding reference faces)
- Use the verification model (for direct 1:1 comparisons)
"""

import os
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.optimizers import SGD
from tensorflow.keras.callbacks import (
    ModelCheckpoint, ReduceLROnPlateau, TensorBoard
)
import cv2
from datetime import datetime
import json
from pathlib import Path
import logging

# ============================================================
# SETUP & CONFIGURATION
# ============================================================

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

CONFIG = {
    # Data Configuration
    'image_size': 112,
    'batch_size': 512,
    'num_training_people': 200,  # For training only
    'images_per_person': 100,
    'max_negative_images': 100000,  # Non-facial images
    
    # Training Configuration
    'epochs': 100,
    'learning_rate': 0.001,
    'warmup_epochs': 5,
    'embedding_dim': 512,
    'validation_split': 0.2,
    
    # ArcFace Configuration (used during training only)
    'arcface_margin': 0.5,
    'arcface_scale': 64.0,
    
    # Data Augmentation
    'use_augmentation': True,
    'augmentation_prob': 0.5,
    
    # Regularization
    'dropout_rate': 0.5,
    'l2_regularization': 0.0001,
    
    # Negative sampling - to learn to reject non-facial images
    'negative_sampling_ratio': 1.0,
    
    'seed': 42,
}

np.random.seed(CONFIG['seed'])
tf.random.set_seed(CONFIG['seed'])

# ============================================================
# TRAINING LOSS - Only for training, discarded after
# ============================================================

class ArcFaceLoss(keras.losses.Loss):
    """
    ArcFace Loss with Angular Margin
    
    Used ONLY during training to:
    1. Push embeddings of same person closer together
    2. Push embeddings of different people apart
    3. Learn to distinguish facial images from non-facial
    
    The classification head is DISCARDED after training.
    Only the embedding network is used in production.
    """
    
    def __init__(self, num_classes, margin=0.5, scale=64.0, name='arcface_loss'):
        super().__init__(name=name)
        self.num_classes = num_classes
        self.margin = margin
        self.scale = scale
    
    def call(self, y_true, logits):
        y_true = tf.cast(y_true, tf.float32)
        logits = tf.cast(logits, tf.float32)
        
        logits = tf.clip_by_value(logits, -1.0 + 1e-7, 1.0 - 1e-7)
        theta = tf.acos(logits)
        theta_m = theta + self.margin * y_true
        cos_theta_m = tf.cos(theta_m)
        scaled_logits = self.scale * cos_theta_m
        
        loss = keras.losses.categorical_crossentropy(
            y_true, scaled_logits, from_logits=True
        )
        
        return tf.reduce_mean(loss)

# ============================================================
# DATA LOADING
# ============================================================

class ArcFaceDataGenerator(keras.utils.Sequence):
    """
    Custom data generator for training
    
    Mixes:
    - Facial images of 200 people (for training embeddings)
    - Non-facial images (to learn what's NOT a face)
    
    Goal: Learn embeddings where:
    - Same person embeddings are close
    - Different person embeddings are far apart
    - Non-facial images are in a specific region
    """
    
    def __init__(self, positive_images, positive_labels, negative_images, 
                 batch_size, image_size, num_classes, negative_ratio=1.0,
                 augment=True, augment_prob=0.5):
        
        self.positive_images = positive_images
        self.positive_labels = positive_labels
        self.negative_images = negative_images
        self.batch_size = batch_size
        self.image_size = image_size
        self.num_classes = num_classes
        self.negative_ratio = negative_ratio
        self.augment = augment
        self.augment_prob = augment_prob
        
        # Non-facial class ID (temporary, only for training)
        self.non_facial_class_id = num_classes
        
        # Batch composition
        self.facial_per_batch = int(batch_size / (1 + negative_ratio))
        self.non_facial_per_batch = batch_size - self.facial_per_batch
        
        self.positive_indices = np.arange(len(positive_images))
        self.negative_indices = np.arange(len(negative_images))
        
        np.random.shuffle(self.positive_indices)
        np.random.shuffle(self.negative_indices)
        
        logger.info(f"Data Generator initialized:")
        logger.info(f"  Facial images: {len(positive_images)} (training data only)")
        logger.info(f"  Non-facial images: {len(negative_images)} (to learn rejection)")
        logger.info(f"  Per batch: {self.facial_per_batch} facial + {self.non_facial_per_batch} non-facial = {batch_size}")
    
    def __len__(self):
        return int(np.ceil(len(self.positive_images) / self.facial_per_batch))
    
    def __getitem__(self, idx):
        facial_batch_indices = self.positive_indices[
            idx * self.facial_per_batch:(idx + 1) * self.facial_per_batch
        ]
        
        non_facial_batch_indices = np.random.choice(
            len(self.negative_images),
            size=self.non_facial_per_batch,
            replace=True
        )
        
        batch_images_facial = self.positive_images[facial_batch_indices]
        batch_images_non_facial = self.negative_images[non_facial_batch_indices]
        batch_images = np.vstack([batch_images_facial, batch_images_non_facial])
        
        batch_labels_facial = self.positive_labels[facial_batch_indices]
        batch_labels_non_facial = np.full(len(non_facial_batch_indices), self.non_facial_class_id)
        batch_labels = np.concatenate([batch_labels_facial, batch_labels_non_facial])
        
        if self.augment:
            batch_images = np.array([
                self._augment_image(img) if np.random.random() < self.augment_prob else img
                for img in batch_images
            ])
        
        shuffle_indices = np.random.permutation(len(batch_labels))
        batch_images = batch_images[shuffle_indices]
        batch_labels = batch_labels[shuffle_indices]
        
        # One-hot for training loss (temporary)
        batch_labels_onehot = keras.utils.to_categorical(
            batch_labels, 
            num_classes=self.num_classes + 1
        )
        
        return batch_images, batch_labels_onehot
    
    def _augment_image(self, image):
        """Apply random augmentation"""
        if np.random.random() > 0.5:
            image = cv2.flip(image, 1)
        
        if np.random.random() > 0.5:
            brightness = np.random.uniform(0.8, 1.2)
            image = np.clip(image * brightness, 0, 1)
        
        if np.random.random() > 0.5:
            contrast = np.random.uniform(0.8, 1.2)
            image = np.clip((image - 0.5) * contrast + 0.5, 0, 1)
        
        if np.random.random() > 0.5:
            angle = np.random.uniform(-10, 10)
            h, w = image.shape[:2]
            M = cv2.getRotationMatrix2D((w/2, h/2), angle, 1.0)
            image = cv2.warpAffine(image, M, (w, h))
            image = np.clip(image, 0, 1)
        
        return image
    
    def on_epoch_end(self):
        np.random.shuffle(self.positive_indices)


def load_image(image_path, image_size):
    """Load and preprocess image"""
    try:
        image = cv2.imread(str(image_path))
        if image is None:
            return None
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = cv2.resize(image, (image_size, image_size))
        image = image.astype('float32') / 255.0
        return image
    except Exception as e:
        logger.warning(f"Error loading {image_path}: {e}")
        return None


def load_positive_dataset(positive_dir, num_classes, images_per_person, image_size):
    """Load facial images (used for training only)"""
    logger.info("Loading POSITIVE dataset (facial images - for training only)...")
    
    images = []
    labels = []
    loaded_classes = 0
    
    for class_idx in range(num_classes):
        class_dir = Path(positive_dir) / f'person_{class_idx}'
        
        if not class_dir.exists():
            continue
        
        image_files = list(class_dir.glob('*.[jJpP][pPnN][gG]*'))
        
        if len(image_files) == 0:
            continue
        
        sampled_files = np.random.choice(
            image_files,
            size=min(images_per_person, len(image_files)),
            replace=False
        )
        
        for img_file in sampled_files:
            img = load_image(img_file, image_size)
            if img is not None:
                images.append(img)
                labels.append(class_idx)
        
        loaded_classes += 1
        
        if loaded_classes % 50 == 0:
            logger.info(f"  Loaded {loaded_classes} people, {len(labels)} facial images")
    
    images = np.array(images)
    labels = np.array(labels)
    
    logger.info(f"✅ Loaded: {len(labels)} facial images from {loaded_classes} people")
    logger.info(f"   (Used for training embeddings only)")
    
    return images, labels


def load_negative_dataset(negative_dir, max_images, image_size):
    """Load non-facial images (used to learn rejection)"""
    logger.info(f"Loading NEGATIVE dataset (non-facial images - for learning rejection)...")
    
    images = []
    image_files = list(Path(negative_dir).rglob('*.[jJpP][pPnN][gG]*'))
    
    logger.info(f"  Found {len(image_files)} non-facial images")
    
    if len(image_files) > max_images:
        image_files = np.random.choice(image_files, size=max_images, replace=False)
        logger.info(f"  Sampling {max_images} images")
    
    loaded = 0
    for img_file in image_files:
        img = load_image(img_file, image_size)
        if img is not None:
            images.append(img)
            loaded += 1
        
        if loaded % 10000 == 0:
            logger.info(f"  Loaded {loaded} non-facial images")
    
    images = np.array(images)
    logger.info(f"✅ Loaded: {len(images)} non-facial images")
    logger.info(f"   (Used to teach model what's NOT a face)")
    
    return images

# ============================================================
# MODEL ARCHITECTURE
# ============================================================

def build_resnet50_backbone(image_size, embedding_dim, l2_reg):
    """Build ResNet50 backbone for embedding extraction"""
    base_model = ResNet50(
        weights='imagenet',
        input_shape=(image_size, image_size, 3),
        include_top=False
    )
    
    base_model.trainable = False
    
    model = models.Sequential([
        layers.Input(shape=(image_size, image_size, 3)),
        base_model,
        layers.GlobalAveragePooling2D(),
        layers.BatchNormalization(),
        
        layers.Dense(
            1024,
            activation='relu',
            kernel_regularizer=keras.regularizers.l2(l2_reg)
        ),
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        
        layers.Dense(
            512,
            activation='relu',
            kernel_regularizer=keras.regularizers.l2(l2_reg)
        ),
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        
        layers.Dense(embedding_dim),
        layers.Lambda(
            lambda x: tf.math.l2_normalize(x, axis=1),
            name='embedding'
        ),
    ], name='resnet50_embedding_network')
    
    return model, base_model


def build_models(image_size, embedding_dim, num_classes, l2_reg):
    """
    Build models for verification:
    1. Embedding Network - extracts normalized embeddings
    2. Verification Model - takes 2 images, outputs similarity (0-1)
    3. Training Model - used only during training with classification head
    
    After training:
    - Save embedding network (for encoding reference faces)
    - Save verification model (for direct 1:1 comparisons)
    - Discard training model
    """
    
    embedding_network, base_model = build_resnet50_backbone(
        image_size, embedding_dim, l2_reg
    )
    
    # ============ EMBEDDING MODEL ============
    # Used to encode reference faces for database
    embedding_input = layers.Input(shape=(image_size, image_size, 3), name='image_input')
    embeddings = embedding_network(embedding_input)
    
    embedding_model = models.Model(
        inputs=embedding_input,
        outputs=embeddings,
        name='embedding_network'
    )
    
    # ============ VERIFICATION MODEL ============
    # Takes 2 images, outputs similarity score directly (0-1)
    image_input_1 = layers.Input(shape=(image_size, image_size, 3), name='image_1')
    image_input_2 = layers.Input(shape=(image_size, image_size, 3), name='image_2')
    
    # Get embeddings for both images using shared embedding network
    embedding_1 = embedding_network(image_input_1)
    embedding_2 = embedding_network(image_input_2)
    
    # Compute cosine similarity
    # For L2 normalized embeddings: cosine_similarity = dot_product
    cosine_sim = layers.Lambda(
        lambda x: tf.reduce_sum(x[0] * x[1], axis=1, keepdims=True),
        name='cosine_similarity'
    )([embedding_1, embedding_2])
    
    # Convert from [-1, 1] to [0, 1]
    similarity_score = layers.Lambda(
        lambda x: (x + 1.0) / 2.0,
        name='similarity_score'
    )(cosine_sim)
    
    verification_model = models.Model(
        inputs=[image_input_1, image_input_2],
        outputs=similarity_score,
        name='verification_model'
    )
    
    # ============ TRAINING MODEL (with classification head) ============
    # Used ONLY during training, discarded afterwards
    training_input = layers.Input(shape=(image_size, image_size, 3), name='training_input')
    training_embeddings = embedding_network(training_input)
    
    # Classification head: helps train embeddings but is DISCARDED later
    dense = layers.Dense(
        num_classes + 1,  # num_classes + 1 for non-facial
        kernel_initializer='glorot_uniform',
        kernel_regularizer=keras.regularizers.l2(l2_reg),
        use_bias=False,
        name='classification_head'
    )
    
    logits = dense(training_embeddings)
    normalized_logits = layers.Lambda(
        lambda x: tf.math.l2_normalize(x, axis=1),
        name='normalized_logits'
    )(logits)
    
    training_model = models.Model(
        inputs=training_input,
        outputs=normalized_logits,
        name='training_model'
    )
    
    return embedding_model, verification_model, training_model, base_model


# ============================================================
# TRAINING
# ============================================================

class UnfreezeBackboneCallback(keras.callbacks.Callback):
    """Unfreeze backbone after warmup"""
    
    def __init__(self, base_model, unfreeze_epoch):
        super().__init__()
        self.base_model = base_model
        self.unfreeze_epoch = unfreeze_epoch
    
    def on_epoch_begin(self, epoch, logs=None):
        if epoch == self.unfreeze_epoch:
            logger.info(f"Unfreezing ResNet50 backbone at epoch {epoch + 1}")
            self.base_model.trainable = True


def create_callbacks(model_name, base_model, unfreeze_epoch=5):
    """Create training callbacks"""
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_dir = f'logs/arcface_{model_name}_{timestamp}'
    checkpoint_dir = 'models'
    
    os.makedirs(checkpoint_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)
    
    callbacks = [
        ModelCheckpoint(
            filepath=f'{checkpoint_dir}/arcface_best_loss.keras',
            monitor='val_loss',
            save_best_only=True,
            mode='min',
            verbose=1
        ),
        
        ModelCheckpoint(
            filepath=f'{checkpoint_dir}/arcface_best_acc.keras',
            monitor='val_accuracy',
            save_best_only=True,
            mode='max',
            verbose=1
        ),
        
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=10,
            min_lr=1e-7,
            verbose=1
        ),
        
        TensorBoard(
            log_dir=log_dir,
            histogram_freq=1,
            update_freq='epoch',
            profile_batch=0
        ),
        
        UnfreezeBackboneCallback(base_model, unfreeze_epoch=unfreeze_epoch),
    ]
    
    return callbacks, log_dir


def train_model(training_model, train_generator, val_generator, config, base_model):
    """Train the model"""
    
    # Compile training model
    training_model.compile(
        optimizer=SGD(
            learning_rate=config['learning_rate'],
            momentum=0.9,
            nesterov=True
        ),
        loss=ArcFaceLoss(
            num_classes=config['num_training_people'] + 1,
            margin=config['arcface_margin'],
            scale=config['arcface_scale']
        ),
        metrics=['accuracy']
    )
    
    callbacks, log_dir = create_callbacks(
        'resnet50_verification',
        base_model,
        unfreeze_epoch=config['warmup_epochs']
    )
    
    logger.info("="*80)
    logger.info("ArcFace Verification Model Training")
    logger.info("="*80)
    logger.info("Training Strategy:")
    logger.info("  - Classification head is temporary (for training only)")
    logger.info("  - Saves embedding network (for encoding faces)")
    logger.info("  - Saves verification model (outputs direct similarity 0-1)")
    logger.info("  - Works with UNLIMITED new people (not just 200)")
    logger.info("="*80)
    
    training_model.summary()
    
    logger.info("\n" + "="*80)
    logger.info("Starting Training (NO EARLY STOPPING)")
    logger.info("="*80)
    
    history = training_model.fit(
        train_generator,
        validation_data=val_generator,
        epochs=config['epochs'],
        callbacks=callbacks,
        verbose=1
    )
    
    return history, log_dir

# ============================================================
# MAIN EXECUTION
# ============================================================

def main():
    """Main training pipeline"""
    
    os.makedirs('models', exist_ok=True)
    os.makedirs('logs', exist_ok=True)
    
    logger.info("="*80)
    logger.info("ArcFace Verification Model Training")
    logger.info("Direct Similarity Output (0-1) for Real-World Applications")
    logger.info("="*80)
    logger.info("\nKey Features:")
    logger.info("  ✓ Trained on 200 people + 100k non-facial images")
    logger.info("  ✓ Outputs similarity score directly (0-1)")
    logger.info("  ✓ Works with UNLIMITED new people without retraining")
    logger.info("  ✓ Template-based verification (store & compare)")
    logger.info("  ✓ No classification head in production")
    logger.info("="*80)
    
    positive_dir = 'biometric_training/face/positive'
    negative_dir = 'biometric_training/face/negative'
    
    if not os.path.exists(positive_dir):
        logger.error(f"Positive data directory not found: {positive_dir}")
        return
    
    if not os.path.exists(negative_dir):
        logger.error(f"Negative data directory not found: {negative_dir}")
        return
    
    # Load datasets
    logger.info("\n📂 Loading datasets...")
    pos_images, pos_labels = load_positive_dataset(
        positive_dir,
        num_classes=CONFIG['num_training_people'],
        images_per_person=CONFIG['images_per_person'],
        image_size=CONFIG['image_size']
    )
    
    neg_images = load_negative_dataset(
        negative_dir,
        max_images=CONFIG['max_negative_images'],
        image_size=CONFIG['image_size']
    )
    
    # Split data
    val_split = int(len(pos_images) * CONFIG['validation_split'])
    val_pos_images = pos_images[:val_split]
    val_pos_labels = pos_labels[:val_split]
    train_pos_images = pos_images[val_split:]
    train_pos_labels = pos_labels[val_split:]
    
    neg_val_split = int(len(neg_images) * CONFIG['validation_split'])
    val_neg_images = neg_images[:neg_val_split]
    train_neg_images = neg_images[neg_val_split:]
    
    logger.info(f"\n📊 Dataset Summary:")
    logger.info(f"  TRAINING (for learning embeddings):")
    logger.info(f"    Facial: {len(train_pos_images)} images from {len(np.unique(train_pos_labels))} people")
    logger.info(f"    Non-facial: {len(train_neg_images)} images (to learn rejection)")
    logger.info(f"  VALIDATION:")
    logger.info(f"    Facial: {len(val_pos_images)} images")
    logger.info(f"    Non-facial: {len(val_neg_images)} images")
    
    # Create generators
    logger.info("\n🔄 Creating data generators...")
    train_generator = ArcFaceDataGenerator(
        positive_images=train_pos_images,
        positive_labels=train_pos_labels,
        negative_images=train_neg_images,
        batch_size=CONFIG['batch_size'],
        image_size=CONFIG['image_size'],
        num_classes=CONFIG['num_training_people'],
        negative_ratio=CONFIG['negative_sampling_ratio'],
        augment=CONFIG['use_augmentation'],
        augment_prob=CONFIG['augmentation_prob']
    )
    
    val_generator = ArcFaceDataGenerator(
        positive_images=val_pos_images,
        positive_labels=val_pos_labels,
        negative_images=val_neg_images,
        batch_size=CONFIG['batch_size'],
        image_size=CONFIG['image_size'],
        num_classes=CONFIG['num_training_people'],
        negative_ratio=CONFIG['negative_sampling_ratio'],
        augment=False
    )
    
    # Build models
    logger.info("\n🏗️  Building models...")
    embedding_model, verification_model, training_model, base_model = build_models(
        image_size=CONFIG['image_size'],
        embedding_dim=CONFIG['embedding_dim'],
        num_classes=CONFIG['num_training_people'],
        l2_reg=CONFIG['l2_regularization']
    )
    
    logger.info("\nVerification Model (for production):")
    verification_model.summary()
    
    logger.info("\nEmbedding Model (for reference encoding):")
    embedding_model.summary()
    
    # Train
    logger.info("\n🚀 Starting training...")
    history, log_dir = train_model(
        training_model=training_model,
        train_generator=train_generator,
        val_generator=val_generator,
        config=CONFIG,
        base_model=base_model
    )
    
    # Save models
    logger.info("\n💾 Saving models...")
    
    # Save verification model (direct similarity output)
    verification_model.save('models/arcface_verification_model.keras')
    logger.info("✅ Saved: arcface_verification_model.keras")
    logger.info("   Input: 2 images (image_1, image_2)")
    logger.info("   Output: Similarity score (0-1)")
    logger.info("   Use: Direct 1:1 face verification")
    
    # Save embedding model (for storing reference faces)
    embedding_model.save('models/arcface_embedding_model.keras')
    logger.info("\n✅ Saved: arcface_embedding_model.keras")
    logger.info("   Input: 1 image")
    logger.info("   Output: 512-dim embedding (L2 normalized)")
    logger.info("   Use: Encode reference faces for database")
    
    # Also save training model for reference
    training_model.save('models/arcface_training_model.keras')
    logger.info("\nAlso saved: arcface_training_model.keras (for reference only)")
    
    # Save config
    with open('models/arcface_config.json', 'w') as f:
        json.dump(CONFIG, f, indent=4)
    
    logger.info("\n" + "="*80)
    logger.info("✅ Training Completed Successfully!")
    logger.info("="*80)
    logger.info("\nProduction Models:")
    logger.info("\n1. VERIFICATION MODEL (Direct Similarity Output)")
    logger.info("   File: arcface_verification_model.keras")
    logger.info("   Input: 2 images (112×112×3)")
    logger.info("   Output: Similarity score (0-1)")
    logger.info("   Usage: Direct face verification")
    
    logger.info("\n2. EMBEDDING MODEL (For Reference Storage)")
    logger.info("   File: arcface_embedding_model.keras")
    logger.info("   Input: 1 image (112×112×3)")
    logger.info("   Output: 512-dim embedding")
    logger.info("   Usage: Encode and store reference faces")
    
    logger.info("\n" + "="*80)
    logger.info("Example Usage 1: Direct Verification (Verification Model)")
    logger.info("="*80)
    logger.info("""
from tensorflow.keras.models import load_model
import numpy as np

# Load verification model
model = load_model('arcface_verification_model.keras')

# Compare two faces directly
similarity = model.predict([image1, image2])
print(f"Similarity: {similarity[0][0]:.4f}")  # 0-1 score

if similarity[0][0] > 0.5:
    print("✅ Same person!")
else:
    print("❌ Different people!")
""")
    
    logger.info("="*80)
    logger.info("Example Usage 2: Template-Based Verification (Embedding Model)")
    logger.info("="*80)
    logger.info("""
from tensorflow.keras.models import load_model
import numpy as np

# Load embedding model
embedding_model = load_model('arcface_embedding_model.keras')

# Encode reference face
reference_embedding = embedding_model.predict(reference_face)
database[person_id] = reference_embedding

# Later, verify a test face
test_embedding = embedding_model.predict(test_face)
similarity = np.dot(test_embedding[0], reference_embedding[0])
similarity = (similarity + 1) / 2  # Convert to 0-1

if similarity > 0.5:
    print("✅ Verified!")
else:
    print("❌ Not verified!")
""")
    
    logger.info("="*80)
    logger.info("\nWorks with UNLIMITED NEW PEOPLE - No retraining needed! 🚀")
    logger.info("="*80)


if __name__ == '__main__':
    main()
