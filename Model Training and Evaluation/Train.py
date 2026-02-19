"""
Module 3: Model Training with EfficientNet
==========================================
Tasks:
  - Implement a neural network model using TensorFlow/Keras (EfficientNetB0).
  - Preprocess and augment defect images (128 x 128 size).
  - Train model using Adam optimizer and cross-entropy loss.

Deliverables:
  - Trained model saved to disk
  - Accuracy and loss metrics printed and plotted
  - Evaluation plots (accuracy/loss curves) and confusion matrix

Evaluation target:
  - >= 95 % classification accuracy on the test set
"""

import os
import math
import numpy as np
import matplotlib
matplotlib.use("Agg")          # non-interactive backend — saves figures to disk
import matplotlib.pyplot as plt
import seaborn as sns

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import (
    ModelCheckpoint, EarlyStopping, ReduceLROnPlateau, CSVLogger
)
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import (
    classification_report, confusion_matrix, accuracy_score
)

# ============================================================
# CONFIGURATION
# ============================================================

SCRIPT_DIR   = os.path.dirname(os.path.abspath(__file__))

# Root of the ROI dataset produced by Module 2
# Expected structure:
#   ROI_DATASET_ROOT/
#     train/
#       Missing_hole/  Mouse_bite/  Open_circuit/  Short/  Spur/  Spurious_copper/
#     val/
#       ...
#     test/
#       ...
ROI_DATASET_ROOT = os.path.join(
    os.path.dirname(SCRIPT_DIR),
    "Contour Detection and ROI Extraction",
    "module2_output",
    "rois"
)

TRAIN_DIR = os.path.join(ROI_DATASET_ROOT, "train")
VAL_DIR   = os.path.join(ROI_DATASET_ROOT, "val")
TEST_DIR  = os.path.join(ROI_DATASET_ROOT, "test")

OUTPUT_DIR = os.path.join(SCRIPT_DIR, "module3_output")
os.makedirs(OUTPUT_DIR, exist_ok=True)

MODEL_SAVE_PATH  = os.path.join(OUTPUT_DIR, "efficientnet_pcb_defect.keras")
BEST_MODEL_PATH  = os.path.join(OUTPUT_DIR, "best_model.keras")
CSV_LOG_PATH     = os.path.join(OUTPUT_DIR, "training_log.csv")

# Hyper-parameters
IMG_SIZE    = 128          # 128 x 128 as per specification
BATCH_SIZE  = 32
EPOCHS      = 30
LR_INITIAL  = 1e-3        # Adam initial learning rate
NUM_CLASSES = 6

CLASS_NAMES = [
    "Missing_hole",
    "Mouse_bite",
    "Open_circuit",
    "Short",
    "Spur",
    "Spurious_copper"
]

# ============================================================
# DATA GENERATORS WITH AUGMENTATION
# ============================================================

train_datagen = ImageDataGenerator(
    rescale=1.0 / 255.0,
    rotation_range=20,
    width_shift_range=0.15,
    height_shift_range=0.15,
    shear_range=0.10,
    zoom_range=0.15,
    horizontal_flip=True,
    vertical_flip=True,
    brightness_range=[0.8, 1.2],
    fill_mode="nearest"
)

val_datagen = ImageDataGenerator(rescale=1.0 / 255.0)

print("=" * 60)
print("MODULE 3 — EfficientNet PCB Defect Classifier Training")
print("=" * 60)

train_generator = train_datagen.flow_from_directory(
    TRAIN_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    color_mode="rgb",
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    classes=CLASS_NAMES,
    shuffle=True,
    seed=42
)

val_generator = val_datagen.flow_from_directory(
    VAL_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    color_mode="rgb",
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    classes=CLASS_NAMES,
    shuffle=False
)

test_generator = val_datagen.flow_from_directory(
    TEST_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    color_mode="rgb",
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    classes=CLASS_NAMES,
    shuffle=False
)

print(f"\nTraining samples  : {train_generator.samples}")
print(f"Validation samples: {val_generator.samples}")
print(f"Test samples      : {test_generator.samples}")
print(f"Class indices     : {train_generator.class_indices}\n")

# ============================================================
# MODEL DEFINITION — EfficientNetB0 + Custom Head
# ============================================================

def build_model(num_classes: int, img_size: int) -> keras.Model:
    """
    Build a transfer-learning model:
      - EfficientNetB0 backbone (ImageNet weights, top excluded)
      - Global Average Pooling
      - Batch Normalisation + Dropout
      - Dense softmax output
    """
    base_model = EfficientNetB0(
        include_top=False,
        weights="imagenet",
        input_shape=(img_size, img_size, 3)
    )

    # Phase 1: freeze backbone for warm-up
    base_model.trainable = False

    inputs = keras.Input(shape=(img_size, img_size, 3))
    x = base_model(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.4)(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = keras.Model(inputs, outputs, name="EfficientNetB0_PCB")
    return model, base_model


model, base_model = build_model(NUM_CLASSES, IMG_SIZE)
model.summary()

# ============================================================
# PHASE 1 — WARM-UP (frozen backbone, train head only)
# ============================================================

model.compile(
    optimizer=Adam(learning_rate=LR_INITIAL),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

callbacks_warmup = [
    EarlyStopping(monitor="val_accuracy", patience=5, restore_best_weights=True),
    ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6, verbose=1),
    ModelCheckpoint(BEST_MODEL_PATH, monitor="val_accuracy", save_best_only=True, verbose=1),
    CSVLogger(CSV_LOG_PATH)
]

WARMUP_EPOCHS = min(10, EPOCHS // 3)

print(f"\n--- Phase 1: Warm-up ({WARMUP_EPOCHS} epochs, backbone frozen) ---")
history_warmup = model.fit(
    train_generator,
    steps_per_epoch=math.ceil(train_generator.samples / BATCH_SIZE),
    validation_data=val_generator,
    validation_steps=math.ceil(val_generator.samples / BATCH_SIZE),
    epochs=WARMUP_EPOCHS,
    callbacks=callbacks_warmup,
    verbose=1
)

# ============================================================
# PHASE 2 — FINE-TUNING (unfreeze top layers of backbone)
# ============================================================

# Unfreeze the top 30 layers of EfficientNetB0
base_model.trainable = True
fine_tune_at = len(base_model.layers) - 30
for layer in base_model.layers[:fine_tune_at]:
    layer.trainable = False

model.compile(
    optimizer=Adam(learning_rate=LR_INITIAL / 10),   # lower LR for fine-tuning
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

callbacks_finetune = [
    EarlyStopping(monitor="val_accuracy", patience=8, restore_best_weights=True),
    ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=4, min_lr=1e-7, verbose=1),
    ModelCheckpoint(BEST_MODEL_PATH, monitor="val_accuracy", save_best_only=True, verbose=1),
    CSVLogger(CSV_LOG_PATH, append=True)
]

FINETUNE_EPOCHS = EPOCHS - WARMUP_EPOCHS

print(f"\n--- Phase 2: Fine-tuning ({FINETUNE_EPOCHS} epochs, top layers unfrozen) ---")
history_finetune = model.fit(
    train_generator,
    steps_per_epoch=math.ceil(train_generator.samples / BATCH_SIZE),
    validation_data=val_generator,
    validation_steps=math.ceil(val_generator.samples / BATCH_SIZE),
    epochs=FINETUNE_EPOCHS,
    callbacks=callbacks_finetune,
    verbose=1
)

# ============================================================
# MERGE HISTORY
# ============================================================

def merge_histories(h1, h2):
    merged = {}
    for key in h1.history:
        merged[key] = h1.history[key] + h2.history[key]
    return merged

history = merge_histories(history_warmup, history_finetune)

# ============================================================
# SAVE FINAL MODEL
# ============================================================

model.save(MODEL_SAVE_PATH)
print(f"\n[OK] Final model saved to: {MODEL_SAVE_PATH}")

# ============================================================
# EVALUATION ON TEST SET
# ============================================================

print("\n--- Evaluating on Test Set ---")
test_loss, test_acc = model.evaluate(
    test_generator,
    steps=math.ceil(test_generator.samples / BATCH_SIZE),
    verbose=1
)
print(f"\nTest Loss    : {test_loss:.4f}")
print(f"Test Accuracy: {test_acc * 100:.2f} %")

# Predictions for detailed metrics
test_generator.reset()
y_pred_probs = model.predict(
    test_generator,
    steps=math.ceil(test_generator.samples / BATCH_SIZE),
    verbose=1
)
y_pred  = np.argmax(y_pred_probs, axis=1)
y_true  = test_generator.classes[:len(y_pred)]

print("\nClassification Report:")
print(classification_report(y_true, y_pred, target_names=CLASS_NAMES))

# ============================================================
# PLOT 1 — ACCURACY AND LOSS CURVES
# ============================================================

epochs_range = range(1, len(history["accuracy"]) + 1)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("EfficientNetB0 — PCB Defect Classification Training", fontsize=14)

axes[0].plot(epochs_range, history["accuracy"],     label="Train Accuracy", color="royalblue")
axes[0].plot(epochs_range, history["val_accuracy"], label="Val Accuracy",   color="tomato")
axes[0].axvline(x=WARMUP_EPOCHS, color="gray", linestyle="--", label="Fine-tune start")
axes[0].set_title("Accuracy")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Accuracy")
axes[0].legend()
axes[0].grid(True, alpha=0.3)

axes[1].plot(epochs_range, history["loss"],     label="Train Loss", color="royalblue")
axes[1].plot(epochs_range, history["val_loss"], label="Val Loss",   color="tomato")
axes[1].axvline(x=WARMUP_EPOCHS, color="gray", linestyle="--", label="Fine-tune start")
axes[1].set_title("Loss")
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Loss")
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plot_path = os.path.join(OUTPUT_DIR, "training_curves.png")
plt.savefig(plot_path, dpi=150)
plt.close()
print(f"[OK] Training curves saved to: {plot_path}")

# ============================================================
# PLOT 2 — CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(y_true, y_pred)
fig, ax = plt.subplots(figsize=(9, 7))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=CLASS_NAMES,
    yticklabels=CLASS_NAMES,
    ax=ax
)
ax.set_title(f"Confusion Matrix  (Test Accuracy: {test_acc * 100:.2f} %)", fontsize=13)
ax.set_xlabel("Predicted Label")
ax.set_ylabel("True Label")
plt.xticks(rotation=30, ha="right")
plt.tight_layout()
cm_path = os.path.join(OUTPUT_DIR, "confusion_matrix.png")
plt.savefig(cm_path, dpi=150)
plt.close()
print(f"[OK] Confusion matrix saved to: {cm_path}")

# ============================================================
# SAVE EVALUATION REPORT
# ============================================================

report_path = os.path.join(OUTPUT_DIR, "evaluation_report.txt")
with open(report_path, "w") as f:
    f.write("PCB Defect Detection — Module 3 Evaluation Report\n")
    f.write("=" * 55 + "\n\n")
    f.write(f"Model          : EfficientNetB0 (Transfer Learning)\n")
    f.write(f"Input size     : {IMG_SIZE} x {IMG_SIZE} x 3\n")
    f.write(f"Optimizer      : Adam\n")
    f.write(f"Loss function  : Categorical Cross-Entropy\n")
    f.write(f"Total epochs   : {len(history['accuracy'])}\n")
    f.write(f"Batch size     : {BATCH_SIZE}\n\n")
    f.write(f"Test Loss      : {test_loss:.4f}\n")
    f.write(f"Test Accuracy  : {test_acc * 100:.2f} %\n\n")
    f.write("Classification Report:\n")
    f.write(classification_report(y_true, y_pred, target_names=CLASS_NAMES))

print(f"[OK] Evaluation report saved to: {report_path}")

print("\n" + "=" * 60)
print("MODULE 3 COMPLETE")
print("=" * 60)
