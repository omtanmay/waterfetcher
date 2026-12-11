#!/usr/bin/env python3
import os
import gc
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from tensorflow.keras.layers import Layer

from classify_dataset import get_time_distributed_model, IMG_SIZE, N_CLASSES, num_frames, batch_size
from dataset_utilities import get_weights_dict
from generator_timedistributed import timedistributed_dataset_from_directory

# =====================
# CONFIG
# =====================
data_dir = "kaggle-dataset-6classes-preprocessed/frames/trainval"
test_data_dir = "kaggle-dataset-6classes-preprocessed/frames/test"
FPS = 30
CLASS_NAMES = [str(i) for i in range(N_CLASSES)]
EPOCHS = 20
MODEL_PATH = "handwash_model.h5"

# =====================
# LOAD DATASETS
# =====================
train_ds = timedistributed_dataset_from_directory(
    data_dir,
    num_frames=num_frames,
    frame_step=FPS // num_frames,
    validation_split=0.2,
    subset="training",
    seed=123,
    image_size=IMG_SIZE,
    shuffle=True,
    label_mode="categorical",
    batch_size=batch_size
).repeat()  # ✅ fix: repeat so dataset never exhausts

val_ds = timedistributed_dataset_from_directory(
    data_dir,
    num_frames=num_frames,
    frame_step=FPS // num_frames,
    validation_split=0.2,
    subset="validation",
    seed=123,
    image_size=IMG_SIZE,
    shuffle=True,
    label_mode="categorical",
    batch_size=batch_size
).repeat()  # ✅ repeat

test_ds = timedistributed_dataset_from_directory(
    test_data_dir,
    num_frames=num_frames,
    frame_step=FPS // num_frames,
    seed=123,
    image_size=IMG_SIZE,
    shuffle=False,
    label_mode="categorical",
    batch_size=batch_size
)

# =====================
# CLASS WEIGHTS
# =====================
weights_dict = get_weights_dict(data_dir, CLASS_NAMES)
print("weights_dict=", weights_dict)

# =====================
# MODEL
# =====================
model = get_time_distributed_model()

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

print(model.summary())

# =====================
# TRAINING
# =====================
es = EarlyStopping(monitor="val_loss", mode="min", patience=5, verbose=1)
mc = ModelCheckpoint(MODEL_PATH, monitor="val_accuracy", mode="max", verbose=1, save_best_only=True)

print("\n🚀 Starting training...\n")

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    steps_per_epoch=500,     # ✅ limit steps per epoch to avoid endless repeat
    validation_steps=100,    # ✅ limit validation steps
    class_weight=weights_dict,
    callbacks=[es, mc]
)

# =====================
# EVALUATE
# =====================
print("\n📊 Evaluating on test set...")
test_loss, test_acc = model.evaluate(test_ds)
print(f"Test Loss: {test_loss}, Test Accuracy: {test_acc}")

# =====================
# SAVE FINAL MODEL
# =====================
model.save("handwash_model_final")
print(f"✅ Model saved as {MODEL_PATH} and handwash_model_final/")
