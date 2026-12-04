import os
import numpy as np
from PIL import Image
import tensorflow as tf
from tensorflow.keras import layers, models

DATASET_DIR = "dataset"
CLASSES = sorted(os.listdir(DATASET_DIR))  # ['board_1', 'board_2']
PATCH_SIZE = 32
AUGMENT_FACTOR = 40  # Generate 40 noisy sub-patches per captured image

X, y = [], []

for label_idx, device_name in enumerate(CLASSES):
    folder = os.path.join(DATASET_DIR, device_name)
    for fname in os.listdir(folder):
        img = np.array(Image.open(os.path.join(folder, fname)), dtype=np.float32) / 255.0
        
        for _ in range(AUGMENT_FACTOR):
            # 1. Random 32x32 spatial crop (simulates querying a specific SRAM address range)
            top = np.random.randint(0, 64 - PATCH_SIZE + 1)
            left = np.random.randint(0, 64 - PATCH_SIZE + 1)
            patch = img[top:top+PATCH_SIZE, left:left+PATCH_SIZE].copy()
            
            # 2. Simulate 4% thermal/voltage bit-flip noise
            noise_mask = np.random.rand(PATCH_SIZE, PATCH_SIZE) < 0.04
            patch[noise_mask] = 1.0 - patch[noise_mask]
            
            X.append(patch[..., np.newaxis])
            y.append(label_idx)

X = np.array(X)
y = np.array(y)

# Shuffle dataset
idx = np.random.permutation(len(X))
X, y = X[idx], y[idx]

# Lightweight CNN Architecture
model = models.Sequential([
    layers.Input(shape=(PATCH_SIZE, PATCH_SIZE, 1)),
    layers.Conv2D(16, (3, 3), activation='relu', padding='same'),
    layers.MaxPooling2D((2, 2)),
    layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
    layers.MaxPooling2D((2, 2)),
    layers.Flatten(),
    layers.Dense(64, activation='relu'),
    layers.Dropout(0.3),
    layers.Dense(len(CLASSES), activation='softmax')
])

model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

model.fit(X, y, epochs=15, batch_size=32, validation_split=0.2)
model.save("sram_puf_cnn.keras")
print("Model saved! Classes:", CLASSES)
