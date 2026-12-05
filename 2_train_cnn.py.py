"""Train and honestly evaluate the SRAM PUF CNN.

Changes from the original 2_train_cnn.py.py:
  1. Whole captures are held out for testing, so no patch of a test capture
     is ever seen in training (the old validation_split leaked patches).
  2. Training noise is 10% bit flips, closer to the ~8-10% measured between
     real power-ups. The test set is evaluated at several noise levels.
  3. A bias-only baseline (fraction of ones in the patch) is reported, so you
     can see how much of the accuracy comes from the simple 1s/0s imbalance
     between boards rather than from the CNN learning a spatial pattern.

Run:   python 2_train_cnn.py
       python 2_train_cnn.py --baseline-only    (no TensorFlow needed)
"""
import argparse
import json
import os
import random

import numpy as np
from PIL import Image

DATASET_DIR = 'dataset'
PATCH = 32
TRAIN_NOISE = 0.10
TEST_NOISES = [0.0, 0.04, 0.10, 0.20]
PATCHES_PER_CAPTURE = 40
HOLDOUT = 3            # captures per board kept for testing
SEED = 42

rng = np.random.default_rng(SEED)
random.seed(SEED)


def load_board(name):
    folder = os.path.join(DATASET_DIR, name)
    files = sorted(f for f in os.listdir(folder) if f.lower().endswith('.png'))
    return [(np.array(Image.open(os.path.join(folder, f))) > 127).astype(np.float32)
            for f in files]


def make_patches(images, noise, per_image):
    out = []
    for img in images:
        for _ in range(per_image):
            t = rng.integers(0, img.shape[0] - PATCH + 1)
            l = rng.integers(0, img.shape[1] - PATCH + 1)
            p = img[t:t + PATCH, l:l + PATCH].copy()
            flip = rng.random(p.shape) < noise
            p[flip] = 1.0 - p[flip]
            out.append(p[..., None])
    return np.array(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--baseline-only', action='store_true')
    ap.add_argument('--epochs', type=int, default=15)
    args = ap.parse_args()

    classes = sorted(d for d in os.listdir(DATASET_DIR)
                     if os.path.isdir(os.path.join(DATASET_DIR, d)))
    train_imgs, test_imgs = {}, {}
    for c in classes:
        imgs = load_board(c)
        idx = list(range(len(imgs)))
        random.shuffle(idx)
        test_imgs[c] = [imgs[i] for i in idx[:HOLDOUT]]
        train_imgs[c] = [imgs[i] for i in idx[HOLDOUT:]]
        print(f'{c}: {len(train_imgs[c])} captures for training, {len(test_imgs[c])} held out')

    def build(split, noise, per_image):
        X, y = [], []
        for label, c in enumerate(classes):
            p = make_patches(split[c], noise, per_image)
            X.append(p)
            y.extend([label] * len(p))
        return np.concatenate(X), np.array(y)

    X_train, y_train = build(train_imgs, TRAIN_NOISE, 80)
    order = rng.permutation(len(X_train))
    X_train, y_train = X_train[order], y_train[order]

    # Bias-only baseline: pick the class whose mean fraction of ones is closest.
    means = [X_train[y_train == k].mean() for k in range(len(classes))]
    results = {'classes': classes, 'train_noise': TRAIN_NOISE, 'baseline': {}, 'cnn': {}}
    print('\nBias-only baseline (fraction of ones in the patch):')
    for noise in TEST_NOISES:
        Xt, yt = build(test_imgs, noise, PATCHES_PER_CAPTURE)
        frac = Xt.reshape(len(Xt), -1).mean(1)
        pred = np.argmin(np.abs(frac[:, None] - np.array(means)[None, :]), axis=1)
        acc = float((pred == yt).mean())
        results['baseline'][str(noise)] = acc
        print(f'  noise {noise * 100:4.0f}%: accuracy {acc * 100:.2f}%')

    if args.baseline_only:
        return

    import tensorflow as tf
    from tensorflow.keras import layers, models

    model = models.Sequential([
        layers.Input(shape=(PATCH, PATCH, 1)),
        layers.Conv2D(16, 3, activation='relu', padding='same'),
        layers.MaxPooling2D(2),
        layers.Conv2D(32, 3, activation='relu', padding='same'),
        layers.MaxPooling2D(2),
        layers.Flatten(),
        layers.Dense(64, activation='relu'),
        layers.Dropout(0.3),
        layers.Dense(len(classes), activation='softmax'),
    ])
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])
    model.fit(X_train, y_train, epochs=args.epochs, batch_size=32, verbose=2)

    print('\nCNN on held-out captures:')
    for noise in TEST_NOISES:
        Xt, yt = build(test_imgs, noise, PATCHES_PER_CAPTURE)
        probs = model.predict(Xt, verbose=0)
        pred, conf = probs.argmax(1), probs.max(1)
        acc = float((pred == yt).mean())
        acc90 = float(((pred == yt) & (conf >= 0.90)).mean())
        results['cnn'][str(noise)] = {'accuracy': acc, 'accepted_at_90': acc90,
                                      'mean_confidence': float(conf.mean())}
        print(f'  noise {noise * 100:4.0f}%: accuracy {acc * 100:.2f}%, '
              f'accepted at 90% threshold {acc90 * 100:.2f}%, '
              f'mean confidence {conf.mean() * 100:.2f}%')

    model.save('sram_puf_cnn.keras')
    json.dump(classes, open('class_names.json', 'w'))
    json.dump(results, open('results.json', 'w'), indent=2)
    print('\nSaved sram_puf_cnn.keras, class_names.json and results.json')


if __name__ == '__main__':
    main()