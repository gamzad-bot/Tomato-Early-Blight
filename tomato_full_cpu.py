#!/usr/bin/env python
# coding: utf-8

# # Tomato early blight — Colab replication
# Paper: Appati et al., Scientific Reports 16:3482, DOI 10.1038/s41598-025-24101-9.
# Run top to bottom on a GPU. Fast protocol uses standard stride 2, staged training, 50 maximum epochs, L2 0.001 and a 10-epoch frozen baseline. These are documented deviations; exact scores and runtime are not guaranteed. All outputs/checkpoints persist on Drive. Validation is also used for model selection and ensemble weighting; it is not an independent test. Original data files must be present. Do not reuse failed v2 weights.

# ## 0 — Setup and configuration

# In[ ]:


# ============================================================
# CELL 0 — IMPORTS, CONFIGURATION AND GOOGLE DRIVE
# ============================================================

import os
import sys
import time
import json
import hashlib
import zipfile
import io
import shutil
import gc
import random
import subprocess

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches

from PIL import Image
from IPython.display import display

import tensorflow as tf
from tensorflow.keras import layers, Model, regularizers

from sklearn.model_selection import train_test_split
from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier
)
from sklearn.svm import SVC

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_curve,
    auc
)

from sklearn.manifold import TSNE
from sklearn.decomposition import PCA

import joblib


# ---------------- EXISTING DATA PATHS ----------------

DATA = Path(
    '/hdd3/seecs/hamza.seecs/Tomato_dataset/Tomato_dataset'
)

ARCHIVE = Path(
    '/hdd3/seecs/hamza.seecs/archive.zip'
)

ROOT = Path(
    '/hdd3/seecs/hamza.seecs/Tomato_Research'
)

# ---------------- MAIN CONFIGURATION ----------------

SEED = 42
SIZE = 224
BATCH = 32

WARM = 5
EPOCHS = 100

STRIDE1 = True

BASELINE_EPOCHS = 10

CONF_THRESH = 0.60

# ---------------- EXPERIMENT FLAGS ----------------

RUN_INDEPENDENT = True
RUN_SHAP = True
RUN_GRADCAM = True
RUN_TFLITE = True
RUN_DUPLICATE_CHECK = True

# Run these separately after the main model is finished.

RUN_ABLATIONS = True
RUN_EARLY_EXPERIMENTS = True

# Equal training budgets within the ablation study.
# Increase to 100 for a full-budget ablation study.

ABL_EPOCHS = 10
ABL_WARM = 3

EARLY_EXP_EPOCHS = 10

# ---------------- EXISTING CHECKPOINT PATHS ----------------
# DO NOT CHANGE THESE PATHS.

RUN_ID = 'full_replication_100epochs_cpu'

CK = ROOT / RUN_ID / 'checkpoints'
OUT = ROOT / RUN_ID / 'outputs'

FIG = OUT / 'figures'
TAB = OUT / 'tables'
CACHE = ROOT / RUN_ID / 'cache'

for p in [CK, OUT, FIG, TAB, CACHE]:
    p.mkdir(parents=True, exist_ok=True)

# ---------------- NO INTERNAL TIME LIMITS ----------------

START = time.monotonic()
DEADLINE = float('inf')

# ---------------- REPRODUCIBILITY ----------------

random.seed(SEED)
np.random.seed(SEED)

tf.keras.utils.set_random_seed(SEED)

GPUS = tf.config.list_physical_devices("GPU")
DEVICE = "GPU" if GPUS else "CPU"
tf.keras.mixed_precision.set_global_policy("mixed_float16" if GPUS else "float32")
print("Execution device:", DEVICE)

NAMES = ['early_blight', 'healthy']

rng = np.random.default_rng(SEED)

# ---------------- OUTPUT FUNCTIONS ----------------

def figsave(name):

    plt.tight_layout()

    plt.savefig(
        FIG / name,
        dpi=200,
        bbox_inches='tight'
    )

    pass  # HPC non-interactive plotting
    plt.close()

    print('Saved figure:', FIG / name)


def table(df, name):

    df.to_csv(
        TAB / name,
        index=False
    )

    display(df)

    print('Saved table:', TAB / name)


def atomic_json(path, obj):

    tmp = path.with_suffix('.tmp')

    tmp.write_text(json.dumps(obj))

    os.replace(tmp, path)


def atomic_npz(path, **arrays):

    tmp = path.with_suffix('.tmp.npz')

    np.savez(tmp, **arrays)

    os.replace(tmp, path)


print('TensorFlow:', tf.__version__)

print(
    'GPU:',
    tf.config.list_physical_devices('GPU')
)

print('Run ID:', RUN_ID)
print('Checkpoint directory:', CK)
print('CNN target epochs:', EPOCHS)
print('STRIDE1:', STRIDE1)
print('Internal training deadline: DISABLED')


# ## 1 — Dataset and stratified split

# In[ ]:


# ============================================================
# CELL 1 — DATA LOADING, PREPROCESSING AND TABLE 1
# ============================================================

EXT = {
    '.jpg', '.jpeg', '.png',
    '.bmp', '.tif', '.tiff'
}

EXCLUDED = [
    'potato', 'pepper', 'apple',
    'grape', 'corn', 'peach',
    'cherry', 'soybean', 'strawberry',
    'raspberry', 'blueberry'
]
def label(path):
    s = str(path).lower().replace(
        '-', '_'
    ).replace(' ', '_')
    parts = s.split('/')[:-1]
    for p in reversed(parts):
        if any(k in p for k in EXCLUDED):
            return None
        if 'early' in p and 'blight' in p:
            return 0
        if 'healthy' in p and not any(
            k in p for k in EXCLUDED
        ):
            return 1
    return None
def select(paths, cap, strict=True):
    r = np.random.default_rng(SEED)
    selected = []
    for c in [0, 1]:
        pool = sorted(
            str(p)
            for p in paths
            if Path(p).suffix.lower() in EXT
            and label(p) == c
        )
        print(NAMES[c], len(pool), 'available')
        if strict and len(pool) < cap:

            raise ValueError(
                f'{NAMES[c]} has fewer than {cap} images'
            )

        selected.extend(
            (str(p), c)
            for p in r.choice(
                pool,
                min(cap, len(pool)),
                replace=False
            )
        )

    return selected


def decode(source):

    with Image.open(source) as im:

        im = im.convert('RGB')

        w, h = im.size
        s = min(w, h)

        l = (w - s) // 2
        t = (h - s) // 2

        return np.array(
            im.crop(
                (l, t, l+s, t+s)
            ).resize(
                (SIZE, SIZE),
                Image.Resampling.BILINEAR
            ),
            dtype=np.uint8
        )


assert DATA.exists(), DATA

items = select(
    [
        str(p.relative_to(DATA))
        for p in DATA.rglob('*')
        if p.is_file()
    ],
    991
)

# Preserve the original dataset manifest.

manifest = hashlib.sha256(
    json.dumps(items).encode()
).hexdigest()[:16]

cache = CACHE / f'main_{manifest}.npz'

CK = (
    ROOT / RUN_ID / 'checkpoints'
    / (manifest + f'_warm{WARM}_batch{BATCH}')
)

CK.mkdir(parents=True, exist_ok=True)

print('Dataset manifest:', manifest)
print('Checkpoint path:', CK)

# ---------------- LOAD CACHED DATA ----------------

if cache.exists():

    print('Loading existing dataset cache...')

    with np.load(cache) as d:
        X, y = d['X'], d['y']

else:

    print('Building dataset cache...')

    X = np.stack([
        decode(DATA / p)
        for p, c in items
    ])

    y = np.array([
        c for p, c in items
    ])

    atomic_npz(cache, X=X, y=y)

assert X.shape == (1982, 224, 224, 3)

assert np.array_equal(
    np.bincount(y),
    [991, 991]
)

# ---------------- DATA SPLIT ----------------

split_hashes = np.array([
    hashlib.sha256(a.tobytes()).hexdigest()
    for a in X
])

for split_seed in range(SEED, SEED + 1000):
    tr, va = train_test_split(
        np.arange(len(y)),
        test_size=.2,
        stratify=y,
        random_state=split_seed
    )

    if not (
        set(split_hashes[tr])
        & set(split_hashes[va])
    ):
        break
else:
    raise RuntimeError(
        "Unable to create duplicate-free split"
    )

print("Duplicate-free split seed:", split_seed)

Xtr, ytr = X[tr], y[tr]
Xva, yva = X[va], y[va]

# Preserve the existing 30-image subset.

rng = np.random.default_rng(SEED)

sub = np.concatenate([
    rng.choice(
        np.flatnonzero(yva == c),
        15,
        replace=False
    )
    for c in [0, 1]
])

rng.shuffle(sub)

print('Dataset:', X.shape)
print('Train:', len(tr), np.bincount(ytr))
print('Validation:', len(va), np.bincount(yva))
print('Validation subset:', len(sub))

# ---------------- EXACT DUPLICATE CHECK ----------------

hashes = np.array([
    hashlib.sha256(a.tobytes()).hexdigest()
    for a in X
])

overlap = set(hashes[tr]) & set(hashes[va])

print(
    'Exact cross-split duplicate hashes:',
    len(overlap)
)

if overlap:
    print(
        'WARNING: potential validation leakage.'
    )

# ---------------- DATASET MANIFEST ----------------

pd.DataFrame({
    'path': [p for p, c in items],
    'label': y,
    'sha256_pixels': hashes,
    'split': np.where(
        np.isin(np.arange(len(y)), tr),
        'train',
        'validation'
    )
}).to_csv(
    TAB / 'dataset_manifest.csv',
    index=False
)

# ---------------- PERCEPTUAL NEAR-DUPLICATE CHECK ----------------
# dHash is a screening method, not proof of independence.

def dhash(image):

    gray = Image.fromarray(image).convert('L')

    gray = np.asarray(
        gray.resize(
            (9, 8),
            Image.Resampling.BILINEAR
        )
    )

    bits = gray[:, 1:] > gray[:, :-1]

    value = 0

    for bit in bits.ravel():
        value = (value << 1) | int(bit)

    return value


near_rows = []

if RUN_DUPLICATE_CHECK:

    dh = [dhash(a) for a in X]

    train_dh = [dh[i] for i in tr]

    for i in va:

        distances = [
            bin(dh[i] ^ h).count("1")
            for h in train_dh
        ]

        j = int(np.argmin(distances))

        if distances[j] <= 4:

            k = int(tr[j])

            near_rows.append({
                'validation_image': items[i][0],
                'training_image': items[k][0],
                'validation_label': int(y[i]),
                'training_label': int(y[k]),
                'hamming_distance': distances[j],
                'exact_pixel_match': hashes[i] == hashes[k]
            })

    near_df = pd.DataFrame(
        near_rows,
        columns=[
            'validation_image',
            'training_image',
            'validation_label',
            'training_label',
            'hamming_distance',
            'exact_pixel_match'
        ]
    )

    table(
        near_df,
        'near_duplicate_candidates.csv'
    )

    print(
        'Potential near-duplicate candidates:',
        len(near_df)
    )

# Do not remove images now because that would change
# the training dataset and invalidate old checkpoints.

# ---------------- VERIFY EXISTING CHECKPOINTS ----------------

for tag in ['warm', 'fine']:

    hp = CK / tag / 'history.json'

    cp = tf.train.latest_checkpoint(
        str(CK / tag / 'state')
    )

    if hp.exists():

        print(
            tag,
            'logged epochs:',
            len(json.loads(hp.read_text()))
        )

        print('Saved checkpoint:', cp)

# ---------------- FIGURE 1 ----------------

fig, axs = plt.subplots(
    2, 4,
    figsize=(12, 6)
)

for c in [0, 1]:

    selected_ids = rng.choice(
        np.flatnonzero(y == c),
        4,
        replace=False
    )

    for ax, i in zip(
        axs[c],
        selected_ids
    ):

        ax.imshow(X[i])
        ax.axis('off')

    axs[c, 0].set_title(
        'Early Blight' if c == 0 else 'Healthy'
    )

figsave('fig01_samples.png')

# ---------------- TABLE 1 ----------------

preprocessing = pd.DataFrame([

    ('Resizing', '224 x 224, bilinear interpolation'),

    ('Center cropping', 'Applied before resizing'),

    ('RGB conversion', 'Three colour channels'),

    ('Pixel normalization',
     '[0,1] during augmentation and model input'),

    ('Warm-up rotation', '+/-28.8 degrees'),

    ('Fine-tuning rotation', '+/-90 degrees'),

    ('Warm-up translation', '+/-10%'),

    ('Fine-tuning translation', '+/-40%'),

    ('Flipping', 'Horizontal and vertical'),

    ('Warm-up brightness', '80-120%'),

    ('Fine-tuning brightness', '20-120%'),

    ('Warm-up zoom', '+/-10% zoom factor'),

    ('Fine-tuning zoom', '+/-40% zoom factor'),

    ('Shear', '+/-0.4 degrees in fine-tuning'),

    ('Contrast', '80-120% in fine-tuning'),

    ('Random cropping', 'Random crop 80-100%, resized to 224 x 224'),

    ('Validation augmentation', 'None'),

    ('Training split', '80% stratified'),

    ('Validation split', '20% stratified'),

], columns=[
    'Preprocessing step',
    'Actual replication configuration'
])

table(
    preprocessing,
    'table01_preprocessing.csv'
)


# ## 2 — Architecture, augmentation and checkpoint helpers

# In[ ]:


# ============================================================
# CELL 2 — MODEL ARCHITECTURE AND RESUMABLE TRAINING
# ============================================================

def dataset(
    x, y,
    training=False,
    strong=False,
    batch_size=BATCH
):

    ds = tf.data.Dataset.from_tensor_slices(
        (x, y.astype('float32').reshape(-1, 1))
    )

    if training:

        ds = ds.shuffle(
            len(y),
            seed=SEED,
            reshuffle_each_iteration=True
        )

    ds = ds.batch(
        batch_size if training else 64
    )

    if training:

        shift = .4 if strong else .1
        rot = .25 if strong else .08

        aug = tf.keras.Sequential([

            layers.RandomFlip(
                'horizontal_and_vertical',
                dtype='float32'
            ),

            layers.RandomRotation(
                rot,
                fill_mode='nearest',
                dtype='float32'
            ),

            layers.RandomTranslation(
                shift,
                shift,
                fill_mode='nearest',
                dtype='float32'
            ),

            layers.RandomZoom(
                shift,
                fill_mode='nearest',
                dtype='float32'
            )
        ])

        def transform(a, b):

            a = aug(
                tf.cast(a, tf.float32) / 255.,
                training=True
            )

            z = tf.shape(a)[0]

            if strong:
                scale = tf.random.uniform([z], .8, 1.)
                top = tf.random.uniform([z]) * (1-scale)
                left = tf.random.uniform([z]) * (1-scale)

                boxes = tf.stack([
                    top, left,
                    top + scale,
                    left + scale
                ], axis=1)

                a = tf.image.crop_and_resize(
                    a, boxes, tf.range(z),
                    [SIZE, SIZE]
                )

            if strong:

                k = tf.tan(
                    tf.random.uniform([z], -.4, .4)
                    * np.pi / 180.
                )

                zero = tf.zeros_like(k)
                one = tf.ones_like(k)

                mat = tf.stack([
                    one, k, -k*112,
                    zero, one, zero,
                    zero, zero
                ], axis=1)

                a = tf.raw_ops.ImageProjectiveTransformV3(
                    images=a,
                    transforms=mat,
                    output_shape=[SIZE, SIZE],
                    fill_value=0.,
                    interpolation='BILINEAR',
                    fill_mode='NEAREST'
                )

            a = a * tf.random.uniform(
                [z, 1, 1, 1],
                .2 if strong else .8,
                1.2
            )

            if strong:

                mu = tf.reduce_mean(
                    a,
                    axis=[1, 2],
                    keepdims=True
                )

                a = (
                    (a-mu)
                    * tf.random.uniform(
                        [z, 1, 1, 1],
                        .8, 1.2
                    )
                    + mu
                )

            return (
                tf.clip_by_value(a, 0., 1.) * 255.,
                b
            )

        ds = ds.map(
            transform,
            num_parallel_calls=tf.data.AUTOTUNE
        )

    return ds.prefetch(tf.data.AUTOTUNE)


# ---------------- MODEL ----------------

def make_model(
    custom=True,
    alpha=1.,
    pretrained=True,
    block1=True,
    block2=True,
    dense=True,
    stride1=STRIDE1,
    softmax=False
):

    base = tf.keras.applications.MobileNetV2(
        input_shape=(SIZE, SIZE, 3),
        include_top=False,
        weights='imagenet' if pretrained else None,
        alpha=alpha
    )

    if custom and stride1:

        def clone(layer):

            cfg = layer.get_config()

            if layer.name == 'Conv1':
                cfg['strides'] = (1, 1)

            return layer.__class__.from_config(cfg)

        new = tf.keras.models.clone_model(
            base,
            clone_function=clone
        )

        new.set_weights(base.get_weights())

        base = new

    base.trainable = not pretrained

    inp = layers.Input(
        (SIZE, SIZE, 3),
        dtype='float32'
    )

    x = layers.Rescaling(
        1/255.,
        offset=0,
        dtype='float32'
    )(inp)

    x = (
        base(x, training=False)
        if pretrained
        else base(x)
    )

    x = layers.Activation(
        'linear',
        name='base_map'
    )(x)

    reg = regularizers.l2(.001)

    if custom:

        for enabled, n, k, act in [
            (block1, 32, 3, 'relu'),
            (block2, 64, 5, 'swish')
        ]:

            if enabled:

                x = layers.Conv2D(
                    n,
                    k,
                    padding='same',
                    kernel_regularizer=reg,
                    kernel_initializer='he_normal',
                    name=f'custom_conv{n}'
                )(x)

                x = layers.BatchNormalization()(x)
                x = layers.Activation(act)(x)

                x = layers.MaxPooling2D(
                    2,
                    padding='same'
                )(x)

                x = layers.Dropout(.5)(x)

    x = layers.GlobalAveragePooling2D(
        name='gap'
    )(x)

    if custom and dense:

        x = layers.Dense(
            128,
            activation='relu',
            kernel_regularizer=reg,
            kernel_initializer='he_normal',
            name='embedding'
        )(x)

    # Main model retains its existing sigmoid head.
    # Softmax is used only for the optional ablation.

    if softmax:

        x = layers.Dense(
            2,
            activation='softmax',
            dtype='float32',
            name='softmax_head'
        )(x)

        out = layers.Dense(
            1,
            use_bias=False,
            trainable=False,
            kernel_initializer=tf.keras.initializers.Constant(
                [[0.], [1.]]
            ),
            dtype='float32',
            name='out'
        )(x)

    else:

        out = layers.Dense(
            1,
            activation='sigmoid',
            dtype='float32',
            name='out'
        )(x)

    return Model(inp, out), base


def compile_model(m, lr):

    m.compile(

        optimizer=tf.keras.optimizers.Adam(lr),

        loss='binary_crossentropy',

        metrics=[
            'accuracy',
            tf.keras.metrics.Precision(
                name='precision'
            ),
            tf.keras.metrics.Recall(
                name='recall'
            )
        ]
    )


# ---------------- CHECKPOINT CALLBACK ----------------

class SaveEpoch(tf.keras.callbacks.Callback):

    def __init__(
        self,
        folder,
        manager,
        epoch,
        best,
        history
    ):

        super().__init__()

        self.folder = folder
        self.manager = manager
        self.epoch = epoch
        self.best = best
        self.history = history

    def on_epoch_end(self, epoch, logs=None):

        logs = {
            k: float(v)
            for k, v in (logs or {}).items()
        }

        logs['epoch'] = epoch + 1

        logs['lr'] = float(
            tf.keras.backend.get_value(
                self.model.optimizer.learning_rate
            )
        )

        self.history = [
            r for r in self.history
            if r['epoch'] != epoch + 1
        ] + [logs]

        # Preserve the existing best-model criterion.

        if logs['val_accuracy'] > float(
            self.best.numpy()
        ):

            self.best.assign(
                logs['val_accuracy']
            )

            self.model.save_weights(
                self.folder / 'best.weights.h5'
            )

        self.epoch.assign(epoch + 1)

        atomic_json(
            self.folder / 'history.json',
            self.history
        )

        self.manager.save(
            checkpoint_number=epoch + 1
        )

        # NO TIME-BASED STOPPING.


# ---------------- TRAIN OR RESUME ----------------

def phase(
    m,
    tag,
    epochs,
    lr,
    strong=False,
    augment=True,
    train_data=None,
    val_data=None
):

    folder = CK / tag
    folder.mkdir(parents=True, exist_ok=True)

    compile_model(m, lr)

    ep = tf.Variable(
        0,
        dtype=tf.int64
    )

    best = tf.Variable(
        -1.,
        dtype=tf.float32
    )

    checkpoint = tf.train.Checkpoint(
        model=m,
        optimizer=m.optimizer,
        epoch=ep,
        best=best
    )

    manager = tf.train.CheckpointManager(
        checkpoint,
        str(folder / 'state'),
        max_to_keep=2
    )

    hp = folder / 'history.json'

    if manager.latest_checkpoint:

        status = checkpoint.restore(
            manager.latest_checkpoint
        )

        status.assert_existing_objects_matched()
        status.expect_partial()

        print(
            f'[{tag}] Restored:',
            manager.latest_checkpoint
        )

    elif hp.exists() and json.loads(hp.read_text()):

        raise RuntimeError(
            f'[{tag}] History exists but checkpoint '
            'is missing. Do not restart automatically.'
        )

    start = int(ep.numpy())

    history = (
        json.loads(hp.read_text())
        if hp.exists()
        else []
    )

    history = [
        r for r in history
        if r['epoch'] <= start
    ]

    if start and len(history) != start:

        raise RuntimeError(
            f'[{tag}] Checkpoint/history mismatch.'
        )

    if start > epochs:

        raise RuntimeError(
            f'[{tag}] Saved epoch exceeds target.'
        )

    cb = SaveEpoch(
        folder,
        manager,
        ep,
        best,
        history
    )

    xa, ya = (
        train_data
        if train_data is not None
        else (Xtr, ytr)
    )

    xv, yv = (
        val_data
        if val_data is not None
        else (Xva, yva)
    )

    print(
        f'[{tag}] Completed epochs:',
        start,
        '/',
        epochs
    )

    if start < epochs:

        print(
            f'[{tag}] Continuing from epoch '
            f'{start+1}/{epochs}'
        )

        m.fit(

            dataset(
                xa, ya,
                augment,
                strong
            ),

            validation_data=dataset(
                xv, yv
            ),

            initial_epoch=start,

            epochs=epochs,

            callbacks=[

                tf.keras.callbacks.LearningRateScheduler(
                    lambda e: float(
                        max(
                            lr * np.exp(
                                -.1 * max(0, e-4)
                            ),
                            1e-6
                        )
                    )
                ),

                cb
            ],

            verbose=2
        )

    else:

        print(
            f'[{tag}] Already completed.'
        )

    bp = folder / 'best.weights.h5'

    if bp.exists():

        m.load_weights(bp)

    elif int(ep.numpy()) > 0:

        raise RuntimeError(
            f'[{tag}] Best weights missing.'
        )

    return cb.history, int(ep.numpy())


# ---------------- HELPERS ----------------

def probs(m, x):

    return m.predict(
        x,
        batch_size=64,
        verbose=0
    ).ravel()


def extractor(m, which='base'):

    x = (
        m.get_layer('base_map').output
        if which == 'base'
        else m.get_layer('gap').output
    )

    if which == 'base':

        x = layers.GlobalAveragePooling2D(
            dtype='float32'
        )(x)

    return Model(m.input, x)


def enable_finetuning(base):

    base.trainable = True

    for l in base.layers:
        l.trainable = False

    for l in base.layers[-30:]:

        if not isinstance(
            l,
            layers.BatchNormalization
        ):

            l.trainable = True


print('Model and checkpoint functions ready.')


# ## 3 — Train modified MobileNet, resume automatically

# In[ ]:


# ============================================================
# CELL 3 — MAIN CNN TRAINING AND FIGURES 2–4
# ============================================================

model, base = make_model()

print('Parameters:', model.count_params())

print(
    'Actual first convolution stride:',
    base.get_layer('Conv1').strides
)

assert base.get_layer('Conv1').strides == (1, 1)

# ---------------- WARM-UP ----------------

h1, e1 = phase(
    model,
    'warm',
    WARM,
    .001
)

assert e1 == WARM

# ---------------- FINE-TUNING ----------------

enable_finetuning(base)

h2, e2 = phase(
    model,
    'fine',
    EPOCHS-WARM,
    1e-4,
    strong=True
)

# ---------------- SELECT BEST PHASE ----------------

if not h2 or (

    max(r['val_accuracy'] for r in h1)
    >=
    max(r['val_accuracy'] for r in h2)

):

    model, base = make_model()
    model.load_weights(
        CK / 'warm' / 'best.weights.h5'
    )

model.save_weights(
    CK / 'selected.weights.h5'
)

# ---------------- TRAINING HISTORY ----------------

hist = pd.DataFrame(

    h1 + [
        dict(
            r,
            epoch=r['epoch']+WARM
        )
        for r in h2
    ]
)

hist['phase'] = (
    ['warm'] * len(h1)
    + ['fine'] * len(h2)
)

hist = hist.sort_values(
    'epoch'
).reset_index(drop=True)

for prefix in ['', 'val_']:

    p = hist[prefix+'precision']
    r = hist[prefix+'recall']

    hist[prefix+'f1'] = (
        2*p*r / (p+r+1e-9)
    )

table(
    hist.head(10),
    'table02_first10.csv'
)

hist.to_csv(
    TAB / 'training_all.csv',
    index=False
)

# ---------------- FIGURE 2: PIPELINE ----------------

fig, ax = plt.subplots(figsize=(10, 10))

ax.set_xlim(0, 10)
ax.set_ylim(0, 12)
ax.axis('off')

stages = [

    (
        'Data Preparation',
        'PlantVillage: 1,982 images\n'
        '224 x 224 | 80/20 split',
        '#DDEBF7'
    ),

    (
        'Training Augmentation',
        'Rotation, translation, flipping,\n'
        'zoom, shear, brightness and contrast',
        '#DDEBF7'
    ),
    (
        'Modified MobileNetV2',
        'ImageNet weights | Stride 1\n'
        '5 warm-up + 95 fine-tuning epochs',
        '#FCE4D6'
    ),
    (
        'Custom Feature Extraction',
        '3x3 Conv-32 | 5x5 Conv-64\n'
        'GAP | Dense-128 | Sigmoid CNN',
        '#E2F0D9'
    ),
    (
        'Hybrid Classification',
        '1,280-D base features\n'
        'RF | SVM | GB | F1-weighted ensemble',
        '#FFF2CC'
    ),
    (
        'Evaluation',
        '397-image validation | 30-image subset\n'
        'Independent evaluation | SHAP | Grad-CAM',
        '#E4DFEC'
    )
]
for i, (title, desc, colour) in enumerate(stages):
    y0 = 10.3-i*1.85
    rect = patches.FancyBboxPatch(
        (1, y0),
        8,
        1.35,
        boxstyle='round,pad=.08',
        facecolor=colour,
        edgecolor='black'
    )
    ax.add_patch(rect)
    ax.text(
        5, y0+1.0,
        title,
        ha='center',
        fontsize=12,
        fontweight='bold'
    )
    ax.text(
        5, y0+.43,
        desc,
        ha='center',
        va='center',
        fontsize=10
    )
    if i < len(stages)-1:
        ax.annotate(
            '',
            xy=(5, y0-.47),
            xytext=(5, y0),
            arrowprops=dict(
                arrowstyle='->',
                lw=1.5
            )
        )
ax.set_title(
    'Modified MobileNetV2 Replication Pipeline',
    fontsize=15
)
figsave('fig02_pipeline.png')
# ---------------- FIGURES 3 AND 4 ----------------
for metric, number, title in [
    ('loss', 3, 'Model Loss'),
    ('accuracy', 4, 'Model Accuracy')
]:
    plt.figure(figsize=(8, 6))
    plt.plot(
        hist.epoch,
        hist[metric],
        label=f'Training {metric.title()}'
    )
    plt.plot(
        hist.epoch,
        hist['val_'+metric],
        label=f'Validation {metric.title()}'
    )
    plt.title(title, fontsize=14)
    plt.xlabel('Epoch')
    plt.ylabel(metric.title())
    plt.xlim(0, EPOCHS)
    plt.legend()
    figsave(
        f'fig0{number}_{metric}.png'
    )
# ---------------- CNN EVALUATION ----------------
cnn = probs(model, Xva)
cnn_pred = (
    cnn >= .5
).astype(int)
print(
    'CNN prediction counts:',
    np.bincount(cnn_pred, minlength=2)
)
print(
    'Selected CNN validation accuracy:',
    accuracy_score(yva, cnn_pred)
)
print(
    'Best logged validation accuracy:',
    hist.val_accuracy.max()
)
print(
    'TOTAL EPOCHS COMPLETED:',
    e1+e2,
    '/',
    EPOCHS
)
assert e1+e2 == EPOCHS, (
    'Training incomplete. Resume Cell 3.'
)
print('Main CNN completed successfully.')


# ## 4 — Extract features and train RF, SVM, Gradient Boosting

# In[ ]:


# ============================================================
# CELL 4 — FEATURE EXTRACTION AND CLASSIFIERS
# ============================================================
assert e1+e2 == EPOCHS
# Cache against the actual numeric model weights.
hasher = hashlib.sha256()
for w in model.get_weights():
    hasher.update(
        np.ascontiguousarray(w).tobytes()
    )
weight_hash = hasher.hexdigest()[:16]
key = manifest + '_' + weight_hash
feature_model = extractor(model, 'base')
custom_model = extractor(model, 'custom')
# ---------------- FEATURE CACHE ----------------
fp = CACHE / f'features_{key}.npz'
if fp.exists():
    print('Restoring cached features...')
    with np.load(fp) as d:
        Ftr, Fva = d['train'], d['val']
else:
    print('Extracting training features...')
    Ftr = feature_model.predict(
        Xtr,
        batch_size=64,
        verbose=1
    ).astype('float32')
    print('Extracting validation features...')
    Fva = feature_model.predict(
        Xva,
        batch_size=64,
        verbose=1
    ).astype('float32')
    atomic_npz(
        fp,
        train=Ftr,
        val=Fva
    )
assert np.isfinite(Ftr).all()
assert np.isfinite(Fva).all()
assert Ftr.std(axis=0).mean() > 1e-7
print('Training features:', Ftr.shape)
print('Validation features:', Fva.shape)
print(
    'Mean feature standard deviation:',
    Ftr.std(axis=0).mean()
)
# ---------------- CLASSIFIER FACTORY ----------------
def make_classifiers():
    return {
        'RF': RandomForestClassifier(
            n_estimators=100,
            criterion='gini',
            max_depth=None,
            min_samples_split=2,
            min_samples_leaf=1,
            bootstrap=True,
            n_jobs=2,
            random_state=SEED
        ),
        'SVM': SVC(
            C=1.,
            gamma='scale',
            kernel='rbf',
            probability=True,
            random_state=SEED
        ),

        'GB': GradientBoostingClassifier(
            n_estimators=100,
            learning_rate=.1,
            subsample=1.,
            random_state=SEED
        )
    }


# ---------------- TRAIN OR RESTORE ----------------

cp = CK / f'classifiers_{key}.joblib'

if cp.exists():

    clfs, W = joblib.load(cp)

    print('Classifiers restored.')

else:

    clfs = make_classifiers()

    for name, c in clfs.items():

        p = CK / f'{name}_{key}.joblib'

        if p.exists():

            clfs[name] = joblib.load(p)

            print(name, 'restored.')

        else:

            print('Training', name)

            t0 = time.monotonic()

            c.fit(Ftr, ytr)

            joblib.dump(c, p)

            print(
                name,
                'training seconds:',
                round(time.monotonic()-t0, 1)
            )

    scores = np.array([

        f1_score(
            yva,
            c.predict(Fva),
            pos_label=0,
            zero_division=0
        )

        for c in clfs.values()
    ])

    W = (
        scores/scores.sum()
        if scores.sum() > 0
        else np.ones(3)/3
    )

    joblib.dump(
        (clfs, W),
        cp
    )

print(
    'Ensemble weights:',
    dict(zip(clfs, W))
)

# ---------------- ENSEMBLE ----------------

def ensemble(F):

    return sum(
        w*c.predict_proba(F)
        for w, c in zip(
            W,
            clfs.values()
        )
    )


def predictions(F, p):

    return {

        **{
            k: c.predict(F)
            for k, c in clfs.items()
        },

        'Ensemble': ensemble(F).argmax(1),

        'CNN': (p >= .5).astype(int)
    }


def metrics(y, p):

    return dict(

        Accuracy=100*accuracy_score(y, p),

        Precision=100*precision_score(
            y, p,
            pos_label=0,
            zero_division=0
        ),

        Recall=100*recall_score(
            y, p,
            pos_label=0,
            zero_division=0
        ),

        F1=100*f1_score(
            y, p,
            pos_label=0,
            zero_division=0
        ),

        Macro_F1=100*f1_score(
            y, p,
            average='macro',
            zero_division=0
        )
    )


pred = predictions(Fva, cnn)

rows = []

for name, p in pred.items():

    for scope, idx in [

        ('validation', np.arange(len(yva))),

        ('30-image subset', sub)

    ]:

        rows.append(dict(
            Model=name,
            Scope=scope,
            N=len(idx),
            **metrics(yva[idx], p[idx])
        ))

    print('\nClassification report:', name)

    print(
        classification_report(
            yva,
            p,
            labels=[0, 1],
            target_names=NAMES,
            zero_division=0,
            digits=4
        )
    )

results = pd.DataFrame(rows).round(2)

table(
    results,
    'table08_09_metrics.csv'
)

# ---------------- TABLE 8: RANDOM FOREST ----------------

rf = metrics(
    yva[sub],
    pred['RF'][sub]
)

paper_rf = {
    'Accuracy': 97.,
    'Precision': 100.,
    'Recall': 93.,
    'F1': 97.
}

table8 = pd.DataFrame([

    dict(
        Metric=k,
        Paper=paper_rf[k],
        Replication=rf[k],
        Difference_pp=rf[k]-paper_rf[k]
    )

    for k in paper_rf

]).round(2)

table(
    table8,
    'table08_random_forest.csv'
)

# ---------------- TABLE 9: SVM AND GB ----------------

table9 = []

for name in ['SVM', 'GB']:

    m = metrics(
        yva[sub],
        pred[name][sub]
    )

    for k in [
        'Accuracy',
        'Precision',
        'Recall',
        'F1'
    ]:

        table9.append(dict(
            Model=name,
            Metric=k,
            Paper=100.,
            Replication=m[k],
            Difference_pp=m[k]-100.
        ))

table(
    pd.DataFrame(table9).round(2),
    'table09_svm_gradient_boosting.csv'
)

# ---------------- ENSEMBLE CONTRIBUTION ----------------

table(
    pd.DataFrame({

        'Classifier': list(clfs.keys()),

        'F1_weight': W

    }),

    'ensemble_weights.csv'
)

cnn_f1 = metrics(
    yva,
    pred['CNN']
)['F1']

ensemble_f1 = metrics(
    yva,
    pred['Ensemble']
)['F1']

print(
    'Ensemble F1 contribution:',
    round(ensemble_f1-cnn_f1, 3),
    'percentage points'
)

# ---------------- SAVE IMAGE-LEVEL PREDICTIONS ----------------

prediction_df = pd.DataFrame({

    'Image': [items[i][0] for i in va],

    'True_label': yva,

    'CNN_probability_healthy': cnn,

    **{
        f'{k}_prediction': p
        for k, p in pred.items()
    }

})

prediction_df.to_csv(
    TAB / 'validation_predictions.csv',
    index=False
)


# ## 5 — Classification examples and confusion matrices

# In[ ]:


# ============================================================
# CELL 5 — CLASSIFICATION EXAMPLES AND CONFUSION MATRICES
# ============================================================

P = {
    k: c.predict_proba(Fva)
    for k, c in clfs.items()
}

# ---------------- FIGURE 5: MISCLASSIFIED IMAGE ----------------

wrong_all_sub = [

    i for i in sub

    if all(
        pred[k][i] != yva[i]
        for k in clfs
    )
]

wrong_any_sub = [

    i for i in sub

    if any(
        pred[k][i] != yva[i]
        for k in clfs
    )
]

wrong_all_full = [

    i for i in range(len(yva))

    if all(
        pred[k][i] != yva[i]
        for k in clfs
    )
]

wrong_any_full = [

    i for i in range(len(yva))

    if any(
        pred[k][i] != yva[i]
        for k in clfs
    )
]

if wrong_all_sub:

    i5 = wrong_all_sub[0]
    source5 = '30-image subset; all classifiers wrong'

elif wrong_any_sub:

    i5 = wrong_any_sub[0]
    source5 = '30-image subset; at least one classifier wrong'

elif wrong_all_full:

    i5 = wrong_all_full[0]
    source5 = 'Full validation; all classifiers wrong'

elif wrong_any_full:

    i5 = wrong_any_full[0]
    source5 = 'Full validation; at least one classifier wrong'

else:

    i5 = None
    source5 = 'No misclassification found'


def show_example(i, filename, source):

    print('Example source:', source)
    print('True label:', NAMES[yva[i]])

    rows = []

    for k in clfs:

        predicted_class = int(pred[k][i])

        confidence = float(
            P[k][i, predicted_class]
        )

        rows.append({

            'Model': k,

            'True_label': NAMES[yva[i]],

            'Predicted_label': NAMES[predicted_class],

            'Confidence': confidence,

            'Probability_argmax': NAMES[P[k][i].argmax()],

            'Below_threshold': confidence < CONF_THRESH,

            'Source': source

        })

    display(pd.DataFrame(rows))

    pd.DataFrame(rows).to_csv(
        TAB / filename.replace('.png', '.csv'),
        index=False
    )

    plt.figure(figsize=(5, 5))

    plt.imshow(Xva[i])

    plt.title(
        'True: '+NAMES[yva[i]]
    )

    figsave(filename)


if i5 is not None:

    show_example(
        i5,
        'fig05_misclassified.png',
        source5
    )

else:

    print(
        'Figure 5 omitted: no genuine '
        'misclassified image exists.'
    )

    stale = FIG / 'fig05_misclassified.png'

    if stale.exists():
        stale.unlink()

# ---------------- FIGURE 6: HEALTHY IMAGE ----------------

right_healthy = [

    i for i in sub

    if yva[i] == 1

    and all(
        pred[k][i] == 1
        for k in clfs
    )
]

if not right_healthy:

    right_healthy = [

        i for i in range(len(yva))

        if yva[i] == 1

        and all(
            pred[k][i] == 1
            for k in clfs
        )
    ]

if right_healthy:

    show_example(
        right_healthy[0],
        'fig06_correct_healthy.png',
        'Validation dataset'
    )

# ---------------- CONFUSION MATRIX ----------------

def plot_cm(ax, yt, yp, title):

    cm = confusion_matrix(
        yt, yp,
        labels=[0, 1]
    )

    ConfusionMatrixDisplay(
        cm,
        display_labels=NAMES
    ).plot(
        ax=ax,
        colorbar=False,
        cmap='Blues'
    )

    ax.set_title(title)

    return cm

# ---------------- FIGURE 7 ----------------

fig, axs = plt.subplots(
    1, 2,
    figsize=(12, 5)
)

plot_cm(
    axs[0],
    yva[sub],
    pred['RF'][sub],
    'Confusion Matrix for Classifier 0'
)

plot_cm(
    axs[1],
    yva[sub],
    pred['SVM'][sub],
    'Confusion Matrix for Classifier 1'
)

figsave('fig07_RF_SVM.png')

# ---------------- FIGURE 8 ----------------

fig, ax = plt.subplots(
    figsize=(6, 5)
)

plot_cm(
    ax,
    yva[sub],
    pred['GB'][sub],
    'Confusion Matrix for Classifier 2'
)

figsave('fig08_GB.png')

# ---------------- ALL CLASSIFIERS ----------------

for scope, ids in [

    ('subset30', sub),

    ('validation', np.arange(len(yva)))

]:

    fig, axs = plt.subplots(
        2, 3,
        figsize=(14, 9)
    )

    counts = []

    for ax, (name, p) in zip(
        axs.ravel(),
        pred.items()
    ):

        cm = plot_cm(
            ax,
            yva[ids],
            p[ids],
            name
        )

        for c in [0, 1]:

            counts.append(dict(
                Model=name,
                Class=NAMES[c],
                TP=int(cm[c, c]),
                FP=int(cm[1-c, c]),
                TN=int(cm[1-c, 1-c]),
                FN=int(cm[c, 1-c])
            ))

    axs.ravel()[-1].axis('off')

    figsave(
        f'confusion_matrices_{scope}.png'
    )

    table(
        pd.DataFrame(counts),
        f'counts_{scope}.csv'
    )

# ---------------- PER-CLASS COUNTS ----------------

def per_class_counts(yt, yp):

    cm = confusion_matrix(
        yt, yp,
        labels=[0, 1]
    )

    return pd.DataFrame({

        'Metric': [
            'True positives',
            'False positives',
            'True negatives',
            'False negatives'
        ],

        'Early blight': [
            cm[0, 0],
            cm[1, 0],
            cm[1, 1],
            cm[0, 1]
        ],

        'Healthy': [
            cm[1, 1],
            cm[0, 1],
            cm[0, 0],
            cm[1, 0]
        ]

    })


for name in ['RF', 'SVM', 'GB']:

    table(

        per_class_counts(
            yva[sub],
            pred[name][sub]
        ),

        f'experiment3_{name}_counts.csv'
    )

# ---------------- CONFIDENCE THRESHOLD ----------------

threshold_rows = []

for k, p in P.items():

    confidence = p.max(axis=1)

    low = confidence < CONF_THRESH

    raw = p.argmax(axis=1)

    flipped = np.where(
        low,
        1-raw,
        raw
    )

    threshold_rows.append(dict(

        Model=k,

        Below_threshold=int(low.sum()),

        Original_predict_accuracy=100*accuracy_score(
            yva,
            pred[k]
        ),

        Probability_argmax_accuracy=100*accuracy_score(
            yva,
            raw
        ),

        Experimental_flipped_accuracy=100*accuracy_score(
            yva,
            flipped
        )

    ))

table(

    pd.DataFrame(threshold_rows).round(2),

    'confidence_threshold_experiment.csv'
)

# Do not replace main predictions with flipped predictions.
# The flipping rule is evaluated separately.

# ---------------- ROC CURVES ----------------

disease_y = (
    yva == 0
).astype(int)

scores = {

    **{
        k: v[:, 0]
        for k, v in P.items()
    },

    'Ensemble': ensemble(Fva)[:, 0],

    'CNN': 1.-cnn
}

plt.figure(figsize=(8, 6))

roc_rows = []

for k, p in scores.items():

    f, t, _ = roc_curve(
        disease_y,
        p
    )

    score = auc(f, t)

    roc_rows.append({
        'Model': k,
        'AUC': score
    })

    plt.plot(
        f, t,
        label=f'{k} (AUC={score:.5f})'
    )

plt.plot(
    [0, 1],
    [0, 1],
    '--',
    label='Random classifier'
)

plt.title('ROC Curves - Early Blight Detection')

plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')

plt.legend(loc='lower right')

figsave('roc.png')

table(
    pd.DataFrame(roc_rows),
    'roc_auc.csv'
)


# ## 6 — t-SNE and first-layer filters (corrected Cell 9)

# In[ ]:


# ============================================================
# CELL 6 — t-SNE AND CONVOLUTION FILTERS
# ============================================================

def tsne(F):

    F = np.asarray(
        F,
        dtype=np.float32
    )

    assert np.isfinite(F).all()

    if (
        len(F) < 4
        or np.max(F.std(axis=0)) < 1e-8
    ):

        print(
            't-SNE skipped: insufficient variation.'
        )

        return None

    if F.shape[1] > 50:

        F = PCA(
            n_components=min(
                50,
                len(F)-1,
                F.shape[1]
            ),
            random_state=SEED
        ).fit_transform(F)

    return TSNE(

        n_components=2,

        perplexity=min(
            30,
            max(2, (len(F)-1)//3)
        ),

        init='random',

        learning_rate='auto',

        random_state=SEED

    ).fit_transform(F)


def scatter(Z, labels, title, ax=None):

    if ax is None:
        ax = plt.gca()

    ax.set_title(title)

    ax.set_xlabel('t-SNE component 1')
    ax.set_ylabel('t-SNE component 2')

    if Z is not None:

        for c in [0, 1]:

            ax.scatter(
                *Z[labels == c].T,
                label=NAMES[c],
                s=30
            )

        ax.legend()

# ---------------- CUSTOM FEATURE CACHE ----------------

custom_fp = CACHE / f'custom_features_{key}.npz'

if custom_fp.exists():

    with np.load(custom_fp) as d:
        Cva = d['val']

else:

    Cva = custom_model.predict(
        Xva,
        batch_size=64,
        verbose=1
    ).astype('float32')

    atomic_npz(
        custom_fp,
        val=Cva
    )

# ---------------- FIGURE 9 ----------------

Z = tsne(Fva[sub])

if Z is not None:

    plt.figure(figsize=(8, 6))

    sc = plt.scatter(
        Z[:, 0],
        Z[:, 1],
        c=yva[sub],
        cmap='viridis',
        vmin=0,
        vmax=1,
        s=45
    )

    cb = plt.colorbar(
        sc,
        ticks=[0, 1]
    )

    cb.set_ticklabels([
        'Early Blight',
        'Healthy'
    ])

    plt.title(
        't-SNE Visualization of Extracted Features',
        fontsize=14
    )

    figsave('fig09_tsne.png')

    # Additional labelled version.

    plt.figure(figsize=(8, 6))

    scatter(
        Z,
        yva[sub],
        'MobileNet Features - 30 Images'
    )

    figsave('tsne_labelled.png')

    table(

        pd.DataFrame({

            'Component_1': Z[:, 0],

            'Component_2': Z[:, 1],

            'Class': yva[sub]

        }),

        'tsne_coordinates.csv'
    )

# ---------------- FIRST CONVOLUTION FILTERS ----------------

w = base.get_layer(
    'Conv1'
).get_weights()[0].astype('float32')

raw_filter_std = w.std(
    axis=(0, 1, 2)
)

denom = np.ptp(
    w,
    axis=(0, 1, 2),
    keepdims=True
)

w_normalized = (

    w-w.min(
        axis=(0, 1, 2),
        keepdims=True
    )

) / (denom+1e-8)

fig, axs = plt.subplots(
    4, 8,
    figsize=(12, 6)
)

fig.suptitle(
    'First Convolutional Layer Filters'
)

for i, ax in enumerate(axs.ravel()):

    if i < w.shape[-1]:

        ax.imshow(
            w_normalized[..., i],
            interpolation='nearest'
        )

        ax.set_title(
            f'Filter {i+1}',
            fontsize=7
        )

    ax.axis('off')

figsave('first_conv_filters.png')

table(

    pd.DataFrame({

        'Filter': np.arange(
            1,
            len(raw_filter_std)+1
        ),

        'Weight_standard_deviation': raw_filter_std

    }),

    'first_conv_filter_statistics.csv'
)

print(
    'Nearly constant filters:',
    int((raw_filter_std < 1e-8).sum())
)


# ## 7 — Baseline MobileNet and matched t-SNE comparison

# In[ ]:


# ============================================================
# CELL 7 — BASELINE MOBILENET COMPARISON
# ============================================================

# ---------------- TABLE 11 ----------------

architecture_comparison = pd.DataFrame([

    ('Backbone',
     'Modified MobileNetV2',
     'Standard MobileNetV2'),

    ('First convolution stride',
     1,
     2),

    ('ImageNet pretraining',
     'Yes',
     'Yes'),

    ('Custom Block 1',
     '3x3 Conv, 32 filters',
     'None'),

    ('Custom Block 2',
     '5x5 Conv, 64 filters',
     'None'),

    ('Dense layer',
     '128 units, ReLU',
     'None'),

    ('Output',
     'Sigmoid',
     'Sigmoid'),

    ('Regularization',
     'L2=0.001',
     'No custom-layer L2'),

    ('Dropout',
     0.5,
     'None'),

    ('Training augmentation',
     'Mild then strong',
     'None'),

    ('Training strategy',
     'Warm-up and partial fine-tuning',
     'Frozen backbone'),

    ('Training epochs',
     EPOCHS,
     BASELINE_EPOCHS),

    ('Feature extraction',
     'Base GAP and custom GAP',
     'Base GAP'),

], columns=[

    'Aspect',
    'Custom model',
    'Baseline MobileNet'
])

table(
    architecture_comparison,
    'table11_architecture_comparison.csv'
)

# ---------------- TRAIN OR RESTORE BASELINE ----------------

baseline, bb = make_model(

    custom=False,

    stride1=False
)

hb, eb = phase(

    baseline,

    'baseline',

    BASELINE_EPOCHS,

    .001,

    augment=False
)

assert eb == BASELINE_EPOCHS

bp = probs(
    baseline,
    Xva
)

bp_pred = (
    bp >= .5
).astype(int)

# ---------------- TABLE 12 ----------------

baseline_results = pd.DataFrame([

    dict(
        Model='Baseline MobileNet',
        **metrics(yva, bp_pred)
    ),

    dict(
        Model='Custom CNN',
        **metrics(yva, pred['CNN'])
    ),

    dict(
        Model='Custom + Ensemble',
        **metrics(yva, pred['Ensemble'])
    )

]).round(2)

table(
    baseline_results,
    'table12_baseline.csv'
)

paper12 = {

    'Baseline MobileNet': {
        'Accuracy': 92.5,
        'Precision': 93.5,
        'Recall': 91.5,
        'F1': 92.5
    },

    'Custom CNN': {
        'Accuracy': 97.,
        'Precision': 93.,
        'Recall': 100.,
        'F1': 97.
    }
}

rows12 = []

for name, actual in [

    ('Baseline MobileNet', metrics(yva, bp_pred)),

    ('Custom CNN', metrics(yva, pred['CNN']))

]:

    for k in [
        'Accuracy',
        'Precision',
        'Recall',
        'F1'
    ]:

        rows12.append(dict(
            Model=name,
            Metric=k,
            Paper=paper12[name][k],
            Replication=actual[k],
            Difference_pp=actual[k]-paper12[name][k]
        ))

table(

    pd.DataFrame(rows12).round(2),

    'table12_paper_comparison.csv'
)

pd.DataFrame(hb).to_csv(
    TAB / 'baseline_training_history.csv',
    index=False
)

# ---------------- BASELINE FEATURES ----------------

baseline_features = extractor(
    baseline,
    'base'
)

Bva = baseline_features.predict(
    Xva,
    batch_size=64,
    verbose=1
).astype('float32')

# ---------------- FIGURE 10: PAPER-STYLE ----------------

Zb_full = tsne(Bva)

Zc_sub = tsne(Cva[sub])

fig, axs = plt.subplots(
    1, 2,
    figsize=(14, 6)
)

scatter(
    Zb_full,
    yva,
    'Base MobileNet - 397 Images',
    axs[0]
)

scatter(
    Zc_sub,
    yva[sub],
    'Custom Model - 30 Images',
    axs[1]
)

fig.suptitle(
    't-SNE of Base MobileNet and Custom Model'
)

figsave('fig10_tsne_comparison.png')

# ---------------- CONTROLLED COMPARISON ----------------

Zb_sub = tsne(
    Bva[sub]
)

fig, axs = plt.subplots(
    1, 2,
    figsize=(12, 5)
)

scatter(
    Zb_sub,
    yva[sub],
    'Baseline - Same 30 Images',
    axs[0]
)

scatter(
    Zc_sub,
    yva[sub],
    'Custom Model - Same 30 Images',
    axs[1]
)

figsave('tsne_controlled_comparison.png')

# ---------------- BASELINE IMPROVEMENT ----------------

baseline_f1 = metrics(
    yva,
    bp_pred
)['F1']

custom_f1 = metrics(
    yva,
    pred['CNN']
)['F1']

print(
    'Custom CNN F1 change:',
    round(custom_f1-baseline_f1, 3),
    'percentage points'
)

print('Baseline comparison completed.')


# ## 8 — SHAP and Grad-CAM (corrected Cell 11)

# In[ ]:


# ============================================================
# CELL 8 — GRAD-CAM AND SHAP
# ============================================================

# ---------------- GRAD-CAM ----------------

if RUN_GRADCAM:

    # Extract the convolution activation and the
    # input to the final sigmoid classification layer.

    out_layer = model.get_layer('out')

    gm = Model(

        model.input,

        [
            model.get_layer(
                'custom_conv64'
            ).output,

            out_layer.input
        ]
    )

    def gradcam(img):

        inp = tf.cast(
            img[None],
            tf.float32
        )

        with tf.GradientTape() as tape:

            tape.watch(inp)

            activation, head_input = gm(
                inp,
                training=False
            )

            logits = tf.matmul(

                tf.cast(
                    head_input,
                    tf.float32
                ),

                tf.cast(
                    out_layer.kernel,
                    tf.float32
                )
            )

            if out_layer.use_bias:

                logits += tf.cast(
                    out_layer.bias,
                    tf.float32
                )

            logit = logits[0, 0]

            cls = int(
                float(logit.numpy()) >= 0
            )

            score = (
                logit
                if cls == 1
                else -logit
            )

        g = tape.gradient(
            score,
            activation
        )

        if g is None:

            raise RuntimeError(
                'Grad-CAM gradient disconnected.'
            )

        a = tf.cast(
            activation,
            tf.float32
        )

        g = tf.cast(
            g,
            tf.float32
        )

        weights = tf.reduce_mean(
            g,
            axis=(1, 2),
            keepdims=True
        )

        cam = tf.nn.relu(

            tf.reduce_sum(
                a*weights,
                axis=-1
            )

        )[0]

        cam = tf.math.divide_no_nan(
            cam,
            tf.reduce_max(cam)
        )

        cam = tf.image.resize(
            cam[..., None],
            [SIZE, SIZE]
        ).numpy()[..., 0]

        return cam, cls

    # ---------------- FIVE SAMPLE IMAGES ----------------

    ids = np.concatenate([

        np.flatnonzero(yva == 1)[:3],

        np.flatnonzero(yva == 0)[:2]

    ])

    fig, axs = plt.subplots(
        3, 5,
        figsize=(15, 9)
    )

    fig.suptitle(
        'Attention Analysis: Model Interpretability',
        fontsize=14
    )

    cam_rows = []

    for j, i in enumerate(ids):

        cam, cls = gradcam(Xva[i])

        axs[0, j].imshow(
            Xva[i]
        )

        axs[0, j].set_title(

            f'True: {NAMES[yva[i]]}\n'

            f'Pred: {NAMES[cls]}',

            fontsize=9
        )

        axs[1, j].imshow(
            cam,
            cmap='hot',
            vmin=0,
            vmax=1
        )

        axs[1, j].set_title(
            'Attention Heatmap',
            fontsize=9
        )

        axs[2, j].imshow(
            Xva[i]
        )

        axs[2, j].imshow(
            cam,
            cmap='jet',
            alpha=.4,
            vmin=0,
            vmax=1
        )

        axs[2, j].set_title(
            'Attention Overlay',
            fontsize=9
        )

        cam_rows.append(dict(

            Image_index=int(i),

            True_label=NAMES[yva[i]],

            Predicted_label=NAMES[cls],

            Maximum_CAM=float(cam.max()),

            Zero_map=bool(cam.max() == 0)

        ))

        for r in range(3):
            axs[r, j].axis('off')

    figsave('fig11_gradcam.png')

    table(

        pd.DataFrame(cam_rows),

        'gradcam_sample_results.csv'
    )

# ---------------- SHAP ----------------

if RUN_SHAP:

    try:

        try:
            import shap

        except ImportError:


            import shap

        print('Calculating SHAP values...')

        # Use the full 397-image validation dataset.

        S = Fva

        shap_file = CACHE / f'shap_{key}.npz'

        if shap_file.exists():

            with np.load(shap_file) as d:
                sv = d['values']

        else:

            explainer = shap.TreeExplainer(
                clfs['GB']
            )

            raw = explainer.shap_values(S)

            if isinstance(raw, list):

                if len(raw) == 2:

                    sv = np.asarray(raw[0])

                else:

                    sv = -np.asarray(raw[0])

            else:

                sv = np.asarray(raw)

                if (
                    sv.ndim == 3
                    and sv.shape[-1] == 2
                ):

                    sv = sv[:, :, 0]

                elif sv.ndim == 3:

                    sv = -sv.squeeze()

                else:

                    # Binary GB ordinarily explains class 1.
                    # Reverse sign to represent Early Blight.

                    sv = -sv

            assert sv.shape == S.shape

            atomic_npz(
                shap_file,
                values=sv
            )

        shap.summary_plot(

            sv,

            S,

            feature_names=[

                f'feat_{i}'

                for i in range(S.shape[1])

            ],

            max_display=20,

            show=False
        )

        plt.title(
            'Gradient Boosting SHAP Summary'
        )

        plt.xlabel(
            'SHAP value: positive towards Early Blight'
        )

        figsave('fig12_shap.png')

        importance = np.abs(sv).mean(
            axis=0
        )

        shap_table = pd.DataFrame({

            'Feature': [
                f'feat_{i}'
                for i in range(S.shape[1])
            ],

            'Mean_absolute_SHAP': importance

        }).sort_values(

            'Mean_absolute_SHAP',

            ascending=False
        )

        table(

            shap_table.head(20),

            'shap_top20_features.csv'
        )

        print('SHAP completed.')

    except Exception as exc:

        print(
            'SHAP failed:',
            repr(exc)
        )

        print(
            'Other model results remain saved.'
        )

        atomic_json(

            OUT / 'shap_error.json',

            {'error': repr(exc)}
        )


# ## 9 — Independent archive evaluation in batches

# In[ ]:


# ============================================================
# CELL 9 — INDEPENDENT DATASET EVALUATION
# ============================================================

independent_complete = False

if RUN_INDEPENDENT and ARCHIVE.exists():

    with zipfile.ZipFile(ARCHIVE) as z:

        items_i = select(

            z.namelist(),

            2060,

            strict=False
        )

        class_counts = np.bincount(

            [c for p, c in items_i],

            minlength=2
        )

        assert min(class_counts) > 0

        print(
            'Independent class counts:',
            class_counts
        )

        if len(items_i) != 4120:

            print(
                'WARNING: dataset differs from '
                'the paper target of 4,120 images.'
            )

        ikey = hashlib.sha256(

            json.dumps(items_i).encode()

        ).hexdigest()[:12]

        idir = CACHE / f'independent_{key}_{ikey}'

        idir.mkdir(
            parents=True,
            exist_ok=True
        )

        train_hashes = set(hashes[tr])

        all_primary_hashes = set(hashes)

        if RUN_DUPLICATE_CHECK:

            train_dh = [

                dhash(a)

                for a in Xtr
            ]

        # Combined inference avoids running the
        # CNN backbone twice for each batch.

        inference_model = Model(

            model.input,

            [

                feature_model.output,

                model.output
            ]
        )

        pieces = []

        total_batches = (
            len(items_i)+127
        )//128

        for j in range(
            0,
            len(items_i),
            128
        ):

            pp = idir / f'{j:05d}.npz'

            chunk = items_i[j:j+128]

            batch_number = j//128+1

            # Restore only complete compatible caches.

            valid_cache = False

            if pp.exists():

                try:

                    with np.load(pp) as d:

                        valid_cache = (

                            all(
                                k in d.files

                                for k in [
                                    'F', 'y', 'p',
                                    'dup', 'primary_dup',
                                    'near'
                                ]
                            )

                            and len(d['y']) == len(chunk)
                        )

                except Exception:

                    valid_cache = False

            if not valid_cache:

                print(

                    f'Processing batch '

                    f'{batch_number}/{total_batches}'
                )

                xx = np.stack([

                    decode(
                        io.BytesIO(z.read(p))
                    )

                    for p, c in chunk
                ])

                yy = np.array([
                    c for p, c in chunk
                ])

                ff, cc = inference_model.predict(

                    xx,

                    batch_size=64,

                    verbose=0
                )

                cc = cc.ravel().astype('float32')

                ff = ff.astype('float32')

                image_hashes = [

                    hashlib.sha256(
                        a.tobytes()
                    ).hexdigest()

                    for a in xx
                ]

                dup = np.array([

                    h in train_hashes

                    for h in image_hashes
                ])

                primary_dup = np.array([

                    h in all_primary_hashes

                    for h in image_hashes
                ])

                near = np.zeros(
                    len(xx),
                    dtype=bool
                )

                if RUN_DUPLICATE_CHECK:

                    for q, image in enumerate(xx):

                        h = dhash(image)

                        near[q] = any(

                            bin(h ^ th).count("1") <= 4

                            for th in train_dh
                        )

                atomic_npz(

                    pp,

                    F=ff,

                    y=yy,

                    p=cc,

                    dup=dup,

                    primary_dup=primary_dup,

                    near=near
                )

                del xx, yy, ff, cc

            else:

                print(

                    f'Restored batch '

                    f'{batch_number}/{total_batches}'
                )

            with np.load(pp) as d:

                pieces.append(

                    tuple(

                        d[k]

                        for k in [

                            'F', 'y', 'p',

                            'dup', 'primary_dup',

                            'near'
                        ]
                    )
                )

        (
            Fi, yi, ci,
            dup, primary_dup, near
        ) = [

            np.concatenate([

                p[k]

                for p in pieces
            ])

            for k in range(6)
        ]

    assert len(yi) == len(items_i)

    # ---------------- INDEPENDENT RESULTS ----------------

    ip = predictions(
        Fi,
        ci
    )

    rows = []

    scopes = [

        (
            'all',

            np.ones(len(yi), bool)
        ),

        (
            'exclude_exact_training_duplicates',

            ~dup
        ),

        (
            'exclude_exact_primary_duplicates',

            ~primary_dup
        )
    ]

    if RUN_DUPLICATE_CHECK:

        scopes.append(

            (
                'exclude_exact_primary_and_training_near_candidates',

                ~(primary_dup | near)
            )
        )

    for name, p in ip.items():

        for scope, mask in scopes:

            if not mask.any():
                continue

            cm = confusion_matrix(

                yi[mask],

                p[mask],

                labels=[0, 1]
            )

            tp, fn, fp_, tn = cm.ravel()

            rows.append(dict(

                Model=name,

                Scope=scope,

                N=int(mask.sum()),

                Early_blight=int(
                    (yi[mask] == 0).sum()
                ),

                Healthy=int(
                    (yi[mask] == 1).sum()
                ),

                **metrics(
                    yi[mask],
                    p[mask]
                ),

                TP=int(tp),

                TN=int(tn),

                FP=int(fp_),

                FN=int(fn)
            ))

    independent_results = pd.DataFrame(
        rows
    ).round(2)

    table(

        independent_results,

        'table10_independent.csv'
    )

    # ---------------- TABLE 10 PAPER COMPARISON ----------------

    observed = metrics(

        yi,

        ip['Ensemble']
    )

    cm = confusion_matrix(

        yi,

        ip['Ensemble'],

        labels=[0, 1]
    )

    tp, fn, fp_, tn = cm.ravel()

    paper10 = pd.DataFrame([

        ('Accuracy (%)', 94.5, observed['Accuracy']),

        ('Precision (%)', 95.1, observed['Precision']),

        ('Recall (%)', 93.9, observed['Recall']),

        ('F1-score (%)', 94.5, observed['F1']),

        ('TP Early Blight', 1947, tp),

        ('TN Healthy', 1965, tn),

        ('Total images', 4120, len(yi))

    ], columns=[

        'Metric',

        'Paper',

        'Replication'
    ])

    table(

        paper10.round(2),

        'table10_paper_comparison.csv'
    )

    # ---------------- INDEPENDENT CONFUSION MATRIX ----------------

    fig, ax = plt.subplots(
        figsize=(7, 6)
    )

    plot_cm(

        ax,

        yi,

        ip['Ensemble'],

        'Independent Dataset - Ensemble'
    )

    figsave('independent_cm.png')

    # ---------------- DUPLICATE SUMMARY ----------------

    print('Total independent images:', len(yi))

    print(
        'Exact training duplicates:',
        int(dup.sum())
    )

    print(
        'Exact primary dataset duplicates:',
        int(primary_dup.sum())
    )

    print(
        'Potential training near-duplicates:',
        int(near.sum())
    )

    table(

        pd.DataFrame({

            'Path': [p for p, c in items_i],

            'True_label': yi,

            'CNN_prediction': ip['CNN'],

            'Ensemble_prediction': ip['Ensemble'],

            'Exact_training_duplicate': dup,

            'Exact_primary_duplicate': primary_dup,

            'Potential_training_near_duplicate': near

        }),

        'independent_predictions.csv'
    )

    independent_complete = True

    print(
        'Independent evaluation completed.'
    )

else:

    print(

        'Independent evaluation disabled '

        'or archive missing:',

        ARCHIVE
    )


# ## 10 — Optional ablations (separate session recommended)

# In[ ]:


# ============================================================
# CELL 10 — IMPROVED ABLATION STUDY
# ============================================================

# Change to True after completing the main experiment.

RUN_ABLATIONS = True

# 20 epochs = useful reduced-budget ablation.
# 100 epochs = closer to main-model training budget.

ABL_EPOCHS = 10
ABL_WARM = 3

ablation_complete = False

if RUN_ABLATIONS:

    assert ABL_EPOCHS > ABL_WARM

    variants = {

        'Full model': {},

        'Width multiplier 0.5': {
            'alpha': .5
        },

        'Width multiplier 0.75': {
            'alpha': .75
        },

        'Without Block 1': {
            'block1': False
        },

        'Without Block 2': {
            'block2': False
        },

        'Simplified softmax head': {

            'dense': False,

            'softmax': True
        },

        'Without ImageNet pretraining': {

            'pretrained': False
        }
    }

    rows = []

    for name, kw in variants.items():

        print('\n'+'='*60)

        print('ABLATION:', name)

        print('='*60)

        safe_name = ''.join(

            c for c in name

            if c.isalnum()
        )

        tag = (

            f'ablation_v4_{safe_name}'

            f'_epochs{ABL_EPOCHS}'

            f'_warm{ABL_WARM}'
        )

        result_path = CK / tag / 'result.json'

        result_path.parent.mkdir(

            parents=True,

            exist_ok=True
        )

        # Completed variants are restored directly.

        if result_path.exists():

            result = json.loads(

                result_path.read_text()
            )

            rows.append(result)

            print(
                'Completed ablation restored.'
            )

            continue

        tf.keras.utils.set_random_seed(SEED)

        m, b = make_model(**kw)

        # ---------------- PHASE 1 ----------------

        ha, ea = phase(

            m,

            tag+'/warm',

            ABL_WARM,

            .001
        )

        assert ea == ABL_WARM

        # ---------------- PHASE 2 ----------------

        if kw.get('pretrained', True):

            enable_finetuning(b)

        else:

            # Randomly initialized backbone must learn
            # its representations from the dataset.

            b.trainable = True

        hf, ef = phase(

            m,

            tag+'/fine',

            ABL_EPOCHS-ABL_WARM,

            1e-4,

            strong=True
        )

        assert ea+ef == ABL_EPOCHS

        # ---------------- SELECT BEST PHASE ----------------

        if max(
            r['val_accuracy'] for r in ha
        ) >= max(
            r['val_accuracy'] for r in hf
        ):

            m, b = make_model(**kw)
            m.load_weights(

                CK / tag / 'warm'

                / 'best.weights.h5'
            )

        pp = (

            probs(m, Xva) >= .5

        ).astype(int)

        result = dict(

            Variant=name,

            Epochs=ea+ef,

            Parameters=m.count_params(),

            **metrics(
                yva,
                pp
            )
        )

        atomic_json(
            result_path,
            result
        )

        rows.append(result)

        pd.DataFrame(rows).to_csv(

            TAB / 'ablation_study.csv',

            index=False
        )

        print(result)

        del m, b

        gc.collect()

    # ---------------- ABLATION RESULTS ----------------

    A = pd.DataFrame(rows)

    full = A.loc[
        A['Variant'] == 'Full model'
    ].iloc[0]

    for metric in [

        'Accuracy',

        'Precision',

        'Recall',

        'F1'

    ]:

        A[f'{metric}_change_pp'] = (

            A[metric]-full[metric]
        )

    table(

        A.round(2),

        'ablation_study.csv'
    )

    # ---------------- PAPER CLAIM COMPARISON ----------------

    paper_ablations = [

        (
            'Without Block 1',

            'Recall',

            -15.
        ),

        (
            'Without Block 2',

            'Precision',

            -12.
        ),

        (
            'Simplified softmax head',

            'F1',

            -8.
        ),

        (
            'Without ImageNet pretraining',

            'Accuracy',

            -12.
        )
    ]

    comparison = []

    for name, metric, paper_change in paper_ablations:

        actual_change = A.loc[

            A['Variant'] == name,

            f'{metric}_change_pp'

        ].iloc[0]

        comparison.append(dict(

            Variant=name,

            Metric=metric,

            Paper_change_pp=paper_change,

            Replication_change_pp=actual_change
        ))

    table(

        pd.DataFrame(comparison).round(2),

        'ablation_paper_comparison.csv'
    )

    # ---------------- ABLATION PLOT ----------------

    ax = A.set_index('Variant')[[

        'Accuracy',

        'Precision',

        'Recall',

        'F1'

    ]].plot(

        kind='bar',

        figsize=(13, 6),

        ylim=(0, 105)
    )

    ax.set_title(

        f'Ablation Study - '

        f'{ABL_EPOCHS} Epochs per Variant'
    )

    ax.set_ylabel('Performance (%)')

    plt.xticks(

        rotation=30,

        ha='right'
    )

    plt.legend(loc='lower right')

    figsave('ablation_study.png')

    ablation_complete = True

    print('Ablation study completed.')

else:

    print(

        'Ablation disabled. '

        'Set RUN_ABLATIONS=True '

        'to execute separately.'
    )


# ## 11 — Paper comparison and archive results

# In[ ]:


# ============================================================
# CELL 11 — RECONSTRUCTED EARLY EXPERIMENTS
# ============================================================

# Enable separately if required.

RUN_EARLY_EXPERIMENTS = True

EARLY_EXP_EPOCHS = 10

early_experiments_complete = False

if RUN_EARLY_EXPERIMENTS:

    # ========================================================
    # EXPERIMENT 1
    # Reconstructed initial aggressive-training protocol.
    # ========================================================

    tf.keras.utils.set_random_seed(SEED)

    m1, b1 = make_model()

    # Emulate initial full-backbone fine-tuning.

    b1.trainable = True

    for l in b1.layers:

        if isinstance(
            l,
            layers.BatchNormalization
        ):

            l.trainable = False

    h_exp1, e_exp1 = phase(

        m1,

        f'experiment1_reconstructed_{EARLY_EXP_EPOCHS}',

        EARLY_EXP_EPOCHS,

        .001,

        strong=True
    )

    assert e_exp1 == EARLY_EXP_EPOCHS

    f1_model = extractor(
        m1,
        'base'
    )

    F1tr = f1_model.predict(

        Xtr,

        batch_size=64,

        verbose=0
    ).astype('float32')

    F1va = f1_model.predict(

        Xva,

        batch_size=64,

        verbose=0
    ).astype('float32')

    exp1_clfs = make_classifiers()

    exp1_rows = []

    for number, (name, c) in enumerate(

        exp1_clfs.items(),

        start=3
    ):

        path = CK / (

            f'exp1_reconstructed_'

            f'{EARLY_EXP_EPOCHS}_{name}.joblib'
        )

        if path.exists():

            c = joblib.load(path)

        else:

            c.fit(F1tr, ytr)

            joblib.dump(c, path)

        pp = c.predict(F1va)

        table(

            per_class_counts(
                yva,
                pp
            ),

            f'table0{number}_experiment1_{name}.csv'
        )

        exp1_rows.append(dict(

            Model=name,

            Scope='Held-out validation',

            N=len(yva),

            Paper_reported_accuracy=50.,

            **metrics(
                yva,
                pp
            )
        ))

    table(

        pd.DataFrame(exp1_rows).round(2),

        'experiment1_summary.csv'
    )

    del m1, b1, f1_model, F1tr, F1va

    gc.collect()

    # ========================================================
    # EXPERIMENT 2
    # Reconstructed enhanced protocol evaluated on 200 images.
    # ========================================================

    tf.keras.utils.set_random_seed(SEED)

    r2 = np.random.default_rng(SEED)

    sub200 = np.concatenate([

        r2.choice(

            np.flatnonzero(yva == c),

            100,

            replace=False
        )

        for c in [0, 1]
    ])

    r2.shuffle(sub200)

    m2, b2 = make_model()

    warm2 = min(
        5,
        EARLY_EXP_EPOCHS//2
    )

    h_exp2a, e_exp2a = phase(

        m2,

        f'experiment2_{EARLY_EXP_EPOCHS}/warm',

        warm2,

        .001
    )

    enable_finetuning(b2)

    h_exp2b, e_exp2b = phase(

        m2,

        f'experiment2_{EARLY_EXP_EPOCHS}/fine',

        EARLY_EXP_EPOCHS-warm2,

        1e-4,

        strong=True
    )

    assert (

        e_exp2a+e_exp2b

        == EARLY_EXP_EPOCHS
    )

    if max(
        r['val_accuracy'] for r in h_exp2a
    ) >= max(
        r['val_accuracy'] for r in h_exp2b
    ):

        m2, b2 = make_model()
        m2.load_weights(

            CK

            / f'experiment2_{EARLY_EXP_EPOCHS}'

            / 'warm'

            / 'best.weights.h5'
        )

    f2_model = extractor(m2, 'base')

    F2tr = f2_model.predict(

        Xtr,

        batch_size=64,

        verbose=0
    )

    F2va = f2_model.predict(

        Xva,

        batch_size=64,

        verbose=0
    )

    exp2_clfs = make_classifiers()

    for name, c in exp2_clfs.items():

        path = CK / (

            f'exp2_reconstructed_'

            f'{EARLY_EXP_EPOCHS}_{name}.joblib'
        )

        if path.exists():

            exp2_clfs[name] = joblib.load(path)

        else:

            c.fit(
                F2tr,
                ytr
            )

            joblib.dump(
                c,
                path
            )

    # Equal probability weighting is an explicit
    # reconstruction assumption for Experiment 2.

    exp2_probability = np.mean([

        c.predict_proba(F2va)

        for c in exp2_clfs.values()

    ], axis=0)

    exp2_pred = exp2_probability.argmax(1)

    # ---------------- TABLE 6 ----------------

    table(

        per_class_counts(

            yva[sub200],

            exp2_pred[sub200]
        ),

        'table06_experiment2_counts.csv'
    )

    # ---------------- TABLE 7 ----------------

    m_exp2 = metrics(

        yva[sub200],

        exp2_pred[sub200]
    )

    table(

        pd.DataFrame([

            dict(

                Metric=k,

                Paper=60.,

                Replication=m_exp2[k]
            )

            for k in [

                'Accuracy',

                'Precision',

                'Recall',

                'F1'
            ]

        ]).round(2),

        'table07_experiment2_metrics.csv'
    )

    early_experiments_complete = True

    print(

        'Reconstructed early experiments completed.'

    )

    print(

        'These are alternative implementations, '

        'not exact reproductions of the paper.'

    )

    del m2, b2, f2_model, F2tr, F2va

    gc.collect()

else:

    print(

        'Experiments 1 and 2 disabled. '

        'Enable separately if required.'
    )


# CELL 12 — Literature comparison Tables 13 and 14, final parameters Table 15
# This cell includes the missing literature comparisons. The published numerical values are transcribed from your uploaded paper, and your own measured performance is added separately.

# In[ ]:


# ============================================================
# CELL 12 — TABLES 13, 14 AND 15
# ============================================================

# ---------------- TABLE 13 ----------------
# Published reference values from paper Table 13.

literature = [

    (
        'Howard et al. (2019)',
        'MobileNetV2',
        92.5, 94.0, 91.0, 92.5
    ),

    (
        'Sandler et al. (2020)',
        'MobileNet Lite',
        93.5, 94.5, 92.5, 93.5
    ),

    (
        'Wspanialy and Moussa',
        'ResNet and modified U-Net',
        96.0, None, None, None
    ),

    (
        'Singh et al.',
        'VGG16',
        80.86, None, None, None
    ),

    (
        'Sarojadeyi (2022)',
        'Fuzzy-SVM, CNN, R-CNN',
        96.74, None, None, None
    ),

    (
        'Elhassouny and Smarandache (2019)',
        'MobileNet',
        90.3, None, None, None
    ),

    (
        'Chen et al. (2020)',
        'B-ARNet',
        89.0, None, None, None
    ),

    (
        'Zho et al. (2021)',
        'ResNet-50 / SE-ResNet-50',
        96.81, None, None, None
    ),

    (
        'Huang et al. (2021)',
        'DenseNet121',
        97.75, 97.74, 97.75, 97.75
    ),

    (
        'Ningning et al. (2021)',
        'ShuffleNetV2',
        97.25, 97.24, 97.25, 97.25
    ),

    (
        'Shetty et al. (2022)',
        'Multiple Classifiers',
        96., 97., 98., 98.
    ),

    (
        'Omkar et al. (2022)',
        'EfficientNetV2B0',
        97.58, 98., 96., 97.
    ),

    (
        'Mezenner et al. (2022)',
        'CNN + SVM',
        98.25, None, None, None
    ),

    (
        'Baser et al. (2023)',
        'TomConv',
        98.19, None, None, None
    ),

    (
        'Original paper',
        'Modified MobileNet',
        97., 100., 93., 97.
    )
]

t13 = pd.DataFrame(

    literature,

    columns=[

        'Author',

        'Model',

        'Accuracy',

        'Precision',

        'Recall',

        'F1'
    ]
)

t13['Result_source'] = (

    'Published reference - paper Table 13'
)

# Add actual results without modifying the
# original published reference values.

for name in ['CNN', 'Ensemble']:

    for scope, ids in [

        ('30-image subset', sub),

        ('397-image validation', np.arange(len(yva)))

    ]:

        m = metrics(

            yva[ids],

            pred[name][ids]
        )

        t13.loc[len(t13)] = [

            'This replication',

            name,

            m['Accuracy'],

            m['Precision'],

            m['Recall'],

            m['F1'],

            scope
        ]

table(

    t13.round(2),

    'table13_literature_comparison.csv'
)

# ---------------- TABLE 14 ----------------
# Published values from paper Table 14.
# All metrics are expressed as fractions.

state_of_art = [

    (
        'Modified MobileNet (paper)',
        '0.97-1.00',
        .93, 1.00, .97
    ),

    (
        'Deep Learning-based Segmentation',
        .92, .91, .93, .92
    ),

    (
        'PlaNet',
        .88, .87, .89, .88
    ),

    (
        'Radiologist-level Models',
        .91, .90, .92, .91
    ),

    (
        'Deep Learning-based Grading',
        .94, .93, .95, .94
    ),

    (
        'CNN-GRU',
        .89, .88, .90, .89
    ),

    (
        'ResNet',
        .93, .92, .94, .93
    ),

    (
        'InceptionV3',
        .90, .89, .91, .90
    ),

    (
        'EfficientNet',
        .92, .91, .93, .92
    ),

    (
        'MobileNetV2',
        .91, .90, .92, .91
    )
]

t14 = pd.DataFrame(

    state_of_art,

    columns=[

        'Model',

        'Accuracy',

        'Precision',

        'Recall',

        'F1'
    ]
)

t14['Result_source'] = (

    'Published reference - paper Table 14'
)

for name in ['CNN', 'Ensemble']:

    m = metrics(

        yva,

        pred[name]
    )

    t14.loc[len(t14)] = [

        name+' - this replication',

        round(m['Accuracy']/100, 4),

        round(m['Precision']/100, 4),

        round(m['Recall']/100, 4),

        round(m['F1']/100, 4),

        '397-image validation'
    ]

table(

    t14,

    'table14_state_of_art_comparison.csv'
)

# ---------------- TABLE 15 ----------------

parameters = [

    (
        'CNN',
        'Backbone',
        'MobileNetV2',
        'MobileNetV2'
    ),

    (
        'CNN',
        'First convolution stride',
        1,
        base.get_layer('Conv1').strides[0]
    ),

    (
        'CNN',
        'Input size',
        '224x224',
        SIZE
    ),

    (
        'CNN',
        'Learning rate',
        .001,
        '0.001 warm-up / 0.0001 fine-tuning'
    ),

    (
        'CNN',
        'Optimizer',
        'Adam',
        'Adam'
    ),

    (
        'CNN',
        'Batch size',
        32,
        BATCH
    ),

    (
        'CNN',
        'Epochs',
        '50 in Table 15; 100 in figures',
        EPOCHS
    ),

    (
        'CNN',
        'Dropout',
        .5,
        .5
    ),

    (
        'CNN',
        'L2 regularization',
        '0.01 architecture; 0.001 Experiment 3',
        .001
    ),

    (
        'CNN',
        'Activation',
        'ReLU, Swish, Sigmoid',
        'ReLU, Swish, Sigmoid'
    ),

    (
        'CNN',
        'Weight initialization',
        'He Normal',
        'He Normal - custom layers'
    ),

    (
        'CNN',
        'Early stopping',
        'Enabled',
        'Disabled to complete 100 epochs'
    ),

    (
        'CNN',
        'Warm-up epochs',
        'Not specified',
        WARM
    ),

    (
        'CNN',
        'Fine-tuning',
        'Described',
        'Last 30 backbone layers; BN frozen'
    ),

    (
        'CNN',
        'Random cropping',
        'Experiment 3',
        'Not implemented in current model'
    ),

    (
        'CNN',
        'Normalization',
        '[0,1] described',
        'MobileNetV2 [-1,1]'
    ),

    (
        'RF',
        'Estimators',
        100,
        100
    ),

    (
        'RF',
        'Maximum depth',
        'None',
        'None'
    ),

    (
        'RF',
        'Minimum samples split',
        2,
        2
    ),

    (
        'RF',
        'Minimum samples leaf',
        1,
        1
    ),

    (
        'RF',
        'Criterion',
        'Gini',
        'Gini'
    ),

    (
        'RF',
        'Bootstrap',
        True,
        True
    ),

    (
        'SVM',
        'Kernel',
        'RBF',
        'RBF'
    ),

    (
        'SVM',
        'C',
        1.,
        1.
    ),

    (
        'SVM',
        'Gamma',
        'scale',
        'scale'
    ),

    (
        'GB',
        'Estimators',
        100,
        100
    ),

    (
        'GB',
        'Learning rate',
        .1,
        .1
    ),

    (
        'GB',
        'Subsample',
        1.,
        1.
    ),

    (
        'GB',
        'Loss',
        'Deviance',
        'log_loss'
    ),

    (
        'Ensemble',
        'Weighting',
        'Validation F1 normalized',
        'Validation F1 normalized'
    ),

    (
        'Evaluation',
        'Confidence threshold',
        'Threshold described',
        CONF_THRESH
    ),

    (
        'Evaluation',
        'Low-confidence flipping',
        'Described',
        'Separate exploratory analysis'
    )
]

t15 = pd.DataFrame(

    parameters,

    columns=[

        'Model',

        'Parameter',

        'Paper value',

        'Replication value'
    ]
)

table(

    t15,

    'table15_final_parameters.csv'
)

print('Literature and parameter tables completed.')


# **CELL 13** — Model parameters, inference latency, model size and TFLite export
# 
# 

# In[ ]:


# ============================================================
# CELL 13 — MODEL EFFICIENCY AND TFLITE EXPORT
# ============================================================

# ---------------- PARAMETER COUNTS ----------------

total_parameters = model.count_params()

trainable_parameters = int(

    sum(

        np.prod(v.shape)

        for v in model.trainable_weights
    )
)

non_trainable_parameters = (

    total_parameters-trainable_parameters
)

weights_file = CK / 'selected.weights.h5'

weights_size_mb = (

    weights_file.stat().st_size/1e6
)

print('Total parameters:', total_parameters)

print('Trainable parameters:', trainable_parameters)

print(
    'Non-trainable parameters:',
    non_trainable_parameters
)

print(
    'HDF5 weights size (MB):',
    weights_size_mb
)

# ---------------- CNN INFERENCE LATENCY ----------------

x1 = tf.convert_to_tensor(

    Xva[:1],

    dtype=tf.float32
)

@tf.function
def benchmark_predict(x):

    return model(
        x,
        training=False
    )

# Warm-up; .numpy() synchronizes computation.

for _ in range(10):

    _ = benchmark_predict(x1).numpy()

times = []

for _ in range(50):

    t0 = time.perf_counter()

    _ = benchmark_predict(x1).numpy()

    times.append(

        (time.perf_counter()-t0)*1000
    )

cnn_latency_ms = float(
    np.mean(times)
)

cnn_median_ms = float(
    np.median(times)
)

cnn_p95_ms = float(
    np.percentile(times, 95)
)

print(

    'CNN mean latency:',

    round(cnn_latency_ms, 3),

    'ms/image'
)

# ---------------- HYBRID ENSEMBLE LATENCY ----------------

@tf.function
def benchmark_features(x):

    return feature_model(
        x,
        training=False
    )

for _ in range(5):

    f = benchmark_features(x1).numpy()

    _ = ensemble(f)

ensemble_times = []

for _ in range(20):

    t0 = time.perf_counter()

    f = benchmark_features(x1).numpy()

    _ = ensemble(f).argmax(1)

    ensemble_times.append(

        (time.perf_counter()-t0)*1000
    )

ensemble_latency_ms = float(

    np.mean(ensemble_times)
)

print(

    'Hybrid ensemble latency:',

    round(ensemble_latency_ms, 3),

    'ms/image'
)

# ---------------- TFLITE EXPORT ----------------

tflite_complete = False

tflite_size_mb = None

tflite_agreement = None

tflite_accuracy = None

tflite_file = OUT / 'custom_model.tflite'

if RUN_TFLITE:

    try:

        # Rebuild an equivalent float32 inference model.
        # Original mixed-precision CNN remains untouched.

        previous_policy = (

            tf.keras.mixed_precision.global_policy().name
        )

        try:

            tf.keras.mixed_precision.set_global_policy(
                'float32'
            )

            # No ImageNet download is needed for export.

            export_model, export_base = make_model(

                pretrained=False,

                stride1=STRIDE1
            )

            export_model.set_weights(

                model.get_weights()
            )

        finally:

            tf.keras.mixed_precision.set_global_policy(

                previous_policy
            )

        # Explicit inference signature.

        @tf.function(

            input_signature=[

                tf.TensorSpec(

                    [None, SIZE, SIZE, 3],

                    tf.float32,

                    name='image'
                )
            ]
        )
        def serving_fn(x):

            return export_model(

                x,

                training=False
            )

        concrete_fn = serving_fn.get_concrete_function()

        converter = (

            tf.lite.TFLiteConverter.from_concrete_functions(

                [concrete_fn],

                export_model
            )
        )

        tflite_bytes = converter.convert()

        tflite_file.write_bytes(
            tflite_bytes
        )

        tflite_size_mb = (

            len(tflite_bytes)/1e6
        )

        # ---------------- VERIFY TFLITE OUTPUT ----------------

        interpreter = tf.lite.Interpreter(

            model_path=str(tflite_file)
        )

        interpreter.allocate_tensors()

        inp_detail = interpreter.get_input_details()[0]

        out_detail = interpreter.get_output_details()[0]

        tflite_probs = []

        for i in sub:

            image = Xva[i:i+1].astype(

                inp_detail['dtype']
            )

            interpreter.set_tensor(

                inp_detail['index'],

                image
            )

            interpreter.invoke()

            value = interpreter.get_tensor(

                out_detail['index']
            ).ravel()[0]

            tflite_probs.append(
                float(value)
            )

        tflite_probs = np.asarray(

            tflite_probs
        )

        tflite_pred = (

            tflite_probs >= .5

        ).astype(int)

        tflite_agreement = float(

            100*np.mean(

                tflite_pred == pred['CNN'][sub]
            )
        )

        tflite_accuracy = float(

            100*accuracy_score(

                yva[sub],

                tflite_pred
            )
        )

        tflite_complete = True

        print(

            'TFLite size:',

            round(tflite_size_mb, 3),

            'MB'
        )

        print(

            'TFLite vs original CNN agreement:',

            tflite_agreement,

            '%'
        )

        print(

            'TFLite accuracy on 30 images:',

            tflite_accuracy,

            '%'
        )

        del export_model, export_base

        gc.collect()

    except Exception as exc:

        print(

            'TFLite conversion or verification failed:',

            repr(exc)
        )

        atomic_json(

            OUT / 'tflite_error.json',

            {'error': repr(exc)}
        )

# ---------------- EFFICIENCY COMPARISON ----------------

efficiency = pd.DataFrame([

    (
        'Model parameters',

        '<=4,200,000',

        total_parameters,

        'Actual parameter count'
    ),

    (
        'CNN mean latency (ms)',

        'Not separately specified here',

        cnn_latency_ms,

        'Colab GPU, batch 1'
    ),

    (
        'CNN median latency (ms)',

        'Not specified',

        cnn_median_ms,

        'Colab GPU, batch 1'
    ),

    (
        'CNN P95 latency (ms)',

        'Not specified',

        cnn_p95_ms,

        'Colab GPU, batch 1'
    ),

    (
        'Hybrid ensemble latency (ms)',

        'Not directly comparable',

        ensemble_latency_ms,

        'GPU feature extraction + CPU classifiers'
    ),

    (
        'Raspberry Pi 4 latency (ms)',

        23,

        'Not measured',

        'Requires Raspberry Pi 4 hardware'
    ),

    (
        'HDF5 weights size (MB)',

        'Not directly comparable',

        weights_size_mb,

        'Weights file only'
    ),

    (
        'TFLite size (MB)',

        'Not directly specified',

        tflite_size_mb,

        'CNN deployment model'
    ),

    (
        'TFLite CNN prediction agreement (%)',

        'Not specified',

        tflite_agreement,

        '30-image validation subset'
    ),

    (
        'TFLite validation accuracy (%)',

        'Not specified',

        tflite_accuracy,

        '30-image validation subset'
    )

], columns=[

    'Metric',

    'Paper',

    'Replication',

    'Measurement condition'
])

table(

    efficiency,

    'model_efficiency_comparison.csv'
)

# ---------------- SAVE TRAINED CLASSIFIERS ----------------

joblib.dump(

    (clfs, W),

    OUT / 'final_ensemble_classifiers.joblib'
)

shutil.copy2(

    weights_file,

    OUT / 'final_cnn.weights.h5'
)

print('Efficiency benchmarking completed.')


# CELL 14 — Final paper comparison, completeness report and output ZIP

# In[ ]:


# ============================================================
# CELL 14 — FINAL COMPARISON AND OUTPUT ZIP
# ============================================================

# ---------------- MAIN EXPERIMENT COMPLETION ----------------

assert e1+e2 == EPOCHS, (
    'Main CNN training is incomplete.'
)

cnn_results = metrics(

    yva,

    pred['CNN']
)

ensemble_results = metrics(

    yva,

    pred['Ensemble']
)

# ---------------- PAPER COMPARISON ----------------

paper_values = {

    'RF': 97.,

    'SVM': 100.,

    'GB': 100.
}

comparison = []

for name in ['RF', 'SVM', 'GB']:

    m30 = metrics(

        yva[sub],

        pred[name][sub]
    )

    mfull = metrics(

        yva,

        pred[name]
    )

    comparison.append(dict(

        Model=name,

        Paper_accuracy_30=paper_values[name],

        Replication_accuracy_30=m30['Accuracy'],

        Difference_pp=(

            m30['Accuracy']-paper_values[name]
        ),

        Replication_accuracy_397=mfull['Accuracy']
    ))

table(

    pd.DataFrame(comparison).round(2),

    'final_classifier_comparison.csv'
)

# ---------------- OVERALL SUMMARY ----------------

summary = [

    (
        'Primary dataset images',

        1982,

        len(y)
    ),

    (
        'Training images',

        '80%',

        len(ytr)
    ),

    (
        'Validation images',

        '20%',

        len(yva)
    ),

    (
        'Validation subset',

        30,

        len(sub)
    ),

    (
        'CNN epochs',

        100,

        e1+e2
    ),

    (
        'CNN accuracy (%)',

        97.,

        cnn_results['Accuracy']
    ),

    (
        'CNN precision (%)',

        93.,

        cnn_results['Precision']
    ),

    (
        'CNN recall (%)',

        100.,

        cnn_results['Recall']
    ),

    (
        'CNN F1-score (%)',

        97.,

        cnn_results['F1']
    ),

    (
        'Ensemble validation accuracy (%)',

        'Not directly comparable',

        ensemble_results['Accuracy']
    ),

    (
        'Ensemble F1 contribution (pp)',

        2.1,

        ensemble_results['F1']-cnn_results['F1']
    ),

    (
        'Model parameters',

        '<=4.2 million',

        model.count_params()
    ),

    (
        'First convolution stride',

        1,

        base.get_layer('Conv1').strides[0]
    ),

    (
        'Raspberry Pi 4 latency (ms)',

        23,

        'Not measured'
    ),

    (
        'Exact cross-split duplicate hashes',

        'Not specified',

        len(overlap)
    ),

    (
        'Potential near-duplicate candidates',

        'Not specified',

        len(near_rows)

        if RUN_DUPLICATE_CHECK

        else 'Not checked'
    )
]

if 'baseline_results' in globals():

    summary.append(

        (

            'Baseline accuracy (%)',

            92.5,

            metrics(yva, bp_pred)['Accuracy']
        )
    )

if globals().get(
    'independent_complete',
    False
):

    summary.extend([

        (

            'Independent dataset images',

            4120,

            len(yi)
        ),

        (

            'Independent ensemble accuracy (%)',

            94.5,

            metrics(

                yi,

                ip['Ensemble']

            )['Accuracy']
        ),

        (

            'Independent ensemble precision (%)',

            95.1,

            metrics(

                yi,

                ip['Ensemble']

            )['Precision']
        ),

        (

            'Independent ensemble recall (%)',

            93.9,

            metrics(

                yi,

                ip['Ensemble']

            )['Recall']
        ),

        (

            'Independent ensemble F1 (%)',

            94.5,

            metrics(

                yi,

                ip['Ensemble']

            )['F1']
        )
    ])

summary_df = pd.DataFrame(

    summary,

    columns=[

        'Parameter',

        'Paper',

        'Replication'
    ]
)

summary_df['Replication'] = (

    summary_df['Replication'].map(

        lambda x:

        round(float(x), 4)

        if isinstance(

            x,

            (float, np.floating)

        )

        else x
    )
)

table(

    summary_df,

    'final_replication_summary.csv'
)

# ---------------- FINAL PERFORMANCE GRAPH ----------------

comparison_plot = pd.DataFrame({

    'Classifier': [

        'Random Forest',

        'SVM',

        'Gradient Boosting'
    ],

    'Paper': [

        97,

        100,

        100
    ],

    'Replication': [

        metrics(

            yva[sub],

            pred[name][sub]

        )['Accuracy']

        for name in [

            'RF',

            'SVM',

            'GB'
        ]
    ]
})

ax = comparison_plot.set_index(

    'Classifier'

).plot(

    kind='bar',

    figsize=(9, 5),

    ylim=(0, 108)
)

ax.set_title(

    'Paper vs Replication - 30-image Subset'
)

ax.set_ylabel('Accuracy (%)')

plt.xticks(rotation=0)

for container in ax.containers:

    ax.bar_label(

        container,

        fmt='%.2f'
    )

figsave('paper_replication_comparison.png')

# ---------------- FIGURE COMPLETENESS ----------------

figure_requirements = {

    'Figure 1': 'fig01_samples.png',

    'Figure 2': 'fig02_pipeline.png',

    'Figure 3': 'fig03_loss.png',

    'Figure 4': 'fig04_accuracy.png',

    'Figure 5': 'fig05_misclassified.png',

    'Figure 6': 'fig06_correct_healthy.png',

    'Figure 7': 'fig07_RF_SVM.png',

    'Figure 8': 'fig08_GB.png',

    'Figure 9': 'fig09_tsne.png',

    'Figure 10': 'fig10_tsne_comparison.png',

    'Figure 11 - Grad-CAM': 'fig11_gradcam.png',

    'Figure 12 - SHAP': 'fig12_shap.png'
}

figure_status = []

for name, filename in figure_requirements.items():

    exists = (FIG / filename).exists()

    status = (

        'File present'

        if exists

        else 'Not generated'
    )

    if name == 'Figure 5' and not exists:

        if globals().get('i5') is None:

            status = 'No genuine misclassification found'

    figure_status.append(dict(

        Figure=name,

        Filename=filename,

        Status=status
    ))

table(

    pd.DataFrame(figure_status),

    'figure_completion_status.csv'
)

# ---------------- TABLE COMPLETENESS ----------------

table_requirements = {

    'Table 1': 'table01_preprocessing.csv',

    'Table 2': 'table02_first10.csv',

    'Table 3': 'table03_experiment1_RF.csv',

    'Table 4': 'table04_experiment1_SVM.csv',

    'Table 5': 'table05_experiment1_GB.csv',

    'Table 6': 'table06_experiment2_counts.csv',

    'Table 7': 'table07_experiment2_metrics.csv',

    'Table 8': 'table08_random_forest.csv',

    'Table 9': 'table09_svm_gradient_boosting.csv',

    'Table 10': 'table10_independent.csv',

    'Table 11': 'table11_architecture_comparison.csv',

    'Table 12': 'table12_baseline.csv',

    'Table 13': 'table13_literature_comparison.csv',

    'Table 14': 'table14_state_of_art_comparison.csv',

    'Table 15': 'table15_final_parameters.csv'
}

table_status = []

for name, filename in table_requirements.items():

    exists = (TAB / filename).exists()

    status = (

        'File present'

        if exists

        else 'Not generated'
    )

    if name in [

        'Table 3',

        'Table 4',

        'Table 5',

        'Table 6',

        'Table 7'

    ]:

        status = (

            'Reconstructed experiment output present'

            if exists

            else 'Optional reconstruction pending'
        )

    table_status.append(dict(

        Table=name,

        Filename=filename,

        Status=status
    ))

table(

    pd.DataFrame(table_status),

    'table_completion_status.csv'
)

# ---------------- METHODOLOGICAL DIFFERENCES ----------------

limitations = pd.DataFrame([

    (

        'Training schedule',

        'Five frozen-backbone warm-up epochs, '

        'followed by partial fine-tuning.'
    ),

    (

        'Learning rate',

        '0.001 warm-up and 0.0001 fine-tuning.'
    ),

    (

        'Random cropping',

        'Not added to preserve the existing experiment.'
    ),

    (

        'Early stopping',

        'Disabled to complete all 100 epochs.'
    ),

    (

        'Best model',

        'Selected using validation accuracy; '

        'not necessarily final epoch weights.'
    ),

    (

        'Baseline',

        '10-epoch frozen-backbone baseline; '

        'not an equal-budget comparison.'
    ),

    (

        'Ensemble',

        'Weights selected using validation F1. '

        'Same validation set is used for reporting.'
    ),

    (

        'Dataset identity',

        'Exact original paper image list unavailable.'
    ),

    (

        'Independent evaluation',

        'PlantVillage-derived data may contain '

        'augmented or near-duplicate images.'
    ),

    (

        'Duplicate detection',

        'Exact hashes and dHash screening do not '

        'guarantee complete independence.'
    ),

    (

        'Early experiments',

        'Optional reconstructed protocols; '

        'not exact reproductions.'
    ),

    (

        'Ablation depth multiplier',

        'Not implemented because exact depth '

        'modification is not specified.'
    ),

    (

        'Ablation training budget',

        str(ABL_EPOCHS)+' epochs per variant.'
    ),

    (

        'Literature comparisons',

        'Published values transcribed; '

        'external models were not retrained.'
    ),

    (

        'Deployment latency',

        'Colab timing is not equivalent to '

        'Raspberry Pi 4 timing.'
    ),

    (

        'Positive class',

        'Classifier evaluation uses Early Blight; '

        'historical CNN training metrics use Healthy.'
    ),

    (

        'TFLite',

        'CNN-only export, not the complete '

        'hybrid ensemble.'
    )

], columns=[

    'Aspect',

    'Replication limitation'
])

table(

    limitations,

    'methodological_differences.csv'
)

# ---------------- SAVE RUN CONFIGURATION ----------------

config = dict(

    seed=SEED,

    stride1=STRIDE1,

    actual_stride=list(

        base.get_layer('Conv1').strides
    ),

    manifest=manifest,

    weight_hash=weight_hash,

    warm_epochs_completed=e1,

    fine_epochs_completed=e2,

    total_epochs_completed=e1+e2,

    requested_epochs=EPOCHS,

    cnn_training_complete=(

        e1+e2 == EPOCHS
    ),

    baseline_epochs_completed=globals().get(

        'eb',

        0
    ),

    independent_complete=globals().get(

        'independent_complete',

        False
    ),

    ablation_complete=globals().get(

        'ablation_complete',

        False
    ),

    early_experiments_complete=globals().get(

        'early_experiments_complete',

        False
    ),

    tflite_complete=globals().get(

        'tflite_complete',

        False
    ),

    l2=.001,

    feature_source='base_gap',

    positive_class='early_blight',

    cnn_training_log_positive_class='healthy',

    ensemble_weight_source='validation',

    internal_deadline='disabled',

    exact_cross_split_duplicates=len(overlap),

    cnn_validation_accuracy=float(

        cnn_results['Accuracy']
    ),

    ensemble_validation_accuracy=float(

        ensemble_results['Accuracy']
    ),

    tensorflow_version=tf.__version__,

    session_elapsed_minutes=(

        time.monotonic()-START

    )/60
)

atomic_json(

    OUT / 'run_config.json',

    config
)

# ---------------- FILE INVENTORY ----------------

inventory = []

for p in sorted(OUT.rglob('*')):

    if p.is_file():

        inventory.append(dict(

            File=str(p.relative_to(OUT)),

            Size_MB=round(

                p.stat().st_size/1e6,

                4
            )
        ))

table(

    pd.DataFrame(inventory),

    'output_file_inventory.csv'
)

# ---------------- CREATE ZIP ----------------

zip_path = shutil.make_archive(

    str(

        ROOT / RUN_ID

        / 'paper_replication_outputs'
    ),

    'zip',

    OUT
)

# ---------------- FINAL SUMMARY ----------------

print('\n'+'='*65)

print('FINAL RESEARCH REPLICATION SUMMARY')

print('='*65)

print(

    'CNN epochs:',

    e1+e2,

    '/',

    EPOCHS
)

print(

    'CNN validation accuracy:',

    round(cnn_results['Accuracy'], 4),

    '%'
)

print(

    'Ensemble validation accuracy:',

    round(ensemble_results['Accuracy'], 4),

    '%'
)

print(

    'Independent complete:',

    config['independent_complete']
)

print(

    'Ablation complete:',

    config['ablation_complete']
)

print(

    'Early experiments complete:',

    config['early_experiments_complete']
)

print(

    'TFLite export verified:',

    config['tflite_complete']
)

print(

    'Current session elapsed minutes:',

    round(

        (time.monotonic()-START)/60,

        2
    )
)

print('Figures:', FIG)

print('Tables:', TAB)

print('Checkpoints:', CK)

print('ZIP output:', zip_path)

print('='*65)

# Optional: download the output ZIP to your PC.

# from google.colab import files
# files.download(zip_path)

