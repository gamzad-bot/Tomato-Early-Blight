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

SEED = 43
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

RUN_ID = 'seed43'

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

rng = np.random.default_rng(42)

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
    r = np.random.default_rng(42)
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

for split_seed in range(42, 42 + 1000):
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

rng = np.random.default_rng(42)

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


original_manifest = pd.read_csv(
    ROOT / "full_replication_100epochs_cpu"
    / "outputs/tables/dataset_manifest.csv"
)

new_manifest = pd.read_csv(
    TAB / "dataset_manifest.csv"
)

pd.testing.assert_frame_equal(
    original_manifest,
    new_manifest
)

assert manifest == "a8970beb902978cb"
assert len(Xtr) == 1585
assert len(Xva) == 397
assert not overlap

print("ORIGINAL DATASET AND SPLIT VERIFIED")
print("TRAINING SEED:", SEED)

assert not tf.config.list_physical_devices("GPU")
assert tf.__version__ == "2.10.1"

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



assert e1 + e2 == 100
assert eb == 10

model.save_weights(
    OUT / "final_cnn.weights.h5"
)

joblib.dump(
    (clfs, W),
    OUT / "final_ensemble_classifiers.joblib"
)

atomic_json(
    OUT / "seed_complete.json",
    {
        "seed": SEED,
        "dataset_manifest": manifest,
        "epochs": e1 + e2,
        "baseline_epochs": eb,
        "validation_images": len(yva),
        "completed": True
    }
)

print("SEED", SEED, "COMPLETED SUCCESSFULLY")
