import os
import logging
import numpy as np
from datetime import datetime
from config import CONFIG
from data_collector import load_raw_data
from data_preprocessor import (
    extract_features_targets, create_special_sequences, create_lo2so_sequences
)
from models import build_special_prize_model, build_lo2so_model
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint, CSVLogger

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def get_class_weights(y):
    n_samples = len(y)
    n_classes = y.shape[1]
    class_counts = np.sum(y, axis=0)
    weights = {}
    for i in range(n_classes):
        if class_counts[i] == 0:
            weights[i] = 1.0
        else:
            weights[i] = n_samples / (n_classes * class_counts[i])
    return weights


def shuffle_together(X, y):
    idx = np.random.permutation(len(X))
    return X[idx], y[idx]


def train_special_model(data_store, code):
    special_path = CONFIG['special_model_path']
    os.makedirs(os.path.dirname(special_path), exist_ok=True)

    special_digits, _, timestamps = extract_features_targets(data_store, code)
    if special_digits is None:
        logger.warning(f"Not enough data for special model ({code})")
        return False

    X, y = create_special_sequences(special_digits, timestamps)
    if X is None or len(X) < CONFIG['sequence_length']:
        logger.warning(f"Too few sequences for special model: {len(X) if X is not None else 0}")
        return False

    X, y = shuffle_together(X, y)
    logger.info(f"Special model: {len(X)} sequences, shape {X.shape}")
    logger.info(f"  Feature dim: {X.shape[2]}")

    class_weights = get_class_weights(y)
    logger.info(f"  Class weights: {{{', '.join(f'{k}:{v:.2f}' for k,v in sorted(class_weights.items()))}}}")

    feat_dim = X.shape[2]
    CONFIG['special_feat_dim'] = feat_dim
    model = build_special_prize_model(feat_dim=feat_dim)
    logger.info(f"  Params: {model.count_params():,}")

    callbacks = [
        EarlyStopping(
            monitor='val_loss',
            patience=CONFIG['early_stop_patience'],
            restore_best_weights=True,
            verbose=1
        ),
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=CONFIG['reduce_lr_factor'],
            patience=CONFIG['reduce_lr_patience'],
            min_lr=CONFIG['min_learning_rate'],
            verbose=1
        ),
    ]

    history = model.fit(
        X, y,
        epochs=CONFIG['special_epochs'],
        batch_size=CONFIG['batch_size'],
        validation_split=CONFIG['validation_split'],
        class_weight=class_weights,
        callbacks=callbacks,
        verbose=1
    )

    best_val_acc = max(history.history['val_accuracy'])
    best_val_loss = min(history.history['val_loss'])
    final_train_loss = history.history['loss'][-1]
    logger.info(f"Special model done - train_loss: {final_train_loss:.4f}, val_loss: {best_val_loss:.4f}, val_acc: {best_val_acc:.4f}")

    model.save(special_path)
    logger.info(f"Saved to {special_path}")
    return True


def train_lo2so_model(data_store, code):
    lo2so_path = CONFIG['lo2so_model_path']
    os.makedirs(os.path.dirname(lo2so_path), exist_ok=True)

    _, lo2so_lists, timestamps = extract_features_targets(data_store, code)
    if lo2so_lists is None:
        logger.warning(f"Not enough data for lo2so model ({code})")
        return False

    X, y = create_lo2so_sequences(lo2so_lists, timestamps)
    if X is None or len(X) < CONFIG['sequence_length']:
        logger.warning(f"Too few sequences for lo2so model: {len(X) if X is not None else 0}")
        return False

    X, y = shuffle_together(X, y)
    logger.info(f"Lo2so model: {len(X)} sequences, shape {X.shape}")
    logger.info(f"  Feature dim: {X.shape[2]}")

    feat_dim = X.shape[2]
    CONFIG['lo2so_feat_dim'] = feat_dim
    model = build_lo2so_model(feat_dim=feat_dim)
    logger.info(f"  Params: {model.count_params():,}")

    callbacks = [
        EarlyStopping(
            monitor='val_loss',
            patience=CONFIG['early_stop_patience'],
            restore_best_weights=True,
            verbose=1
        ),
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=CONFIG['reduce_lr_factor'],
            patience=CONFIG['reduce_lr_patience'],
            min_lr=CONFIG['min_learning_rate'],
            verbose=1
        ),
    ]

    history = model.fit(
        X, y,
        epochs=CONFIG['lo2so_epochs'],
        batch_size=CONFIG['batch_size'],
        validation_split=CONFIG['validation_split'],
        callbacks=callbacks,
        verbose=1
    )

    best_val_acc = max(history.history['val_accuracy'])
    best_val_loss = min(history.history['val_loss'])
    final_train_loss = history.history['loss'][-1]
    logger.info(f"Lo2so model done - train_loss: {final_train_loss:.4f}, val_loss: {best_val_loss:.4f}, val_acc: {best_val_acc:.4f}")

    model.save(lo2so_path)
    logger.info(f"Saved to {lo2so_path}")
    return True


def train_all(code=None):
    if code is None:
        code = CONFIG['codes'][0]
    data_store = load_raw_data()
    total = sum(len(v) for v in data_store.values())
    logger.info(f"Training with {total} total records")

    if total < CONFIG['min_data_for_training']:
        logger.warning(f"Need {CONFIG['min_data_for_training']}, have {total}")
        return False

    ok_special = train_special_model(data_store, code)
    ok_lo2so = train_lo2so_model(data_store, code)

    if ok_special and ok_lo2so:
        logger.info("All models trained successfully")
        return True
    return False


if __name__ == '__main__':
    train_all()
