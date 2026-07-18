import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Model, load_model as tf_load_model
from tensorflow.keras.layers import (
    Input, LSTM, GRU, Dense, Dropout, BatchNormalization, LayerNormalization,
    Bidirectional, Attention, Concatenate, Flatten, Reshape,
    GlobalAveragePooling1D, GlobalMaxPooling1D, Multiply, Add,
    MultiHeadAttention, Layer
)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.regularizers import l2
from config import CONFIG


class TransformerBlock(Layer):
    def __init__(self, d_model, num_heads, ff_dim, dropout=0.1, **kwargs):
        super().__init__(**kwargs)
        self.d_model = d_model
        self.num_heads = num_heads
        self.ff_dim = ff_dim
        self.dropout_rate = dropout
        self.att = MultiHeadAttention(num_heads=num_heads, key_dim=d_model // num_heads)
        self.ffn = tf.keras.Sequential([
            Dense(ff_dim, activation='gelu'),
            Dense(d_model),
        ])
        self.ln1 = LayerNormalization()
        self.ln2 = LayerNormalization()
        self.drop1 = Dropout(dropout)
        self.drop2 = Dropout(dropout)

    def call(self, x, training=False):
        attn_output = self.att(x, x)
        attn_output = self.drop1(attn_output, training=training)
        x = self.ln1(x + attn_output)
        ffn_output = self.ffn(x)
        ffn_output = self.drop2(ffn_output, training=training)
        x = self.ln2(x + ffn_output)
        return x


def attention_pooling(x):
    avg_pool = GlobalAveragePooling1D()(x)
    max_pool = GlobalMaxPooling1D()(x)
    concat = Concatenate()([avg_pool, max_pool])
    return concat


def res_block(x, units, name_prefix):
    shortcut = x
    x = Dense(units, kernel_regularizer=l2(1e-4), name=f'{name_prefix}_dense')(x)
    x = LayerNormalization(name=f'{name_prefix}_ln')(x)
    x = Dropout(CONFIG['dropout_rate'] * 0.5, name=f'{name_prefix}_drop')(x)
    if shortcut.shape[-1] != units:
        shortcut = Dense(units, kernel_regularizer=l2(1e-4), name=f'{name_prefix}_proj')(shortcut)
    x = Add(name=f'{name_prefix}_add')([shortcut, x])
    return x


def build_special_prize_model(seq_len=None, feat_dim=None):
    if seq_len is None:
        seq_len = CONFIG['sequence_length']
    if feat_dim is None:
        feat_dim = CONFIG.get('special_feat_dim', 10)

    inp = Input(shape=(seq_len, feat_dim), name='special_input')

    x = Bidirectional(GRU(256, return_sequences=True, kernel_regularizer=l2(1e-4)), name='special_gru_1')(inp)
    x = LayerNormalization(name='special_ln_1')(x)
    x = Dropout(CONFIG['dropout_rate'], name='special_dropout_1')(x)

    x = Bidirectional(LSTM(128, return_sequences=True, kernel_regularizer=l2(1e-4)), name='special_lstm_1')(x)
    x = LayerNormalization(name='special_ln_2')(x)
    x = Dropout(CONFIG['dropout_rate'], name='special_dropout_2')(x)

    x = Bidirectional(GRU(64, return_sequences=True, kernel_regularizer=l2(1e-4)), name='special_gru_2')(x)
    x = LayerNormalization(name='special_ln_3')(x)
    x = Dropout(CONFIG['dropout_rate'] * 0.8, name='special_dropout_3')(x)

    transformer_out = TransformerBlock(128, 4, 256, CONFIG['dropout_rate'])(x)
    transformer_out = TransformerBlock(128, 4, 256, CONFIG['dropout_rate'])(transformer_out)

    pooled = attention_pooling(transformer_out)
    x = res_block(pooled, 128, 'special_res_1')
    x = res_block(x, 64, 'special_res_2')
    x = Dropout(CONFIG['dropout_rate'] * 0.3, name='special_dropout_final')(x)

    out = Dense(10, activation='softmax', name='special_output')(x)
    model = Model(inputs=inp, outputs=out, name='special_prize_model')
    model.compile(
        optimizer=Adam(learning_rate=CONFIG['learning_rate'], clipnorm=1.0),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    return model


def build_lo2so_model(seq_len=None, feat_dim=None):
    if seq_len is None:
        seq_len = CONFIG['sequence_length']
    if feat_dim is None:
        feat_dim = CONFIG.get('lo2so_feat_dim', 400)

    inp = Input(shape=(seq_len, feat_dim), name='lo2so_input')

    x = Bidirectional(GRU(256, return_sequences=True, kernel_regularizer=l2(1e-4)), name='lo2so_gru_1')(inp)
    x = LayerNormalization(name='lo2so_ln_1')(x)
    x = Dropout(CONFIG['dropout_rate'], name='lo2so_dropout_1')(x)

    x = LSTM(128, return_sequences=True, kernel_regularizer=l2(1e-4), name='lo2so_lstm_1')(x)
    x = LayerNormalization(name='lo2so_ln_2')(x)
    x = Dropout(CONFIG['dropout_rate'], name='lo2so_dropout_2')(x)

    x = GRU(64, return_sequences=False, kernel_regularizer=l2(1e-4), name='lo2so_gru_2')(x)
    x = LayerNormalization(name='lo2so_ln_3')(x)
    x = Dropout(CONFIG['dropout_rate'] * 0.8, name='lo2so_dropout_3')(x)

    x = res_block(x, 128, 'lo2so_res_1')
    x = res_block(x, 64, 'lo2so_res_2')
    x = Dropout(CONFIG['dropout_rate'] * 0.5, name='lo2so_dropout_4')(x)

    out = Dense(100, activation='sigmoid', name='lo2so_output')(x)
    model = Model(inputs=inp, outputs=out, name='lo2so_model')
    model.compile(
        optimizer=Adam(learning_rate=CONFIG['learning_rate'], clipnorm=1.0),
        loss='binary_crossentropy',
        metrics=['accuracy']
    )
    return model


def load_special_model(path=None):
    if path is None:
        path = CONFIG['special_model_path']
    return tf_load_model(path, compile=False)


def load_lo2so_model(path=None):
    if path is None:
        path = CONFIG['lo2so_model_path']
    return tf_load_model(path, compile=False)
