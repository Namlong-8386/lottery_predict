import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

CONFIG = {
    'api_url': 'https://hay88bot.com/server/lottery/call',
    'codes': ['mb45g', 'mb75g'],
    'per_page': 200,
    'max_backfill_pages': 10,
    'raw_data_file': os.path.join(BASE_DIR, 'data', 'raw_data.json'),
    'special_model_path': os.path.join(BASE_DIR, 'saved_models', 'special_prize.h5'),
    'lo2so_model_path': os.path.join(BASE_DIR, 'saved_models', 'lo2so.h5'),
    'sequence_length': 40,
    'special_epochs': 200,
    'lo2so_epochs': 200,
    'batch_size': 64,
    'validation_split': 0.2,
    'poll_interval': 30,
    'min_data_for_training': 300,
    'retrain_after_new': 50,
    'learning_rate': 0.001,
    'min_learning_rate': 1e-6,
    'lstm_units_special': [256, 128, 64],
    'lstm_units_lo2so': [256, 128, 64],
    'dropout_rate': 0.4,
    'prediction_threshold': 0.3,
    'early_stop_patience': 50,
    'reduce_lr_patience': 20,
    'reduce_lr_factor': 0.5,
    'gradient_clip': 1.0,
    'ensemble_model_weight': 0.6,
    'ensemble_stat_weight': 0.4,
}
