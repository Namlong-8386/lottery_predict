import os
import logging
import numpy as np
from collections import Counter
from config import CONFIG
from data_collector import load_raw_data
from data_preprocessor import (
    extract_features_targets, get_latest_sequences, extract_lo2so_numbers
)
from models import load_special_model, load_lo2so_model
from feature_engineering import (
    compute_frequency_features,
    compute_gap_features,
    compute_streak_features,
    compute_lo2so_frequency,
    compute_lo2so_gaps,
    compute_lo2so_cooccurrence
)

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def get_statistical_special_predictions(special_digits, top_k=10):
    if len(special_digits) < 10:
        return None

    predictions = []

    freq = compute_frequency_features(special_digits, window=20)
    for d in range(10):
        predictions.append({
            'number': f'{d:02d}',
            'digit': d,
            'probability': round(freq[d] * 100, 2),
            'source': 'frequency'
        })

    gap = compute_gap_features(special_digits)
    gap_inv = 1.0 / (gap + 0.01)
    gap_inv /= gap_inv.sum()
    for d in range(10):
        predictions.append({
            'number': f'{d:02d}',
            'digit': d,
            'probability': round(gap_inv[d] * 100, 2),
            'source': 'gap'
        })

    streak = compute_streak_features(special_digits)
    streak_digit = int(streak[1] * 10)
    streak_len = streak[0] * len(special_digits)
    if streak_len > 1:
        predictions.append({
            'number': f'{streak_digit:02d}',
            'digit': streak_digit,
            'probability': min(95.0, round(30.0 + streak_len * 5, 2)),
            'source': 'streak'
        })

    return predictions


def get_statistical_lo2so_predictions(lo2so_lists, top_k=10):
    if len(lo2so_lists) < 10:
        return None

    predictions = []

    freq = compute_lo2so_frequency(lo2so_lists, window=20)
    freq_sorted = np.argsort(freq)[::-1][:top_k]
    for num in freq_sorted:
        predictions.append({
            'number': f'{num:02d}',
            'probability': round(freq[num] * 100, 2),
            'source': 'frequency'
        })

    gap = compute_lo2so_gaps(lo2so_lists)
    gap_inv = 1.0 / (gap + 0.01)
    gap_sorted = np.argsort(gap_inv)[::-1][:top_k]
    for num in gap_sorted:
        predictions.append({
            'number': f'{num:02d}',
            'probability': round(gap_inv[num] * 100, 2),
            'source': 'gap'
        })

    return predictions


def ensemble_special_predictions(model_preds, stat_preds, top_k=5):
    scores = {}

    for p in model_preds:
        d = p['digit']
        if d not in scores:
            scores[d] = {'digit': d, 'model_score': 0, 'stat_score': 0, 'count': 0}
        scores[d]['model_score'] += p['probability']
        scores[d]['count'] += 1

    if stat_preds:
        for p in stat_preds:
            d = p['digit']
            if d not in scores:
                scores[d] = {'digit': d, 'model_score': 0, 'stat_score': 0, 'count': 0}
            scores[d]['stat_score'] += p['probability']
            scores[d]['count'] += 1

    model_weight = CONFIG.get('ensemble_model_weight', 0.6)
    stat_weight = CONFIG.get('ensemble_stat_weight', 0.4)

    results = []
    for d, s in scores.items():
        final_score = (s['model_score'] * model_weight + s['stat_score'] * stat_weight)
        results.append({
            'number': f'{d:02d}',
            'digit': d,
            'probability': round(min(99.0, final_score), 2)
        })

    results.sort(key=lambda x: x['probability'], reverse=True)
    return results[:top_k]


def ensemble_lo2so_predictions(model_preds, stat_preds, top_k=10):
    scores = {}

    if model_preds:
        for p in model_preds:
            n = int(p['number'])
            if n not in scores:
                scores[n] = {'number': n, 'model_score': 0, 'stat_score': 0}
            scores[n]['model_score'] += p['probability']

    if stat_preds:
        for p in stat_preds:
            n = int(p['number'])
            if n not in scores:
                scores[n] = {'number': n, 'model_score': 0, 'stat_score': 0}
            scores[n]['stat_score'] += p['probability']

    model_weight = CONFIG.get('ensemble_model_weight', 0.6)
    stat_weight = CONFIG.get('ensemble_stat_weight', 0.4)

    results = []
    for n, s in scores.items():
        final_score = (s['model_score'] * model_weight + s['stat_score'] * stat_weight)
        results.append({
            'number': f'{n:02d}',
            'probability': round(min(99.0, final_score), 2)
        })

    results.sort(key=lambda x: x['probability'], reverse=True)
    return results[:top_k]


def predict_special_last_digit(num_predictions=5):
    special_path = CONFIG['special_model_path']
    if not os.path.exists(special_path):
        logger.error(f"Special model not found at {special_path}")
        return None

    data_store = load_raw_data()
    code = CONFIG['codes'][0]
    special_input, _ = get_latest_sequences(data_store, code)

    if special_input is None:
        logger.error("Not enough data for prediction")
        return None

    model = load_special_model(special_path)
    probs = model.predict(special_input, verbose=0)[0]

    model_preds = []
    for i in range(10):
        model_preds.append({
            'number': f'{i:02d}',
            'digit': i,
            'probability': round(float(probs[i]) * 100, 2)
        })

    records = data_store.get(code, {})
    sorted_expects = sorted(records.keys(), key=lambda x: int(x))
    special_digits = []
    for exp in sorted_expects:
        rec = records[exp]
        sd_raw = rec.get('special_formatted', [])
        if sd_raw and len(sd_raw) > 0:
            try:
                special_digits.append(int(sd_raw[-1]))
            except (ValueError, TypeError):
                pass

    stat_preds = get_statistical_special_predictions(special_digits)
    ensemble = ensemble_special_predictions(model_preds, stat_preds, num_predictions)

    return ensemble


def predict_lo2so(num_predictions=10):
    lo2so_path = CONFIG['lo2so_model_path']
    if not os.path.exists(lo2so_path):
        logger.error(f"Lo2so model not found at {lo2so_path}")
        return None

    data_store = load_raw_data()
    code = CONFIG['codes'][0]
    _, lo2so_input = get_latest_sequences(data_store, code)

    if lo2so_input is None:
        logger.error("Not enough data for prediction")
        return None

    model = load_lo2so_model(lo2so_path)
    probs = model.predict(lo2so_input, verbose=0)[0]

    model_preds = []
    for i in range(100):
        model_preds.append({
            'number': f'{i:02d}',
            'probability': round(float(probs[i]) * 100, 2)
        })

    records = data_store.get(code, {})
    sorted_expects = sorted(records.keys(), key=lambda x: int(x))
    lo2so_lists = []
    for exp in sorted_expects:
        rec = records[exp]
        lo2so = extract_lo2so_numbers(rec.get('opencode', ''))
        if len(lo2so) == 27:
            lo2so_lists.append(lo2so)

    stat_preds = get_statistical_lo2so_predictions(lo2so_lists)
    ensemble = ensemble_lo2so_predictions(model_preds, stat_preds, num_predictions)

    return ensemble


def predict_xien2(num_pairs=5, top_numbers=6):
    lo2so_preds = predict_lo2so(top_numbers)
    if lo2so_preds is None:
        return None

    base_numbers = [p['number'] for p in lo2so_preds]
    pairs = []
    for i in range(len(base_numbers)):
        for j in range(i + 1, len(base_numbers)):
            n1, n2 = base_numbers[i], base_numbers[j]
            prob1 = lo2so_preds[i]['probability']
            prob2 = lo2so_preds[j]['probability']
            joint_prob = round(prob1 * prob2 / 100, 2)
            pairs.append({
                'pair': f'{n1}/{n2}',
                'number1': n1,
                'number2': n2,
                'probability': joint_prob
            })

    pairs.sort(key=lambda x: x['probability'], reverse=True)
    return pairs[:num_pairs]


def predict_all(special_count=5, lo2so_count=10, xien2_count=5):
    special = predict_special_last_digit(special_count)
    lo2so = predict_lo2so(lo2so_count)
    xien2 = predict_xien2(xien2_count)

    return {
        'special_last_digit': special,
        'lo2so': lo2so,
        'xien2': xien2,
    }


def analyze_hot_cold(recent_draws=50):
    data_store = load_raw_data()
    code = CONFIG['codes'][0]
    records = data_store.get(code, {})
    if not records:
        return None

    sorted_expects = sorted(records.keys(), key=lambda x: int(x), reverse=True)
    recent = sorted_expects[:recent_draws]

    lo2so_counter = Counter()
    for exp in recent:
        rec = records[exp]
        lo2so = extract_lo2so_numbers(rec.get('opencode', ''))
        lo2so_counter.update(lo2so)

    all_nums = [f'{i:02d}' for i in range(100)]
    freq = {num: lo2so_counter.get(num, 0) for num in all_nums}
    sorted_freq = sorted(freq.items(), key=lambda x: x[1], reverse=True)

    hot = [{'number': n, 'count': c} for n, c in sorted_freq[:10]]
    cold = [{'number': n, 'count': c} for n, c in sorted_freq[-10:] if c == 0 or c <= 1]

    return {'hot': hot, 'cold': cold}
