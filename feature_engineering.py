import numpy as np
from collections import Counter
from config import CONFIG


def compute_frequency_features(digits, window=20):
    freq = np.zeros(10, dtype=np.float32)
    recent = digits[-window:]
    for d in recent:
        freq[d] += 1
    freq /= len(recent)
    return freq


def compute_gap_features(digits):
    gaps = np.zeros(10, dtype=np.float32)
    for d in range(10):
        positions = [i for i, x in enumerate(digits) if x == d]
        if len(positions) >= 2:
            diffs = [positions[j] - positions[j-1] for j in range(1, len(positions))]
            gaps[d] = np.mean(diffs)
        else:
            gaps[d] = len(digits)
    return gaps / len(digits)


def compute_streak_features(digits):
    features = np.zeros(20, dtype=np.float32)
    if len(digits) == 0:
        return features

    streak = 1
    streak_type = digits[-1]
    for i in range(len(digits) - 2, -1, -1):
        if digits[i] == streak_type:
            streak += 1
        else:
            break
    features[0] = streak / len(digits)
    features[1] = streak_type / 10.0

    last_5 = digits[-5:] if len(digits) >= 5 else digits
    unique = len(set(last_5))
    features[2] = unique / 10.0

    last_10 = digits[-10:] if len(digits) >= 10 else digits
    for d in range(10):
        features[3 + d] = last_10.count(d) / len(last_10)

    return features


def compute_positional_features(digits):
    features = np.zeros(30, dtype=np.float32)

    for pos in range(min(3, len(digits))):
        d = digits[-(pos+1)]
        features[pos * 10 + d] = 1.0

    for i in range(10):
        count = sum(1 for d in digits[-20:] if d == i)
        features[30 - 10 + i] = count / 20.0

    return features


def compute_time_features(opentimestamp):
    if opentimestamp == 0:
        return np.zeros(8, dtype=np.float32)

    from datetime import datetime
    dt = datetime.fromtimestamp(opentimestamp)
    features = np.zeros(8, dtype=np.float32)
    features[0] = dt.hour / 24.0
    features[1] = dt.minute / 60.0
    features[2] = dt.weekday() / 7.0
    features[3] = dt.day / 31.0
    features[4] = (dt.hour * 60 + dt.minute) / 1440.0
    features[5] = 1.0 if dt.weekday() < 5 else 0.0
    features[6] = dt.hour / 12.0
    features[7] = dt.minute / 30.0

    return features


def build_special_features(special_digits, timestamps=None):
    n = len(special_digits)
    freq_feat = compute_frequency_features(special_digits, window=20)
    gap_feat = compute_gap_features(special_digits)
    streak_feat = compute_streak_features(special_digits)
    pos_feat = compute_positional_features(special_digits)

    base_features = np.concatenate([freq_feat, gap_feat, streak_feat, pos_feat])
    feature_dim = len(base_features)

    return feature_dim


def create_rich_special_sequences(special_digits, timestamps=None, seq_len=None):
    if seq_len is None:
        seq_len = CONFIG['sequence_length']
    n = len(special_digits)
    if n <= seq_len:
        return None, None

    test_feat_dim = build_special_features(special_digits)
    onehot_dim = 10
    total_feat_dim = onehot_dim + test_feat_dim

    X, y = [], []
    for i in range(seq_len, n):
        seq = special_digits[i - seq_len:i]
        target = special_digits[i]

        onehot_seq = np.eye(10, dtype=np.float32)[seq]

        freq_feat = compute_frequency_features(special_digits[:i], window=20)
        gap_feat = compute_gap_features(special_digits[:i])
        streak_feat = compute_streak_features(special_digits[:i])
        pos_feat = compute_positional_features(special_digits[:i])
        context_feat = np.concatenate([freq_feat, gap_feat, streak_feat, pos_feat])

        context_matrix = np.tile(context_feat, (seq_len, 1))
        rich_seq = np.concatenate([onehot_seq, context_matrix], axis=1)

        X.append(rich_seq)
        y.append(np.eye(10, dtype=np.float32)[target])

    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)


def compute_lo2so_frequency(lo2so_lists, window=20):
    freq = np.zeros(100, dtype=np.float32)
    recent = lo2so_lists[-window:] if len(lo2so_lists) >= window else lo2so_lists
    for nums in recent:
        for n in nums:
            if 0 <= int(n) < 100:
                freq[int(n)] += 1
    freq /= max(len(recent), 1)
    return freq


def compute_lo2so_gaps(lo2so_lists):
    gaps = np.zeros(100, dtype=np.float32)
    for num in range(100):
        num_str = f'{num:02d}'
        positions = [i for i, nums in enumerate(lo2so_lists) if num_str in nums]
        if len(positions) >= 2:
            diffs = [positions[j] - positions[j-1] for j in range(1, len(positions))]
            gaps[num] = np.mean(diffs)
        else:
            gaps[num] = len(lo2so_lists)
    return gaps / max(len(lo2so_lists), 1)


def compute_lo2so_cooccurrence(lo2so_lists, window=20):
    recent = lo2so_lists[-window:] if len(lo2so_lists) >= window else lo2so_lists
    cooc = np.zeros(100, dtype=np.float32)

    all_nums = set()
    for nums in recent:
        for n in nums:
            all_nums.add(n)

    for nums in recent:
        for n in nums:
            if 0 <= int(n) < 100:
                cooc[int(n)] += 1

    cooc /= max(len(recent), 1)
    return cooc


def create_rich_lo2so_sequences(lo2so_lists, timestamps=None, seq_len=None):
    if seq_len is None:
        seq_len = CONFIG['sequence_length']
    n = len(lo2so_lists)
    if n <= seq_len:
        return None, None

    binary_dim = 100
    context_dim = 300
    total_dim = binary_dim + context_dim

    X, y = [], []
    for i in range(seq_len, n):
        seq_lists = lo2so_lists[i - seq_len:i]
        target_list = lo2so_lists[i]

        binary_seq = np.zeros((seq_len, binary_dim), dtype=np.float32)
        for j, nums in enumerate(seq_lists):
            for n_str in nums:
                if 0 <= int(n_str) < 100:
                    binary_seq[j, int(n_str)] = 1.0

        freq_feat = compute_lo2so_frequency(lo2so_lists[:i], window=20)
        gap_feat = compute_lo2so_gaps(lo2so_lists[:i])
        cooc_feat = compute_lo2so_cooccurrence(lo2so_lists[:i], window=20)
        context_feat = np.concatenate([freq_feat, gap_feat, cooc_feat])

        context_matrix = np.tile(context_feat, (seq_len, 1))
        rich_seq = np.concatenate([binary_seq, context_matrix], axis=1)

        target_vec = np.zeros(binary_dim, dtype=np.float32)
        for n_str in target_list:
            if 0 <= int(n_str) < 100:
                target_vec[int(n_str)] = 1.0

        X.append(rich_seq)
        y.append(target_vec)

    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)
