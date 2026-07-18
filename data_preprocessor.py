import numpy as np
from collections import Counter
from config import CONFIG
from feature_engineering import (
    create_rich_special_sequences,
    create_rich_lo2so_sequences,
    build_special_features
)


def parse_opencode(opencode_str):
    parts = opencode_str.split('|')
    all_numbers = []
    for part in parts:
        for num in part.split(','):
            num = num.strip()
            if num:
                all_numbers.append(num)
    return all_numbers


def extract_lo2so_numbers(opencode_str):
    numbers = parse_opencode(opencode_str)
    lo2so = []
    for num in numbers:
        if len(num) >= 2:
            lo2so.append(num[-2:])
    return lo2so


def get_special_last_digit(special_formatted):
    if special_formatted and len(special_formatted) > 0:
        return int(special_formatted[-1])
    return None


def to_binary_vector(lo2so_list):
    bv = np.zeros(100, dtype=np.float32)
    for num_str in lo2so_list:
        bv[int(num_str)] = 1.0
    return bv


def extract_features_targets(data_store, code):
    records = data_store.get(code, {})
    if not records:
        return None, None, None

    sorted_expects = sorted(records.keys(), key=lambda x: int(x))

    special_digits = []
    lo2so_lists = []
    timestamps = []

    for exp in sorted_expects:
        rec = records[exp]
        sd = get_special_last_digit(rec.get('special_formatted', []))
        lo2so = extract_lo2so_numbers(rec.get('opencode', ''))
        ts = rec.get('opentimestamp', 0)

        if sd is not None and len(lo2so) == 27:
            special_digits.append(sd)
            lo2so_lists.append(lo2so)
            timestamps.append(ts)

    if len(special_digits) < CONFIG['sequence_length'] + 1:
        return None, None, None

    return (
        np.array(special_digits, dtype=np.int32),
        lo2so_lists,
        timestamps
    )


def create_special_sequences(special_digits, timestamps=None, seq_len=None):
    return create_rich_special_sequences(special_digits, timestamps, seq_len)


def create_lo2so_sequences(lo2so_lists, timestamps=None, seq_len=None):
    return create_rich_lo2so_sequences(lo2so_lists, timestamps, seq_len)


def get_latest_sequences(data_store, code, seq_len=None):
    if seq_len is None:
        seq_len = CONFIG['sequence_length']
    records = data_store.get(code, {})
    if not records:
        return None, None

    sorted_expects = sorted(records.keys(), key=lambda x: int(x))
    if len(sorted_expects) < seq_len + 1:
        return None, None

    special_digits = []
    lo2so_lists = []
    timestamps = []

    for exp in sorted_expects:
        rec = records[exp]
        sd = get_special_last_digit(rec.get('special_formatted', []))
        lo2so = extract_lo2so_numbers(rec.get('opencode', ''))
        ts = rec.get('opentimestamp', 0)
        if sd is not None and len(lo2so) == 27:
            special_digits.append(sd)
            lo2so_lists.append(lo2so)
            timestamps.append(ts)

    if len(special_digits) < seq_len:
        return None, None

    special_input, _ = create_rich_special_sequences(
        np.array(special_digits), timestamps, seq_len
    )
    lo2so_input, _ = create_rich_lo2so_sequences(
        lo2so_lists, timestamps, seq_len
    )

    if special_input is None or lo2so_input is None:
        return None, None

    return special_input[-1:], lo2so_input[-1:]
