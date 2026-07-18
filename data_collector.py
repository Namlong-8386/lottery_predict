import requests
import json
import time
import os
import logging
from datetime import datetime
from config import CONFIG

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def fetch_data(code, page=1, per_page=None):
    if per_page is None:
        per_page = CONFIG['per_page']
    url = CONFIG['api_url']
    payload = {
        'per_page': per_page,
        'page': page,
        'code': code
    }
    headers = {'Content-Type': 'application/json'}
    try:
        resp = requests.post(url, json=payload, headers=headers, timeout=15)
        resp.raise_for_status()
        result = resp.json()
        if result.get('code') == 200 and 'data' in result:
            return result['data']
        else:
            logger.warning(f"API returned non-200 code: {result.get('code')} for {code}")
            return []
    except requests.exceptions.RequestException as e:
        logger.error(f"Request failed for {code} page {page}: {e}")
        return []


def load_raw_data():
    path = CONFIG['raw_data_file']
    if os.path.exists(path):
        with open(path, 'r', encoding='utf-8') as f:
            return json.load(f)
    return {}


def save_raw_data(data):
    path = CONFIG['raw_data_file']
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def collect_once(data_store=None):
    if data_store is None:
        data_store = load_raw_data()

    new_count = 0
    for code in CONFIG['codes']:
        if code not in data_store:
            data_store[code] = {}

        existing_expects = set(data_store[code].keys())
        records_found = True
        page = 1

        while records_found and page <= 10:
            records = fetch_data(code, page=page)
            if not records:
                records_found = False
                break

            for record in records:
                expect = str(record.get('expect', ''))
                if not expect or expect in existing_expects:
                    continue
                data_store[code][expect] = {
                    'expect': expect,
                    'opencode': record.get('opencode', ''),
                    'special_formatted': record.get('special_formatted', []),
                    'num_formatted': record.get('num_formatted', []),
                    'opentimestamp': record.get('opentimestamp', 0),
                    'opentime': record.get('opentime', ''),
                }
                existing_expects.add(expect)
                new_count += 1

            page += 1

    if new_count > 0:
        save_raw_data(data_store)
        logger.info(f"Collected {new_count} new records")
    else:
        logger.info("No new records found")

    return data_store, new_count


def backfill_historical():
    data_store = load_raw_data()
    total_new = 0

    for code in CONFIG['codes']:
        if code not in data_store:
            data_store[code] = {}

        existing_expects = set(data_store[code].keys())
        logger.info(f"Backfilling {code} - existing: {len(existing_expects)} records")

        for page in range(1, CONFIG['max_backfill_pages'] + 1):
            records = fetch_data(code, page=page)
            if not records:
                logger.info(f"  Page {page}: empty, stopping")
                break

            page_new = 0
            for record in records:
                expect = str(record.get('expect', ''))
                if not expect or expect in existing_expects:
                    continue
                data_store[code][expect] = {
                    'expect': expect,
                    'opencode': record.get('opencode', ''),
                    'special_formatted': record.get('special_formatted', []),
                    'num_formatted': record.get('num_formatted', []),
                    'opentimestamp': record.get('opentimestamp', 0),
                    'opentime': record.get('opentime', ''),
                }
                existing_expects.add(expect)
                page_new += 1

            total_new += page_new
            logger.info(f"  Page {page}: +{page_new} new records")
            time.sleep(0.5)

    if total_new > 0:
        save_raw_data(data_store)

    logger.info(f"Backfill complete: +{total_new} total new records")
    return data_store


def count_total_records(data_store):
    return sum(len(records) for records in data_store.values())


def collect_loop(once=False):
    logger.info("Starting data collection...")
    data_store = load_raw_data()
    initial_count = count_total_records(data_store)
    logger.info(f"Existing records: {initial_count}")

    if initial_count < CONFIG['min_data_for_training']:
        logger.info(f"Not enough data ({initial_count} < {CONFIG['min_data_for_training']}), backfilling historical data...")
        data_store = backfill_historical()

    if once:
        collect_once(data_store)
        total = count_total_records(data_store)
        logger.info(f"Collection done. Total records: {total}")
        return

    while True:
        try:
            _, new_count = collect_once(data_store)
            total = count_total_records(data_store)
            logger.info(f"Total records: {total}")
        except Exception as e:
            logger.error(f"Collection error: {e}")
        time.sleep(CONFIG['poll_interval'])


if __name__ == '__main__':
    collect_loop()
