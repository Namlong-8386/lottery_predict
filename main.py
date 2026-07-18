import sys
import os
import logging
from datetime import datetime

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def cmd_collect(args):
    from data_collector import collect_loop
    once = '--once' in args
    collect_loop(once=once)


def cmd_train(args):
    from trainer import train_all
    code = args[0] if args else None
    success = train_all(code)
    sys.exit(0 if success else 1)


def cmd_predict(args):
    from predictor import predict_all, analyze_hot_cold

    special_count = 5
    lo2so_count = 10
    xien2_count = 5

    i = 0
    while i < len(args):
        if args[i] == '--special' and i + 1 < len(args):
            special_count = int(args[i + 1])
            i += 2
        elif args[i] == '--lo2so' and i + 1 < len(args):
            lo2so_count = int(args[i + 1])
            i += 2
        elif args[i] == '--xien2' and i + 1 < len(args):
            xien2_count = int(args[i + 1])
            i += 2
        else:
            i += 1

    print('=' * 60)
    print(f'  LOTTERY PREDICTION - {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}')
    print('=' * 60)

    result = predict_all(special_count, lo2so_count, xien2_count)

    if result.get('special_last_digit'):
        print(f'\n[ SPECIAL PRIZE LAST DIGIT ] - Top {special_count}')
        print('-' * 40)
        for p in result['special_last_digit']:
            bar = '#' * int(p['probability'] / 5)
            print(f"  {p['number']}  ({p['probability']:5.1f}%) {bar}")

    if result.get('lo2so'):
        print(f'\n[ LO 2 SO 1K ] - Top {lo2so_count}')
        print('-' * 40)
        cols = 5
        for idx, p in enumerate(result['lo2so'], 1):
            bar = '#' * int(p['probability'] / 5)
            print(f"  {idx:2d}. {p['number']}  ({p['probability']:5.1f}%) {bar}")

    if result.get('xien2'):
        print(f'\n[ XIEN 2 ] - Top {xien2_count}')
        print('-' * 40)
        for idx, p in enumerate(result['xien2'], 1):
            print(f"  {idx:2d}. {p['pair']}  ({(p['probability']):5.1f}%)")

    stats = analyze_hot_cold()
    if stats:
        print(f'\n[ HOT/COLD STATS (last 50 draws) ]')
        print('-' * 40)
        hot_str = ', '.join([f"{h['number']}({h['count']})" for h in stats['hot']])
        cold_str = ', '.join([f"{c['number']}" for c in stats['cold']])
        print(f"  Hot:  {hot_str}")
        print(f"  Cold: {cold_str}")

    print('=' * 60)
    print('  Good luck!')
    print('=' * 60)


def cmd_retrain(args):
    from data_collector import load_raw_data, collect_once
    from trainer import train_all

    logger.info("Collecting latest data before retraining...")
    collect_once()
    logger.info("Starting retraining...")
    code = args[0] if args else None
    success = train_all(code)
    sys.exit(0 if success else 1)


def cmd_status(args):
    from data_collector import load_raw_data
    from config import CONFIG
    import os

    data_store = load_raw_data()
    total = sum(len(v) for v in data_store.values())

    print('=' * 50)
    print('  LOTTERY PREDICTION SYSTEM STATUS')
    print('=' * 50)
    print(f'  Total records:     {total}')
    for code, records in data_store.items():
        print(f'    - {code}: {len(records)} records')

    special_exists = os.path.exists(CONFIG['special_model_path'])
    lo2so_exists = os.path.exists(CONFIG['lo2so_model_path'])
    print(f'\n  Models:')
    print(f'    Special prize:   {"READY" if special_exists else "NOT TRAINED"}')
    print(f'    Lo 2 so:         {"READY" if lo2so_exists else "NOT TRAINED"}')
    print(f'\n  Config:')
    print(f'    Sequence length: {CONFIG["sequence_length"]}')
    print(f'    Poll interval:   {CONFIG["poll_interval"]}s')
    print(f'    Min training:    {CONFIG["min_data_for_training"]} records')
    print('=' * 50)


def print_help():
    print('''
LOTTERY PREDICTION SYSTEM - Usage
=================================
Commands:
  python main.py collect          Continuous data collection
  python main.py collect --once   Collect one batch then exit
  python main.py train            Train models on collected data
  python main.py predict          Make predictions (default)
  python main.py predict --special N --lo2so N --xien2 N   Custom prediction counts
  python main.py retrain          Collect + retrain in one step
  python main.py status           Show system status
  python main.py help             Show this help

Examples:
  python main.py predict
  python main.py predict --special 7 --lo2so 15 --xien2 10
  python main.py retrain
''')


def main():
    args = sys.argv[1:]
    if not args:
        cmd_predict([])
        return

    cmd = args[0]
    rest = args[1:]

    if cmd == 'collect':
        cmd_collect(rest)
    elif cmd == 'train':
        cmd_train(rest)
    elif cmd == 'predict':
        cmd_predict(rest)
    elif cmd == 'retrain':
        cmd_retrain(rest)
    elif cmd == 'status':
        cmd_status(rest)
    elif cmd in ('help', '--help', '-h'):
        print_help()
    else:
        print(f'Unknown command: {cmd}')
        print_help()


if __name__ == '__main__':
    main()
