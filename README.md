# Lottery Prediction System (Dự Đoán Xổ Số)

Hệ thống dự đoán xổ số Miền Bắc sử dụng Deep Learning (LSTM) với khả năng thu thập dữ liệu liên tục, tự động huấn luyện lại và dự đoán theo thời gian thực.

## Tính Năng Chính

| Tính năng | Mô tả |
|-----------|-------|
| **Số cuối giải đặc biệt** | Dự đoán chữ số cuối cùng (hàng đơn vị) của giải đặc biệt, trả về 4-7 số có xác suất cao nhất |
| **Số thứ Năm của giải đặc biệt** | Dự đoán số thứ 5 (chữ số cuối) của giải đặc biệt 5 số |
| **Lô 2 số 1K** | Dự đoán các cặp 2 số (00-99) sẽ xuất hiện ở 27 vị trí giải thưởng |
| **Xiên 2** | Dự đoán các cặp 2 số sẽ cùng xuất hiện trong kỳ quay |
| **Phân tích nóng/lạnh** | Thống kê tần suất xuất hiện của các số trong 50 kỳ gần nhất |

## Cấu Trúc Dự Án

```
lottery_predict/
├── main.py                  # Giao diện dòng lệnh (CLI)
├── config.py                # Cấu hình toàn hệ thống
├── data_collector.py        # Thu thập dữ liệu từ API
├── data_preprocessor.py     # Tiền xử lý dữ liệu, tạo features
├── models.py                # Định nghĩa mô hình LSTM (Keras)
├── trainer.py               # Huấn luyện mô hình
├── predictor.py             # Dự đoán sử dụng mô hình đã huấn luyện
├── requirements.txt         # Thư viện Python cần thiết
├── README.md                # Tài liệu hướng dẫn
├── data/
│   └── raw_data.json        # Dữ liệu gốc thu thập từ API
├── saved_models/
│   ├── special_prize.h5     # Mô hình dự đoán số cuối giải đặc biệt
│   └── lo2so.h5             # Mô hình dự đoán lô 2 số
└── logs/                    # Log files
```

## Cài Đặt

### Yêu cầu
- Python 3.8+
- pip (Python package manager)

### Các bước cài đặt

```bash
# 1. Cài đặt thư viện
pip install -r requirements.txt

# 2. Kiểm tra trạng thái hệ thống
python main.py status
```

## Hướng Dẫn Sử Dụng

### 1. Thu thập dữ liệu

```bash
# Thu thập liên tục (chạy nền)
python main.py collect

# Thu thập một lần
python main.py collect --once
```

Dữ liệu được lấy từ API: `https://hay88bot.com/server/lottery/call`

**Các loại xổ số hỗ trợ:**
- `mb45g` - Miền Bắc VIP 45 giây (mặc định)
- `mb75g` - Miền Bắc VIP 75 giây

**Cấu trúc dữ liệu API trả về:**
```json
{
    "code": 200,
    "data": [{
        "id": 52818472,
        "code": "mb45g",
        "expect": 202607180808,
        "opencode": "32002|02454|23859,16437|...",
        "special_formatted": ["3","2","0","0","2"],
        "num_formatted": ["2,9,6,4,3","3,3","2,4,8,7,2",...]
    }]
}
```

**Field `opencode`** chứa kết quả tất cả các giải ngăn cách bởi `|`:
| Vị trí | Giải | Số lượng | Ví dụ |
|--------|------|----------|-------|
| 1 | Đặc biệt | 1 số 5 chữ số | 32002 |
| 2 | Giải nhất | 1 số 5 chữ số | 02454 |
| 3 | Giải nhì | 2 số 5 chữ số | 23859, 16437 |
| 4 | Giải ba | 6 số 5 chữ số | ... |
| 5 | Giải tư | 4 số 4 chữ số | ... |
| 6 | Giải năm | 6 số 4 chữ số | ... |
| 7 | Giải sáu | 3 số 3 chữ số | ... |
| 8 | Giải bảy | 4 số 2 chữ số | ... |
| | **Tổng** | **27 vị trí** | |

### 2. Huấn luyện mô hình

```bash
# Huấn luyện tất cả mô hình
python main.py train
```

**Quá trình huấn luyện:**
- Sử dụng mạng LSTM (Long Short-Term Memory)
- Sequence-to-sequence learning
- Input: 50 kỳ quay gần nhất
- Output: Dự đoán kỳ tiếp theo
- Early stopping để tránh overfitting
- ReduceLROnPlateau để tối ưu learning rate

**Cấu trúc mô hình:**

#### Mô hình Số Cuối Giải Đặc Biệt (`special_prize.h5`)
```
Input(50, 10)  # one-hot 10 digits (0-9), 50 kỳ
  → LSTM(128, return_sequences=True)
  → Dropout(0.25)
  → LSTM(64)
  → Dropout(0.25)
  → Dense(32, relu)
  → Dense(10, softmax)  # xác suất 10 chữ số
```

#### Mô hình Lô 2 Số (`lo2so.h5`)
```
Input(50, 100)  # 100 số (00-99), 50 kỳ
  → LSTM(256, return_sequences=True)
  → Dropout(0.25)
  → BatchNormalization
  → LSTM(128)
  → Dropout(0.25)
  → Dense(64, relu)
  → Dense(100, sigmoid)  # xác suất từng số
```

### 3. Dự đoán

```bash
# Dự đoán mặc định (5 số đặc biệt, 10 lô, 5 xiên)
python main.py predict

# Tùy chỉnh số lượng dự đoán
python main.py predict --special 7 --lo2so 15 --xien2 10
```

**Các tham số:**
- `--special N`: Dự đoán N số cuối giải đặc biệt (mặc định: 5, khuyến nghị: 4-7)
- `--lo2so N`: Dự đoán N số lô 2 số (mặc định: 10)
- `--xien2 N`: Dự đoán N cặp xiên 2 (mặc định: 5)

**Giải thích kết quả:**

```
[ SỐ CUỐI GIẢI ĐẶC BIỆT ] - Top 5
----------------------------------------
  03  (23.40%) #####
  07  (18.50%) ####
  01  (15.20%) ###
  09  (12.80%) ##
  05  (10.10%) ##

[ LÔ 2 SỐ 1K ] - Top 10
----------------------------------------
   1. 45  (12.30%) ###
   2. 78  (11.50%) ###
   3. 23  (10.80%) ##
   ...

[ XIÊN 2 ] - Top 5
----------------------------------------
   1. 45/78  (1.41%)
   2. 23/45  (1.33%)
   ...

[ THỐNG KÊ NÓNG/LẠNH ]
----------------------------------------
  Số nóng: 45(5), 78(4), 23(4), ...
  Số lạnh: 00, 11, 22, ...
```

### 4. Tự động thu thập + Huấn luyện

```bash
# Thu thập dữ liệu mới nhất và huấn luyện lại
python main.py retrain
```

## Lưu Ý Quan Trọng

1. **Dữ liệu càng nhiều càng tốt**: Hệ thống cần tối thiểu 200-300 kỳ quay để bắt đầu huấn luyện có ý nghĩa. Thu thập càng nhiều dữ liệu, mô hình càng chính xác.

2. **Continuous Learning**: Nên chạy `python main.py collect --once` định kỳ (mỗi 30-60 giây) hoặc chạy `python main.py collect` liên tục để không bỏ lỡ dữ liệu. Sau mỗi 50 kỳ mới, chạy `python main.py retrain` để cập nhật mô hình.

3. **Dự đoán mang tính tham khảo**: Xổ số là trò chơi may rủi. Hệ thống chỉ phân tích xác suất thống kê và pattern từ dữ liệu lịch sử, không thể đảm bảo chính xác 100%.

4. **Định dạng số**: Tất cả số dự đoán đều ở định dạng 2 chữ số (00-99). Ví dụ: số 1 → "01", số 5 → "05".

## Cấu Hình Nâng Cao (`config.py`)

| Tham số | Mặc định | Mô tả |
|---------|----------|-------|
| `sequence_length` | 50 | Số kỳ quay làm đầu vào cho mô hình |
| `per_page` | 100 | Số lượng records mỗi lần gọi API |
| `poll_interval` | 30 | Giây giữa các lần poll API |
| `min_data_for_training` | 200 | Dữ liệu tối thiểu để huấn luyện |
| `retrain_after_new` | 50 | Số records mới để kích hoạt retrain |
| `learning_rate` | 0.001 | Tốc độ học |
| `lstm_units_special` | [128, 64] | Số units LSTM cho mô hình đặc biệt |
| `lstm_units_lo2so` | [256, 128] | Số units LSTM cho mô hình lô 2 số |
| `dropout_rate` | 0.25 | Tỉ lệ dropout (chống overfitting) |
| `special_epochs` | 80 | Số epoch huấn luyện tối đa |
| `lo2so_epochs` | 80 | Số epoch huấn luyện tối đa |

## Các Module .h5

Sau khi huấn luyện, các file `.h5` được lưu trong thư mục `saved_models/`:

1. **`special_prize.h5`**: Mô hình dự đoán chữ số cuối giải đặc biệt
   - Input: sequence 50 kỳ, mỗi kỳ là one-hot 10 digits
   - Output: xác suất 10 digits (0-9)
   - Có thể load độc lập: `models.load_special_model('path/to/special_prize.h5')`

2. **`lo2so.h5`**: Mô hình dự đoán lô 2 số
   - Input: sequence 50 kỳ, mỗi kỳ là binary vector 100 số
   - Output: xác suất 100 số (00-99)
   - Có thể load độc lập: `models.load_lo2so_model('path/to/lo2so.h5')`

### Sử dụng module .h5 độc lập

```python
from models import load_special_model, load_lo2so_model

# Load mô hình
special_model = load_special_model('saved_models/special_prize.h5')
lo2so_model = load_lo2so_model('saved_models/lo2so.h5')

# Dự đoán với dữ liệu mới
# special_input shape: (1, 50, 10)
# lo2so_input shape: (1, 50, 100)
special_pred = special_model.predict(special_input)
lo2so_pred = lo2so_model.predict(lo2so_input)
```

## Workflow Đề Xuất

```bash
# Bước 1: Thu thập dữ liệu lần đầu (chạy khoảng 5-10 phút để có đủ data)
python main.py collect --once
python main.py collect --once
... (lặp lại nhiều lần hoặc chạy collect ở chế độ nền)

# Bước 2: Huấn luyện mô hình
python main.py train

# Bước 3: Dự đoán
python main.py predict --special 5 --lo2so 10 --xien2 5

# Bước 4: Cập nhật dữ liệu và retrain định kỳ
# Chạy lệnh này mỗi khi có dữ liệu mới
python main.py retrain
```

## API Tham Khảo

- **URL**: `https://hay88bot.com/server/lottery/call`
- **Method**: `POST`
- **Content-Type**: `application/json`
- **Payload**:
  ```json
  {
      "per_page": 100,
      "page": 1,
      "code": "mb45g"
  }
  ```
- **Codes**: `mb45g` (45 giây), `mb75g` (75 giây)
- **per_page**: Có thể tăng lên 200-500 để lấy nhiều dữ liệu lịch sử hơn
