
from pathlib import Path

# مسیر اصلی پروژه
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# مسیرهای داده و نتایج
DATA_DIR = PROJECT_ROOT / "data"
SYNTHETIC_DIR = DATA_DIR / "synthetic"
CALTECH_DIR = DATA_DIR / "caltech101"
RESULTS_DIR = PROJECT_ROOT / "results"
ACTIVITY2_RESULTS_DIR = RESULTS_DIR / "activity2"

# ساخت پوشه‌های نتایج در صورت وجود نداشتن
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
ACTIVITY2_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# تنظیمات تصاویر
IMAGE_SIZE = 128
CALTECH_IMAGE_HEIGHT = 140

# تنظیمات فیلترهای Gabor
NUM_ORIENTATIONS = 4
GABOR_SCALES = [7, 9, 11, 13, 15, 17, 19, 21]
GABOR_GAMMA = 0.3

# تنظیمات C1
C1_GRIDS = [8, 10, 12, 14]
C1_STRIDES = [4, 5, 6, 7]

# نام کلاس‌های مورد استفاده در Caltech-101
CLASS_NAMES = [
    "Faces",
    "Motorbikes",
    "airplanes",
    "side_car",
    "Leopards",
]

# تنظیمات تقسیم داده
TRAIN_IMAGES_PER_CLASS = 30
TEST_IMAGES_PER_CLASS = 50
NUM_RANDOM_SPLITS = 3

# تنظیمات اجرای پروژه
DEVICE = "cpu"
RANDOM_SEED = 42
