import json
from pathlib import Path

from src.config import CALTECH_DIR

split_path = CALTECH_DIR / "splits" / "split_1.json"

with open(split_path, "r", encoding="utf-8") as file:
    data = json.load(file)

print("نوع داده:", type(data))
print("کلیدهای اصلی:", list(data.keys()))

print("\nساختار train:")
print("نوع train:", type(data["train"]))
print("تعداد نمونه‌های train:", len(data["train"]))

print("\nاولین نمونه train:")
print(data["train"][0])