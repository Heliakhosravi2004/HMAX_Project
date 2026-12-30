
import numpy as np
import torch
import neurosush.hmax as h

from src.config import (
    SYNTHETIC_DIR,
    GABOR_SCALES,
    C1_GRIDS,
    C1_STRIDES,
)
from src.student_hmax import pool_1c


# 1. بارگذاری تصویر افقی
image_array = np.load(SYNTHETIC_DIR / "horizontal.npy")

# تبدیل تصویر به Tensor با شکل (B, C, H, W)
image = torch.from_numpy(image_array).float()
image = image.unsqueeze(0).unsqueeze(0)

# 2. ساخت بانک Gabor و انتخاب هشت مقیاس اول
gabor_bank = h.serre2007_gabor_bank()[:len(GABOR_SCALES)]

# 3. محاسبه پاسخ‌های S1 با کتابخانه
s1_outputs = h.s1_response(image, gabor_bank)

# 4. ساخت C1 با تابعی که خودمان نوشته‌ایم
c1_outputs = pool_1c(
    s1_outputs,
    grids=C1_GRIDS,
    strides=C1_STRIDES,
)

# 5. نمایش شکل خروجی‌ها
print("S1 output shapes:")
for i, output in enumerate(s1_outputs):
    print(f"Scale {i + 1}: {tuple(output.shape)}")

print("\nC1 output shapes:")
for i, output in enumerate(c1_outputs):
    print(f"Band {i + 1}: {tuple(output.shape)}")

print("\nC1 implementation test completed successfully!")
