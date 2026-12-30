
import json
from pathlib import Path

import torch
from PIL import Image
import torchvision.transforms as transforms
import neurosush.hmax as h

from src.config import PROJECT_ROOT, GABOR_SCALES, GABOR_GAMMA
from src.student_hmax import pool_1c, rbf_2s, max_global_2c


def main():
    # 1. خواندن اولین تصویر آموزشی
    split_path = PROJECT_ROOT / "data/caltech101/splits/split_1.json"

    with open(split_path, "r", encoding="utf-8") as f:
        split_data = json.load(f)

    sample = split_data["train"][0]
    image_path = PROJECT_ROOT / sample["path"]

    image = Image.open(image_path).convert("L")
    image_tensor = transforms.ToTensor()(image).unsqueeze(0)

    print("Image:", sample["path"])
    print("Image tensor:", tuple(image_tensor.shape))

    # 2. ساخت بانک Gabor و محاسبه S1
    bank = h.gabor_bank(
    sizes=GABOR_SCALES,
    wavelengths=[3.5, 4.6, 5.6, 6.8, 7.9, 9.1, 10.3, 11.5],
    sigmas=[2.8, 3.6, 4.5, 5.4, 6.3, 7.3, 8.2, 9.2],
    thetas=h.SERRE2007_THETAS,
    gamma=GABOR_GAMMA
    )

    s1 = h.s1_response(image_tensor, bank)

    # 3. محاسبه C1 با تابع اختصاصی خودمان
    c1 = pool_1c(
        s1,
        grids=[8, 10, 12, 14],
        strides=[4, 5, 6, 7]
    )

    print("\nC1 band shapes:")
    for i, band in enumerate(c1):
        print(f"Band {i + 1}: {tuple(band.shape)}")

    # 4. بارگذاری پروتوتایپ‌های N=12
    prototype_path = (
        PROJECT_ROOT
        / "data/caltech101/prototypes/prototypes_N12.pt"
    )

    prototype_sets = torch.load(
        prototype_path,
        map_location="cpu"
    )

    # 5. محاسبه S2 و C2 جداگانه برای هر اندازه
    c2_features = []

    for patch_size in [4, 8, 12, 16]:
        prototypes = prototype_sets[patch_size]

        print(f"\nPatch size: {patch_size}")
        print("Prototype shape:", tuple(prototypes.shape))

        s2_outputs = []

        for band_index, band in enumerate(c1):
            height, width = band.shape[-2:]

            if height >= patch_size and width >= patch_size:
                s2 = rbf_2s(
                    band,
                    prototypes,
                    beta=0.05
                )

                s2_outputs.append(s2)

                print(
                    f"  Band {band_index + 1}: "
                    f"S2 shape = {tuple(s2.shape)}"
                )
            else:
                print(f"  Band {band_index + 1}: skipped")

        c2 = max_global_2c(s2_outputs)
        c2_features.append(c2)

        print("C2 shape for this size:", tuple(c2.shape))

    # 6. اتصال چهار گروه ویژگی
    final_c2 = torch.cat(c2_features, dim=1)

    print("\nFinal C2 feature vector:")
    print("Shape:", tuple(final_c2.shape))
    print("Minimum:", final_c2.min().item())
    print("Maximum:", final_c2.max().item())
    print("Mean:", final_c2.mean().item())
    print("All finite:", torch.isfinite(final_c2).all().item())


if __name__ == "__main__":
    main()
