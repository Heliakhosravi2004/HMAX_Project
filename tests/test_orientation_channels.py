import torch
import neurosush.hmax as h

def main():

    # ساخت دو تصویر مصنوعی
    horizontal = torch.zeros(1, 1, 128, 128)
    vertical = torch.zeros(1, 1, 128, 128)

    # میله افقی
    horizontal[:, :, 60:68, :] = 1.0

    # میله عمودی
    vertical[:, :, :, 60:68] = 1.0

    # ساخت بانک فیلتر Gabor
    filters = h.serre2007_gabor_bank()

    # محاسبه پاسخ S1
    response_h = h.s1_response(horizontal, filters)
    response_v = h.s1_response(vertical, filters)

    # محاسبه میانگین پاسخ هر کانال
    print("\nHorizontal bar:")
    for i in range(response_h[0].shape[1]):
        value = response_h[0][0, i].mean().item()
        print(f"Channel {i}: {value:.6f}")

    print("\nVertical bar:")
    for i in range(response_v[0].shape[1]):
        value = response_v[0][0, i].mean().item()
        print(f"Channel {i}: {value:.6f}")


if __name__ == "__main__":
    main()