
import torch

from src.student_hmax import max_global_2c

torch.manual_seed(42)

# Three S2 bands, each with:
# 2 images, 5 prototypes, and different spatial dimensions.

s2_band_1 = torch.rand(2, 5, 17, 17)
s2_band_2 = torch.rand(2, 5, 12, 12)
s2_band_3 = torch.rand(2, 5, 8, 8)

s2_outputs = [
    s2_band_1,
    s2_band_2,
    s2_band_3,
]

c2 = max_global_2c(s2_outputs)

print("S2 band shapes:")
for i, band in enumerate(s2_outputs, start=1):
    print(f"Band {i}: {band.shape}")

print("\nC2 output shape:", c2.shape)
print("C2 values:\n", c2)

# Expected shape: (2, 5)
assert c2.shape == (2, 5)

# Verify that each C2 value is the maximum across all bands.
expected = torch.stack(
    [
        band.amax(dim=(2, 3))
        for band in s2_outputs
    ],
    dim=0
).amax(dim=0)

assert torch.allclose(c2, expected)

print("\nAll C2 tests passed!")
