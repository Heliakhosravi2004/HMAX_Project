
import torch

from src.student_hmax import rbf_2s

torch.manual_seed(42)

# One image, four orientations, feature map 20x20
c1 = torch.rand(1, 4, 20, 20)

# Three prototypes, each with four orientations and size 4x4
prototypes = torch.rand(3, 4, 4, 4)

beta = 0.05

result = rbf_2s(c1, prototypes, beta)

print("Input shape:", c1.shape)
print("Prototype shape:", prototypes.shape)
print("Output shape:", result.shape)

print("Minimum response:", result.min().item())
print("Maximum response:", result.max().item())

# Check output dimensions.
assert result.shape == (1, 3, 17, 17)

# RBF responses must be between zero and one.
assert torch.all(result >= 0)
assert torch.all(result <= 1)

# Identical patch and prototype must produce response 1.
test_patch = torch.rand(1, 4, 4, 4)
test_prototype = test_patch.clone()

identical_result = rbf_2s(
    test_patch,
    test_prototype,
    beta=0.05
)

print("Identical patch response:", identical_result.item())

assert torch.allclose(
    identical_result,
    torch.ones_like(identical_result),
    atol=1e-6
)

print("\nAll RBF tests passed!")
