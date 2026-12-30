
import torch
import torch.nn.functional as F


def pool_1c(
    s1_outputs: list[torch.Tensor],
    grids: list[int],
    strides: list[int],
) -> list[torch.Tensor]:
    """
    Build C1 feature maps from S1 responses.

    Each pair of consecutive S1 scales forms one C1 band:
    1. Take the element-wise maximum across the two scales.
    2. Apply local max pooling.

    Args:
        s1_outputs: List of tensors, each with shape (B, T, H, W).
        grids: Max-pooling window sizes for each band.
        strides: Max-pooling strides for each band.

    Returns:
        A list of C1 tensors, one tensor per band.
    """

    # بررسی ورودی‌ها
    if len(s1_outputs) == 0:
        raise ValueError("s1_outputs cannot be empty.")

    if len(s1_outputs) % 2 != 0:
        raise ValueError("The number of S1 scales must be even.")

    num_bands = len(s1_outputs) // 2

    if len(grids) != num_bands or len(strides) != num_bands:
        raise ValueError(
            "grids and strides must contain one value per C1 band."
        )

    c1_outputs = []

    # هر دو مقیاس متوالی، یک band می‌سازند
    for band_index in range(num_bands):

        scale_a = s1_outputs[2 * band_index]
        scale_b = s1_outputs[2 * band_index + 1]

        # شکل دو نقشه باید یکسان باشد
        if scale_a.shape != scale_b.shape:
            raise ValueError(
                f"Scale shapes do not match in band {band_index}."
            )

        # مرحله اول: انتخاب بیشینه بین دو مقیاس
        combined = torch.maximum(scale_a, scale_b)

        # مرحله دوم: بیشینه‌گیری محلی
        pooled = F.max_pool2d(
            combined,
            kernel_size=grids[band_index],
            stride=strides[band_index],
            padding=0,
        )

        c1_outputs.append(pooled)

    return c1_outputs






def rbf_2s(
    c1_band: torch.Tensor,
    prototypes: torch.Tensor,
    beta: float,
) -> torch.Tensor:
    """
    Vectorized S2 RBF matching.

    c1_band:
        (B, T, H, W)

    prototypes:
        (P, T, n, n)

    returns:
        (B, P, H-n+1, W-n+1)
    """

    if c1_band.ndim != 4:
        raise ValueError("c1_band must have shape (B,T,H,W)")

    if prototypes.ndim != 4:
        raise ValueError("prototypes must have shape (P,T,n,n)")

    if c1_band.shape[1] != prototypes.shape[1]:
        raise ValueError("Orientation dimensions must match")

    if prototypes.shape[-1] != prototypes.shape[-2]:
        raise ValueError("Prototypes must be square")

    if beta <= 0:
        raise ValueError("beta must be positive")

    B, T, H, W = c1_band.shape
    P, _, n, _ = prototypes.shape

    if H < n or W < n:
        raise ValueError("Prototype is larger than C1 feature map")

    # Use float64 for numerically stable distance calculation.
    x = c1_band.to(torch.float64)
    p = prototypes.to(torch.float64)

    # Extract every n x n window.
    # Shape: (B, T*n*n, number_of_positions)
    patches = F.unfold(x, kernel_size=n, stride=1)

    # Flatten prototypes.
    # Shape: (P, T*n*n)
    p_flat = p.reshape(P, -1)

    # Squared norms.
    x_squared = (patches * patches).sum(dim=1)
    p_squared = (p_flat * p_flat).sum(dim=1)

    # Dot products between every patch and every prototype.
    dot_products = torch.matmul(
        p_flat.unsqueeze(0),
        patches
    )

    # Squared Euclidean distance.
    distances = (
        x_squared.unsqueeze(1)
        - 2.0 * dot_products
        + p_squared.view(1, P, 1)
    )

    distances = torch.clamp(distances, min=0.0)

    # RBF response.
    responses = torch.exp(-beta * distances)

    # Restore spatial dimensions.
    out_h = H - n + 1
    out_w = W - n + 1

    return responses.reshape(B, P, out_h, out_w).to(c1_band.dtype)




def max_global_2c(s2_outputs: list[torch.Tensor]) -> torch.Tensor:
    """
    Global max pooling over spatial positions and C1 bands.

    Each S2 tensor has shape:
        (B, P, H, W)

    Returns:
        (B, P)
    """

    if len(s2_outputs) == 0:
        raise ValueError("s2_outputs cannot be empty")

    first = s2_outputs[0]

    if first.ndim != 4:
        raise ValueError("Each S2 output must have shape (B,P,H,W)")

    batch_size, num_prototypes = first.shape[:2]

    global_max = None

    for s2 in s2_outputs:

        if s2.ndim != 4:
            raise ValueError("Each S2 output must have shape (B,P,H,W)")

        if s2.shape[0] != batch_size:
            raise ValueError("Batch dimensions must match")

        if s2.shape[1] != num_prototypes:
            raise ValueError("Prototype dimensions must match")

        # Maximum over spatial dimensions.
        band_max = s2.amax(dim=(2, 3))

        # Maximum over C1 bands.
        if global_max is None:
            global_max = band_max
        else:
            global_max = torch.maximum(global_max, band_max)

    return global_max

