
import torch
import neurosush.hmax as h


def make_gabor_filter(
    size,
    sigma,
    wavelength,
    theta,
    gamma=0.3,
):
    """
    Build a 2D Gabor filter using the equation provided
    in the project statement.

    The x-axis follows image rows.
    """

    if size % 2 == 0:
        raise ValueError("Filter size must be odd.")

    # Coordinates centered around zero
    radius = size // 2

    coordinates = torch.arange(
        -radius,
        radius + 1,
        dtype=torch.float64,
    )

    # x follows rows, y follows columns
    x, y = torch.meshgrid(
        coordinates,
        coordinates,
        indexing="ij",
    )

    # Rotate coordinates
    x0 = x * torch.cos(torch.tensor(theta, dtype=torch.float64)) \
         + y * torch.sin(torch.tensor(theta, dtype=torch.float64))

    y0 = -x * torch.sin(torch.tensor(theta, dtype=torch.float64)) \
         + y * torch.cos(torch.tensor(theta, dtype=torch.float64))

    # Gaussian envelope
    gaussian = torch.exp(
        -(x0**2 + gamma**2 * y0**2) / (2 * sigma**2)
    )

    # Cosine carrier
    cosine = torch.cos(
        (2 * torch.pi / wavelength) * x0
    )

    # Gabor filter from the project equation
    kernel = gaussian * cosine

    # Zero-mean normalization
    kernel = kernel - kernel.mean()

    # Unit L2 norm normalization
    kernel = kernel / torch.linalg.vector_norm(kernel)

    return kernel.float()


def compare_with_library():
    """
    Compare manually generated 7x7 filters
    with the corresponding library filters.
    """

    sigma = 2.8
    wavelength = 3.5
    gamma = 0.3

    # Obtain the library Gabor bank
    bank = h.serre2007_gabor_bank()

    # First scale contains 7x7 filters
    library_filters = bank[0]

    print("Manual Gabor vs Library Gabor")
    print("--------------------------------")

    for index, theta in enumerate(h.SERRE2007_THETAS):

        manual_filter = make_gabor_filter(
            size=7,
            sigma=sigma,
            wavelength=wavelength,
            theta=float(theta),
            gamma=gamma,
        )

        library_filter = library_filters[index, 0].float()

        difference = torch.abs(
            manual_filter - library_filter
        )

        print(f"\nOrientation {index + 1}")
        print(f"Theta (radians): {float(theta):.6f}")
        print(f"Manual mean: {manual_filter.mean().item():.8f}")
        print(
            f"Manual L2 norm: "
            f"{torch.linalg.vector_norm(manual_filter).item():.8f}"
        )
        print(
            f"Maximum absolute difference: "
            f"{difference.max().item():.8e}"
        )
        print(
            f"Mean absolute difference: "
            f"{difference.mean().item():.8e}"
        )


if __name__ == "__main__":
    compare_with_library()
