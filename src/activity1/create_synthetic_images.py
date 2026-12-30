
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# Image dimensions
IMAGE_SIZE = 128

# Create output directory
OUTPUT_DIR = Path("data/synthetic")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def create_bar_image(angle, size=IMAGE_SIZE, bar_width=8):
    """
    Create a grayscale image containing a bright bar
    on a dark background.

    angle: orientation of the bar in degrees.
    """
    image = np.zeros((size, size), dtype=np.float32)

    # Coordinate grid
    y, x = np.mgrid[0:size, 0:size]

    # Center coordinates
    center = (size - 1) / 2

    x_centered = x - center
    y_centered = y - center

    # Distance from each pixel to the bar centerline
    distance = (
        -x_centered * np.sin(np.deg2rad(angle))
        + y_centered * np.cos(np.deg2rad(angle))
    )

    # Draw the bar
    image[np.abs(distance) <= bar_width / 2] = 1.0

    return image


# Create three images
images = {
    "horizontal": create_bar_image(0),
    "vertical": create_bar_image(90),
    "diagonal": create_bar_image(45),
}

# Save images and display them
fig, axes = plt.subplots(1, 3, figsize=(12, 4))

for ax, (name, image) in zip(axes, images.items()):

    # Save as NumPy array
    np.save(OUTPUT_DIR / f"{name}.npy", image)

    # Save as PNG
    plt.imsave(
        OUTPUT_DIR / f"{name}.png",
        image,
        cmap="gray",
        vmin=0,
        vmax=1
    )

    ax.imshow(image, cmap="gray", vmin=0, vmax=1)
    ax.set_title(name)
    ax.axis("off")

plt.tight_layout()
plt.show()

print("Synthetic images created successfully!")

for name, image in images.items():
    print(
        f"{name}: shape={image.shape}, "
        f"min={image.min()}, max={image.max()}"
    )
