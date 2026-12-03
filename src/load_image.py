from pathlib import Path
import numpy as np
from PIL import Image

image_path = Path("data/sample_receipt.jpg")

if not image_path.exists():
    raise FileNotFoundError(
        f"Could not find {image_path}. Please place a receipt image there first!"
    )

img = Image.open(image_path)
grid = np.array(img)

print("Image format:", img.format)
print("Color mode:", img.mode)
print("Grid shape (Height, Width, Channels):", grid.shape)
print("Number type:", grid.dtype)
print("\nTop-left 3x3 pixels (Red, Green, Blue values from 0 to 255):")
print(grid[:3, :3])

img.show()