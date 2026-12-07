from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter
from PIL import Image


# ==========================================================
# Terrain configuration
# ==========================================================

SEED = 42

LENGTH = 4.0          # m
WIDTH = 1.0           # m
RESOLUTION = 0.025    # m

SMOOTH_SIGMA = 0.5    # grid cells

HOME_HALF_LENGTH = 0.18
TRANSITION_LENGTH = 0.12

OUTPUT_PATH = (
    Path(__file__).resolve().parent
    / "rough_heightfield.png"
)


def generate_heightfield():

    nx = round(LENGTH / RESOLUTION) + 1
    ny = round(WIDTH / RESOLUTION) + 1

    x = np.linspace(-LENGTH / 2, LENGTH / 2, nx)

    # 1. Generate random terrain
    rng = np.random.default_rng(SEED)
    noise = rng.standard_normal((ny, nx))

    # 2. Smooth the random surface
    terrain = gaussian_filter(
        noise,
        sigma=SMOOTH_SIGMA,
        mode="reflect",
    )

    # 3. Normalize to [0, 1]
    terrain -= terrain.min()
    terrain /= terrain.max()

    # 4. Keep the home region flat
    s = np.clip(
        (np.abs(x) - HOME_HALF_LENGTH)
        / TRANSITION_LENGTH,
        0.0,
        1.0,
    )

    # Cubic smoothstep
    envelope = s**2 * (3.0 - 2.0 * s)

    terrain *= envelope[None, :]
    terrain /= terrain.max()

    # 5. Convert to grayscale PNG
    pixels = np.rint(
        terrain * 255.0
    ).astype(np.uint8)

    Image.fromarray(pixels).save(OUTPUT_PATH)

    print("=" * 50)
    print("Rough heightfield generated")
    print(f"Seed: {SEED}")
    print(f"Grid: {ny} x {nx}")
    print(f"Terrain: {LENGTH} x {WIDTH} m")
    print(f"Resolution: {RESOLUTION} m")
    print(f"Output: {OUTPUT_PATH}")
    print("=" * 50)


if __name__ == "__main__":
    generate_heightfield()