"""Convert one raw UYVY frame from `robotctl frame` into a PNG we can look at."""
import sys

import numpy as np
from PIL import Image

src, dst, w, h, rotate = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
buf = np.fromfile(src, dtype=np.uint8)
buf = buf[: w * h * 2].reshape(h, w // 2, 4)

u = buf[:, :, 0].astype(np.float32)
v = buf[:, :, 2].astype(np.float32)
y = buf[:, :, 1:4:2].astype(np.float32).reshape(h, w)

u = np.repeat(u, 2, axis=1) - 128.0
v = np.repeat(v, 2, axis=1) - 128.0
r = 1.164 * (y - 16) + 1.596 * v
g = 1.164 * (y - 16) - 0.392 * u - 0.813 * v
b = 1.164 * (y - 16) + 2.017 * u
rgb = np.clip(np.stack([r, g, b], axis=-1), 0, 255).astype(np.uint8)

img = Image.fromarray(rgb, "RGB")
if rotate:
    img = img.rotate(-rotate, expand=True)
img.save(dst)
print("%s -> %s  %dx%d (rotated %d)" % (src, dst, img.width, img.height, rotate))
