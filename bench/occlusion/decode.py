"""把单手照片解成与 Canvas getImageData 相同的 RGBA 排列。"""
import sys
from PIL import Image

with Image.open(sys.argv[1]) as photo:
    sys.stdout.buffer.write(photo.width.to_bytes(4, "little"))
    sys.stdout.buffer.write(photo.convert("RGBA").tobytes())
