// Expand whole pixel cells before the packager generates native icon sizes.
import { readFileSync, writeFileSync } from 'node:fs';
import { PNG } from 'pngjs';

const source = PNG.sync.read(readFileSync('../public/favicon.png'));
const icon = new PNG({ width: 1024, height: 1024 });
const scale = Math.floor(icon.width / source.width);
const inset = Math.floor((icon.width - scale * source.width) / 2);
for (let y = 0; y < source.height; y++) {
  for (let x = 0; x < source.width; x++) {
    const offset = (y * source.width + x) * 4;
    const pixel = source.data.subarray(offset, offset + 4);
    for (let row = 0; row < scale; row++) {
      const start = (inset + y * scale + row) * icon.width + inset + x * scale;
      icon.data.fill(pixel, start * 4, (start + scale) * 4);
    }
  }
}
writeFileSync('icon.png', PNG.sync.write(icon));
