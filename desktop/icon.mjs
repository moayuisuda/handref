import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { PNG } from 'pngjs';

const source = PNG.sync.read(readFileSync('../public/favicon.png'));

// Sample the original pixel grid directly. Filtered resizing adds intermediate shades.
function png(size, extent = size, options) {
  const image = new PNG({ width: size, height: size });
  image.data.fill(0);
  const inset = Math.floor((size - extent) / 2);
  const sample = Array.from({ length: extent }, (_, i) => Math.floor((i + 0.5) * source.width / extent));
  for (let y = 0; y < extent; y++) {
    for (let x = 0; x < extent; x++) {
      const from = (sample[y] * source.width + sample[x]) * 4;
      const to = ((y + inset) * size + x + inset) * 4;
      image.data.writeUInt32BE(source.data.readUInt32BE(from), to);
    }
  }
  return PNG.sync.write(image, options);
}

// ICO directory entries point at the original PNG bytes. A zero dimension denotes 256.
function ico(sizes) {
  const directory = Buffer.alloc(6 + 16 * sizes.length);
  directory.writeUInt16LE(1, 2);
  directory.writeUInt16LE(sizes.length, 4);
  let offset = directory.length;
  const images = sizes.map((size, i) => {
    const data = png(size);
    const entry = 6 + 16 * i;
    directory[entry] = directory[entry + 1] = size % 256;
    directory.writeUInt16LE(1, entry + 4);
    directory.writeUInt16LE(32, entry + 6);
    directory.writeUInt32LE(data.length, entry + 8);
    directory.writeUInt32LE(offset, entry + 12);
    offset += data.length;
    return data;
  });
  return Buffer.concat([directory, ...images]);
}

// ICNS uses four-byte size identifiers and includes each entry's header in its length.
function chunk(type, data) {
  const header = Buffer.alloc(8);
  header.write(type);
  header.writeUInt32BE(data.length + header.length, 4);
  return Buffer.concat([header, data]);
}

const windows = ico([16, 32, 48, 64, 128, 256]);
if (process.argv.includes('--web')) {
  writeFileSync('../public/favicon.ico', windows);
  // Flatten home screen icons to RGB so the launcher can't fill transparent pixels.
  const white = { colorType: 2, bgColor: { red: 255, green: 255, blue: 255 } };
  writeFileSync('../public/apple-touch-icon.png', png(180, 7 * source.width, white));
  // Keep the entire pixel art inside the maskable icon's 80% safe circle.
  writeFileSync('../public/home-icon.png', png(512, 16 * source.width, white));
  writeFileSync('../docs/images/handref.png', png(176, 8 * source.width));
}

mkdirSync('icons', { recursive: true });
writeFileSync('icons/icon.ico', windows);
const mac = { icp4: 16, icp5: 32, icp6: 64, ic07: 128, ic08: 256, ic09: 512, ic10: 1024, ic11: 32, ic12: 64, ic13: 256, ic14: 512 };
const entries = Object.entries(mac).map(([type, size]) => chunk(type, png(size)));
writeFileSync('icons/icon.icns', chunk('icns', Buffer.concat(entries)));
writeFileSync('icons/32x32.png', png(32));
writeFileSync('icons/128x128.png', png(128));
writeFileSync('icons/128x128@2x.png', png(256));
