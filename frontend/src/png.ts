// A minimal PNG decoder: 8-bit RGB or RGBA, not interlaced, which is what
// `cnndemo samples` writes. The page decodes the bundled images with it rather
// than through a canvas, because a canvas may alter pixels (colour management,
// or anti-fingerprinting noise), and the golden probes need them exact.

import type { Pixels } from "./core";

/** zlib inflate via the platform's DecompressionStream: browsers and Node 18+. */
export async function inflate(bytes: Uint8Array): Promise<Uint8Array> {
  const stream = new Blob([bytes as Uint8Array<ArrayBuffer>]).stream().pipeThrough(new DecompressionStream("deflate"));
  return new Uint8Array(await new Response(stream).arrayBuffer());
}

export async function decodePNG(bytes: Uint8Array): Promise<Pixels> {
  const sig = [137, 80, 78, 71, 13, 10, 26, 10];
  if (!sig.every((b, i) => bytes[i] === b)) throw new Error("not a PNG");
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  let w = 0, h = 0, colour = 0;
  const idat: Uint8Array[] = [];
  for (let o = 8; o < bytes.length; ) {
    const len = view.getUint32(o);
    const type = String.fromCharCode(...bytes.subarray(o + 4, o + 8));
    const body = bytes.subarray(o + 8, o + 8 + len);
    if (type === "IHDR") {
      w = view.getUint32(o + 8);
      h = view.getUint32(o + 12);
      const [depth, ct, , , interlace] = body.subarray(8, 13);
      if (depth !== 8 || (ct !== 2 && ct !== 6) || interlace !== 0)
        throw new Error(`unsupported PNG: depth ${depth}, colour type ${ct}, interlace ${interlace}`);
      colour = ct;
    } else if (type === "IDAT") idat.push(body);
    else if (type === "IEND") break;
    o += 12 + len;
  }
  const z = new Uint8Array(idat.reduce((n, b) => n + b.length, 0));
  idat.reduce((o, b) => (z.set(b, o), o + b.length), 0);
  const raw = await inflate(z);

  const bpp = colour === 6 ? 4 : 3, stride = w * bpp;
  const cur = new Uint8Array(stride), prev = new Uint8Array(stride);
  const n = w * h, data = new Uint8Array(3 * n);
  for (let y = 0; y < h; y++) {
    const f = raw[y * (stride + 1)];
    const line = raw.subarray(y * (stride + 1) + 1, (y + 1) * (stride + 1));
    for (let i = 0; i < stride; i++) {
      const a = i >= bpp ? cur[i - bpp] : 0, b = prev[i], c = i >= bpp ? prev[i - bpp] : 0;
      let p: number;
      switch (f) {
        case 0: p = 0; break;
        case 1: p = a; break;
        case 2: p = b; break;
        case 3: p = (a + b) >> 1; break;
        case 4: {
          const q = a + b - c, pa = Math.abs(q - a), pb = Math.abs(q - b), pc = Math.abs(q - c);
          p = pa <= pb && pa <= pc ? a : pb <= pc ? b : c;
          break;
        }
        default: throw new Error(`bad PNG filter ${f}`);
      }
      cur[i] = (line[i] + p) & 255;
    }
    for (let x = 0; x < w; x++)
      for (let c = 0; c < 3; c++) data[c * n + y * w + x] = cur[x * bpp + c];
    prev.set(cur);
  }
  return { data, h, w };
}
