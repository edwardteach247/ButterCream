"""Replaces the SWF's DefineBitsJPEG2 banner tag (what Haxe emits for @:bitmap) with a
DefineBitsLossless2 tag (tag 36, format 3: 8-bit paletted premultiplied RGBA, zlib-compressed)
built from banner.jpg + banner.alpha.z.

The game's Scaleform GFx strips the JPEG/PNG decoders (DefineBitsJPEG2 / DefineBitsJPEG3 fail
with ArgumentError #2015 on `new BannerData(0, 0)`), whereas DefineBitsLossless2 (zlib) is
built in and keeps the 816x262 RGBA banner at ~80 KB.

Usage: python3 -I banner_lossless.py menu.swf banner.jpg banner.alpha.z"""
import sys
import zlib
from PIL import Image


def tags(d, header_end):
    o = header_end
    while o < len(d):
        start = o
        h = int.from_bytes(d[o:o + 2], "little")
        code, length = h >> 6, h & 63
        o += 2
        if length == 63:
            length = int.from_bytes(d[o:o + 4], "little")
            o += 4
        yield code, d[o:o + length], d[start:o + length]
        o += length
        if code == 0:
            break


def long_tag(code, body):
    return (code << 6 | 63).to_bytes(2, "little") + len(body).to_bytes(4, "little") + body


def encode_lossless2_fmt3(jpg_file, alpha_file):
    im = Image.open(jpg_file).convert("RGBA")
    w, h = im.size
    alpha = zlib.decompress(open(alpha_file, "rb").read())
    if len(alpha) != w * h:
        sys.exit(f"alpha length {len(alpha)} does not match {w}x{h}")
    # Zero RGB on fully transparent pixels so they share one palette entry.
    raw = bytearray(im.tobytes())
    for i, a in enumerate(alpha):
        p = i * 4
        raw[p + 3] = a
        if a == 0:
            raw[p] = raw[p + 1] = raw[p + 2] = 0
    im = Image.frombytes("RGBA", (w, h), bytes(raw))
    q = im.quantize(colors=256, method=Image.Quantize.FASTOCTREE, dither=Image.Dither.FLOYDSTEINBERG)
    pal = q.getpalette("RGBA")
    ncolors = len(pal) // 4
    # SWF DefineBitsLossless2 format 3 palette entries are premultiplied RGBA.
    pm = bytearray(ncolors * 4)
    for i in range(ncolors):
        r, g, b, a = pal[i * 4], pal[i * 4 + 1], pal[i * 4 + 2], pal[i * 4 + 3]
        pm[i * 4] = (r * a + 127) // 255
        pm[i * 4 + 1] = (g * a + 127) // 255
        pm[i * 4 + 2] = (b * a + 127) // 255
        pm[i * 4 + 3] = a
    # Colormap rows are padded to a 4-byte boundary.
    stride = (w + 3) & ~3
    idx = q.tobytes()
    rows = bytearray()
    pad = b"\0" * (stride - w)
    for y in range(h):
        rows.extend(idx[y * w:(y + 1) * w])
        if pad:
            rows.extend(pad)
    zdata = zlib.compress(bytes(pm) + bytes(rows), 9)
    return w, h, ncolors, zdata


def main(swf, jpg_file, alpha_file):
    d = open(swf, "rb").read()
    if d[:3] != b"FWS":
        sys.exit("expected an uncompressed SWF (FWS)")
    w, h, ncolors, zdata = encode_lossless2_fmt3(jpg_file, alpha_file)
    nbits = d[8] >> 3
    header_end = 8 + (5 + 4 * nbits + 7) // 8 + 4
    out, done = [], 0
    for code, body, raw in tags(d, header_end):
        if code == 21:  # DefineBitsJPEG2 -> DefineBitsLossless2 (format 3)
            cid = body[:2]
            payload = (
                cid
                + bytes([3])
                + w.to_bytes(2, "little")
                + h.to_bytes(2, "little")
                + bytes([ncolors - 1])
                + zdata
            )
            out.append(long_tag(36, payload))
            done += 1
        else:
            out.append(raw)
    if done != 1:
        sys.exit(f"expected one JPEG image, found {done}")
    body = d[8:header_end] + b"".join(out)
    open(swf, "wb").write(d[:4] + (8 + len(body)).to_bytes(4, "little") + body)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3])
