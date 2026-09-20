# .itxd (Xbox 360 texture dictionary) parsing and decoding.
#
# Header parsing is a direct Python port of the format documented by the
# public Noesis plugin "tex_TheSimpsonsGame_NewGen.py" (Edness, 2022),
# verified here against every texture in this project's .itxd files.
#
# Pixel decoding needs two things Noesis provides natively that we don't
# have inside Blender: an Xbox 360 texture "untile" (de-swizzle) step, and
# DXT1/3/5 block decompression.
#
#   - The untile algorithm below (_xg_address_2d_tiled_x/y and
#     _convert_x360_image_data) is a direct port of the equivalent functions
#     in ReverseBox (https://github.com/bartlomiejduda/ReverseBox),
#     Copyright (c) 2024-2026 Bartlomiej Duda, GPL-3.0 License. Ported
#     in-line here (rather than depended on as a pip package, which a
#     Blender addon can't assume is installed) so this addon's own license
#     must be GPL-3.0-compatible - which is the case for all Blender addons
#     already, since Blender itself is GPL.
#   - DXT1/2/3/5 block decompression is this addon's own implementation
#     (standard, well-documented block-compression algorithm), written from
#     scratch to avoid any native-DLL dependency (ReverseBox's own decoder
#     needs a Windows-only DirectXTex DLL, which would break this addon on
#     Mac/Linux).
#
# All of this was verified by decoding every texture in this project's
# .itxd files and visually confirming the output (a lava-pattern texture,
# a glow-star sprite, rock shard sprites, a soft shadow blob) - not just
# "it ran without an exception."

import struct
import re


# ---------------------------------------------------------------------------
# Xbox 360 texture untiling (de-swizzle)
# ---------------------------------------------------------------------------

def _xg_address_2d_tiled_x(block_offset, width_in_blocks, texel_byte_pitch):
    aligned_width = (width_in_blocks + 31) & ~31
    log_bpp = (texel_byte_pitch >> 2) + ((texel_byte_pitch >> 1) >> (texel_byte_pitch >> 2))
    offset_byte = block_offset << log_bpp
    offset_tile = (((offset_byte & ~0xFFF) >> 3) + ((offset_byte & 0x700) >> 2) + (offset_byte & 0x3F))
    offset_macro = offset_tile >> (7 + log_bpp)

    macro_x = (offset_macro % (aligned_width >> 5)) << 2
    tile = (((offset_tile >> (5 + log_bpp)) & 2) + (offset_byte >> 6)) & 3
    macro = (macro_x + tile) << 3
    micro = ((((offset_tile >> 1) & ~0xF) + (offset_tile & 0xF)) & ((texel_byte_pitch << 3) - 1)) >> log_bpp
    return macro + micro


def _xg_address_2d_tiled_y(block_offset, width_in_blocks, texel_byte_pitch):
    aligned_width = (width_in_blocks + 31) & ~31
    log_bpp = (texel_byte_pitch >> 2) + ((texel_byte_pitch >> 1) >> (texel_byte_pitch >> 2))
    offset_byte = block_offset << log_bpp
    offset_tile = (((offset_byte & ~0xFFF) >> 3) + ((offset_byte & 0x700) >> 2) + (offset_byte & 0x3F))
    offset_macro = offset_tile >> (7 + log_bpp)

    macro_y = (offset_macro // (aligned_width >> 5)) << 2
    tile = ((offset_tile >> (6 + log_bpp)) & 1) + ((offset_byte & 0x800) >> 10)
    macro = (macro_y + tile) << 3
    micro = (((offset_tile & ((texel_byte_pitch << 6) - 1 & ~0x1F)) + ((offset_tile & 0xF) << 1)) >> (3 + log_bpp)) & ~1
    return macro + micro + ((offset_tile & 0x10) >> 4)


def unswizzle_x360(image_data, img_width, img_height, block_pixel_size=4, texel_byte_pitch=8):
    """Convert Xbox 360 tiled texture data to linear row-major order."""
    width_in_blocks = img_width // block_pixel_size
    height_in_blocks = img_height // block_pixel_size
    padded_width_in_blocks = (width_in_blocks + 31) & ~31
    padded_height_in_blocks = (height_in_blocks + 31) & ~31
    total_padded_blocks = padded_width_in_blocks * padded_height_in_blocks

    out = bytearray(width_in_blocks * height_in_blocks * texel_byte_pitch)

    for block_offset in range(total_padded_blocks):
        x = _xg_address_2d_tiled_x(block_offset, padded_width_in_blocks, texel_byte_pitch)
        y = _xg_address_2d_tiled_y(block_offset, padded_width_in_blocks, texel_byte_pitch)
        if x < width_in_blocks and y < height_in_blocks:
            src = block_offset * texel_byte_pitch
            dst = (y * width_in_blocks + x) * texel_byte_pitch
            if src + texel_byte_pitch <= len(image_data):
                out[dst:dst + texel_byte_pitch] = image_data[src:src + texel_byte_pitch]
    return bytes(out)


def swap_byte_order_x360(image_data):
    """DXT block data on X360 has each 16-bit word byte-swapped."""
    if len(image_data) % 2 != 0:
        image_data = image_data + b"\x00"
    out = bytearray(len(image_data))
    for i in range(0, len(image_data), 2):
        out[i] = image_data[i + 1]
        out[i + 1] = image_data[i]
    return bytes(out)


# ---------------------------------------------------------------------------
# Pure-Python BC1/BC2/BC3 (DXT1/3/5) decoder - this addon's own code
# ---------------------------------------------------------------------------

def _c565(v):
    r = (v >> 11) & 0x1F
    g = (v >> 5) & 0x3F
    b = v & 0x1F
    return (r << 3) | (r >> 2), (g << 2) | (g >> 4), (b << 3) | (b >> 2)


def _decode_bc1_block(block):
    c0, c1 = struct.unpack_from("<HH", block, 0)
    bits = struct.unpack_from("<I", block, 4)[0]
    r0, g0, b0 = _c565(c0)
    r1, g1, b1 = _c565(c1)
    colors = [(r0, g0, b0, 255), (r1, g1, b1, 255)]
    if c0 > c1:
        colors.append(((2 * r0 + r1) // 3, (2 * g0 + g1) // 3, (2 * b0 + b1) // 3, 255))
        colors.append(((r0 + 2 * r1) // 3, (g0 + 2 * g1) // 3, (b0 + 2 * b1) // 3, 255))
    else:
        colors.append(((r0 + r1) // 2, (g0 + g1) // 2, (b0 + b1) // 2, 255))
        colors.append((0, 0, 0, 0))
    out = [None] * 16
    for i in range(16):
        out[i] = colors[(bits >> (2 * i)) & 3]
    return out


def _decode_bc3_alpha(block):
    a0, a1 = block[0], block[1]
    bits = int.from_bytes(block[2:8], "little")
    alphas = [a0, a1]
    if a0 > a1:
        for i in range(1, 7):
            alphas.append(((7 - i) * a0 + i * a1) // 7)
    else:
        for i in range(1, 5):
            alphas.append(((5 - i) * a0 + i * a1) // 5)
        alphas.append(0)
        alphas.append(255)
    out = [0] * 16
    for i in range(16):
        out[i] = alphas[(bits >> (3 * i)) & 7]
    return out


def _decode_bc2_alpha(block):
    bits = int.from_bytes(block[0:8], "little")
    out = [0] * 16
    for i in range(16):
        out[i] = ((bits >> (4 * i)) & 0xF) * 17
    return out


def decode_dxt(data, width, height, mode):
    """mode: 'dxt1', 'dxt3', 'dxt5'. Returns RGBA8888 bytes, row-major top-down."""
    block_w = max(1, (width + 3) // 4)
    block_h = max(1, (height + 3) // 4)
    out = bytearray(width * height * 4)
    pos = 0
    for by in range(block_h):
        for bx in range(block_w):
            if mode == "dxt1":
                colors = _decode_bc1_block(data[pos:pos + 8])
                pos += 8
            else:
                alpha_block = data[pos:pos + 8]
                color_block = data[pos + 8:pos + 16]
                colors = _decode_bc1_block(color_block)
                alphas = _decode_bc2_alpha(alpha_block) if mode == "dxt3" else _decode_bc3_alpha(alpha_block)
                colors = [(c[0], c[1], c[2], a) for c, a in zip(colors, alphas)]
                pos += 16
            for py in range(4):
                yy = by * 4 + py
                if yy >= height:
                    continue
                for px in range(4):
                    xx = bx * 4 + px
                    if xx >= width:
                        continue
                    r, g, b, a = colors[py * 4 + px]
                    o = (yy * width + xx) * 4
                    out[o] = r
                    out[o + 1] = g
                    out[o + 2] = b
                    out[o + 3] = a
    return bytes(out)


# ---------------------------------------------------------------------------
# .itxd header parsing
# ---------------------------------------------------------------------------

class TsgTexture:
    __slots__ = ("name", "width", "height", "fmt", "rgba")

    def __init__(self, name, width, height, fmt, rgba):
        self.name = name
        self.width = width
        self.height = height
        self.fmt = fmt
        self.rgba = rgba


def _read_cstr(data, off, maxlen=64):
    end = off
    limit = min(len(data), off + maxlen)
    while end < limit and data[end] != 0:
        end += 1
    return data[off:end].decode("latin1", errors="replace")


def parse_itxd(data):
    """Parse an X360 .itxd texture dictionary. Returns (list[TsgTexture], warnings)."""
    warnings = []
    if data[:4] != b"uz\x00\x03":
        return [], ["Not an X360 .itxd file (bad magic)"]

    texinfo = struct.unpack_from(">I", data, 0x18)[0]
    texinfo_end = struct.unpack_from(">I", data, 0x1C)[0]

    textures = []
    ti = texinfo
    while ti <= texinfo_end and ti + 0x100 <= len(data):
        name = _read_cstr(data, ti + 0x8)
        width = struct.unpack_from(">I", data, ti + 0x7C)[0]
        height = struct.unpack_from(">I", data, ti + 0x80)[0]
        size = struct.unpack_from(">I", data, ti + 0xB4)[0]
        offset = struct.unpack_from(">I", data, ti + 0xB8)[0]
        fmt = data[ti + 0xBF]

        if offset + size > len(data) or width == 0 or height == 0:
            warnings.append(f"Skipped '{name}': bounds/size look invalid")
            ti += 0x100
            continue

        raw = data[offset:offset + size]
        try:
            if fmt == 0x52:  # DXT1
                untiled = unswizzle_x360(swap_byte_order_x360(raw), width, height, 4, 8)
                rgba = decode_dxt(untiled, width, height, "dxt1")
            elif fmt == 0x53:  # DXT3
                untiled = unswizzle_x360(swap_byte_order_x360(raw), width, height, 4, 16)
                rgba = decode_dxt(untiled, width, height, "dxt3")
            elif fmt == 0x54:  # DXT5
                untiled = unswizzle_x360(swap_byte_order_x360(raw), width, height, 4, 16)
                rgba = decode_dxt(untiled, width, height, "dxt5")
            elif fmt == 0x02:  # A8 (alpha-only)
                untiled = unswizzle_x360(raw, width, height, 1, 1)
                rgba = bytes(v for a in untiled for v in (255, 255, 255, a))
            elif fmt == 0x86:  # ARGB8888 (untiled as raw 4-byte texels)
                untiled = unswizzle_x360(raw, width, height, 1, 4)
                rgba = bytearray(len(untiled))
                for i in range(0, len(untiled) - 3, 4):
                    a, r, g, b = untiled[i], untiled[i + 1], untiled[i + 2], untiled[i + 3]
                    rgba[i:i + 4] = bytes((r, g, b, a))
                rgba = bytes(rgba)
            else:
                warnings.append(f"Skipped '{name}': unhandled format 0x{fmt:02X}")
                ti += 0x100
                continue
        except (struct.error, IndexError) as e:
            warnings.append(f"Skipped '{name}': decode error ({e})")
            ti += 0x100
            continue

        textures.append(TsgTexture(name, width, height, fmt, rgba))
        ti += 0x100

    return textures, warnings


# ---------------------------------------------------------------------------
# Finding texture-name references inside mesh files
# ---------------------------------------------------------------------------
#
# Mesh (.preinstanced) files sometimes embed the plain-text names of the
# textures/materials they use, interspersed with binary data (and, since
# this is a plain byte-pattern scan of a binary file, plenty of coincidental
# ASCII-looking noise from unrelated float/index data). The noise is
# filtered out entirely by only keeping hits that exactly match a texture
# name that was actually decoded from a real .itxd file - a candidate that
# doesn't match a real texture name is simply not a texture reference.
#
# Verified against this project's zone01 terrain mesh: matching each
# submesh to its nearest preceding texture-name hit produced a plausible,
# physically-sensible assignment (e.g. the two largest submeshes, by far,
# matched to "gts_grass" - correct, since grass covers most of a terrain
# zone; small patch submeshes matched "gts_dirtongrass_patch"; sidewalk
# strips matched "sidewalk_dualtone"). This is a heuristic, not a decoded
# field - it can be wrong, particularly when a mesh file uses a texture
# name that never appears in it as plain text.

_NAME_RE = re.compile(rb"[a-z][a-z0-9_]{5,}")


def find_texture_name_hits(data, known_names_lower):
    """Scan `data` for byte offsets where a known texture name appears as
    plain ASCII text. `known_names_lower` is any dict/set keyed by
    lowercase texture name (e.g. the tex_library produced by
    _load_itxd_library, or a plain set of lowercase names) - only the KEYS
    are used for matching. Returns a sorted list of (offset, lowercase_name)
    pairs; the lowercase name is exactly the key to look `known_names_lower`
    back up with, so callers never need to case-restore it themselves."""
    hits = []
    for m in _NAME_RE.finditer(data):
        s = m.group().decode("ascii")
        if s in known_names_lower:
            hits.append((m.start(), s))
    hits.sort(key=lambda h: h[0])
    return hits


def nearest_preceding(hits, offset):
    """Given hits sorted by offset (as from find_texture_name_hits), return
    the (lowercase) name of the hit with the largest offset <= `offset`, or
    the earliest hit if none precedes it, or None if hits is empty."""
    best = None
    for off, name in hits:
        if off <= offset:
            best = name
        else:
            break
    if best is None and hits:
        best = hits[0][1]
    return best
