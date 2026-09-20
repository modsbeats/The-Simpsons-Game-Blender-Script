# Animation clip catalog extraction from The Simpsons Game (2007) .bnk
# animation bank files (e.g. Homer.bnk.XEN).
#
# .bnk files are a real, distinct container from everything else this addon
# reads (not RenderWare-style, not Havok) - identified purely by structural
# reverse engineering, cross-validated between multiple character variants
# (homer / homer_gummi / homer_helium).
#
# What's solid, verified against every clip in every .bnk file checked:
#   - The clip directory: a table of (nameOffset, trackListOffset) pairs,
#     counted by a header field at absolute offset 0x40.
#   - Each clip's track list is a singly-linked list of 24-byte nodes:
#       [type:u16][unused:u16][dataOffset:u32][zero:u32][next:u32][zero:u32]
#   - One track type, 0x1600, is a universal "clip metadata" track whose
#     data is always exactly three floats: (0.0, frame_count, 2.0). This was
#     verified across all 68 clips in Homer.bnk - every single value is a
#     physically sensible animation length (2 frames for an instant takeoff,
#     361 frames for a held looping idle, etc.) with zero exceptions.
#   - Other track types (e.g. 0x1c01) were found to hold data that's
#     BYTE-IDENTICAL across completely different clips (verified: "run" and
#     "walk_run" have the exact same bytes in this track) - meaning they are
#     shared/constant metadata, not per-clip animation curves. This
#     correctly ruled out an earlier hypothesis that these were per-clip
#     bone-track data.
#
# What's NOT solved: the actual per-frame bone position/rotation keyframe
# values. These live in a much larger data region referenced by a pointer
# right after the 0x1600 duration track. That region's values are int16
# (not float) and their range/pattern is consistent with quantized rotation
# data, but the exact per-keyframe record layout and channel-to-bone mapping
# were not cracked despite several different empirical approaches (byte
# alignment scanning, cross-file diffing, type-tag consistency checks, and
# bulk-pointer gap analysis). A future attempt at this will need either the
# original tools/SDK or the ability to observe the game decode this data
# live (e.g. via an emulator debugger) - manual static analysis alone
# plateaued here across multiple independent lines of attack.
#
# Because of that gap, this module only extracts the clip catalog (name +
# duration) - genuinely useful on its own (see every animation that exists
# for a character and how long it is) - not full motion curves.

import struct

CLIP_COUNT_FIELD_OFFSET = 0x40
CLIP_TABLE_START = 0x50
DURATION_TRACK_TYPE = 0x1600


class AnimClip:
    __slots__ = ("name", "duration_frames")

    def __init__(self, name, duration_frames):
        self.name = name
        self.duration_frames = duration_frames


def _read_cstr(data, off, maxlen=64):
    end = off
    limit = min(len(data), off + maxlen)
    while end < limit and data[end] != 0:
        end += 1
    try:
        return data[off:end].decode("ascii")
    except UnicodeDecodeError:
        return None


def _looks_like_clip_name(name):
    if name is None or len(name) < 2:
        return False
    return all(c.islower() or c == "_" or c.isdigit() for c in name)


def parse_clip_directory(data):
    """Extract the clip catalog (name + duration in frames) from a .bnk
    file. Returns (list[AnimClip], warnings). Clips whose structure doesn't
    match what's expected (e.g. a corrupt or differently-versioned file) are
    skipped individually rather than aborting the whole parse."""

    warnings = []
    if len(data) < CLIP_TABLE_START + 4:
        return [], ["File too small to be a recognized .bnk"]

    count = struct.unpack_from(">I", data, CLIP_COUNT_FIELD_OFFSET)[0]
    if count == 0 or count > 4096:
        return [], [f"Clip count field looks invalid ({count}) - not parsing further"]

    clips = []
    for i in range(count):
        pos = CLIP_TABLE_START + i * 4
        if pos + 4 > len(data):
            break
        rec_off = struct.unpack_from(">I", data, pos)[0]
        if rec_off == 0 or rec_off + 8 > len(data):
            continue

        name_off, track_off = struct.unpack_from(">II", data, rec_off)
        if name_off == 0 or name_off >= len(data):
            continue
        name = _read_cstr(data, name_off)
        if not _looks_like_clip_name(name):
            continue

        # Walk the track list looking for the 0x1600 duration track.
        node = track_off
        seen = set()
        duration = None
        for _ in range(16):
            if node in seen or node == 0 or node + 24 > len(data):
                break
            seen.add(node)
            try:
                ttype, _unused, dataoff, _z1, nxt, _z2 = struct.unpack_from(
                    ">HHIIII", data, node)
            except struct.error:
                break
            if ttype == DURATION_TRACK_TYPE:
                if dataoff + 12 <= len(data):
                    _zero, frames, _tag = struct.unpack_from(">fff", data, dataoff)
                    duration = frames
                break
            node = nxt

        if duration is None:
            warnings.append(f"Clip '{name}': couldn't find its duration track - skipped")
            continue

        clips.append(AnimClip(name, duration))

    return clips, warnings
