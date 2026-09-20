# Bone hierarchy extraction from The Simpsons Game (2007) .hko / .hkt Havok
# ragdoll files.
#
# These files are genuine Havok Physics 4.1.0 packfiles (confirmed via the
# magic bytes 57 E0 E0 57 10 C0 C0 10, and cross-checked structurally against
# the public HavokLib project). Fully decoding the physics object graph
# (per-bone rigid body position/rotation/shape) needs Havok 4.1's exact
# in-memory class layouts, which aren't recoverable from these files alone -
# see the addon README for what was and wasn't solved there.
#
# What IS reliably extractable, with zero ambiguity, is the bone hierarchy
# itself: the ragdoll setup stores each collidable bone's full ancestry as a
# plain pipe-delimited path string, e.g.:
#   CHARACTER|MODEL|skel_lotr4|reference|AITrajectory|m_pelvis|l_hip|l_knee|l_ankle|ignore_collision_l_ankle
# The last segment is always "ignore_collision_<last bone>" (a collision
# filter pair name, not a bone) and is dropped. What's left, in order, is a
# root-to-leaf bone chain - the union of all such chains across the file
# gives the complete parent/child hierarchy for every bone that has a
# collision body.
#
# NOTE: this is the ragdoll/collision skeleton, not necessarily every bone
# in the full animation rig (fingers, facial bones, etc. commonly have no
# collision body and so won't appear here).

import re
import math

_PATH_RE = re.compile(rb"[ -~]{4,}")


def guess_bone_direction(name):
    """Best-effort, name-based guess of which way a bone should point in a
    generated placeholder rest pose, since real bind-pose transforms aren't
    recoverable from this file (see module docstring). Returns a
    ((dx, dy, dz), length) pair - a normalized-ish direction the bone
    extends from its parent's tail, and a plausible length in meters.

    This is deliberately just a heuristic to make the generated armature
    look roughly like a humanoid T-pose (spine up, legs down, arms out)
    instead of a straight vertical stack, so it's easier to hand-pose
    against an imported mesh. It is NOT real bind-pose data.
    """
    side = -1.0 if name.startswith("l_") else (1.0 if name.startswith("r_") else 0.0)
    n = name.lower()

    # (dx, dy, dz), length - dx gets multiplied by side (0 for center bones)
    if "twist" in n:
        vec, length = (0.6, 0.0, -0.3), 0.08
    elif "clav" in n:
        vec, length = (0.8, 0.0, 0.15), 0.12
    elif "shoulder" in n:
        vec, length = (1.0, 0.0, -0.05), 0.28
    elif "elbow" in n:
        vec, length = (1.0, 0.0, -0.15), 0.25
    elif "wrist" in n or "hand" in n:
        vec, length = (1.0, 0.0, -0.1), 0.2
    elif "hip" in n:
        vec, length = (0.5, 0.0, -0.9), 0.45
    elif "knee" in n:
        vec, length = (0.15, 0.0, -1.0), 0.45
    elif "ankle" in n:
        vec, length = (0.0, 0.3, -0.4), 0.15
    elif "pelvis" in n:
        vec, length = (0.0, 0.0, 1.0), 0.2
    elif "lumbar" in n:
        vec, length = (0.0, 0.0, 1.0), 0.18
    elif "thoracic" in n:
        vec, length = (0.0, 0.0, 1.0), 0.22
    elif "neck" in n:
        vec, length = (0.0, 0.0, 1.0), 0.12
    elif "head" in n:
        vec, length = (0.0, 0.0, 1.0), 0.2
    else:
        vec, length = (0.3, 0.0, 1.0), 0.15

    dx, dy, dz = vec
    dx *= side
    mag = math.sqrt(dx * dx + dy * dy + dz * dz) or 1.0
    return (dx / mag, dy / mag, dz / mag), length


class BoneHierarchy:
    __slots__ = ("skeleton_name", "parents", "order")

    def __init__(self, skeleton_name, parents, order):
        self.skeleton_name = skeleton_name  # e.g. "skel_lotr4"
        self.parents = parents              # dict: bone_name -> parent_name or None
        self.order = order                  # list of bone names in first-seen order


def parse_bone_hierarchy(data):
    """Extract the bone hierarchy from a .hko/.hkt file's embedded ragdoll
    path strings. Returns a BoneHierarchy, or None if no such strings are
    found (e.g. a pure static-collision .hkt with no ragdoll bones)."""

    strings = _PATH_RE.findall(data)
    paths = [s.decode("latin1") for s in strings
             if b"|" in s and s.startswith(b"CHARACTER|MODEL|")]
    if not paths:
        return None

    parents = {}
    order = []
    skeleton_name = None

    for p in paths:
        parts = p.split("|")
        if len(parts) < 6:
            continue
        skeleton_name = parts[2]
        # parts[0:5] = CHARACTER, MODEL, <skeleton name>, reference, AITrajectory
        # parts[-1]  = ignore_collision_<last bone> (not a bone - drop it)
        bones = parts[5:-1]
        prev = None
        for b in bones:
            if b not in parents:
                parents[b] = prev
                order.append(b)
            prev = b

    if not order:
        return None
    return BoneHierarchy(skeleton_name, parents, order)
