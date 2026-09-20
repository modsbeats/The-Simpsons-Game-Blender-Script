bl_info = {
    "name": "The Simpsons Game (2007) - XEN Import/Export",
    "author": "Antonio (with Claude)",
    "version": (1, 1, 0),
    "blender": (4, 0, 0),
    "location": "File > Import-Export",
    "description": "Import meshes (.preinstanced), textures (.itxd) and ragdoll bone "
                    "hierarchies (.hko/.hkt) from The Simpsons Game (2007) Xbox 360 (XEN) "
                    "build, and re-export (patch) edited mesh geometry back into a copy "
                    "of the original file.",
    "warning": "Mesh export only supports edits that keep vertex count/order unchanged. "
                "Collision shape data (exact per-bone size/position) and full bind-pose "
                "skinning are not solved.",
    "category": "Import-Export",
}

import bpy
import bmesh
import io
import os
import re
import struct
import math
from bpy.props import (
    StringProperty,
    BoolProperty,
    CollectionProperty,
)
from bpy_extras.io_utils import ImportHelper, ExportHelper

from . import tsg_textures
from . import tsg_bones
from . import tsg_animations

# ---------------------------------------------------------------------------
# Format notes
# ---------------------------------------------------------------------------
# The Simpsons Game (2007) ships "preinstanced" mesh files: a RenderWare-derived
# container that has already been pre-instanced for the target platform's GPU.
# XEN (Xbox 360 / Xenon) and PS3 (Cell) builds are both big-endian, and share
# the same outer chunk signature; only the PC/pal_it build differs.
#
# A per-mesh "clump" chunk is identified by the byte signature:
#   33 EA 00 00 <4 bytes> 2D 00 02 1C
# Immediately after that signature come two little-endian 32-bit fields
# (FaceDataOff, MeshDataSize) followed by a big-endian offset table and a
# per-submesh table, matching the layout used by the community's PS3
# importer (Turk645/Simpsons-Game-PS3-Blender-Plugin).
#
# IMPORTANT DIVERGENCE FROM THE PS3 REFERENCE, found by direct verification
# against this project's XEN files (byte-level inspection + reconstructing
# real geometry and checking bounding boxes/index validity):
#   - VertexStart is NOT offset by FaceDataOff in these XEN files - only by
#     MeshChunkStart. Adding FaceDataOff (as the PS3 script does) points into
#     unrelated/garbage data here.
#   - The "FaceCount" field at a fixed relative offset in the vertex
#     sub-header is unreliable in these files (reads huge/zero garbage).
#     Instead, the index (triangle-strip) buffer is located empirically: it
#     always ends exactly where the (correctly-computed) vertex buffer
#     begins, so we scan backward from VertexStart while 16-bit big-endian
#     values are either a valid vertex index or the 0xFFFF strip terminator.
#
# Vertex sub-chunk (relative, all reads big-endian unless noted):
#   +0x00  u32  VertChunkTotalSize
#   +0x04  u32  VertChunkSize          (bytes per vertex)
#   +0x10  u32  VertexStart (relative) -> add MeshChunkStart only
#
# Each vertex record has position as the first 3 big-endian floats, and a
# UV pair as the LAST 8 bytes of the record (2 big-endian floats, V flipped).
# Everything in between (normals/tangents/skin weights/color) is untouched by
# this addon - it is preserved byte-for-byte on export.
#
# Faces are stored as triangle strips, each terminated by index 0xFFFF.
#
# Not every regex match / table entry yields a valid submesh (some XEN files
# contain degenerate or duplicate sub-table entries - e.g. collision proxies
# or empty LOD slots). Those are detected (zero-volume bounding box, no
# decodable indices, out-of-range indices, duplicate offsets) and skipped.

MESH_SIG = re.compile(b"\x33\xEA\x00\x00....\x2D\x00\x02\x1C", re.DOTALL)

MAX_REASONABLE_INDICES = 400000
MAX_REASONABLE_VERTS = 200000


def strip_to_faces(strip):
    """Convert one triangle strip (list of vertex indices) into triangle tuples."""
    faces = []
    flipped = False
    for i in range(len(strip) - 2):
        a, b, c = strip[i], strip[i + 1], strip[i + 2]
        if a == b or b == c or a == c:
            flipped = not flipped
            continue
        if flipped:
            faces.append((c, b, a))
        else:
            faces.append((b, c, a))
        flipped = not flipped
    return faces


class SubMesh:
    """One parsed submesh: geometry plus the exact file offsets it came from,
    so an editor can write modified positions/UVs back into a copy of the
    original file later."""

    __slots__ = (
        "verts", "uvs", "faces",
        "vertex_start", "vertex_chunk_size", "vertex_count",
        "uv_offset_in_chunk",
        "vertex_subheader_addr", "mesh_chunk_start",
    )

    def __init__(self):
        self.verts = []
        self.uvs = []
        self.faces = []
        self.vertex_start = 0
        self.vertex_chunk_size = 0
        self.vertex_count = 0
        self.uv_offset_in_chunk = 0
        # Needed only for the experimental full-rebuild exporter: the
        # address of this submesh's vertex sub-header (p2 - where
        # VertChunkTotalSize/VertChunkSize/VertexStart-relative live) and
        # the mesh_chunk_start that VertexStart is relative to. The safe
        # Patch exporter doesn't need these; it only overwrites bytes that
        # already exist.
        self.vertex_subheader_addr = 0
        self.mesh_chunk_start = 0


def find_face_start(data, vertex_start, vert_count, pad_tolerance=4):
    """The index (triangle-strip) buffer for a submesh always ends at or
    near where its vertex buffer begins. Walk backward from vertex_start
    while 16-bit big-endian values are either a plausible vertex index or
    the 0xFFFF strip terminator.

    Some submeshes have a couple of bytes of padding between the index
    buffer's final 0xFFFF terminator and the start of the vertex buffer
    (observed directly: the value immediately before vertex_start is
    garbage, but the value 4 bytes before it is a valid 0xFFFF terminator,
    consistently, across multiple otherwise-normal submeshes). Without
    tolerating this, those submeshes' index buffers were being missed
    entirely (read as zero-length), silently dropping real geometry - on
    one file in this project, this was the exact cause of an entire
    character's legs being skipped on import.

    The fix is narrowly scoped on purpose: only the boundary immediately
    at vertex_start is allowed to have a few bytes of padding skipped
    (tried once, stepping inward by up to pad_tolerance words). After that
    single adjustment, the scan is the same strict "stop at the first
    non-matching word" walk as before. An earlier version of this fix
    tolerated gaps throughout the *whole* backward scan, which was wrong -
    it let the scan wander through unrelated file data whenever a
    coincidental small number happened to be less than vert_count,
    corrupting results even for submeshes that worked fine before (caught
    by comparing index counts before/after against known-good files, not
    just checking the previously-broken ones).
    """
    start = vertex_start
    for skip_words in range(pad_tolerance + 1):
        candidate = vertex_start - skip_words * 2
        if candidate - 2 < 0:
            break
        v = struct.unpack_from(">H", data, candidate - 2)[0]
        if v == 0xFFFF or v < vert_count:
            start = candidate
            break
    else:
        start = vertex_start

    pos = start
    while pos - 2 >= 0:
        v = struct.unpack_from(">H", data, pos - 2)[0]
        if v == 0xFFFF or v < vert_count:
            pos -= 2
        else:
            break
    return pos


def parse_preinstanced(data, filesize_hint=None):
    """Parse a .preinstanced byte buffer. Returns a list of SubMesh, one per
    successfully-parsed clump/submesh combo found. Malformed matches (regex
    false-positives, degenerate/duplicate sub-table entries, or headers that
    don't fit the layout described above) are skipped with a warning rather
    than raised, since the signature scan is a heuristic, not a real chunk
    directory - see the format notes above this function."""

    filesize = filesize_hint if filesize_hint is not None else len(data)
    results = []
    warnings = []
    seen_offsets = set()

    def u32be(off):
        return struct.unpack_from(">I", data, off)[0]

    def u32le(off):
        return struct.unpack_from("<I", data, off)[0]

    for match_index, m in enumerate(MESH_SIG.finditer(data)):
        try:
            pos = m.end() + 4
            if pos + 8 > len(data):
                continue
            pos += 4  # FaceDataOff (present in the header, unused for geometry)
            pos += 4  # MeshDataSize (unused)
            mesh_chunk_start = pos

            pos += 0x14
            if pos + 8 > len(data):
                continue
            table_count = u32be(pos)
            pos += 4
            sub_count = u32be(pos)
            pos += 4

            if table_count > 4096 or sub_count > 4096:
                # Almost certainly a false-positive signature match.
                continue

            pos += table_count * 8  # (u32 unused, u32 offset) pairs, skipped
            sub_table_start = pos

            for i in range(sub_count):
                p = sub_table_start + i * 0xC + 8
                if p + 4 > len(data):
                    continue
                offset = u32be(p)
                chunk_head_pos = offset + mesh_chunk_start + 0xC
                if chunk_head_pos + 4 > len(data):
                    continue
                vert_count_data_off = u32be(chunk_head_pos) + mesh_chunk_start
                p2 = vert_count_data_off
                if p2 + 0x14 > len(data):
                    continue

                dedupe_key = (mesh_chunk_start, offset)
                if dedupe_key in seen_offsets:
                    continue  # duplicate sub-table entry (seen in some files)
                seen_offsets.add(dedupe_key)

                vert_chunk_total_size = u32be(p2)
                vert_chunk_size = u32be(p2 + 0x04)
                if vert_chunk_size == 0:
                    continue
                vert_count = vert_chunk_total_size // vert_chunk_size
                if vert_count == 0 or vert_count > MAX_REASONABLE_VERTS:
                    continue

                vertex_start = u32be(p2 + 0x10) + mesh_chunk_start
                if vertex_start < 0 or vertex_start + vert_count * vert_chunk_size > filesize:
                    continue

                face_start = find_face_start(data, vertex_start, vert_count)
                n_idx = (vertex_start - face_start) // 2
                if n_idx < 3 or n_idx > MAX_REASONABLE_INDICES:
                    continue

                # --- indices / triangle strips ---
                idxs = struct.unpack_from(f">{n_idx}H", data, face_start)
                strips = []
                cur = []
                for idx in idxs:
                    if idx == 0xFFFF:
                        if cur:
                            strips.append(cur)
                        cur = []
                    else:
                        cur.append(idx)
                if cur:
                    strips.append(cur)

                faces = []
                for s in strips:
                    faces.extend(strip_to_faces(s))
                if not faces:
                    continue

                max_idx = max(max(f) for f in faces)
                if max_idx >= vert_count:
                    continue  # index buffer doesn't match this vertex chunk

                # --- vertices / uvs ---
                # UV location depends on the vertex format, determined
                # empirically by scanning every plausible offset and picking
                # the one that gives sane, varying 0-1-ish values (verified
                # against real files of each size found in this project):
                #   - Skinned character formats (48/56 bytes - these carry
                #     bone index/weight data) put UV at a FIXED offset of 16,
                #     right after position + one other field. The trailing
                #     bytes are bone/skin data, NOT uv - reading the "last 8
                #     bytes" here (as this addon's first version did) silently
                #     produced garbage (constant huge floats, even NaN).
                #   - Non-skinned formats (28/36 bytes - props/terrain) put
                #     UV in the LAST 8 bytes.
                # If a future file uses some other vertex size, this falls
                # back to the last-8-bytes rule, but validates the result and
                # discards the submesh rather than importing garbage UVs.
                uv_offset = 16 if vert_chunk_size >= 40 else vert_chunk_size - 8

                verts = []
                uvs = []
                uv_ok = True
                for v in range(vert_count):
                    base = vertex_start + v * vert_chunk_size
                    x, y, z = struct.unpack_from(">fff", data, base)
                    verts.append((x, y, z))
                    u, vv = struct.unpack_from(">ff", data, base + uv_offset)
                    if not (math.isfinite(u) and math.isfinite(vv)
                            and -8.0 <= u <= 8.0 and -8.0 <= vv <= 8.0):
                        uv_ok = False
                        break
                    uvs.append((u, 1.0 - vv))

                if not uv_ok:
                    warnings.append(
                        f"Submesh at vertex_start={hex(vertex_start)} (vertex size "
                        f"{vert_chunk_size}) had out-of-range UVs at the expected "
                        f"offset - imported with blank (0,0) UVs instead of garbage")
                    uvs = [(0.0, 0.0)] * vert_count

                # Degenerate check: an all-identical vertex buffer is a
                # duplicate/placeholder entry, not real geometry.
                xs = [v[0] for v in verts]
                ys = [v[1] for v in verts]
                zs = [v[2] for v in verts]
                if (max(xs) - min(xs)) + (max(ys) - min(ys)) + (max(zs) - min(zs)) < 1e-6:
                    continue

                sm = SubMesh()
                sm.vertex_start = vertex_start
                sm.vertex_chunk_size = vert_chunk_size
                sm.vertex_count = vert_count
                sm.uv_offset_in_chunk = uv_offset
                sm.vertex_subheader_addr = p2
                sm.mesh_chunk_start = mesh_chunk_start
                sm.verts = verts
                sm.uvs = uvs
                sm.faces = faces
                results.append(sm)

        except (struct.error, IndexError):
            warnings.append(f"Skipped malformed chunk at match #{match_index}")
            continue

    return results, warnings


# ---------------------------------------------------------------------------
# Import
# ---------------------------------------------------------------------------

def _get_or_create_image(tex):
    """Create (or reuse, by name) a packed Blender image from a decoded
    TsgTexture. Shared by the texture importer and the mesh importer's
    auto-material-assignment path so the same texture isn't decoded/stored
    twice in one session."""
    existing = bpy.data.images.get(tex.name)
    if existing is not None and existing.size[0] == tex.width and existing.size[1] == tex.height:
        return existing

    img = bpy.data.images.new(tex.name, width=tex.width, height=tex.height, alpha=True)
    flat = [c / 255.0 for c in tex.rgba]
    row_len = tex.width * 4
    flipped = []
    for y in range(tex.height - 1, -1, -1):
        flipped.extend(flat[y * row_len:(y + 1) * row_len])
    img.pixels.foreach_set(flipped)
    img.pack()
    return img


def _get_or_create_material(tex):
    mat_name = f"TSG_{tex.name}"
    existing = bpy.data.materials.get(mat_name)
    if existing is not None:
        return existing

    mat = bpy.data.materials.new(mat_name)
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    bsdf = nodes.get("Principled BSDF")
    tex_node = nodes.new("ShaderNodeTexImage")
    tex_node.image = _get_or_create_image(tex)
    tex_node.location = (-300, 300)
    if bsdf is not None:
        links.new(tex_node.outputs["Color"], bsdf.inputs["Base Color"])
        if "Alpha" in bsdf.inputs:
            links.new(tex_node.outputs["Alpha"], bsdf.inputs["Alpha"])
    return mat


def _load_itxd_library(textures_dir):
    """Recursively parse every .itxd under textures_dir. Returns
    (dict[lower_name -> TsgTexture], list[warning str])."""
    warnings = []
    by_name = {}
    for root, _dirs, files in os.walk(textures_dir):
        for fn in files:
            if not fn.lower().endswith(".itxd"):
                continue
            path = os.path.join(root, fn)
            try:
                with open(path, "rb") as fh:
                    data = fh.read()
            except OSError as e:
                warnings.append(f"Couldn't read {path}: {e}")
                continue
            textures, tex_warnings = tsg_textures.parse_itxd(data)
            warnings.extend(tex_warnings)
            for t in textures:
                by_name[t.name.lower()] = t
    return by_name, warnings


def _find_textures_root(start_dir, max_levels=10):
    """Climb up from start_dir looking for the nearest ancestor directory
    whose subtree contains at least one .itxd file. Mesh and texture files
    in this game commonly live under a shared root (e.g. .../pal_it/) but
    in completely different, non-adjacent subfolders (.../assets/chars/...
    vs .../assets_rws/.../texture_dictionary/...), so a simple "look in the
    same folder" check isn't enough - this is what lets material
    auto-assignment work with zero manual configuration in the common case
    of importing straight from an extracted game archive."""
    d = os.path.abspath(start_dir)
    for _ in range(max_levels):
        for root, _dirs, files in os.walk(d):
            if any(f.lower().endswith(".itxd") for f in files):
                return d
        parent = os.path.dirname(d)
        if parent == d:
            break
        d = parent
    return None


class IMPORT_OT_simpsons_xen(bpy.types.Operator, ImportHelper):
    bl_idname = "import_scene.simpsons_xen_preinstanced"
    bl_label = "Import"
    bl_description = "Import The Simpsons Game (2007) XEN .preinstanced mesh(es)"
    bl_options = {"PRESET", "UNDO"}

    filename_ext = ".preinstanced"
    filter_glob: StringProperty(default="*.preinstanced", options={"HIDDEN"})
    files: CollectionProperty(type=bpy.types.OperatorFileListElement)
    directory: StringProperty(subtype="DIR_PATH")

    apply_z_up_rotation: BoolProperty(
        name="Rotate to Blender Z-up",
        description="Apply the +90 deg X rotation the game's Y-up meshes need in Blender",
        default=True,
    )
    auto_assign_materials: BoolProperty(
        name="Auto-Assign Materials from Textures",
        description=(
            "Search for .itxd texture dictionaries and try to assign each "
            "submesh a matching material, based on texture-name text found "
            "inside the mesh file itself. This is a heuristic (nearest matching "
            "name found before each submesh's data), verified to work well on "
            "this project's files but not guaranteed for every mesh - see README. "
            "If Textures Folder is left blank, this searches upward from each "
            "imported file's own folder for the nearest one that contains any "
            ".itxd files - works automatically for a normal extracted game "
            "archive, no manual folder picking needed"
        ),
        default=True,
    )
    join_submeshes: BoolProperty(
        name="Join Submeshes Into One Object",
        description=(
            "Join all of each file's submeshes into a single object for a "
            "tidier outliner. WARNING: this permanently disables Export Patch "
            "for the joined result - the exporter needs each submesh's own "
            "file-offset metadata, which a Blender join operation discards. "
            "Leave off if you plan to edit and re-export back into the game"
        ),
        default=False,
    )
    textures_dir: StringProperty(
        name="Textures Folder",
        description="Folder to search (recursively) for .itxd files. Leave blank "
                    "to auto-detect by searching upward from each imported file",
        subtype="DIR_PATH",
    )

    def execute(self, context):
        paths = [os.path.join(self.directory, f.name) for f in self.files] if self.files \
            else [self.filepath]

        tex_library = {}
        if self.auto_assign_materials:
            explicit_dir = bpy.path.abspath(self.textures_dir) if self.textures_dir else None
            if explicit_dir and os.path.isdir(explicit_dir):
                tex_library, tex_warnings = _load_itxd_library(explicit_dir)
                for w in tex_warnings:
                    self.report({"WARNING"}, w)
            else:
                # Auto-detect: search upward from each mesh file's own
                # folder, since different meshes in one batch could live in
                # different parts of the asset tree.
                seen_roots = set()
                for path in paths:
                    if not os.path.isfile(path):
                        continue
                    root = _find_textures_root(os.path.dirname(path))
                    if root and root not in seen_roots:
                        seen_roots.add(root)
                        lib, tex_warnings = _load_itxd_library(root)
                        for w in tex_warnings:
                            self.report({"WARNING"}, w)
                        tex_library.update(lib)
                if not tex_library:
                    self.report(
                        {"WARNING"},
                        "Auto-Assign Materials is on but no .itxd textures were found "
                        "searching upward from the imported file(s) - importing without "
                        "materials. Set Textures Folder explicitly to fix this.")

        total_meshes = 0
        total_materials = 0
        for path in paths:
            if not os.path.isfile(path):
                continue
            with open(path, "rb") as fh:
                data = fh.read()

            submeshes, warnings = parse_preinstanced(data)
            for w in warnings:
                self.report({"WARNING"}, w)

            if not submeshes:
                self.report({"WARNING"}, f"No meshes found in {os.path.basename(path)}")
                continue

            base_name = os.path.basename(path)
            for ext in (".XEN.preinstanced", ".preinstanced"):
                if base_name.lower().endswith(ext.lower()):
                    base_name = base_name[: -len(ext)]
                    break

            tex_hits = []
            if tex_library:
                tex_hits = tsg_textures.find_texture_name_hits(data, tex_library)

            collection = bpy.data.collections.new(base_name)
            context.scene.collection.children.link(collection)
            file_objects = []

            for i, sm in enumerate(submeshes):
                mesh = bpy.data.meshes.new(f"{base_name}_{i}")
                obj = bpy.data.objects.new(f"{base_name}_{i}", mesh)
                collection.objects.link(obj)

                bm = bmesh.new()
                bverts = [bm.verts.new(v) for v in sm.verts]
                bm.verts.ensure_lookup_table()
                uv_layer = bm.loops.layers.uv.verify()
                for tri in sm.faces:
                    try:
                        f = bm.faces.new((bverts[tri[0]], bverts[tri[1]], bverts[tri[2]]))
                    except ValueError:
                        continue
                    f.smooth = True
                    for loop in f.loops:
                        loop[uv_layer].uv = sm.uvs[loop.vert.index]

                bm.to_mesh(mesh)
                bm.free()
                # Belt-and-suspenders: make sure smooth shading actually
                # landed on the mesh, not just the bmesh we freed.
                for poly in mesh.polygons:
                    poly.use_smooth = True
                mesh.update()

                if tex_hits:
                    tex_name_lower = tsg_textures.nearest_preceding(tex_hits, sm.vertex_start)
                    if tex_name_lower is not None:
                        tex_obj = tex_library.get(tex_name_lower)
                        if tex_obj is not None:
                            mat = _get_or_create_material(tex_obj)
                            mesh.materials.append(mat)
                            total_materials += 1

                if self.apply_z_up_rotation:
                    obj.rotation_euler = (1.5707963705062866, 0.0, 0.0)

                # Metadata needed to patch this geometry back into a copy of
                # the source file on export. Vertex count/order must stay the
                # same for the patch to be valid.
                obj["preinstanced_source"] = path
                obj["preinstanced_vertex_start"] = sm.vertex_start
                obj["preinstanced_vertex_chunk_size"] = sm.vertex_chunk_size
                obj["preinstanced_vertex_count"] = sm.vertex_count
                obj["preinstanced_uv_offset"] = sm.uv_offset_in_chunk
                obj["preinstanced_vertex_subheader_addr"] = sm.vertex_subheader_addr
                obj["preinstanced_mesh_chunk_start"] = sm.mesh_chunk_start

                file_objects.append(obj)
                total_meshes += 1

            if self.join_submeshes and len(file_objects) > 1:
                # Joining discards the per-submesh file-offset metadata the
                # exporter needs (a joined mesh has one shared vertex list,
                # not a way back to which original submesh - and therefore
                # which file offset - each vertex came from). Strip the
                # metadata from the result rather than leave it pointing at
                # only the active object's old values, which would make the
                # exporter patch the wrong bytes without any error.
                for obj in file_objects:
                    obj.select_set(True)
                context.view_layer.objects.active = file_objects[0]
                with bpy.context.temp_override(
                        active_object=file_objects[0], selected_objects=file_objects,
                        selected_editable_objects=file_objects):
                    bpy.ops.object.join()
                joined = context.view_layer.objects.active
                joined.name = base_name
                for key in list(joined.keys()):
                    if key.startswith("preinstanced_"):
                        del joined[key]

        msg = f"Imported {total_meshes} mesh part(s)"
        if self.auto_assign_materials:
            msg += f", {total_materials} with an auto-assigned material"
        if self.join_submeshes:
            msg += " (joined - Export Patch is unavailable for joined objects)"
        self.report({"INFO"}, msg)
        return {"FINISHED"}


# ---------------------------------------------------------------------------
# Export (patch)
# ---------------------------------------------------------------------------

class EXPORT_OT_simpsons_xen(bpy.types.Operator, ExportHelper):
    bl_idname = "export_scene.simpsons_xen_preinstanced"
    bl_label = "Export"
    bl_description = (
        "Re-inject selected object(s)' vertex positions and UVs into a copy of "
        "the original .preinstanced file they were imported from. Vertex "
        "count/order must be unchanged, and the object's rotation must NOT be "
        "applied (Ctrl+A) - mesh data is patched in the same local space it "
        "was imported in. This does not rebuild the file structure, only "
        "patches existing vertex data in place."
    )
    bl_options = {"PRESET"}

    filename_ext = ".preinstanced"
    filter_glob: StringProperty(default="*.preinstanced", options={"HIDDEN"})

    def invoke(self, context, event):
        objs = [o for o in context.selected_objects
                if o.type == "MESH" and "preinstanced_source" in o]
        if objs:
            self.filepath = objs[0]["preinstanced_source"]
        return super().invoke(context, event)

    def execute(self, context):
        objs = [o for o in context.selected_objects
                if o.type == "MESH" and "preinstanced_source" in o]
        if not objs:
            self.report({"ERROR"},
                        "Select one or more mesh objects that were imported by this addon "
                        "(they carry the original file offsets needed to patch)")
            return {"CANCELLED"}

        source_paths = {o["preinstanced_source"] for o in objs}
        if len(source_paths) != 1:
            self.report({"ERROR"},
                        "Selected objects come from different source files - "
                        "export one file's parts at a time")
            return {"CANCELLED"}
        source_path = next(iter(source_paths))

        if not os.path.isfile(source_path):
            self.report({"ERROR"}, f"Original source file not found: {source_path}")
            return {"CANCELLED"}

        with open(source_path, "rb") as fh:
            buf = bytearray(fh.read())

        patched = 0
        for obj in objs:
            expected_count = obj["preinstanced_vertex_count"]
            mesh = obj.data
            if len(mesh.vertices) != expected_count:
                self.report(
                    {"ERROR"},
                    f"'{obj.name}': vertex count changed ({len(mesh.vertices)} vs "
                    f"{expected_count} at import) - this addon can only patch "
                    f"position/UV of existing vertices, not add or remove them. Skipped."
                )
                continue

            vstart = obj["preinstanced_vertex_start"]
            vsize = obj["preinstanced_vertex_chunk_size"]
            uv_off = obj["preinstanced_uv_offset"]

            # NOTE: obj.rotation_euler (set at import time for a friendlier
            # Blender viewport orientation) is a display-only object
            # transform - mesh.vertices stay in the file's original local
            # space unless the user explicitly applies that rotation
            # (Ctrl+A > Rotation). So no inverse rotation is needed here.
            # If the user DID apply rotation, this patch will be wrong -
            # that's called out in this operator's tooltip.

            uv_layer = mesh.uv_layers.active
            # Build per-vertex UV by averaging loop UVs (all loops of a vert
            # should share the same UV in this format; average is a safe
            # fallback if the artist introduced a seam).
            vert_uv_sum = [[0.0, 0.0] for _ in range(expected_count)]
            vert_uv_n = [0] * expected_count
            if uv_layer is not None:
                for loop in mesh.loops:
                    uv = uv_layer.data[loop.index].uv
                    vi = loop.vertex_index
                    vert_uv_sum[vi][0] += uv.x
                    vert_uv_sum[vi][1] += uv.y
                    vert_uv_n[vi] += 1

            for vi, v in enumerate(mesh.vertices):
                co = v.co
                off = vstart + vi * vsize
                struct.pack_into(">fff", buf, off, co.x, co.y, co.z)

                if uv_layer is not None and vert_uv_n[vi] > 0:
                    u = vert_uv_sum[vi][0] / vert_uv_n[vi]
                    vv = vert_uv_sum[vi][1] / vert_uv_n[vi]
                    struct.pack_into(">ff", buf, off + uv_off, u, 1.0 - vv)

            patched += 1

        if patched == 0:
            self.report({"ERROR"}, "Nothing was patched")
            return {"CANCELLED"}

        out_path = self.filepath
        if not out_path.lower().endswith(".preinstanced"):
            out_path += ".preinstanced"
        with open(out_path, "wb") as fh:
            fh.write(buf)

        self.report({"INFO"}, f"Patched {patched} mesh part(s) -> {out_path}")
        return {"FINISHED"}


class EXPORT_OT_simpsons_xen_rebuild(bpy.types.Operator, ExportHelper):
    bl_idname = "export_scene.simpsons_xen_preinstanced_rebuild"
    bl_label = "Export"
    bl_description = (
        "EXPERIMENTAL / BEST-EFFORT: rebuild the file with fully new geometry "
        "for the selected submesh(es), allowing the vertex/triangle count to "
        "change (unlike Export Patch, which can only move existing vertices). "
        "New geometry is appended to a copy of the file rather than resizing "
        "data in place, and only the specific pointer fields this addon has "
        "directly verified are updated. IMPORTANT: the byte offset the game's "
        "own loader uses to find a submesh's index buffer was never confirmed "
        "against the game itself (only a heuristic used for reading existing "
        "files) - the result is verified to re-parse correctly with THIS "
        "addon's own reader, but is NOT guaranteed to load correctly in the "
        "actual game. Use Export Patch instead if you only moved vertices."
    )
    bl_options = {"PRESET"}

    filename_ext = ".preinstanced"
    filter_glob: StringProperty(default="*.preinstanced", options={"HIDDEN"})

    def invoke(self, context, event):
        objs = [o for o in context.selected_objects
                if o.type == "MESH" and "preinstanced_source" in o]
        if objs:
            self.filepath = objs[0]["preinstanced_source"]
        return super().invoke(context, event)

    def execute(self, context):
        selected_mesh_objs = [o for o in context.selected_objects if o.type == "MESH"]
        patchable = [o for o in selected_mesh_objs if "preinstanced_source" in o]
        required_keys = (
            "preinstanced_source", "preinstanced_vertex_chunk_size",
            "preinstanced_uv_offset", "preinstanced_vertex_subheader_addr",
            "preinstanced_mesh_chunk_start", "preinstanced_vertex_start",
        )
        objs = [o for o in patchable if all(k in o for k in required_keys)]
        if not objs:
            if patchable:
                # Has some of this addon's tracking data (preinstanced_source)
                # but not the newer keys this operator needs - almost always
                # means these objects were imported by an older version of
                # this addon, before Mesh Rebuild existed.
                self.report(
                    {"ERROR"},
                    f"{len(patchable)} selected object(s) were imported by an "
                    f"older version of this addon and are missing the extra "
                    f"tracking data Mesh Rebuild needs (Export Patch still "
                    f"works fine on them). Re-import the .preinstanced file "
                    f"with the current addon version, then select the newly "
                    f"imported objects and try again.")
            else:
                self.report(
                    {"ERROR"},
                    "None of the selected objects have this addon's mesh "
                    "tracking data. If you used 'Join Submeshes Into One "
                    "Object' when importing, that deliberately removes this "
                    "data (a joined mesh can't be patched or rebuilt - "
                    "re-import without that option checked). Otherwise, "
                    "select mesh objects imported by this addon's Mesh "
                    "importer.")
            return {"CANCELLED"}

        source_paths = {o["preinstanced_source"] for o in objs}
        if len(source_paths) != 1:
            self.report({"ERROR"},
                        "Selected objects come from different source files - "
                        "export one file's parts at a time")
            return {"CANCELLED"}
        source_path = next(iter(source_paths))

        if not os.path.isfile(source_path):
            self.report({"ERROR"}, f"Original source file not found: {source_path}")
            return {"CANCELLED"}

        with open(source_path, "rb") as fh:
            original_data = fh.read()
        buf = bytearray(original_data)

        rebuilt = 0
        for obj in objs:
            mesh = obj.data
            vsize = obj["preinstanced_vertex_chunk_size"]
            uv_off = obj["preinstanced_uv_offset"]
            p2 = obj["preinstanced_vertex_subheader_addr"]
            mesh_chunk_start = obj["preinstanced_mesh_chunk_start"]
            old_vertex_start = obj["preinstanced_vertex_start"]
            old_vertex_count = obj["preinstanced_vertex_count"]

            new_count = len(mesh.vertices)
            if new_count == 0:
                self.report({"WARNING"}, f"'{obj.name}': no vertices, skipped")
                continue
            if new_count > 0xFFFE:
                self.report(
                    {"WARNING"},
                    f"'{obj.name}': {new_count} vertices exceeds this format's "
                    f"16-bit index limit (65534) - skipped")
                continue

            mesh.calc_loop_triangles()
            uv_layer = mesh.uv_layers.active
            vert_uv_sum = [[0.0, 0.0] for _ in range(new_count)]
            vert_uv_n = [0] * new_count
            if uv_layer is not None:
                for loop in mesh.loops:
                    uv = uv_layer.data[loop.index].uv
                    vi = loop.vertex_index
                    vert_uv_sum[vi][0] += uv.x
                    vert_uv_sum[vi][1] += uv.y
                    vert_uv_n[vi] += 1

            # Per-vertex bytes this addon doesn't understand (normals, skin
            # weights, color, etc.) can't be synthesized from Blender data -
            # reuse the nearest original vertex's own bytes as a template so
            # they're at least plausible, rather than zero-filling (which
            # would likely break skinning/shading entirely).
            new_vertex_bytes = bytearray(new_count * vsize)
            for vi, v in enumerate(mesh.vertices):
                template_i = min(vi, old_vertex_count - 1)
                template_off = old_vertex_start + template_i * vsize
                record = bytearray(original_data[template_off:template_off + vsize])
                struct.pack_into(">fff", record, 0, v.co.x, v.co.y, v.co.z)
                if uv_layer is not None and vert_uv_n[vi] > 0:
                    u = vert_uv_sum[vi][0] / vert_uv_n[vi]
                    vv = vert_uv_sum[vi][1] / vert_uv_n[vi]
                    struct.pack_into(">ff", record, uv_off, u, 1.0 - vv)
                new_vertex_bytes[vi * vsize:(vi + 1) * vsize] = record

            # Each triangle as its own 0xFFFF-terminated "strip" - simplest
            # possible valid encoding, no strip-optimization needed for
            # correctness (just for the GPU-side efficiency this addon isn't
            # attempting to replicate).
            # A guard of clearly-invalid index values, placed before the new
            # index buffer. Without this, the reader's backward index-buffer
            # scan (find_face_start - see its docstring) can wander past our
            # true boundary into whatever original file bytes happen to sit
            # right before it, if those bytes coincidentally look like valid
            # indices - caught by self-testing this rebuild against real
            # data, where it silently added one extra bogus triangle in
            # every test until this guard was added. 0xFFFE is never a
            # strip terminator (that's 0xFFFF) and is far larger than any
            # realistic vertex count, so it can never be mistaken for a
            # real index; more words than find_face_start's pad_tolerance
            # ensures the scan can't skip over all of them.
            new_index_bytes = bytearray(b"\xff\xfe" * 8)
            for tri in mesh.loop_triangles:
                new_index_bytes += struct.pack(">HHH", *(v for v in tri.vertices))
                new_index_bytes += struct.pack(">H", 0xFFFF)

            new_face_start = len(buf)
            buf += new_index_bytes
            new_vertex_start = len(buf)
            buf += new_vertex_bytes

            struct.pack_into(">I", buf, p2, new_count * vsize)   # VertChunkTotalSize
            struct.pack_into(">I", buf, p2 + 0x04, vsize)        # VertChunkSize (unchanged)
            struct.pack_into(">I", buf, p2 + 0x10,               # VertexStart, relative
                              new_vertex_start - mesh_chunk_start)

            rebuilt += 1

        if rebuilt == 0:
            self.report({"ERROR"}, "Nothing was rebuilt")
            return {"CANCELLED"}

        # Self-check: can THIS addon's own reader find the new data back?
        # Doesn't prove the game can, but catches an obviously broken write.
        try:
            resubs, rewarnings = parse_preinstanced(bytes(buf))
            if rewarnings:
                self.report(
                    {"WARNING"},
                    f"Rebuilt file re-parses with {len(rewarnings)} warning(s) from "
                    f"this addon's own reader - something may be off: {rewarnings[0]}")
        except Exception as e:
            self.report(
                {"WARNING"},
                f"Rebuilt file failed this addon's own self-check ({e}) - "
                f"the write likely has a bug, proceed with caution")

        out_path = self.filepath
        if not out_path.lower().endswith(".preinstanced"):
            out_path += ".preinstanced"
        with open(out_path, "wb") as fh:
            fh.write(buf)

        self.report(
            {"INFO"},
            f"Rebuilt {rebuilt} mesh part(s) -> {out_path} (EXPERIMENTAL - "
            f"not confirmed to load in-game, see this operator's tooltip)")
        return {"FINISHED"}


# ---------------------------------------------------------------------------
# Import: textures (.itxd)
# ---------------------------------------------------------------------------

class IMPORT_OT_simpsons_xen_textures(bpy.types.Operator, ImportHelper):
    bl_idname = "import_scene.simpsons_xen_itxd"
    bl_label = "Import"
    bl_description = (
        "Import all textures from a The Simpsons Game (2007) XEN .itxd texture"
    )
    bl_options = {"PRESET", "UNDO"}

    filename_ext = ".itxd"
    filter_glob: StringProperty(default="*.itxd", options={"HIDDEN"})
    files: CollectionProperty(type=bpy.types.OperatorFileListElement)
    directory: StringProperty(subtype="DIR_PATH")

    def execute(self, context):
        paths = [os.path.join(self.directory, f.name) for f in self.files] if self.files \
            else [self.filepath]

        total = 0
        for path in paths:
            if not os.path.isfile(path):
                continue
            with open(path, "rb") as fh:
                data = fh.read()

            textures, warnings = tsg_textures.parse_itxd(data)
            for w in warnings:
                self.report({"WARNING"}, w)

            for tex in textures:
                img = bpy.data.images.new(
                    tex.name, width=tex.width, height=tex.height, alpha=True)
                # Blender wants floats 0-1, bottom-up rows; our data is top-down bytes.
                flat = [c / 255.0 for c in tex.rgba]
                # Flip rows (Blender image origin is bottom-left).
                row_len = tex.width * 4
                flipped = []
                for y in range(tex.height - 1, -1, -1):
                    flipped.extend(flat[y * row_len:(y + 1) * row_len])
                img.pixels.foreach_set(flipped)
                img.pack()
                total += 1

        self.report({"INFO"}, f"Imported {total} texture(s)")
        return {"FINISHED"}


# ---------------------------------------------------------------------------
# Import: bone hierarchy (.hko / .hkt ragdoll files)
# ---------------------------------------------------------------------------

class IMPORT_OT_simpsons_xen_bones(bpy.types.Operator, ImportHelper):
    bl_idname = "import_scene.simpsons_xen_bones"
    bl_label = "Import"
    bl_description = (
        "Import the bone hierarchy (names + parent/child structure) from a "
        "The Simpsons Game (2007) .hko/.hkt Havok ragdoll file, as a Blender "
        "Armature. IMPORTANT: bone POSITIONS are placeholder only (a simple "
        "generated chain)"
    )
    bl_options = {"PRESET", "UNDO"}

    filename_ext = ".XEN"
    filter_glob: StringProperty(
        default="*.hko.xen;*.hko.XEN;*.hkt.xen;*.hkt.XEN",
        options={"HIDDEN"})
    bone_scale: bpy.props.FloatProperty(
        name="Bone Scale", default=1.0, min=0.01,
        description="Scale factor applied to the generated placeholder pose "
                    "(the default is sized for a roughly human-scale character)")

    def execute(self, context):
        path = self.filepath
        if not os.path.isfile(path):
            self.report({"ERROR"}, f"File not found: {path}")
            return {"CANCELLED"}

        with open(path, "rb") as fh:
            data = fh.read()

        hierarchy = tsg_bones.parse_bone_hierarchy(data)
        if hierarchy is None:
            self.report({"WARNING"},
                        "No ragdoll bone hierarchy found in this file (static "
                        "collision files like terrain .hkt have none)")
            return {"CANCELLED"}

        arm_name = hierarchy.skeleton_name or "skeleton"
        arm_data = bpy.data.armatures.new(arm_name)
        arm_obj = bpy.data.objects.new(arm_name, arm_data)
        context.scene.collection.objects.link(arm_obj)
        context.view_layer.objects.active = arm_obj

        bpy.ops.object.mode_set(mode="EDIT")
        edit_bones = arm_data.edit_bones
        created = {}

        # Placeholder layout: each bone's direction and length are guessed
        # from its NAME (see tsg_bones.guess_bone_direction) so the result
        # looks like a rough humanoid T-pose - spine up, legs down and
        # slightly apart, arms out to the sides - instead of a plain
        # vertical stack. This is NOT the game's real bind pose (that data
        # wasn't recoverable - see README); it exists purely so the
        # hierarchy is visually inspectable and immediately re-postable by
        # hand against an imported mesh.
        def place(name):
            if name in created:
                return created[name]
            parent_name = hierarchy.parents.get(name)
            eb = edit_bones.new(name)
            if parent_name is not None:
                parent_eb = place(parent_name)
                eb.parent = parent_eb
                eb.use_connect = False
                head = parent_eb.tail.copy()
            else:
                head = (0.0, 0.0, 0.0)
            (dx, dy, dz), length = tsg_bones.guess_bone_direction(name)
            length *= self.bone_scale
            eb.head = head
            eb.tail = (head[0] + dx * length, head[1] + dy * length, head[2] + dz * length)
            created[name] = eb
            return eb

        for bone_name in hierarchy.order:
            place(bone_name)

        bpy.ops.object.mode_set(mode="OBJECT")
        arm_obj["preinstanced_source"] = path
        arm_obj["preinstanced_bone_positions_are_placeholder"] = True

        self.report(
            {"INFO"},
            f"Imported {len(hierarchy.order)} bone(s) as '{arm_name}' - "
            f"positions are placeholder, see the operator tooltip / README")
        return {"FINISHED"}


# ---------------------------------------------------------------------------
# Import: animation clip catalog (.bnk)
# ---------------------------------------------------------------------------

class IMPORT_OT_simpsons_xen_anim_list(bpy.types.Operator, ImportHelper):
    bl_idname = "import_scene.simpsons_xen_bnk"
    bl_label = "Import"
    bl_description = (
        "Import the animation clip catalog (names + exact frame durations) from a "
        "The Simpsons Game (2007) .bnk animation bank. IMPORTANT: this does NOT "
        "import real motion curves - only the clip list and duration, which is all "
        "that was successfully decoded from this format so far."
    )
    bl_options = {"PRESET", "UNDO"}

    filename_ext = ".XEN"
    filter_glob: StringProperty(default="*.bnk.xen;*.bnk.XEN", options={"HIDDEN"})

    def execute(self, context):
        path = self.filepath
        if not os.path.isfile(path):
            self.report({"ERROR"}, f"File not found: {path}")
            return {"CANCELLED"}

        with open(path, "rb") as fh:
            data = fh.read()

        clips, warnings = tsg_animations.parse_clip_directory(data)
        for w in warnings:
            self.report({"WARNING"}, w)

        if not clips:
            self.report({"WARNING"}, "No animation clips found in this file")
            return {"CANCELLED"}

        lines = [f"{os.path.basename(path)} - {len(clips)} clip(s)",
                 "(names + frame durations only - no motion curve data, see README)",
                 ""]
        for clip in clips:
            action = bpy.data.actions.new(clip.name)
            action.use_fake_user = True
            action.use_frame_range = True
            action.frame_start = 1.0
            action.frame_end = 1.0 + clip.duration_frames
            action["tsg_duration_frames"] = clip.duration_frames
            action["tsg_source"] = path
            lines.append(f"{clip.name}: {clip.duration_frames:.0f} frames")

        text = bpy.data.texts.new(f"{os.path.basename(path)}_clips")
        text.from_string("\n".join(lines))

        self.report(
            {"INFO"},
            f"Imported {len(clips)} clip name(s)/duration(s) as empty Actions - "
            f"see the '{text.name}' text block for a full list")
        return {"FINISHED"}


# ---------------------------------------------------------------------------
# Registration
# ---------------------------------------------------------------------------

def menu_func_import(self, context):
    self.layout.operator(IMPORT_OT_simpsons_xen.bl_idname,
                          text="The Simpsons Game 2007 - XEN Mesh (.preinstanced)")
    self.layout.operator(IMPORT_OT_simpsons_xen_textures.bl_idname,
                          text="The Simpsons Game 2007 - XEN Textures (.itxd)")
    self.layout.operator(IMPORT_OT_simpsons_xen_bones.bl_idname,
                          text="The Simpsons Game 2007 - XEN Bone Hierarchy (.hko/.hkt)")
    self.layout.operator(IMPORT_OT_simpsons_xen_anim_list.bl_idname,
                          text="The Simpsons Game 2007 - XEN Animation Clip List (.bnk)")


def menu_func_export(self, context):
    self.layout.operator(EXPORT_OT_simpsons_xen.bl_idname,
                          text="The Simpsons Game 2007 - XEN Mesh Patch (.preinstanced)")
    self.layout.operator(EXPORT_OT_simpsons_xen_rebuild.bl_idname,
                          text="The Simpsons Game 2007 - XEN Mesh Rebuild EXPERIMENTAL (.preinstanced)")


classes = (
    IMPORT_OT_simpsons_xen,
    EXPORT_OT_simpsons_xen,
    EXPORT_OT_simpsons_xen_rebuild,
    IMPORT_OT_simpsons_xen_textures,
    IMPORT_OT_simpsons_xen_bones,
    IMPORT_OT_simpsons_xen_anim_list,
)


def register():
    for c in classes:
        bpy.utils.register_class(c)
    bpy.types.TOPBAR_MT_file_import.append(menu_func_import)
    bpy.types.TOPBAR_MT_file_export.append(menu_func_export)


def unregister():
    bpy.types.TOPBAR_MT_file_import.remove(menu_func_import)
    bpy.types.TOPBAR_MT_file_export.remove(menu_func_export)
    for c in reversed(classes):
        bpy.utils.unregister_class(c)


if __name__ == "__main__":
    register()
