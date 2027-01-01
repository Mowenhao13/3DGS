"""Standard 3DGS PLY and Wavefront OBJ reading/writing (numpy optional).

Supported PLY dialects: binary_little_endian 1.0, binary_big_endian 1.0 and
ascii 1.0.  Property ordering inside the vertex element is arbitrary; columns
are located by name, never by position.

Standard 3DGS vertex properties: x, y, z, f_dc_0..2, f_rest_0..N, opacity
(logit), scale_0..2 (log-scale) and rot_0..3 (quaternion w, x, y, z).
"""

from __future__ import annotations

import math
import struct
from array import array
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

try:
    import numpy as _np
    HAS_NUMPY = True
except Exception:
    _np = None
    HAS_NUMPY = False

PLY_MAGIC = "ply"

# PLY scalar type name -> (struct format char, byte size, is_integer)
_PLY_TYPES = dict([
    ("char", ("b", 1, True)),
    ("int8", ("b", 1, True)),
    ("uchar", ("B", 1, True)),
    ("uint8", ("B", 1, True)),
    ("short", ("h", 2, True)),
    ("int16", ("h", 2, True)),
    ("ushort", ("H", 2, True)),
    ("uint16", ("H", 2, True)),
    ("int", ("i", 4, True)),
    ("int32", ("i", 4, True)),
    ("uint", ("I", 4, True)),
    ("uint32", ("I", 4, True)),
    ("float", ("f", 4, False)),
    ("float32", ("f", 4, False)),
    ("double", ("d", 8, False)),
    ("float64", ("d", 8, False)),
])

SUPPORTED_SH_DEGREES = (0, 1, 2, 3)


def sh_rest_coefficient_count(sh_degree):
    """Number of f_rest coefficients for a given SH degree."""
    if sh_degree not in SUPPORTED_SH_DEGREES:
        raise ValueError("Unsupported SH degree: %r" % (sh_degree,))
    return 3 * ((sh_degree + 1) ** 2 - 1)


def infer_sh_degree(num_rest):
    """Invert sh_rest_coefficient_count (0 -> 0, 9 -> 1, 24 -> 2, 45 -> 3)."""
    for d in SUPPORTED_SH_DEGREES:
        if sh_rest_coefficient_count(d) == num_rest:
            return d
    raise ValueError("f_rest count %d does not match SH degree 0..3" % num_rest)


def splat_property_names(sh_degree):
    """Canonical 3DGS vertex property order for a given SH degree."""
    names = ["x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2"]
    names += ["f_rest_%d" % i for i in range(sh_rest_coefficient_count(sh_degree))]
    names += ["opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
    return names


def sigmoid(x):
    if x >= 0.0:
        z = math.exp(-x) if x < 700.0 else 0.0
        return 1.0 / (1.0 + z)
    z = math.exp(x) if x > -700.0 else 0.0
    return z / (1.0 + z)


def logit(p, eps=1e-12):
    p = min(max(p, eps), 1.0 - eps)
    return math.log(p / (1.0 - p))


class PlyColumn:
    """Fixed-width float column store backed by array('d')."""

    __slots__ = ("width", "data")

    def __init__(self, width, data=None):
        self.width = int(width)
        if data is None:
            self.data = array("d")
        elif isinstance(data, array):
            self.data = data
        else:
            self.data = array("d", [float(v) for v in data])

    @classmethod
    def zeros(cls, count, width):
        return cls(width, array("d", bytes(8 * count * width)))

    @classmethod
    def from_rows(cls, rows):
        rows = list(rows)
        width = len(rows[0]) if rows else 0
        return cls(width, array("d", [float(v) for row in rows for v in row]))

    def __len__(self):
        return len(self.data) // self.width if self.width else 0

    def get(self, i):
        w = self.width
        if w == 0:
            return ()
        base = i * w
        return tuple(self.data[base:base + w])

    def get_list(self, i):
        w = self.width
        if w == 0:
            return []
        base = i * w
        return list(self.data[base:base + w])

    def set(self, i, values):
        w = self.width
        if w == 0:
            return
        base = i * w
        self.data[base:base + w] = array("d", [float(v) for v in values])

    def select(self, indices):
        w = self.width
        flat = array("d")
        for i in indices:
            base = int(i) * w
            flat.extend(self.data[base:base + w])
        return PlyColumn(w, flat)

    def mask(self, keep):
        return self.select([i for i, k in enumerate(keep) if k])

    def append(self, values):
        self.data.extend(array("d", [float(v) for v in values]))

    def extend(self, other):
        if other.width != self.width:
            raise ValueError("Column width mismatch: %d vs %d" % (self.width, other.width))
        self.data.extend(other.data)

    def to_flat(self):
        return list(self.data)

    def iter_rows(self):
        for i in range(len(self)):
            yield self.get(i)


class PlyElement:
    """One PLY element: an ordered property list plus fixed-width columns."""

    def __init__(self, name, count=0, properties=None):
        self.name = name
        self._count = int(count)
        self.properties = list(properties) if properties else []
        self.columns = dict()
        self.list_columns = dict()

    @property
    def count(self):
        """Vertex count: taken from populated columns when available."""
        if self.columns and self.properties:
            col = self.columns.get(self.properties[0][0])
            if col is not None and len(col) > 0:
                return len(col)
        return self._count

    def property_names(self):
        return [p[0] for p in self.properties]

    def has_property(self, name):
        return any(p[0] == name for p in self.properties)

    def property_type(self, name):
        for p in self.properties:
            if p[0] == name:
                return p[1]
        return None

    def add_column(self, name, ply_type, column):
        if not self.has_property(name):
            self.properties.append((name, ply_type))
        self.columns[name] = column

    def get_column(self, name):
        return self.columns.get(name)

    def get_rows(self):
        n = self.count
        names = [p[0] for p in self.properties if p[0] in self.columns]
        cols = [self.columns[name] for name in names]
        for i in range(n):
            rec = dict()
            for k, name in enumerate(names):
                val = cols[k].get(i)
                rec[name] = val[0] if isinstance(val, tuple) and len(val) == 1 else val
            yield rec


class PlyData:
    """Parsed PLY: format string + ordered element list."""

    def __init__(self, fmt="binary_little_endian", version="1.0", elements=None, comments=None):
        self.format = fmt
        self.version = version
        self.elements = list(elements) if elements is not None else []
        self.comments = list(comments) if comments is not None else []

    @property
    def is_binary(self):
        return self.format.startswith("binary")

    @property
    def is_ascii(self):
        return self.format.startswith("ascii")

    @property
    def little_endian(self):
        return self.format == "binary_little_endian"

    def element(self, name):
        for el in self.elements:
            if el.name == name:
                return el
        return None

    def vertex(self):
        el = self.element("vertex")
        if el is None:
            raise ValueError("PLY has no vertex element")
        return el


# ---------------------------------------------------------------------------
# Header parsing
# ---------------------------------------------------------------------------


def _parse_header_line(line, state, elements, comments):
    tok = line.split()
    key = tok[0].lower()
    if key == "format":
        state["format"] = tok[1]
        state["version"] = tok[2] if len(tok) > 2 else "1.0"
    elif key == "comment":
        comments.append(line[len("comment"):].strip())
    elif key == "element":
        elements.append(PlyElement(tok[1], count=int(tok[2])))
        state["current"] = elements[-1]
    elif key == "property" and tok[1].lower() == "list":
        cur = state.get("current")
        if cur is None:
            raise ValueError("property outside of element")
        cur.properties.append((tok[4], tok[2] + ":" + tok[3]))
    elif key == "property":
        cur = state.get("current")
        if cur is None:
            raise ValueError("property outside of element")
        cur.properties.append((tok[2], tok[1]))
    elif key == "obj_info":
        comments.append(line.strip())


def parse_ply_header(stream):
    """Parse a PLY header from a binary stream; returns (PlyData, data_offset)."""
    magic = stream.readline()
    if not magic or not magic.startswith(b"ply"):
        raise ValueError("Not a PLY file (bad magic)")
    state = dict([("format", "binary_little_endian"), ("version", "1.0"), ("current", None)])
    elements = []
    comments = []
    while True:
        raw = stream.readline()
        if not raw:
            raise ValueError("Unexpected EOF in PLY header")
        line = raw.decode("ascii", errors="replace").strip()
        if not line:
            continue
        if line.lower() == "end_header":
            break
        _parse_header_line(line, state, elements, comments)
    data = PlyData(state["format"], state["version"], elements, comments)
    if not elements:
        raise ValueError("PLY header declares no elements")
    return data, stream.tell()


def _element_row_struct(el):
    """Struct format for one fixed-width row, or None if list properties exist."""
    fmt_parts = []
    for name, ptype in el.properties:
        if ":" in ptype:
            return None
        if ptype not in _PLY_TYPES:
            raise ValueError("Unsupported PLY property type: %s" % ptype)
        fmt_parts.append(_PLY_TYPES[ptype][0])
    return "".join(fmt_parts)


def _ascii_token_count(ptype):
    if ":" in ptype:
        return None
    return 1


def _read_binary_element(stream, el, little_endian):
    row_struct = _element_row_struct(el)
    prefix = "<" if little_endian else ">"
    count = el.count
    if row_struct is not None:
        unpack = struct.Struct(prefix + row_struct).unpack_from
        size = struct.Struct(prefix + row_struct).size
        buf = stream.read(size * count)
        if len(buf) < size * count:
            raise ValueError("Truncated PLY body for element %s" % el.name)
        names = el.property_names()
        cols = [PlyColumn(1) for _ in names]
        data = cols
        for i in range(count):
            values = unpack(buf, i * size)
            for k, v in enumerate(values):
                data[k].append((v,))
        for k, name in enumerate(names):
            el.columns[name] = data[k]
        return
    # Slow path: list properties or unknown layout -> read row by row.
    for _ in range(count):
        for name, ptype in el.properties:
            if ":" in ptype:
                cnt_type, val_type = ptype.split(":")
                n = _read_scalar(stream, cnt_type, little_endian)
                vals = [_read_scalar(stream, val_type, little_endian) for _ in range(n)]
                el.list_columns.setdefault(name, PlyColumn(1)).append((float(len(vals)),))
                continue
            v = _read_scalar(stream, ptype, little_endian)
            col = el.columns.get(name)
            if col is None:
                col = PlyColumn(1)
                el.columns[name] = col
            col.append((float(v),))


def _read_scalar(stream, ptype, little_endian):
    if ptype not in _PLY_TYPES:
        raise ValueError("Unsupported PLY property type: %s" % ptype)
    fmt_char, size, _ = _PLY_TYPES[ptype]
    buf = stream.read(size)
    if len(buf) < size:
        raise ValueError("Truncated PLY body")
    return struct.unpack(("<" if little_endian else ">") + fmt_char, buf)[0]


def _read_ascii_element(lines, el, cursor):
    count = el.count
    names = el.property_names()
    cols = [PlyColumn(1) for _ in names]
    list_cols = dict()
    for i in range(count):
        while cursor[0] < len(lines) and not lines[cursor[0]].strip():
            cursor[0] += 1
        if cursor[0] >= len(lines):
            raise ValueError("Truncated ASCII PLY body")
        tok = lines[cursor[0]].split()
        cursor[0] += 1
        pos = 0
        for k, (name, ptype) in enumerate(el.properties):
            if ":" in ptype:
                n = int(tok[pos])
                pos += 1
                vals = [float(t) for t in tok[pos:pos + n]]
                pos += n
                list_cols.setdefault(name, PlyColumn(1)).append((float(n),))
                continue
            cols[k].append((float(tok[pos]),))
            pos += 1
    for k, name in enumerate(names):
        if name in list_cols:
            el.columns[name] = list_cols[name]
        else:
            el.columns[name] = cols[k]


def read_ply(path):
    """Read a PLY file (binary little/big endian or ascii) into PlyData."""
    with open(path, "rb") as fh:
        data, offset = parse_ply_header(fh)
        if data.is_ascii:
            body = fh.read()
            if isinstance(body, bytes):
                body = body.decode("ascii", errors="replace")
            lines = body.splitlines()
            cursor = [0]
            for el in data.elements:
                _read_ascii_element(lines, el, cursor)
        else:
            fh.seek(offset)
            for el in data.elements:
                _read_binary_element(fh, el, data.little_endian)
    return data


# ---------------------------------------------------------------------------
# Splat-level convenience layer
# ---------------------------------------------------------------------------


class GaussianSplat:
    """One 3D Gaussian with linear-domain opacity/scales and a unit quaternion."""

    __slots__ = ("pos", "color_dc", "sh_rest", "opacity", "scale", "rot")

    def __init__(self, pos=(0.0, 0.0, 0.0), color_dc=(0.0, 0.0, 0.0), opacity=0.8,
                 scale=(0.1, 0.1, 0.1), rot=(1.0, 0.0, 0.0, 0.0), sh_rest=None):
        self.pos = tuple(float(v) for v in pos)
        self.color_dc = tuple(float(v) for v in color_dc)
        self.opacity = float(opacity)
        self.scale = tuple(float(v) for v in scale)
        self.rot = _normalize_quat(tuple(float(v) for v in rot))
        self.sh_rest = tuple(float(v) for v in sh_rest) if sh_rest is not None else ()

    @property
    def sh_degree(self):
        return infer_sh_degree(len(self.sh_rest))

    def to_record(self, sh_degree=None):
        """Property-dict record in raw PLY encoding (logit opacity, log scale)."""
        degree = self.sh_degree if sh_degree is None else sh_degree
        rest = list(self.sh_rest)
        want = sh_rest_coefficient_count(degree)
        if len(rest) < want:
            rest += [0.0] * (want - len(rest))
        rec = dict([
            ("x", self.pos[0]), ("y", self.pos[1]), ("z", self.pos[2]),
            ("f_dc_0", self.color_dc[0]), ("f_dc_1", self.color_dc[1]), ("f_dc_2", self.color_dc[2]),
            ("opacity", logit(self.opacity)),
            ("scale_0", math.log(max(self.scale[0], 1e-9))),
            ("scale_1", math.log(max(self.scale[1], 1e-9))),
            ("scale_2", math.log(max(self.scale[2], 1e-9))),
            ("rot_0", self.rot[0]), ("rot_1", self.rot[1]), ("rot_2", self.rot[2]), ("rot_3", self.rot[3]),
        ])
        for i in range(want):
            rec["f_rest_%d" % i] = rest[i]
        return rec

    @classmethod
    def from_record(cls, rec):
        """Decode a raw property dict into linear-domain GaussianSplat."""
        rest = []
        i = 0
        while ("f_rest_%d" % i) in rec:
            rest.append(float(rec["f_rest_%d" % i]))
            i += 1
        return cls(
            pos=(float(rec["x"]), float(rec["y"]), float(rec["z"])),
            color_dc=(float(rec["f_dc_0"]), float(rec["f_dc_1"]), float(rec["f_dc_2"])),
            opacity=sigmoid(float(rec["opacity"])),
            scale=tuple(math.exp(float(rec["scale_%d" % k])) for k in range(3)),
            rot=tuple(float(rec["rot_%d" % k]) for k in range(4)),
            sh_rest=rest,
        )


def _normalize_quat(q):
    n = math.sqrt(sum(v * v for v in q))
    if n < 1e-12:
        return (1.0, 0.0, 0.0, 0.0)
    return tuple(v / n for v in q)


def read_splat_ply(path):
    """Read a 3DGS PLY -> (list of GaussianSplat, sh_degree)."""
    data = read_ply(path)
    el = data.vertex()
    for required in ("x", "y", "z", "f_dc_0", "opacity", "scale_0", "rot_0"):
        if not el.has_property(required):
            raise ValueError("PLY lacks required 3DGS property: %s" % required)
    splats = []
    for i in range(el.count):
        rec = dict([(name, el.columns[name].get(i)[0]) for name in el.property_names() if name in el.columns])
        splats.append(GaussianSplat.from_record(rec))
    num_rest = sum(1 for name in el.property_names() if name.startswith("f_rest_"))
    return splats, infer_sh_degree(num_rest)


def splat_records_from_element(el):
    """Convert a parsed vertex element into raw property dicts."""
    names = [n for n in el.property_names() if n in el.columns]
    cols = [el.columns[n] for n in names]
    out = []
    for i in range(el.count):
        rec = dict()
        for k, name in enumerate(names):
            rec[name] = cols[k].get(i)[0]
        out.append(rec)
    return out


# ---------------------------------------------------------------------------
# Writing
# ---------------------------------------------------------------------------


def _ascii_rows(records, names, ptype_of):
    lines = []
    for rec in records:
        parts = []
        for name in names:
            ptype = ptype_of[name]
            if ":" in ptype:
                vals = rec.get(name, [])
                parts.append(str(len(vals)))
                parts.extend(_fmt_ascii(v, ptype.split(":")[1]) for v in vals)
            else:
                parts.append(_fmt_ascii(rec.get(name, 0.0), ptype))
        lines.append(" ".join(parts))
    return lines


def _fmt_ascii(value, ptype):
    if ptype not in _PLY_TYPES:
        raise ValueError("Unsupported PLY property type: %s" % ptype)
    if _PLY_TYPES[ptype][2]:
        return str(int(value))
    return "%.9g" % float(value)


def write_ply(path, elements, fmt="binary_little_endian", comments=None):
    """Serialize PlyElement list to a PLY file.

    ``elements`` is a list of PlyElement whose columns are populated.
    """
    header = ["ply", "format %s 1.0" % fmt]
    for c in (comments or []):
        header.append("comment %s" % c)
    for el in elements:
        header.append("element %s %d" % (el.name, el.count))
        for name, ptype in el.properties:
            if ":" in ptype:
                cnt_type, val_type = ptype.split(":")
                header.append("property list %s %s %s" % (cnt_type, val_type, name))
            else:
                header.append("property %s %s" % (ptype, name))
    header.append("end_header")
    text = "\n".join(header) + "\n"
    with open(path, "wb") as fh:
        fh.write(text.encode("ascii"))
        if fmt == "ascii":
            for el in elements:
                names = el.property_names()
                ptype_of = dict([(n, t) for n, t in el.properties])
                rows = _ascii_rows(el.get_rows(), names, ptype_of)
                fh.write(("\n".join(rows) + "\n").encode("ascii"))
            return
        prefix = "<" if fmt == "binary_little_endian" else ">"
        for el in elements:
            row_struct = _element_row_struct(el)
            if row_struct is None:
                raise ValueError("List properties are only supported for ascii output")
            st = struct.Struct(prefix + row_struct)
            names = el.property_names()
            cols = [el.columns[n] for n in names]
            buf = bytearray()
            for i in range(el.count):
                buf.extend(st.pack(*[cols[k].get(i)[0] for k in range(len(names))]))
            fh.write(bytes(buf))


def write_splat_ply(path, splats, sh_degree=0, fmt="binary_little_endian", extra_comments=None):
    """Write GaussianSplat objects as a standard 3DGS PLY."""
    records = [s.to_record(sh_degree) for s in splats]
    write_splat_records_ply(path, records, sh_degree, fmt, extra_comments)


def write_splat_records_ply(path, records, sh_degree=0, fmt="binary_little_endian", extra_comments=None):
    """Write raw property-dict records as a standard 3DGS PLY."""
    names = splat_property_names(sh_degree)
    el = PlyElement("vertex", count=len(records), properties=[(n, "float") for n in names])
    for name in names:
        col = PlyColumn(1)
        for rec in records:
            col.append((float(rec.get(name, 0.0)),))
        el.columns[name] = col
    comments = list(extra_comments or [])
    comments.insert(0, "Standard 3DGS point cloud, SH degree %d, generated by pipeline/ply_io.py" % sh_degree)
    write_ply(path, [el], fmt, comments)


# ---------------------------------------------------------------------------
# Wavefront OBJ
# ---------------------------------------------------------------------------


def read_obj(path):
    """Read a Wavefront OBJ -> (vertices, faces); faces are 0-based triangles."""
    verts = []
    faces = []
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for raw in fh:
            tok = raw.split()
            if not tok:
                continue
            if tok[0] == "v" and len(tok) >= 4:
                verts.append((float(tok[1]), float(tok[2]), float(tok[3])))
            elif tok[0] == "f":
                idx = []
                for t in tok[1:]:
                    head = t.split("/")[0]
                    if not head:
                        continue
                    i = int(head)
                    idx.append(i - 1 if i > 0 else len(verts) + i)
                for k in range(1, len(idx) - 1):
                    faces.append((idx[0], idx[k], idx[k + 1]))
    return verts, faces


def write_obj(path, verts, faces, comment=None):
    """Write a triangle Wavefront OBJ (faces are 0-based indices)."""
    lines = ["# pipeline/ply_io.py generated mesh"]
    if comment:
        lines.append("# %s" % comment)
    lines.append("o proxy_collider")
    for v in verts:
        lines.append("v %.6f %.6f %.6f" % (v[0], v[1], v[2]))
    for f in faces:
        lines.append("f %d %d %d" % (f[0] + 1, f[1] + 1, f[2] + 1))
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(lines) + "\n")
