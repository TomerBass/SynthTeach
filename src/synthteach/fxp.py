"""Read, edit and write Surge XT patch files (.fxp).

File layout (all offsets in bytes):
    0..28    VST2 fxp header: 'CcnK', size (Surge writes 0), 'FPCh', version, 'cjs3', ...
    28..56   patch name, 28 bytes, NUL padded
    56..60   chunk size, big-endian
    60..     chunk = Surge's own patch blob:
                 'sub3' | xml size (LE uint32) | 24 bytes of wavetable sizes | XML | wavetable data

The chunk (bytes 60..60+chunk size) is exactly what the Surge plugin uses as its state,
so it is also what we hand to the renderer.
"""
from __future__ import annotations

import re
import struct
from dataclasses import dataclass
from pathlib import Path

_CHUNK_OFFSET = 60
_XML_OFFSET = 92
_PARAM_RE = r'(<{name} type="(\d+)" value=")([^"]*)(")'


class FxpError(ValueError):
    pass


@dataclass(frozen=True)
class SurgePatch:
    """An immutable Surge patch. Edits return a new object; the source file is never touched."""

    header: bytes  # bytes 0..28
    name: str
    wt_sizes: bytes  # 24 bytes after the XML size field
    xml: str
    tail: bytes  # wavetable data after the XML
    path: Path | None = None
    encoding: str = "utf-8"  # a few old patches have Latin-1 names in the XML

    # ---------- IO ----------
    @classmethod
    def from_bytes(cls, b: bytes, path: Path | None = None) -> "SurgePatch":
        if len(b) < _XML_OFFSET or b[:4] != b"CcnK" or b[16:20] != b"cjs3":
            raise FxpError(f"not a Surge .fxp file: {path}")
        if b[_CHUNK_OFFSET:_CHUNK_OFFSET + 4] != b"sub3":
            raise FxpError(f"unexpected chunk tag in {path}")
        chunk_size = struct.unpack(">I", b[56:60])[0]
        chunk = b[_CHUNK_OFFSET:_CHUNK_OFFSET + chunk_size]
        xml_size = struct.unpack("<I", chunk[4:8])[0]
        xml_end = 32 + xml_size
        if xml_end > len(chunk):
            raise FxpError(f"XML size larger than chunk in {path}")
        raw_xml = chunk[32:xml_end]
        try:
            xml, enc = raw_xml.decode("utf-8"), "utf-8"
        except UnicodeDecodeError:
            xml, enc = raw_xml.decode("latin-1"), "latin-1"
        return cls(
            header=b[:28],
            name=b[28:56].split(b"\0", 1)[0].decode("utf-8", "replace"),
            wt_sizes=chunk[8:32],
            xml=xml,
            tail=chunk[xml_end:],
            path=path,
            encoding=enc,
        )

    @classmethod
    def load(cls, path: str | Path) -> "SurgePatch":
        path = Path(path)
        return cls.from_bytes(path.read_bytes(), path)

    def chunk(self) -> bytes:
        """Surge's patch blob — the plugin state."""
        xb = self.xml.encode(self.encoding)
        return b"sub3" + struct.pack("<I", len(xb)) + self.wt_sizes + xb + self.tail

    def to_bytes(self) -> bytes:
        chunk = self.chunk()
        name = self.name.encode("utf-8")[:27].ljust(28, b"\0")
        return self.header + name + struct.pack(">I", len(chunk)) + chunk

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(self.to_bytes())
        return path

    # ---------- parameters ----------
    def get(self, param: str) -> float:
        m = self._find(param)
        return float(m.group(3))

    def params(self) -> dict[str, float]:
        """All plain numeric parameters (<name type=".." value=".."/>)."""
        return {m.group(1): float(m.group(3))
                for m in re.finditer(r'<(\w+) type="(\d+)" value="([^"]*)"', self.xml)}

    def set(self, param: str, value: float) -> "SurgePatch":
        m = self._find(param)
        is_int = m.group(2) == "0"
        v = str(int(round(value))) if is_int else f"{value:.6f}"
        xml = self.xml[:m.start()] + m.group(1) + v + m.group(4) + self.xml[m.end():]
        return self._replace(xml=xml)

    def set_macro(self, i: int, value: float) -> "SurgePatch":
        """Set macro i's (1..8) position: the v attribute of its <customcontroller> entry."""
        pat = rf'(<entry i="{i - 1}"[^>]*?\sv=")[^"]*(")'
        if re.search(pat, self.xml) is None:
            raise KeyError(f"macro {i} not in patch {self.name!r}")
        return self._replace(xml=re.sub(pat, lambda m: f"{m.group(1)}{value:.6f}{m.group(2)}", self.xml, count=1))

    def set_route(self, target: str, source: int, depth: float) -> "SurgePatch":
        """Set the depth of the routing source -> target (added if missing), e.g. LFO 1 (17) -> a_filter1_cutoff.
        Depth is in the target parameter's own unit (semitones for cutoff/pitch, 0..1 for levels)."""
        x = self.xml
        route = f'<modrouting source="{source}" depth="{depth:.6f}" muted="0" source_index="0" />'
        plain = re.search(rf'<{re.escape(target)} (type="\d+" value="[^"]*"[^>]*?)\s*/>', x)
        if plain:
            new = f'<{target} {plain.group(1)}>{route}</{target}>'
            return self._replace(xml=x[:plain.start()] + new + x[plain.end():])
        open_ = re.search(rf'<{re.escape(target)} type="\d+" value="[^"]*"[^>]*>', x)
        close = x.find(f"</{target}>", open_.end()) if open_ else -1
        if close < 0:
            raise KeyError(f"parameter {target!r} not in patch {self.name!r}")
        inner = x[open_.end():close]
        m = re.search(rf'<modrouting source="{source}" depth="[^"]*"', inner)
        if m:
            inner = inner[:m.start()] + f'<modrouting source="{source}" depth="{depth:.6f}"' + inner[m.end():]
        else:
            inner += route
        return self._replace(xml=x[:open_.end()] + inner + x[close:])

    def set_tag(self, param: str, attrs: str) -> "SurgePatch":
        """Replace all attributes of the <param ...> tag (type, value, extend_range, ...) with `attrs`; its
        children (modulation routings) stay. Used when a type switch changes what a parameter slot stores."""
        m = re.search(rf'<{re.escape(param)}\s[^>]*?(\s*/)?>', self.xml)
        if m is None:
            raise KeyError(f"parameter {param!r} not in patch {self.name!r}")
        tag = f'<{param} {attrs}{" /" if m.group(1) else ""}>'
        return self._replace(xml=self.xml[:m.start()] + tag + self.xml[m.end():])

    def with_name(self, name: str) -> "SurgePatch":
        return self._replace(name=name)

    def _find(self, param: str) -> re.Match:
        m = re.search(_PARAM_RE.format(name=re.escape(param)), self.xml)
        if m is None:
            raise KeyError(f"parameter {param!r} not in patch {self.name!r}")
        return m

    def _replace(self, **kw) -> "SurgePatch":
        fields = dict(header=self.header, name=self.name, wt_sizes=self.wt_sizes,
                      xml=self.xml, tail=self.tail, path=None, encoding=self.encoding)
        fields.update(kw)
        return SurgePatch(**fields)
