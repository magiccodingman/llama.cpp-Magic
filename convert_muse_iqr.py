"""Convert Muse Glimmer 1.5 RAD2 text weights to the experimental IQR GGUF dialect."""

import argparse
import mmap
import re
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "gguf-py"))
import gguf

Q = gguf.GGMLQuantizationType


class Template(gguf.GGUFReader):
    # Only metadata and directory needed, so a prefix of the official GGUF suffices.
    def _build_tensors(self, start, fields):
        self.shapes = {
            bytes(f.parts[1]).decode(): tuple(
                int(d) for d in f.parts[3][::-1] if d != 1
            )
            for f in fields
        }


def require(ok, message):
    if not ok:
        raise ValueError(message)


def entries(data):
    h = struct.unpack_from("<II23Q", data)
    require(
        h[:3] == (0x31444152, 2, len(data)),
        "Expected a complete RAD version 2 container",
    )
    strings, size, _, _, directory, count, planes, nplane, enc, nenc = h[8:18]

    def string(off):
        end = data.find(b"\0", strings + off, strings + size)
        require(end >= 0, "Invalid RAD string")
        return data[strings + off : end].decode()

    metadata = {}
    for i in range(h[11]):
        key, kind, val = struct.unpack_from("<QI4xQ", data, h[10] + 24 * i)
        if kind in (1, 2):
            metadata[string(key)] = string(val) if kind == 2 else val
    require(
        (metadata["n_layers"], metadata["n_embd"], metadata["n_vocab"])
        == (52, 6656, 202048),
        "Expected Muse Glimmer 1.5 30B",
    )
    require(float(metadata["qk_scale_factor"]) == 3.87, "Unexpected query scale")
    for i in range(count):
        a = struct.unpack_from("<3QII6qiiiI5Q", data, directory + 136 * i)
        name = string(a[0])
        if name.startswith("dflash."):
            continue
        require(a[3] < nenc and a[15] + a[14] <= nplane and a[4] in (1, 2), name)
        base = enc + 568 * a[3]
        scheme, transform, num = struct.unpack_from("<24s24sI", data, base)
        require(num == a[14] <= 8, name)
        parts = {}
        specs = {}
        for j in range(num):
            role, dtype, _, br, bc, _, _ = struct.unpack_from(
                "<24sII4q", data, base + 56 + 64 * j
            )
            key = role.rstrip(b"\0").decode()
            pos, length = struct.unpack_from("<QQ", data, planes + 16 * (a[15] + j))
            parts[key] = np.frombuffer(data, "u1", length, pos)
            specs[key] = (dtype, br, bc)
        shape = a[5 : 5 + a[4]]
        scheme = scheme.rstrip(b"\0")
        if scheme == b"plain":
            require(specs["codes"][0] == 3 and len(shape) == 1, name)
            w = (parts["codes"].view("<u2").astype("<u4") << 16).view("<f4")
            if name.startswith("blk."):
                w += 1
            yield (
                name.replace(".attn_post.", ".post_attention_norm.").replace(
                    ".ffn_post.", ".post_ffw_norm."
                ),
                Q.F32,
                w,
            )
            continue
        rows, cols = shape
        if scheme == b"muse_qad256":
            require(specs["scale"] == specs["offset"] == (2, 1, 256), name)
            packed = np.empty((rows, cols // 256, 132), dtype="u1")
            for key, start, end in [
                ("scale", 0, 2),
                ("offset", 2, 4),
                ("codes", 4, 132),
            ]:
                packed[:, :, start:end] = parts[key].reshape(rows, -1, end - start)
            yield name, Q.QAD4, packed.reshape(rows, -1)
            continue
        require(scheme == b"trellis" and transform.rstrip(b"\0") == b"fwht128", name)
        bits = parts["codes"].size * 8 // (rows * cols)
        typ = {2: Q.IQR2, 3: Q.IQR3, 5: Q.IQR5}[bits]
        run = specs["trellis"][1]
        require(run in (128, 256, 512, 1024) and rows % run == 0, name)
        require(tuple(parts["trellis.mad"].view("<u4")) == (0xB5297B, 0x2545F491), name)
        require(len(parts["trellis"]) == (32768 if bits == 2 else 65536), name)
        if specs["scale"] == (1, 1, 0):
            scale = parts["scale"].view("<f4").reshape(rows, 1)
        else:
            require(specs["scale"] == (3, 1, 128), name)
            scale = (
                (parts["scale"].view("<u2").astype("<u4") << 16)
                .view("<f4")
                .reshape(rows, -1)
            )
        # The kernels evaluate this fixed MAD codebook instead of uploading a LUT.
        states = np.arange(parts["trellis"].size, dtype=np.uint32)
        values = (states * 0xB5297B + 0x2545F491) & 0x3F3F3F3F
        table = values.view("u1").reshape(-1, 4).sum(axis=1, dtype=np.int32) - 126
        require(
            np.array_equal(table, parts["trellis"].view("i1")),
            "Unsupported trellis table",
        )
        if "scale.col" in parts:
            scale = scale * parts["scale.col"].view("<f4")[None, :]
        require(
            set(parts) <= {"codes", "scale", "trellis", "trellis.mad", "scale.col"},
            str(parts.keys()),
        )
        packed = np.empty((rows, cols // 128, 8 + 16 * bits), dtype="u1")
        packed[:, :, :4].view("<f4")[:, :, 0] = scale
        packed[:, :, 4:8].view("<u4")[:, :, 0] = run
        packed[:, :, 8:] = parts["codes"].reshape(rows, -1, 16 * bits)
        if "ffn_gate_up" in name:
            require(rows % (2 * run) == 0, name)
            for part, w in zip(("gate", "up"), np.split(packed, 2)):
                yield name.replace("gate_up", part), typ, w.reshape(rows // 2, -1)
        else:
            yield name, typ, packed.reshape(rows, -1)


def convert(args):
    template = Template(args.template)
    require(
        template.fields["general.architecture"].contents() == "muse-glimmer",
        "Wrong template",
    )
    require(
        template.fields["tokenizer.ggml.pre"].contents() == "llama4",
        "Unexpected tokenizer",
    )
    require(template.alignment == 32, "Expected 32-byte GGUF alignment")
    require(not args.output.exists(), "Output exists")
    tmp = args.output.with_suffix(".partial.gguf")
    with (
        args.rad.open("rb") as src,
        mmap.mmap(src.fileno(), 0, access=mmap.ACCESS_READ) as data,
        tmp.open("xb") as out,
    ):
        fields = [
            f
            for k, f in template.fields.items()
            if not k.startswith("GGUF.") and k != "general.file_type"
        ]
        out.write(struct.pack("<4sIQQ", b"GGUF", 3, len(template.shapes), len(fields)))
        for f in fields:
            out.write(
                template.data[f.offset : f.offset + sum(x.nbytes for x in f.parts)]
            )
        start = out.tell()

        def align(x):
            return (x + 31) // 32 * 32

        base = align(
            start + sum(24 + len(n) + 8 * len(sh) for n, sh in template.shapes.items())
        )
        out.seek(base)
        directory = bytearray()
        pending = dict(template.shapes)

        def write(name, typ, w):
            shape = pending.pop(name)
            expected = (
                gguf.quant_shape_to_byte_shape(shape, typ) if typ != Q.F32 else shape
            )
            require(w.shape == expected, (name, w.shape, expected))
            directory.extend(
                struct.pack("<Q", len(name))
                + name.encode()
                + struct.pack("<I", len(shape))
            )
            directory.extend(
                struct.pack(
                    "<" + "Q" * len(shape) + "IQ",
                    *shape[::-1],
                    int(typ),
                    out.tell() - base,
                )
            )
            out.write(w)
            out.write(bytes(align(out.tell()) - out.tell()))

        for n, t, w in entries(data):
            write(n, t, w)
        for n in list(pending):
            if re.fullmatch(r"blk\.\d+\.attn_[qk]_norm\.weight", n):
                write(n, Q.F32, np.full(128, 3.87 if "_q_" in n else 1, dtype="f4"))
        require(not pending, list(pending)[:5])
        require(align(start + len(directory)) == base, "Bad tensor directory")
        out.seek(start)
        out.write(directory)
    tmp.rename(args.output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("rad", "template", "output"):
        parser.add_argument(arg, type=Path)
    convert(parser.parse_args())
