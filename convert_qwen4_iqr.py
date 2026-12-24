"""Repack StillDeadcode Qwen4 IQ3R-S V4 RAD2 text weights, using native GGUF metadata only."""

import argparse
import mmap
import re
import struct
from pathlib import Path

import numpy as np

from convert_muse_iqr import Q, Template, gguf, require


class Native(Template):
    def _build_tensors(self, start, fields):
        self.shapes = {
            bytes(f.parts[1]).decode(): tuple(map(int, f.parts[3][::-1]))
            for f in fields
            if not bytes(f.parts[1]).startswith(b"blk.40.")
        }
        for i in range(40):
            key = f"blk.{i}.ffn_"
            self.shapes.pop(key + "gate_exps.weight")
            self.shapes.pop(key + "up_exps.weight")
            self.shapes[key + "gate_up_exps.weight"] = (256, 1024, 2048)
        self.shapes["per_layer_token_embd.scale"] = (1,)


def f32(x):
    return (x.view("<u2").astype("<u4") << 16).view("<f4")


def entries(data):
    h = struct.unpack_from("<II23Q", data)
    require(h[:3] == (0x31444152, 2, len(data)), "Expected complete RAD2")
    # RAD encoding indices are local to a file. Only support the tested layout.
    for index, dtype, run in [
        (0, 3, 0),
        (1, 12, 0),
        (2, 4, 0),
        (5, 8, 0),
        (6, 8, 0),
        (7, 26, 256),
        (8, 19, 128),
        (9, 24, 128),
    ]:
        spec = h[16] + 568 * index
        scheme, transform = struct.unpack_from("<24s24s", data, spec)
        require(
            scheme.rstrip(bytes(1))
            == (b"plain" if index < 2 else b"trellis" if run else b"affine"),
            index,
        )
        require(
            transform.rstrip(bytes(1)) == (b"fwht128" if index >= 6 else b""), index
        )
        require(struct.unpack_from("<I", data, spec + 80)[0] == dtype, index)
        if run:
            require(
                struct.unpack_from("<4q", data, spec + 216) == (run, 1, 65536, 1), index
            )
    weights = {}
    for i in range(h[13]):
        a = struct.unpack_from("<3QII6qiiiI5Q", data, h[12] + 136 * i)
        pos = h[8] + a[0]
        end = data.find(bytes(1), pos, h[8] + h[9])
        require(end > pos, "Invalid tensor name")
        name = data[pos:end].decode()
        require(name not in weights, name)
        if name.startswith(("dflash.", "v.", "vision.")):
            continue
        parts = []
        for j in range(a[14]):
            off, size = struct.unpack_from("<QQ", data, h[14] + 16 * (a[15] + j))
            parts.append(np.frombuffer(data, "u1", size, off))
        weights[name] = (a[3], a[5 : 5 + a[4]], parts)
    states = np.arange(65536, dtype="u4")
    lut = ((states * 0xB5297B + 0x2545F491) & 0x3F3F3F3F).view("u1").reshape(-1, 4).sum(
        axis=1, dtype="i4"
    ) - 126

    def check(p):
        require(
            tuple(p[3].view("<u4")) == (0xB5297B, 0x2545F491)
            and np.array_equal(p[2].view("i1"), lut),
            "Unexpected codebook",
        )

    # Reorder paired value heads into llama.cpp order. For the fused INZ
    # projection the graph reorders activations to preserve trellis runs.
    order = np.arange(32).reshape(16, 2).T.ravel()
    v = (order[:, None] * 128 + np.arange(128)).ravel()
    for name, (enc, shape, p) in weights.items():
        if "_exps." in name or "_hc_inject" in name or enc == 1:
            continue
        if enc == 2:
            require("ple_ngram" in name, name)
            yield "per_layer_token_embd.scale", Q.F32, f32(p[1])
            yield "per_layer_token_embd.weight", Q.F8_E4M3, p[0]
            continue
        if enc == 0:
            w = p[0].view("u2").reshape(shape)
            name = (
                re.sub(r"(attn|ffn)_hc_", r"hc_\1_", name)
                .replace("qsa_", "indexer.")
                .replace("ple_conv.", "ple_conv1d.")
                .replace("ffn_gate_shexp.", "ffn_gate_inp_shexp.")
            )
            if "hc_" in name and "_down." in name and name.startswith("blk."):
                other = re.sub(r"hc_(attn|ffn)_down", r"\1_hc_inject", name)
                w = np.vstack((w, weights[other][2][0].view("u2").reshape(4, -1)))
                name = name.replace("_down.", "_down_inject.")
            if "indexer.qk." in name:
                yield name.replace("qk.", "q_proj."), Q.BF16, w[:512]
                yield name.replace("qk.", "k_proj."), Q.BF16, w[512:]
                continue
            if "ssm_ab." in name:
                name = name.replace("ssm_ab.", "ssm_beta_alpha.")
                w = w[np.r_[order + 32, order]]
            if "ssm_conv1d" in name:
                w = w[np.r_[0:4096, v + 4096]]
            if "ssm_dt" in name:
                w = w[order]
            if "ssm_a_log" in name:
                yield name.replace("ssm_a_log", "ssm_a"), Q.F32, -np.exp(f32(w[order]))
            elif (
                "norm" in name
                or "conv1d" in name
                or "ffn_gate_inp" in name
                or "ssm_dt" in name
            ):
                yield (
                    name,
                    Q.F32,
                    f32(w) + int("norm" in name and "ssm_norm" not in name),
                )
            else:
                yield name, Q.BF16, w
            continue
        rows, cols = shape
        require(enc in (5, 6, 7), name)
        bits = 5 if enc == 7 else 8
        z = np.empty((rows, cols // 128, 8 + 16 * bits), dtype="u1")
        if enc == 7:
            check(p)
            name = name.replace("ssm_inz.", "attn_qkv_gate.").replace(
                "attn_qg.", "attn_q."
            )
            scale = p[1].view("f4")[:, None] * p[4].view("f4")
        else:
            scale = f32(p[1]).reshape(rows, -1)
        z[:, :, :4].view("f4")[:, :, 0] = scale
        z[:, :, 4:8].view("u4")[:, :, 0] = 256 if enc == 7 else int(enc == 6)
        z[:, :, 8:] = p[0].reshape(rows, -1, 16 * bits)
        if "ssm_out" in name:
            z = z[:, order, :]
        if "gate_up_shexp" in name:
            yield name.replace("gate_up", "gate"), Q.IQR8, z[:512]
            yield name.replace("gate_up", "up"), Q.IQR8, z[512:]
        else:
            yield name, Q.IQR5 if enc == 7 else Q.IQR8, z
    for i in range(40):
        print("Expert banks", i, flush=True)
        for part in ("gate_up", "down"):
            name = f"blk.{i}.ffn_{part}_exps"
            experts = [weights[f"{name}.{j}.weight"] for j in range(256)]
            bits = {8: 4, 9: 3}[max(e[0] for e in experts)]
            rows, k = experts[0][1]
            # A bank begins with (byte offset, is_bf16) records. Quantized
            # experts carry column scales followed by (row scale, codes)
            # records. GGML storage is padded only at the end of the bank.
            buf = np.zeros(256 * rows * k // 128 * (8 + 16 * bits), dtype="u1")
            off = 256 * 8
            for j, (enc, shape, p) in enumerate(experts):
                require(shape == (rows, k) and enc in (0, 12 - bits), name)
                struct.pack_into("<II", buf, j * 8, off, int(enc == 0))
                if enc:
                    check(p)
                    off2 = off + k // 32
                    buf[off:off2] = p[4]
                    end = off2 + rows * (4 + k * bits // 8)
                    z = buf[off2:end].reshape(rows, -1)
                    z[:, :4] = p[1].reshape(rows, 4)
                    z[:, 4:] = p[0].reshape(rows, -1)
                    off = end
                else:
                    buf[off : off + p[0].size] = p[0]
                    off += p[0].size
            yield name + ".weight", Q.IQR3_BANK if bits == 3 else Q.IQR4_BANK, buf


def convert(args):
    template = Native(args.template)
    require(
        template.fields["general.architecture"].contents() == "qwen4exp",
        "Wrong template",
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
            if not k.startswith("GGUF.")
            and k not in ("general.file_type", "qwen4exp.nextn_predict_layers")
        ]
        out.write(struct.pack("<4sIQQ", b"GGUF", 3, len(template.shapes), len(fields)))
        for f in fields:
            raw = bytes(
                template.data[f.offset : f.offset + sum(x.nbytes for x in f.parts)]
            )
            if f.name == "qwen4exp.block_count":
                raw = raw[:-4] + struct.pack("<I", 40)
            if (
                f.name
                in (
                    "qwen4exp.attention.recurrent_layers",
                    "qwen4exp.attention.compress_ratios",
                )
                and len(f.data) == 41
            ):
                size = f.parts[-1].nbytes
                raw = (
                    raw[: -41 * size - 8]
                    + struct.pack("<Q", 40)
                    + raw[-41 * size : -size]
                )
            out.write(raw)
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

            b, z = gguf.GGML_QUANT_SIZES[typ]
            require(w.nbytes == np.prod(shape) // b * z, (name, w.shape, shape))
            w = np.ascontiguousarray(w)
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
