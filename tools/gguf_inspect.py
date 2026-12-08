#!/usr/bin/env python3
"""Independent GGUF inspector used to validate format handling before the Rust
implementation is exercised. Reads only the header/metadata/tensor table and a
few tensor payloads (no full model load)."""
import struct
import sys
import os

T_UINT8, T_INT8, T_UINT16, T_INT16, T_UINT32, T_INT32, T_FLOAT32, T_BOOL, \
    T_STRING, T_ARRAY, T_UINT64, T_INT64, T_FLOAT64 = range(13)

GGML = {
    0: ("F32", 1, 4), 1: ("F16", 1, 2), 2: ("Q4_0", 32, 18), 3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22), 7: ("Q5_1", 32, 24), 8: ("Q8_0", 32, 34), 9: ("Q8_1", 32, 36),
    10: ("Q2_K", 256, 84), 11: ("Q3_K", 256, 110), 12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176), 14: ("Q6_K", 256, 210), 15: ("Q8_K", 256, 292),
}


class R:
    def __init__(self, f):
        self.f = f

    def raw(self, n):
        b = self.f.read(n)
        if len(b) != n:
            raise EOFError("short read")
        return b

    def u32(self):
        return struct.unpack("<I", self.raw(4))[0]

    def u64(self):
        return struct.unpack("<Q", self.raw(8))[0]

    def i64(self):
        return struct.unpack("<q", self.raw(8))[0]

    def f32(self):
        return struct.unpack("<f", self.raw(4))[0]

    def f64(self):
        return struct.unpack("<d", self.raw(8))[0]

    def s(self):
        n = self.u64()
        return self.raw(n).decode("utf-8", "replace")


def read_value(r, t):
    if t == T_UINT8:
        return r.raw(1)[0]
    if t == T_INT8:
        return struct.unpack("<b", r.raw(1))[0]
    if t == T_UINT16:
        return struct.unpack("<H", r.raw(2))[0]
    if t == T_INT16:
        return struct.unpack("<h", r.raw(2))[0]
    if t == T_UINT32:
        return r.u32()
    if t == T_INT32:
        return struct.unpack("<i", r.raw(4))[0]
    if t == T_FLOAT32:
        return r.f32()
    if t == T_BOOL:
        return r.raw(1)[0] != 0
    if t == T_STRING:
        return r.s()
    if t == T_UINT64:
        return r.u64()
    if t == T_INT64:
        return r.i64()
    if t == T_FLOAT64:
        return r.f64()
    if t == T_ARRAY:
        et = r.u32()
        n = r.u64()
        return [read_value(r, et) for _ in range(n)]
    raise ValueError("bad value type %d" % t)


def f16_to_f32(h):
    s = (h >> 15) & 1
    e = (h >> 10) & 0x1F
    m = h & 0x3FF
    if e == 0:
        v = m * 2.0 ** -24
    elif e == 31:
        v = float("inf") if m == 0 else float("nan")
    else:
        v = (1 + m / 1024.0) * 2.0 ** (e - 15)
    return -v if s else v


def dequant_q4_0(b):
    d = f16_to_f32(struct.unpack("<H", b[0:2])[0])
    qs = b[2:18]
    out = [0.0] * 32
    for j in range(16):
        out[j] = d * ((qs[j] & 0xF) - 8)
        out[j + 16] = d * ((qs[j] >> 4) - 8)
    return out


def dequant_q8_0(b):
    d = f16_to_f32(struct.unpack("<H", b[0:2])[0])
    qs = struct.unpack("<32b", b[2:34])
    return [d * q for q in qs]


def get_scale_min_k4(j, q):
    if j < 4:
        return q[j] & 63, q[j + 4] & 63
    d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4)
    m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4)
    return d, m


def dequant_q4_k(b):
    d = f16_to_f32(struct.unpack("<H", b[0:2])[0])
    dmin = f16_to_f32(struct.unpack("<H", b[2:4])[0])
    scales = b[4:16]
    qs = b[16:144]
    out = [0.0] * 256
    yi = 0
    is_ = 0
    for _j in range(0, 256, 64):
        sc, m = get_scale_min_k4(is_ + 0, scales)
        d1, m1 = d * sc, dmin * m
        sc, m = get_scale_min_k4(is_ + 1, scales)
        d2, m2 = d * sc, dmin * m
        for l in range(32):
            out[yi] = d1 * (qs[is_ * 16 + l] & 0xF) - m1
            yi += 1
        for l in range(32):
            out[yi] = d2 * (qs[is_ * 16 + l] >> 4) - m2
            yi += 1
        is_ += 2
    return out


def dequant_q6_k(b):
    d = f16_to_f32(struct.unpack("<H", b[208:210])[0])
    ql = b[0:128]
    qh = b[128:192]
    sc = struct.unpack("<16b", b[192:208])
    out = [0.0] * 256
    yi = 0
    for n in range(2):
        qn = ql[n * 64:(n + 1) * 64]
        hn = qh[n * 32:(n + 1) * 32]
        sn = sc[n * 8:(n + 1) * 8]
        for l in range(32):
            is_ = l // 16
            q1 = ((qn[l] & 0xF) | (((hn[l] >> 0) & 3) << 4)) - 32
            q2 = ((qn[l + 32] & 0xF) | (((hn[l] >> 2) & 3) << 4)) - 32
            q3 = ((qn[l] >> 4) | (((hn[l] >> 4) & 3) << 4)) - 32
            q4 = ((qn[l + 32] >> 4) | (((hn[l] >> 6) & 3) << 4)) - 32
            out[yi + l] = d * sn[is_] * q1
            out[yi + l + 32] = d * sn[is_ + 2] * q2
            out[yi + l + 64] = d * sn[is_ + 4] * q3
            out[yi + l + 96] = d * sn[is_ + 6] * q4
        yi += 128
    return out


def dequant_q5_0(b):
    d = f16_to_f32(struct.unpack("<H", b[0:2])[0])
    qh = struct.unpack("<I", b[2:6])[0]
    qs = b[6:22]
    out = [0.0] * 32
    for j in range(16):
        xh0 = ((qh >> j) << 4) & 0x10
        xh1 = (qh >> (j + 12)) & 0x10
        out[j] = d * (((qs[j] & 0xF) | xh0) - 16)
        out[j + 16] = d * (((qs[j] >> 4) | xh1) - 16)
    return out


def dequant_q4_1(b):
    d = f16_to_f32(struct.unpack("<H", b[0:2])[0])
    m = f16_to_f32(struct.unpack("<H", b[2:4])[0])
    qs = b[4:20]
    out = [0.0] * 32
    for j in range(16):
        out[j] = d * (qs[j] & 0xF) + m
        out[j + 16] = d * (qs[j] >> 4) + m
    return out


def dequant_q5_1(b):
    d = f16_to_f32(struct.unpack("<H", b[0:2])[0])
    m = f16_to_f32(struct.unpack("<H", b[2:4])[0])
    qh = struct.unpack("<I", b[4:8])[0]
    qs = b[8:24]
    out = [0.0] * 32
    for j in range(16):
        xh0 = ((qh >> j) << 4) & 0x10
        xh1 = (qh >> (j + 12)) & 0x10
        out[j] = d * ((qs[j] & 0xF) | xh0) + m
        out[j + 16] = d * ((qs[j] >> 4) | xh1) + m
    return out


def dequant_q5_k(b):
    d = f16_to_f32(struct.unpack("<H", b[0:2])[0])
    dmin = f16_to_f32(struct.unpack("<H", b[2:4])[0])
    scales = b[4:16]
    qh = b[16:48]
    ql_all = b[48:176]
    out = [0.0] * 256
    yi = 0
    is_ = 0
    u1, u2 = 1, 2
    for j in range(4):
        ql = ql_all[j * 32:(j + 1) * 32]
        sc, m = get_scale_min_k4(is_ + 0, scales)
        d1, m1 = d * sc, dmin * m
        sc, m = get_scale_min_k4(is_ + 1, scales)
        d2, m2 = d * sc, dmin * m
        for l in range(32):
            out[yi + l] = d1 * ((ql[l] & 0xF) + (16 if qh[l] & u1 else 0)) - m1
        yi += 32
        for l in range(32):
            out[yi + l] = d2 * ((ql[l] >> 4) + (16 if qh[l] & u2 else 0)) - m2
        yi += 32
        is_ += 2
        u1 <<= 1
        u2 <<= 1
    return out


def dequant(ty, b, n_elems):
    name, bs, ts = GGML[ty]
    nb = n_elems // bs
    out = []
    if ty == 0:
        return list(struct.unpack("<%df" % n_elems, b))
    if ty == 1:
        return [f16_to_f32(h) for h in struct.unpack("<%dH" % n_elems, b)]
    for i in range(nb):
        blk = b[i * ts:(i + 1) * ts]
        if ty == 2:
            out += dequant_q4_0(blk)
        elif ty == 3:
            out += dequant_q4_1(blk)
        elif ty == 6:
            out += dequant_q5_0(blk)
        elif ty == 7:
            out += dequant_q5_1(blk)
        elif ty == 13:
            out += dequant_q5_k(blk)
        elif ty == 8:
            out += dequant_q8_0(blk)
        elif ty == 12:
            out += dequant_q4_k(blk)
        elif ty == 14:
            out += dequant_q6_k(blk)
        else:
            raise ValueError("dequant not implemented for " + name)
    return out


def main(path):
    size = os.path.getsize(path)
    with open(path, "rb") as f:
        r = R(f)
        magic = r.raw(4)
        if magic != b"GGUF":
            print("not a GGUF file:", magic)
            return 1
        version = r.u32()
        n_tensors = r.u64()
        n_kv = r.u64()
        print("file: %s (%.1f MiB)" % (path, size / 1048576.0))
        print("magic: GGUF  version: %d  tensors: %d  metadata_kv: %d" % (version, n_tensors, n_kv))

        kv = {}
        for _ in range(n_kv):
            k = r.s()
            t = r.u32()
            v = read_value(r, t)
            kv[k] = v
        arch = kv.get("general.architecture")
        print("architecture:", arch, "| name:", kv.get("general.name"))
        for k in sorted(kv):
            v = kv[k]
            if k.startswith("tokenizer.ggml.") and isinstance(v, list):
                print("  %-34s list[%d] first=%r" % (k, len(v), v[:3]))
            elif isinstance(v, list):
                print("  %-34s list[%d] %r" % (k, len(v), v[:6]))
            else:
                print("  %-34s %r" % (k, v))

        infos = []
        for _ in range(n_tensors):
            name = r.s()
            nd = r.u32()
            dims = [r.u64() for _ in range(nd)]
            ty = r.u32()
            off = r.u64()
            infos.append((name, dims, ty, off))
        align = kv.get("general.alignment", 32)
        data_start = (f.tell() + align - 1) // align * align
        print("\ntensor data starts at %d (alignment %d)" % (data_start, align))
        print("tensor table (first 12 of %d):" % len(infos))
        for name, dims, ty, off in infos[:12]:
            tn = GGML.get(ty, ("?%d" % ty, 0, 0))[0]
            print("  %-42s dims=%-20s type=%-6s off=%d" % (name, dims, tn, off))

        # sanity: dequantize a slice of the output projection and report stats
        targets = [i for i in ("token_embd.weight", "output.weight") if i in [x[0] for x in infos]]
        for tn in targets:
            name, dims, ty, off = [x for x in infos if x[0] == tn][0]
            row = dims[0]
            _, bs, ts = GGML[ty]
            nb = row // bs
            f.seek(data_start + off)
            b = f.read(nb * ts)
            vals = dequant(ty, b, row)
            mean = sum(vals) / len(vals)
            var = sum((v - mean) ** 2 for v in vals) / len(vals)
            print("\n%s: row0 type=%s elems=%d mean=%.5f std=%.5f min=%.4f max=%.4f"
                  % (name, GGML[ty][0], row, mean, var ** 0.5, min(vals), max(vals)))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
