#!/usr/bin/env python3
"""Independent mirror of the engine's byte-level BPE, used to cross-check the
token sequence the Rust tokenizer produces for a prompt."""
import struct
import sys

sys.path.insert(0, r"D:/AETHER ENGINE/tools")
from gguf_inspect import R, read_value  # noqa: E402


def load_vocab(path):
    with open(path, "rb") as f:
        r = R(f)
        assert r.raw(4) == b"GGUF"
        version = r.u32()
        n_tensors = r.u64()
        n_kv = r.u64()
        kv = {}
        for _ in range(n_kv):
            k = r.s()
            t = r.u32()
            kv[k] = read_value(r, t)
        return kv


def bytes_to_unicode():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + \
        list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


B2U = bytes_to_unicode()


def pre_tokenize(text):
    """Same rule as the Rust implementation."""
    chars = list(text)
    out = []
    i = 0
    while i < len(chars):
        start = i
        j = i
        if chars[j] == " ":
            j += 1
        if j >= len(chars):
            out.append("".join(chars[start:j]))
            i = j
            continue
        c = chars[j]
        k = j
        if c.isalpha():
            while k < len(chars) and chars[k].isalpha():
                k += 1
        elif c.isdigit():
            while k < len(chars) and chars[k].isdigit():
                k += 1
        elif c.isspace():
            while k < len(chars) and chars[k].isspace():
                k += 1
        else:
            while k < len(chars) and not (chars[k].isspace() or chars[k].isalnum()):
                k += 1
        out.append("".join(chars[start:k]))
        i = k
    return out


def bpe(chunk, merges):
    syms = [B2U[b] for b in chunk.encode()]
    while len(syms) > 1:
        best = None
        for i in range(len(syms) - 1):
            rank = merges.get((syms[i], syms[i + 1]))
            if rank is not None and (best is None or rank < best[1]):
                best = (i, rank)
        if best is None:
            break
        i = best[0]
        syms[i:i + 2] = [syms[i] + syms[i + 1]]
    return syms


def main(path, text):
    kv = load_vocab(path)
    tokens = kv["tokenizer.ggml.tokens"]
    tok2id = {}
    for i, t in enumerate(tokens):
        tok2id.setdefault(t, i)
    merges = {}
    for rank, m in enumerate(kv["tokenizer.ggml.merges"]):
        left, _, right = m.partition(" ")
        merges[(left, right)] = rank

    print("vocab:", len(tokens), "merges:", len(merges))
    chunks = pre_tokenize(text)
    print("chunks:", chunks)
    ids = []
    pieces = []
    for ch in chunks:
        syms = bpe(ch, merges)
        for s in syms:
            if s in tok2id:
                ids.append(tok2id[s])
                pieces.append(s)
            else:
                for b in s.encode():
                    key = "<0x%02X>" % b
                    ids.append(tok2id.get(key, 0))
                    pieces.append(key)
    print("tokens:", len(ids))
    print("ids:", ids)
    print("pieces:", pieces)

    # reference: id for " Paris" so we can sanity check the model's target
    for probe in [" Paris", "Paris", " the", " is"]:
        print("probe %-8r -> %s" % (probe, tok2id.get(probe)))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "The capital of France is")
