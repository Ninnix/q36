#!/usr/bin/env python3
"""Build compact NemoChonk MTP blocks for QuarkStar's shared target tables."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import ctypes as ct
import hashlib
import os
from pathlib import Path
import struct
import subprocess
import tempfile

import numpy as np

from embed_mtp import GGUF, string, u32, write_gguf


SOURCE = 'fd94a3c4b2356cc464654dba3e5be4dce522ee69fc35f9d073be4e8e92fc0869'
PREFIX = 'blk.40.'
UP, DOWN = (PREFIX + 'ffn_' + op + '_exps.weight' for op in ('up', 'down'))
Q4 = {PREFIX + name + '.weight' for name in ('attn_output', 'ffn_down_shexp')}
SHARED_UP = PREFIX + 'ffn_up_shexp.weight'
WIDTHS = {920: 4096, 800: 3584, 500: 2048, 400: 1536, 350: 1280, 300: 1024}
STEM = 'NemoChonk-Nano-95B-A7B-Preview-MTP-IQ2_XXS'
FP4 = np.array([0,1,2,3,4,6,8,12,0,-1,-2,-3,-4,-6,-8,-12], dtype=np.float32)


def expert(t, i):
    # MXFP4 stores one E8M0 exponent and sixteen pairs, with the upper
    # nibbles belonging to the second half of the 32-value block.
    cols, rows, _ = t['dims']
    n = cols * rows // 32
    b = np.memmap(t['path'], mode='r', dtype=np.uint8,
                  offset=t['absolute'] + i*n*17, shape=(n, 17))
    d = np.ldexp(np.float32(0.5), b[:, 0].astype(np.int32) - 127)
    x = np.empty((n, 32), np.float32)
    x[:, :16] = FP4[b[:, 1:] & 15]
    x[:, 16:] = FP4[b[:, 1:] >> 4]
    x *= d[:, None]
    return x.reshape(rows, cols)


def calibrate(g, path):
    # The routed branch reads the EH projection before attention. This
    # gives its BF16 inputs without replaying the draft's attention cache.
    dtype = np.dtype([('pos', '<u4'), ('token', '<u4'), ('label', '<i4'), ('h', '<f4', 3072)])
    with path.open('rb') as f:
        if f.read(8) != b'NCMTP001' or (path.stat().st_size - 8) % dtype.itemsize:
            raise ValueError('bad calibration trace')
    data = np.memmap(path, mode='r', offset=8, dtype=dtype)
    # Bound the per-worker activation matrix for long traces.
    if len(data) > 1024:
        data = data[np.linspace(0, len(data)-1, 1024, dtype=int)]
    if not len(data) or np.any(data['token'] >= 262144) or not np.isfinite(data['h']).all():
        raise ValueError('invalid calibration data')
    tensors = {t['name']: t for t in g.tensors}

    def weight(name, ids=None):
        t = tensors[name + '.weight']
        dtype = '<u2' if t['kind'] == 30 else '<f4'
        raw = np.memmap(t['path'], mode='r', dtype=dtype,
                        offset=t['absolute'], shape=t['dims'][::-1])
        if ids is not None:
            raw = raw[ids]
        return (raw.astype('<u4') << 16).view('<f4') if t['kind'] == 30 else raw

    def norm(x, name):
        return x * weight(PREFIX + name) / np.sqrt((x*x).mean(axis=1, keepdims=True) + 1e-5)

    e = norm(weight('token_embd', data['token']), 'nextn.enorm')
    h = norm(data['h'], 'nextn.hnorm')
    x = np.concatenate((e, h), axis=1) @ weight(PREFIX + 'nextn.eh_proj').T
    x = norm(x, 'ffn_pre_exp_norm')
    return np.ascontiguousarray((x @ weight(PREFIX + 'ffn_latent_down').T).T)


def activations(up, latent):
    x = up @ latent
    np.maximum(x, 0, out=x)
    x *= 1/16
    np.tanh(x, out=x)
    x *= x
    return x


def refit_down(weight, x, target):
    # Fit the missing contribution after both channel removal and IQ2
    # rounding. Solve in sample space, which is at most 1024 by 1024.
    gram = x.T @ x
    penalty = 0.2 * np.mean(np.diag(gram))
    if penalty == 0:
        return weight
    gram.ravel()[::len(gram)+1] += penalty
    residual = target - weight @ x
    return weight + np.linalg.solve(gram, residual.T).T @ x.T


def quantizer(tmp):
    # The same C quantizers used by qwen36-quantize. Initialize the
    # IQ2 codebook once before handing independent experts to threads.
    so = tmp / 'quants.so'
    subprocess.run([os.environ.get('CC', 'cc'), '-O3', '-std=c11', '-fPIC', '-shared',
                    Path(__file__).with_name('quants.c'), '-lm', '-pthread', '-o', so], check=True)
    lib = ct.CDLL(str(so))
    lib.q36q_quantize_init.restype = None
    lib.q36q_quantize_init(16)
    lib.q36q_unpack_iq2_xxs.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_size_t]
    lib.q36q_unpack_iq2_xxs.restype = None
    pack = lib.q36q_quantize_chunk
    pack.argtypes = [ct.c_int, ct.c_void_p, ct.c_void_p, ct.c_int64, ct.c_int64,
                     ct.c_int64, ct.c_void_p]
    pack.restype = ct.c_size_t

    def quant(x, kind, importance=None):
        rows, cols = x.shape
        block, size = {8: (32, 34), 12: (256, 144), 16: (256, 66)}[kind]
        if cols % block or kind == 16 and importance is None:
            raise ValueError('bad quantization inputs')
        x = np.ascontiguousarray(x, dtype=np.float32)
        out = np.empty((rows, cols // block * size), np.uint8)
        if importance is not None:
            importance = np.ascontiguousarray(importance, dtype=np.float32)
            if importance.shape != (cols,):
                raise ValueError('bad importance vector')
        written = pack(kind, x.ctypes.data, out.ctypes.data, 0, rows, cols,
                       None if importance is None else importance.ctypes.data)
        if written != out.nbytes:
            raise ValueError('short quantization')
        return out
    def unpack(data):
        data = np.ascontiguousarray(data, dtype=np.uint8)
        if data.ndim != 2 or data.shape[1] % 66:
            raise ValueError('bad IQ2 row')
        out = np.empty((len(data), data.shape[1] // 66 * 256), np.float32)
        lib.q36q_unpack_iq2_xxs(data.ctypes.data, out.ctypes.data, data.size // 66)
        return out
    return quant, unpack


def pack_expert(up, down, latent, sizes, quant, unpack=None):
    # Squared ReLU energy scales with the fourth power of the
    # input row norm under isotropic inputs. For pruning, use
    # observed energy when a calibration trace is available.
    prior = np.einsum('ij,ij->i', up, up)**2
    energy, target = prior, None
    if latent is not None:
        x = activations(up, latent)
        energy = np.einsum('ij,ij->i', x, x)
        if min(sizes) <= 400 and unpack is not None:
            target = down @ x
    score = energy * np.einsum('ij,ij->j', down, down)
    rank = np.argsort(-score, kind='stable')
    selected = np.sort(rank[:WIDTHS[max(sizes)]])
    packed = quant(up[selected], 16, np.ones(768, np.float32))
    for size in sizes:
        keep = np.sort(rank[:WIDTHS[size]])
        inputs = packed[np.searchsorted(selected, keep)]
        weight = down[:, keep]
        if size <= 400 and target is not None:
            weight = refit_down(weight.copy(), activations(unpack(inputs), latent), target)
        outputs = quant(weight, 16, (prior if size == 920 else energy)[keep])
        yield size, inputs, outputs


def metadata(g, size, calibrated):
    meta = {k: v for k, v in g.kv.items()
            if not k.startswith(('tokenizer.', 'general.repo_url', 'general.size_label'))}
    for key, value in [('general.name', f'{STEM}-{size}M'), ('general.quantized_by', 'QuarkStar'),
                       ('quarkstar.mtp.source_sha256', SOURCE)]:
        meta[key] = (8, value, string(key) + struct.pack('<I', 8) + string(value))
    meta['general.file_type'] = u32('general.file_type', 19)
    for k, v in [('shared_tables', 1), ('shared_feed_forward_length', 4096),
                 ('calibrated', int(calibrated and size < 920))]:
        key = 'quarkstar.mtp.' + k
        meta[key] = u32(key, v)
    key = 'nemochonk.expert_feed_forward_length'
    typ, _, raw = meta[key]
    meta[key] = (typ, None, raw[:-4] + struct.pack('<i', WIDTHS[size]))
    return meta


def convert(source, dest, sizes, jobs, calibration):
    dest.mkdir(exist_ok=True, parents=True)
    paths = {s: dest / f'{STEM}-{s}M.gguf' for s in sizes}
    for p in paths.values():
        if p.exists():
            raise FileExistsError(p)
    with source.open('rb') as f:
        if hashlib.file_digest(f, 'sha256').hexdigest() != SOURCE:
            raise ValueError('expected the Unsloth NemoChonk MTP BF16 GGUF')
    g = GGUF(source)
    tensors = {t['name']: t for t in g.tensors if t['name'].startswith(PREFIX)}
    latent = calibrate(g, calibration) if calibration and min(sizes) < 920 else None
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        tmp = Path(tmp).resolve()
        quant, unpack = quantizer(tmp)
        banks = {}
        for size in sizes:
            for name in (UP, DOWN):
                banks[size, name] = (tmp / f'{size}-{name}').open('wb')

        def work(i):
            up, down = expert(tensors[UP], i), expert(tensors[DOWN], i)
            for size, inputs, outputs in pack_expert(up, down, latent, sizes, quant, unpack):
                for name, a in [(UP, inputs), (DOWN, outputs)]:
                    f = banks[size, name]
                    if os.pwrite(f.fileno(), a, i*a.nbytes) != a.nbytes:
                        raise OSError('short expert write')

        try:
            with ThreadPoolExecutor(max_workers=jobs) as pool:
                for i, _ in enumerate(pool.map(work, range(512)), 1):
                    if i % 32 == 0:
                        print(f'{i}/512 experts', flush=True)
        finally:
            for f in banks.values():
                f.close()
        for size, path in paths.items():
            items = []
            for name, src in tensors.items():
                t = src.copy()
                if name in (UP, DOWN):
                    width = WIDTHS[size]
                    dims = (768, width, 512) if name == UP else (width, 768, 512)
                    t.update(dims=dims, kind=16, path=banks[size, name].name,
                             absolute=0, span=width*3*66*512)
                elif t['kind'] == 30:
                    q4 = (size < 920 and name == SHARED_UP) or (size == 800 and name in Q4)
                    kind = 12 if q4 else 8
                    f = tmp / f'{kind}-{name}'
                    if not f.exists():
                        raw = np.memmap(source, mode='r', dtype='<u2',
                                        offset=t['absolute'], shape=t['dims'][::-1])
                        quant((raw.astype('<u4') << 16).view('<f4'), kind).tofile(f)
                    t.update(kind=kind, path=f, absolute=0, span=f.stat().st_size)
                items.append(t)
            staged = tmp / path.name
            write_gguf(staged, metadata(g, size, latent is not None), items, g.alignment)
            result = GGUF(staged)
            if result.size >= size*1_000_000 or any(
                    a['span'] != b['span'] for a, b in zip(items, result.tensors)):
                raise ValueError('invalid output size')
            os.link(staged, path)
            print(f'{path} ({result.size:,} bytes)', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('dest', type=Path)
    parser.add_argument('--calibration', type=Path, help='target trace from tests/nemochonk_mtp capture')
    parser.add_argument('--size', type=int, nargs='+', choices=WIDTHS, default=list(WIDTHS),
                        help='decimal MB budgets (default: all)')
    parser.add_argument('--jobs', type=int, default=min(12, os.cpu_count() or 1))
    args = parser.parse_args()
    if not 1 <= args.jobs <= 64:
        parser.error('expected 1 to 64 workers')
    convert(args.source, args.dest, list(dict.fromkeys(args.size)), args.jobs, args.calibration)
