#!/usr/bin/env python3
"""Build a native QuarkStar Muse DFlash2 head from the Unsloth BF16 GGUF."""

import argparse
import hashlib
from pathlib import Path
import tempfile

import numpy as np

from embed_mtp import GGUF, u32, write_gguf

SOURCE = '0ef1a45525ce9ef643c0b6a5d8d9f42e9abfed4992e3bb46387d73ee2c41e180'
MASK = Path(__file__).with_name('muse_dflash_q2_600.hex')


def q1_0(x):
    blocks = x.reshape(-1, 128)
    out = np.empty((len(blocks), 18), dtype=np.uint8)
    out[:, :2] = np.abs(blocks).mean(axis=1).astype('<f2').view(np.uint8).reshape(-1, 2)
    out[:, 2:] = np.packbits(blocks >= 0, axis=1, bitorder='little')
    return out


def fit(blocks, d):
    for _ in range(3):
        codes = np.rint(blocks / np.where(d == 0, 1, d)[:, None]).clip(-1, 2)
        norm = np.maximum((codes**2).sum(axis=1), 1)
        d = (blocks * codes).sum(axis=1) / norm
    return codes, d, d**2 * norm


def q2_0(x, both=False):
    # Either sign of the scale is valid. The least-squares fit with the
    # greatest projected energy minimizes the squared error.
    blocks = x.reshape(-1, 64)
    scale = np.sqrt(np.mean(blocks**2, axis=1))
    if not both:
        scale[blocks.max(axis=1) < -blocks.min(axis=1)] *= -1
    codes, d, energy = fit(blocks, scale)
    if both:
        alt, neg, other = fit(blocks, -scale)
        better = other > energy
        codes[better] = alt[better]
        d[better] = neg[better]
    out = np.empty((len(blocks), 18), dtype=np.uint8)
    out[:, :2] = d.astype('<f2').view(np.uint8).reshape(-1, 2)
    q = (codes + 1).astype(np.uint8)
    out[:, 2:] = q[:, ::4] | q[:, 1::4] << 2 | q[:, 2::4] << 4 | q[:, 3::4] << 6
    return out


def matrix(t):
    return np.memmap(t['path'], dtype='<u2', offset=t['absolute'], mode='r',
                     shape=t['dims'][::-1])


def channels(tensors, layer, width, energy):
    # Rank by the squared contribution at the down projection. In the
    # absence of calibration, approximate activation energy by input norms.
    scores = np.ones(19968) if energy is None else energy[layer].copy()
    for op in (('gate', 'up', 'down') if energy is None else ('down',)):
        t = tensors[f'blk.{layer}.ffn_{op}.weight']
        m = matrix(t)
        norm = np.zeros(19968)
        for i in range(0, len(m), 128):
            v = (m[i:i+128].astype('<u4') << 16).view('<f4')
            if op == 'down':
                norm += (v*v).sum(axis=0)
            else:
                norm[i:i+len(v)] = (v*v).sum(axis=1)
        scores *= norm
    return np.sort(np.argsort(-scores, kind='stable')[:width])


def calibrated_channels(path=MASK):
    # One bit per BF16 channel, in layer order. The source digest pins
    # the row numbering shared by the gate, up and down projections.
    raw = bytes.fromhex(path.read_text())
    mask = np.unpackbits(np.frombuffer(raw, np.uint8), bitorder='little').reshape(5, 19968)
    if not (mask.sum(axis=1) == 13184).all():
        raise ValueError('invalid Q2-600 channel mask')
    return {i: np.flatnonzero(row) for i, row in enumerate(mask)}


def convert(source, dest, mode='q2-600', stats=None, both=False):
    with open(source, 'rb') as f:
        if hashlib.file_digest(f, 'sha256').hexdigest() != SOURCE:
            raise ValueError('expected the original Muse Glimmer 1.5 BF16 DFlash GGUF')
    g = GGUF(source)
    # Tokenization belongs to the target. Retain the noise token and the
    # vocabulary size, without a second copy of the BPE strings and merges.
    meta = {k: v for k, v in g.kv.items() if not k.startswith('tokenizer.') or
            k in ('tokenizer.ggml.pre', 'tokenizer.ggml.mask_token_id')}
    q2 = mode in ('q2', 'q2-600', 'full')
    meta['general.file_type'] = u32('general.file_type', 41 if q2 else 40)
    keep = {}
    if mode in ('q2', 'q2-600'):
        width = 9728 if mode == 'q2' else 13184
        energy = None
        if stats is not None:
            energy = np.fromfile(stats, dtype='<f8').reshape(5, 19968)
            if not np.isfinite(energy).all() or (energy < 0).any() or not energy.any(axis=1).all():
                raise ValueError('invalid calibration data')
        meta['dflash.feed_forward_length'] = u32('dflash.feed_forward_length', width)
        if mode == 'q2-600' and energy is None:
            keep = calibrated_channels()
        else:
            tensors = {t['name']: t for t in g.tensors}
            keep = {i: channels(tensors, i, width, energy) for i in range(5)}
    meta['dflash.vocab_size'] = u32('dflash.vocab_size', 202048)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        path = Path(tmp) / 'weights'
        with path.open('wb') as out:
            for t in g.tensors:
                if t['kind'] == 0:
                    continue
                if t['kind'] != 30 or t['dims'][0] % 128:
                    raise ValueError('unexpected matrix ' + t['name'])
                raw = matrix(t)
                select = None
                if keep and t['name'].endswith(('ffn_up.weight', 'ffn_gate.weight', 'ffn_down.weight')):
                    select = keep[int(t['name'].split('.')[1])]
                    if t['name'].endswith('down.weight'):
                        t['dims'] = (len(select), 6656)
                    else:
                        t['dims'] = (6656, len(select))
                start = out.tell()
                # This small projection modulates every transition in the selector.
                full = t['name'] == 'selector_hidden.weight'
                two = q2 or mode == 'mixed' and (t['name'] == 'fc.weight' or '.attn_' in t['name'] or
                                 '.ffn_conv_proj.' in t['name'])
                step = (1 << 21) // t['dims'][0]
                for i in range(0, t['dims'][1], step):
                    if select is None:
                        rows = raw[i:i+step]
                    elif t['dims'][0] == len(select):
                        rows = raw[i:i+step, select]
                    else:
                        rows = raw[select[i:i+step]]
                    x = (rows.astype('<u4') << 16).view('<f4')
                    (x if full else q2_0(x, both) if two else q1_0(x)).tofile(out)
                t.update(path=path, absolute=start, span=out.tell()-start,
                         kind=0 if full else 42 if two else 41)
        write_gguf(dest, meta, g.tensors, g.alignment)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--mode', choices=['q1', 'mixed', 'q2', 'q2-600', 'full'], default='q2-600',
                        help='default: q2-600 with the bundled BC-250 calibration')
    parser.add_argument('--stats', type=Path, help='SwiGLU energy from tests/test_muse_dflash --calibrate')
    parser.add_argument('--both', action='store_true', help='fit both scale signs for every Q2 block')
    args = parser.parse_args()
    if args.stats and args.mode not in ('q2', 'q2-600'):
        parser.error('--stats requires a pruned Q2 mode')
    if args.output.exists():
        parser.error('output already exists')
    convert(args.source, args.output, args.mode, args.stats, args.both)
    print(f'{args.output} ({args.output.stat().st_size:,} bytes)')
