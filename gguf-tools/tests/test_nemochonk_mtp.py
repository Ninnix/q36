from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import nemochonk_mtp as mtp


class NanoDraft(unittest.TestCase):
    def test_mxfp4(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / 'bank'
            p.write_bytes(bytes(17) + bytes([127] + [0xE7, 0x31] * 8))
            t = dict(path=p, absolute=0, dims=(32, 1, 2))
            np.testing.assert_array_equal(mtp.expert(t, 1), [[6, .5]*8 + [-4, 1.5]*8])

    def test_nested_channels(self):
        # Half the channels never fire on this input despite larger norms.
        up = np.tile(np.array([[1], [-2]], np.float32), (2048, 1))
        down = np.arange(1, 4097, dtype=np.float32)[None, :]
        latent = np.ones((1, 4), np.float32)
        def identity(x, kind, importance):
            return x
        sizes = list(mtp.WIDTHS)
        for size, x, y in mtp.pack_expert(up, down, latent, sizes, identity):
            self.assertEqual(len(x), mtp.WIDTHS[size])
            np.testing.assert_array_equal(up[y[0].astype(int)-1], x)
            if size <= 500:
                np.testing.assert_array_equal(y, down[:, ::2][:, -len(x):])
            single, = mtp.pack_expert(up, down, latent, [size], identity)
            np.testing.assert_array_equal(single[1], x)
            np.testing.assert_array_equal(single[2], y)

    def test_quantizers(self):
        with tempfile.TemporaryDirectory() as tmp:
            quant, unpack = mtp.quantizer(Path(tmp))
            x = np.arange(512, dtype=np.float32).reshape(2, 256)
            for kind, size in [(8, 272), (12, 144), (16, 66)]:
                w = np.ones(256, np.float32) if kind == 16 else None
                self.assertEqual(quant(x, kind, w).shape, (2, size))
            # Grid zero contains eights. A control word of 1 inverts
            # the first sign and the parity sign of the first group.
            raw = np.zeros((2, 66), np.uint8)
            raw[0, :2] = [0, 60]
            raw[0, 6] = 1
            expected = np.zeros((2, 256), np.float32)
            expected[0] = 1
            expected[0, [0, 7]] = -1
            np.testing.assert_array_equal(unpack(raw), expected)

    def test_refit_down(self):
        w = np.array([[1, 2]], np.float32)
        x = np.array([[1, 0, 1], [0, 1, 1]], np.float32)
        y = np.array([[2, 3, 5]], np.float32)
        fitted = mtp.refit_down(w, x, y)
        self.assertLess(np.linalg.norm(y - fitted @ x), np.linalg.norm(y - w @ x))
        np.testing.assert_array_equal(mtp.refit_down(w, x*0, y), w)

    def test_reject_wrong_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / 'bad'
            p.write_bytes(b'GGUF')
            with self.assertRaises(ValueError):
                mtp.convert(p, p.parent, [500], 1, None)
            self.assertEqual(list(p.parent.iterdir()), [p])


if __name__ == '__main__':
    unittest.main()
