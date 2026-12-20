import hashlib
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import muse_dflash as df


class DraftQuantization(unittest.TestCase):
    def test_calibrated_channels(self):
        keep = df.calibrated_channels()
        ids = np.stack([keep[i] for i in range(5)]).astype('<u2')
        self.assertEqual(ids.shape, (5, 13184))
        self.assertEqual(hashlib.sha256(ids.tobytes()).hexdigest(),
                         'ce51f09cdb2ac45d5e7310e1b307b47438a624bad9cadd885a71d996376aec7e')

    def test_invalid_mask(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'mask'
            path.write_text('00' * (5 * 19968 // 8))
            with self.assertRaises(ValueError):
                df.calibrated_channels(path)

    def test_sign_layout(self):
        values = np.tile(np.array([1, -1, 1, 1, -1, -1, -1, 1], np.float32), 16)
        packed = df.q1_0(values)
        self.assertEqual(packed.tobytes(), bytes([0, 60] + [141] * 16))

    def test_signed_scales(self):
        v = np.tile(np.array([-1, 0, 1, 2], np.float32), 16)
        packed = df.q2_0(np.stack([v, -v, v * 0]))
        self.assertEqual(packed[0].tobytes(), bytes([0, 60] + [228] * 16))
        self.assertEqual(packed[1].tobytes(), bytes([0, 188] + [228] * 16))
        self.assertEqual(packed[2].tobytes(), bytes([0, 0] + [85] * 16))

    def test_both_signs(self):
        x = np.random.default_rng(42).standard_normal((128, 64), dtype=np.float32)

        def loss(both):
            blocks = df.q2_0(x, both)
            scales = blocks[:, :2].copy().view('<f2').astype(np.float32)
            bits = blocks[:, 2:, None] >> np.arange(0, 8, 2)
            values = (bits & 3).reshape(x.shape) - 1
            return ((x - values * scales)**2).sum(axis=1)

        self.assertTrue(np.all(loss(True) <= loss(False) + 1e-5))

    def test_wrong_source(self):
        with tempfile.TemporaryDirectory() as d:
            src, dst = Path(d) / 'source', Path(d) / 'head'
            src.write_bytes(b'GGUF')
            with self.assertRaises(ValueError):
                df.convert(src, dst)
            self.assertFalse(dst.exists())


if __name__ == '__main__':
    unittest.main()
