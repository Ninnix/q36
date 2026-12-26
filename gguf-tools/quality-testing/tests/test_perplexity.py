import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


HERE = Path(__file__).resolve().parents[1]
CLI = HERE.parents[1] / "tests/test_perplexity"
SCRIPT = HERE / "perplexity.py"


class PerplexityTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.file = Path(tmp.name) / "corpus"
        self.file.write_bytes(bytes(range(1, 38)))
        self.base = Path(tmp.name) / "base.json"

    def cli(self, *args, status=0):
        p = subprocess.run([CLI, *args], text=True, capture_output=True)
        self.assertEqual(p.returncode, status, p.stderr)
        return p

    def score(self, *args, status=0):
        p = subprocess.run([sys.executable, SCRIPT, *args, "--", CLI],
                           text=True, capture_output=True)
        self.assertEqual(p.returncode, status, p.stderr + p.stdout)
        return p

    def test_quarkstar_corpus(self):
        revision = "24ec4592aa572a7c7b86fd706728e9dd7486f4a3"
        if not (HERE.parents[1] / ".git").exists() or subprocess.run(
                ["git", "cat-file", "-e", revision], cwd=HERE).returncode:
            self.skipTest("pinned QuarkStar revision unavailable")
        out = self.file.parent / "samples"
        subprocess.run([sys.executable, HERE / "fetch_perplexity.py", out],
                       cwd=self.file.parent, check=True)
        expected = {
            "q36-engine.txt": "e16b36452fe50f790fe2ee2314b841cbf51e99d88902962ddc4f67804d0d5cde",
            "q36-agent.txt": "3e8f3ca64d5cae4e0a0560d7b6b847582555fc734eecaae92daf530400a65210",
            "q36-long.txt": "32fea7df30c6aade8778447a61642e83f0d4fd8ee1a17fd954cce6a26f0400ea",
        }
        self.assertEqual({p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in out.iterdir()}, expected)

        bad = subprocess.run([sys.executable, HERE / "fetch_perplexity.py", out,
                              "--redis", self.file], capture_output=True, text=True)
        self.assertNotEqual(bad.returncode, 0)
        self.assertIn("unexpected Redis excerpt", bad.stderr)
        self.assertFalse((out / "redis.txt").exists())

    def test_redis_corpus(self):
        source = HERE / "local/perplexity/t_zset.c"
        if not source.exists():
            self.skipTest("local Redis benchmark unavailable")
        out = self.file.parent / "samples"
        subprocess.run([sys.executable, HERE / "fetch_perplexity.py", out,
                        "--redis", source], check=True)
        self.assertEqual(hashlib.sha256((out / "redis.txt").read_bytes()).hexdigest(),
                         "148e2bf855b7eb2505c701b95ed4c7f5469e9040f102a3d2f20484dca359bcec")

    def test_cli_guards(self):
        self.assertIn("--perplexity-all", self.cli("--help").stdout)
        self.cli("--perplexity-all", status=2)
        for args in (["-p", "chat"], ["--ctx", "32"], ["-n", "0"], ["--inspect"]):
            self.cli("--perplexity-file", self.file, *args, status=2)
        self.file.write_bytes(b"a" * 32)
        self.cli("--perplexity-file", self.file, status=1)

    def test_windows_and_limits(self):
        args = ["--perplexity-file", self.file, "--ctx", "34"]
        single = self.cli(*args)
        self.assertIn("scoring 2 of 5", single.stderr)
        self.assertEqual(len(single.stdout.split()), 5)
        self.assertIn("scored=2 nll=1.046875000", single.stdout)
        for ctx, count, windows in [(34, 5, 3), (33, 5, 5), (37, 5, 1), (34, 4, 2), (34, 3, 2)]:
            limit = [] if count == 5 else ["-n", str(count)]
            p = self.cli(*limit, "--perplexity-all", "--perplexity-file", self.file,
                         "--ctx", str(ctx))
            row = dict(item.split("=") for item in p.stdout.split())
            nll = sum(range(33, 33 + count)) / 64
            self.assertEqual(int(row["windows"]), windows)
            self.assertEqual(int(row["scored"]), count)
            self.assertEqual(float(row["nll"]), nll)
            self.assertAlmostEqual(float(row["ppl"]), math.exp(nll / count), places=8)

    def test_default_does_not_stop_at_generation_budget(self):
        self.file.write_bytes(b"a" * 50033)
        p = self.cli("--perplexity-all", "--perplexity-file", self.file)
        self.assertIn("scored=50001 ", p.stdout)

    def test_no_partial_success(self):
        self.score("-n", "6", self.file, status=1)
        self.file.write_bytes(self.file.read_bytes() + b"\xff")
        p = self.cli("--perplexity-file", self.file, "--perplexity-all", "--ctx", "34", status=1)
        self.assertEqual(p.stdout, "")
        self.assertIn("failed to score token 37", p.stderr)
        self.file.write_bytes(b"a" * 40 + b"\0ignored")
        p = self.cli("--perplexity-file", self.file, "--perplexity-all", status=1)
        self.assertIn("embedded NUL", p.stderr)

    def test_weighted_gate(self):
        other = self.file.with_name("other")
        other.write_bytes(b"a" * 32 + b"@")
        p = self.score("--save", self.base, self.file, other)
        self.assertIn("total scored=6 nll=3.734375000 avg_nll=0.622395833", p.stdout)
        self.score("--baseline", self.base, "--max-delta", "0", self.file, other)
        data = json.loads(self.base.read_text())
        row = data["scores"][1]
        row.update(nll=0.94, avg_nll=0.94, ppl=math.exp(0.94))
        self.base.write_text(json.dumps(data))
        p = self.score("--baseline", self.base, "--max-delta", "0.001", self.file, other, status=1)
        self.assertIn("delta_avg_nll=+0.010000000 ppl_change=+1.005017%", p.stdout)
        self.score("--baseline", self.base, "--max-delta", "0.01", self.file, other)

    def test_incompatible_baselines(self):
        self.score("--save", self.base, self.file)
        original = self.base.read_text()
        for key, value in [("sha256", "0" * 64), ("token_hash", "0" * 16),
                           ("ctx", 512), ("scored", 4), ("nll", math.nan)]:
            data = json.loads(original)
            data["scores"][0][key] = value
            self.base.write_text(json.dumps(data))
            self.score("--baseline", self.base, self.file, status=1)
        self.base.write_text(original)
        self.score("--baseline", self.base, self.file, self.file, status=1)
