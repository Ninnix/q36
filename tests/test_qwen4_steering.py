"""Check Qwen4 steering across the CLI's prefill, fade and MTP paths."""

import array
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile


def main():
    root = Path(__file__).resolve().parents[1]
    model = Path(sys.argv[1]).resolve()
    for quant in ("iq2", "q4"):
        bank = root / f"dir-steering/qwen4-35b-{quant}-factual.f32"
        factual = array.array("f", bank.read_bytes())
        assert len(factual) == 40 * 2048
        for i in range(40):
            norm = sum(x*x for x in factual[i*2048:(i+1)*2048])
            assert abs(norm - (1 if i == 24 else 0)) < 1e-6
    opening = "1, 2,"
    prompt = "Count from one to twenty in order, separated by commas."
    with tempfile.TemporaryDirectory(prefix="q36-qwen4-steer-") as td:
        tmp = Path(td)
        bank = tmp / "bank.f32"
        values = array.array("f", [0.0]) * (40 * 2048)
        for layer in (0, 3, 39):
            values[layer * 2048] = 1
        bank.write_bytes(values.tobytes())
        base = [str(root / "q36"), "-m", str(model), "--vulkan", "--ctx", "256",
                "--nothink", "--temp", "0", "-n", "16", "--inject", opening,
                "--prefill-chunk", "8", "--dir-steering-file", str(bank),
                "--dir-steering-attn", "1", "--dir-steering-fade", "2"]

        def run(name, extra, commands=None):
            env = dict(os.environ, Q36_GRAPH_DUMP_PREFIX=str(tmp / name),
                       Q36_GRAPH_DUMP_NAME="attn_out,ffn_out", Q36_GRAPH_DUMP_LAYER="all",
                       Q36_GRAPH_DUMP_POS="last" if commands else "all", Q36_MTP_STATS="1")
            result = subprocess.run(base + extra, input=commands, capture_output=True,
                                    text=True, cwd=root, env=env, timeout=180)
            assert result.returncode == 0, result.stderr
            return result

        def row(name, stream, layer, pos):
            data = array.array("f")
            data.frombytes((tmp / f"{name}_{stream}-{layer}_pos{pos}.bin").read_bytes())
            assert len(data) == 2048 and all(map(math.isfinite, data))
            return data

        plain = run("plain", ["--dir-steering-ffn", "0", "-p", prompt])
        faded = run("faded", ["--dir-steering-ffn", "1", "-p", prompt])
        assert plain.stdout == faded.stdout and faded.stdout.startswith(opening + " 3"), faded.stdout
        count = int(re.search(r"processing (\d+) input tokens", faded.stderr)[1])
        for pos in range(count + 3):
            for layer in (0, 3, 39):
                assert row("faded", "attn_out", layer, pos)[0] == 0
            # At layer zero earlier FFN edits cannot affect the next token.
            x = row("plain", "ffn_out", 0, pos)
            y = row("faded", "ffn_out", 0, pos)
            assert x[1:] == y[1:]
            factor = min(1, max(0, (pos - count + 1) / 2))
            assert abs(y[0] - x[0] * factor) < 1e-5, (pos, x[0], y[0])
        assert abs(row("plain", "ffn_out", 0, count - 1)[0]) > 1e-6

        chat = run("chat", ["--mtp", "--dir-steering-ffn", "0"],
                   f"/steer 1\n{prompt}\n/steer\n/clear\n{prompt}\n/steer\n/exit\n")
        assert chat.stdout.count(faded.stdout.strip()) == 2, chat.stdout
        assert chat.stdout.count("Steering FFN: 1.") == 3, chat.stdout
        assert re.search(r"MTP stats calls=[1-9]", chat.stderr), chat.stderr
        for layer in range(40):
            for stream in ("attn_out", "ffn_out"):
                assert row("chat", stream, layer, 0) == row("faded", stream, layer, count - 1)
    print("Qwen4 steering, injection, fade, live scale and MTP passed")


if __name__ == "__main__":
    main()
