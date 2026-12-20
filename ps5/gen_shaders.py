#!/usr/bin/env python3
"""Include just the shader variants selected by the engine Makefile."""
from pathlib import Path
import sys

with Path(sys.argv[1]).open('w') as out:
    for name in sys.argv[2:]:
        data = Path(name).read_bytes()
        if len(data) < 20 or len(data) % 4 or data[:4] != b'\x03\x02\x23\x07':
            sys.exit(f'invalid SPIR-V: {name}')
        out.write(f'{{"{name}", {len(data)},\n')
        for i in range(0, len(data), 64):
            out.write('"\\x' + data[i:i+64].hex(' ').replace(' ', '\\x') + '"\n')
        out.write('},\n')
