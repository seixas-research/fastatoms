#!/usr/bin/env python3
"""Fix macOS arm64 Mach-O LINKEDIT alignment for Rust-built Python extensions.

Apple ld-27200 combined with rustc 1.95 on arm64 can emit LC_SYMTAB.stroff at
a 4-byte (non-8-byte) offset, which Python 3.14's dyld rejects with
'mis-aligned LINKEDIT string pool'. This script pads stroff to 8-byte alignment,
pads the end of the string table so LC_CODE_SIGNATURE lands on a 16-byte
boundary, updates __LINKEDIT sizes, and re-signs ad-hoc with codesign.
"""

from __future__ import annotations

import glob
import struct
import subprocess
import sys


def fix_macho(path: str) -> bool:
    subprocess.run(["codesign", "--remove-signature", path], check=False, stderr=subprocess.DEVNULL)
    data = bytearray(open(path, "rb").read())
    magic, _, _, _, ncmds, _, _, _ = struct.unpack_from("<8I", data, 0)
    if magic != 0xFEEDFACF:
        return False

    off = 32
    symtab_off = linkedit_off = None
    for _ in range(ncmds):
        cmd, cmdsize = struct.unpack_from("<2I", data, off)
        if cmd == 0x2:
            symtab_off = off
        elif cmd == 0x19 and data[off + 8 : off + 24].rstrip(b"\x00") == b"__LINKEDIT":
            linkedit_off = off
        off += cmdsize

    if symtab_off is None or linkedit_off is None:
        return False

    changed = False
    symoff, nsyms, stroff, strsize = struct.unpack_from("<4I", data, symtab_off + 8)
    pad = (8 - (stroff % 8)) % 8
    if pad:
        data[stroff:stroff] = b"\x00" * pad
        stroff += pad
        struct.pack_into("<I", data, symtab_off + 16, stroff)
        changed = True

    end = stroff + strsize
    end_pad = (16 - (end % 16)) % 16
    if end_pad:
        data[end:end] = b"\x00" * end_pad
        strsize += end_pad
        struct.pack_into("<I", data, symtab_off + 20, strsize)
        changed = True

    if changed:
        _, vmsize, fileoff, _ = struct.unpack_from("<4Q", data, linkedit_off + 24)
        new_fs = len(data) - fileoff
        new_vs = max(vmsize, ((new_fs + 0x3FFF) // 0x4000) * 0x4000)
        struct.pack_into("<Q", data, linkedit_off + 32, new_vs)
        struct.pack_into("<Q", data, linkedit_off + 48, new_fs)
        with open(path, "wb") as fh:
            fh.write(data)

    subprocess.run(["codesign", "-f", "-s", "-", path], check=True)
    return changed


def main(argv: list[str]) -> int:
    targets = argv[1:] or glob.glob("python/fastatoms/_core*.so")
    if not targets:
        print("No _core*.so targets found.", file=sys.stderr)
        return 1
    for target in targets:
        if target.endswith("darwin.so"):
            patched = fix_macho(target)
            print(f"{'aligned + signed' if patched else 'already aligned + signed'}: {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
