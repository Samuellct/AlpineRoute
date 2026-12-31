# ecriture d'une archive PMTiles v3 : un fichier, un index, des tuiles lues par morceaux
# format : https://github.com/protomaps/PMTiles/blob/main/spec/v3/spec.md

import gzip
import json
import os
import struct

HEADER = 127
ROOT_MAX = 16384 - HEADER      # le premier appel du lecteur doit suffire
WEBP = 4


def tile_id(z, x, y):
    """Rang de la tuile le long de la courbe de Hilbert, tous les zooms a la suite."""
    out = (4 ** z - 1) // 3
    n = 1 << z
    s = n >> 1
    while s:
        rx, ry = int(x & s > 0), int(y & s > 0)
        out += s * s * ((3 * rx) ^ ry)
        if ry == 0:
            if rx:
                x, y = n - 1 - x, n - 1 - y
            x, y = y, x
        s >>= 1
    return out


def _varint(n, out):
    while n > 127:
        out.append(n & 127 | 128)
        n >>= 7
    out.append(n)


def _directory(entries):
    """entries : (id, position, longueur, repetitions). repetitions = 0 : renvoi vers une page de l'index."""
    out, last = bytearray(), 0
    _varint(len(entries), out)
    for e in entries:
        _varint(e[0] - last, out)
        last = e[0]
    for k in (3, 2):
        for e in entries:
            _varint(e[k], out)
    for i, e in enumerate(entries):
        follows = i and e[1] == entries[i - 1][1] + entries[i - 1][2]
        _varint(0 if follows else e[1] + 1, out)
    return gzip.compress(bytes(out), mtime=0)


def _index(entries):
    root = _directory(entries)
    if len(root) <= ROOT_MAX:
        return root, b""
    size = 4096
    while True:
        leaves, pages = b"", []
        for i in range(0, len(entries), size):
            page = _directory(entries[i:i + size])
            pages.append((entries[i][0], len(leaves), len(page), 0))
            leaves += page
        root = _directory(pages)
        if len(root) <= ROOT_MAX:
            return root, leaves
        size *= 2


def write(path, tiles, bounds, center, meta, tile_type=WEBP):
    """tiles : {(z, x, y): octets}. bounds : ouest, sud, est, nord. center : lon, lat, zoom."""
    order = sorted((tile_id(*k), k) for k in tiles)
    entries, at, seen = [], 0, {}
    for i, k in order:
        data = tiles[k]
        if data not in seen:        # meme image : rangee une fois
            seen[data] = at
            at += len(data)
        entries.append((i, seen[data], len(data), 1))
    root, leaves = _index(entries)
    info = gzip.compress(json.dumps(meta, ensure_ascii=False).encode(), mtime=0)
    offs = [HEADER, HEADER + len(root), HEADER + len(root) + len(info), HEADER + len(root) + len(info) + len(leaves)]
    zooms = [k[0] for k in tiles]
    e7 = [round(v * 1e7) for v in (*bounds, center[0], center[1])]
    head = b"PMTiles" + struct.pack(
        "<B11QBBBBBB4iB2i", 3, offs[0], len(root), offs[1], len(info), offs[2], len(leaves), offs[3], at,
        len(entries), len(entries), len(seen), 1, 2, 1, tile_type, min(zooms), max(zooms), *e7[:4], center[2], *e7[4:])
    assert len(head) == HEADER
    with open(path + ".tmp", "wb") as f:
        f.write(head + root + info + leaves)
        written = set()
        for _, k in order:
            if tiles[k] not in written:
                written.add(tiles[k])
                f.write(tiles[k])
    os.replace(path + ".tmp", path)
