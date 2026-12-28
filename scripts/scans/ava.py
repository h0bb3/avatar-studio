"""Reads single photos and cameras out of Meta's Ava-256 (CC BY-NC 4.0) with range requests.

Ava-256 stores one zip per person and camera; only the wanted frame is fetched.
"""
import concurrent.futures as cf
import csv
import io
import json
import struct
import time
import urllib.request
import zipfile
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / 'tmp' / 'ava'
BASE = 'https://fb-baas-f32eacb9-8abb-11eb-b2b8-4857dd089e15.s3.amazonaws.com/ava-256'
GNM = 'https://huggingface.co/datasets/myned-ai/Ava256-FLAME-GNM/resolve/main'


def get(url, rng=None, tries=4):
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={'Range': f'bytes={rng}'} if rng else {})
            with urllib.request.urlopen(req, timeout=20) as r:
                return r.read(), r.headers
        except Exception as e:
            if getattr(e, 'code', None) in (403, 404) or k == tries - 1:
                raise
            time.sleep(0.5 * (k + 1))


def cached(url, path):
    path = CACHE / path
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        data = get(url)[0]
        tmp = path.with_name(path.name + f'.part')
        tmp.write_bytes(data)
        tmp.rename(path)
    return path


def frames(subject, size='16TB'):
    p = cached(f'{BASE}/{size}/{subject}/decoder/frame_list.csv', f'{subject}/frames-{size}.csv')
    with open(p) as f:
        return [(r['seg_id'], int(r['frame_id'])) for r in csv.DictReader(f) if r['frame_id'].isdigit()]


def cameras(subject, size='16TB'):
    p = cached(f'{BASE}/{size}/{subject}/decoder/camera_calibration.json', f'{subject}/cameras-{size}.json')
    return {c['cameraId']: c for c in json.loads(p.read_text())['KRT']}


def photo(subject, camera, frame, size='16TB', kind='image'):
    """The photo (or its segmentation_parts) as a local path, or None when this camera missed the frame."""
    out = CACHE / subject / f'{frame}-{size}' / f"{camera}.{'avif' if kind == 'image' else 'png'}"
    if out.exists():
        return out
    url = f'{BASE}/{size}/{subject}/decoder/{kind}/cam{camera}.zip'
    try:
        tail, headers = get(url, '-400000')
    except Exception as e:
        if getattr(e, 'code', None) in (403, 404):
            return None
        raise
    total = int(headers['Content-Range'].split('/')[1])
    # zipfile accepts a file that starts later than its offsets say; keep the shift
    z = zipfile.ZipFile(io.BytesIO(tail))
    want = [i for i in z.infolist() if Path(i.filename).stem.lstrip('0') == str(frame)]
    if not want:
        return None
    info = want[0]
    offset = info.header_offset + (total - len(tail))
    blob = get(url, f'{offset}-{offset + 30 + len(info.filename) + 200 + info.compress_size}')[0]
    n, e = struct.unpack('<HH', blob[26:30])
    data = blob[30 + n + e:30 + n + e + info.compress_size]
    if info.compress_type == zipfile.ZIP_DEFLATED:
        data = zlib.decompress(data, -15)
    if zlib.crc32(data) != info.CRC:
        raise ValueError(f'checksum mismatch: {subject} {camera} {frame}')
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(data)
    return out


def photos(subject, frame, size='16TB', cams=None, workers=16, kind='image'):
    cams = cams or list(cameras(subject, size))
    with cf.ThreadPoolExecutor(workers) as ex:
        res = dict(zip(cams, ex.map(lambda c: photo(subject, c, frame, size, kind), cams)))
    return {c: p for c, p in res.items() if p}


def mesh(subject):
    return cached(f'{GNM}/gnm/{subject}.npz', f'{subject}/gnm.npz')
