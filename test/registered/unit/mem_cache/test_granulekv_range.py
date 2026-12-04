"""Reviewed deployment boundary: keep the header and unknown SSD bytes protected."""
import json

import pytest

from sglang.srt.mem_cache.storage.granulekv.config import load_config


def write_config(tmp_path, monkeypatch, offset, length, **overrides):
    cfg = dict(bdf='0000:49:00.0', serial='PHAO235601Q31P9EGN',
               ssd_offset=offset, ssd_bytes=length)
    cfg.update(overrides)
    path = tmp_path / 'range.json'
    path.write_text(json.dumps(cfg))
    monkeypatch.setenv('SGLANG_GRANULEKV_CONFIG', str(path))
    return cfg


@pytest.mark.parametrize('offset,length', [
    (4096, 42*1024**3), (4096, 2*1024**3),
    (4096+8*1024**3, 34*1024**3), (42*1024**3, 4096),
])
def test_reviewed_whole_range_and_old_subranges(tmp_path, monkeypatch, offset, length):
    expected = write_config(tmp_path, monkeypatch, offset, length)
    assert load_config() == expected


@pytest.mark.parametrize('offset,length', [
    (0, 4096), (4096, 42*1024**3+4096), (4096+42*1024**3, 4096),
    (4096, 1920383410176), (-4096, 4096), (4097, 4096),
    (4096, 4097), (4096, 0), (4096, True), (True, 4096),
])
def test_reject_header_unknown_region_and_invalid_geometry(tmp_path, monkeypatch, offset, length):
    write_config(tmp_path, monkeypatch, offset, length)
    with pytest.raises(ValueError):
        load_config()


@pytest.mark.parametrize('identity', [dict(bdf='0000:c9:00.0'),
    dict(bdf='0000:cb:00.0'), dict(bdf='0000:cc:00.0'), dict(serial='different-ssd')])
def test_reject_other_device_even_with_valid_range(tmp_path, monkeypatch, identity):
    write_config(tmp_path, monkeypatch, 4096, 42*1024**3, **identity)
    with pytest.raises(ValueError):
        load_config()
