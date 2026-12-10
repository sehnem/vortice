# SPDX-License-Identifier: AGPL-3.0-or-later
"""Cumulative block reuse equals a fresh run, including storage and final QC."""

import shutil
from datetime import datetime
from pathlib import Path

import polars as pl
from polars.testing import assert_frame_equal

import vortice
from vortice.engine.executor import _source
from vortice.engine.reuse import BlockCache

DATA = Path(__file__).parent / "data/ci_cs120"
WINDOW = vortice.Periods(datetime(2025, 1, 15, 12), datetime(2025, 1, 15, 13, 30))


def project(tmp_path):
    root = tmp_path / "project"
    shutil.copytree(DATA, root)
    st = vortice.station.load(root / "station.toml")
    stream = st.station.streams[0]
    df = pl.read_parquet(next((root / "hf").glob("*.parquet")))
    paths = []
    for i, (start, end) in enumerate([(11, 12), (12, 13), (13, 14)]):
        file = root / f"batch-{i}.parquet"
        df.filter(
            (pl.col("TIMESTAMP") > datetime(2025, 1, 15, start))
            & (pl.col("TIMESTAMP") <= datetime(2025, 1, 15, end))
        ).write_parquet(file)
        paths.append(str(file))
    return root, st, stream, paths


def execute(root, cache, out):
    seen = []
    vortice.run(
        vortice.load(root / "processing.toml"),
        periods=WINDOW,
        block=1,
        reuse=cache,
        output=out,
        on_event=seen.append,
    )
    return sum(e.periods for e in seen if isinstance(e, vortice.BlockReused))


def equal_fresh(root, updated, tmp_path):
    fresh = tmp_path / (updated.name + "-fresh")
    vortice.run(vortice.load(root / "processing.toml"), periods=WINDOW, block=1, output=fresh)
    tables = sorted(p.name for p in fresh.glob("*.parquet"))
    assert tables == sorted(p.name for p in updated.glob("*.parquet"))
    for name in tables:
        assert_frame_equal(
            pl.read_parquet(updated / name), pl.read_parquet(fresh / name), check_exact=True
        )


def test_append_change_remove_and_settings_rebuild(tmp_path):
    root, st, stream, paths = project(tmp_path)

    def sources(files):
        st.update(
            st.station.model_copy(
                update={
                    "streams": [
                        stream.model_copy(update={"files": files, "paths": [], "pattern": None})
                    ]
                }
            )
        ).write(root / "station.toml")

    cache = tmp_path / "cache"
    sources(paths[:2])
    assert execute(root, cache, tmp_path / "initial") == 0
    sources(paths)
    out = tmp_path / "append"
    assert execute(root, cache, out) == 2  # two old periods remain unchanged
    equal_fresh(root, out, tmp_path)
    assert execute(root, cache, tmp_path / "unchanged") == 4
    Path(paths[1]).touch()
    out = tmp_path / "changed"
    assert execute(root, cache, out) == 1
    equal_fresh(root, out, tmp_path)
    sources([paths[0], paths[2]])
    out = tmp_path / "removed"
    execute(root, cache, out)
    equal_fresh(root, out, tmp_path)
    proc = vortice.processing.load(root / "processing.toml")
    pp = proc.processing.processing.model_copy(update={"max_missing_pct": 11})
    proc.update(proc.processing.model_copy(update={"processing": pp})).write(
        root / "processing.toml"
    )
    out = tmp_path / "settings"
    assert execute(root, cache, out) == 0
    equal_fresh(root, out, tmp_path)


def test_order_auxiliary_and_global_dependencies(tmp_path):
    root, st, stream, paths = project(tmp_path)

    def config(files):
        st.update(
            st.station.model_copy(
                update={
                    "streams": [
                        stream.model_copy(update={"files": files, "paths": [], "pattern": None})
                    ]
                }
            )
        ).write(root / "station.toml")
        return vortice.load(root / "processing.toml")

    cfg = config(paths)
    from vortice.io.stream import discover

    src = _source(cfg, None, discover(cfg.station.streams[0], cfg.resolve))
    cache = BlockCache(tmp_path / "cache", cfg, src, global_ec=False)
    key = cache.key(list(WINDOW.keys or [datetime(2025, 1, 15, 12)]))
    Path(paths[2]).touch()
    newer = BlockCache(tmp_path / "cache", cfg, src, global_ec=False)
    assert key == newer.key([datetime(2025, 1, 15, 12)])
    all_before = BlockCache(tmp_path / "cache", cfg, src, global_ec=True).fingerprint
    Path(paths[2]).touch()
    assert all_before != BlockCache(tmp_path / "cache", cfg, src, global_ec=True).fingerprint
    duplicate = root / "duplicate.parquet"
    shutil.copyfile(paths[1], duplicate)
    cfg = config([paths[0], paths[1], str(duplicate), paths[2]])
    src = _source(cfg, None, discover(cfg.station.streams[0], cfg.resolve))
    a = BlockCache(tmp_path / "cache", cfg, src, global_ec=False).key([datetime(2025, 1, 15, 12)])
    cfg = config([paths[0], str(duplicate), paths[1], paths[2]])
    src = _source(cfg, None, discover(cfg.station.streams[0], cfg.resolve))
    assert a != BlockCache(tmp_path / "cache", cfg, src, global_ec=False).key(
        [datetime(2025, 1, 15, 12)]
    )


def test_preflight_counts_only_the_saved_processing_window():
    from dataclasses import replace

    cfg = vortice.load(DATA / "processing.toml")
    for start, end, expected in [
        (datetime(2025, 1, 15, 12), datetime(2025, 1, 15, 12, 30), 2),
        (datetime(2030, 1, 1), datetime(2030, 1, 2), 0),
    ]:
        periods = cfg.processing.periods.model_copy(update={"start": start, "end": end})
        selected = replace(cfg, processing=cfg.processing.model_copy(update={"periods": periods}))
        assert vortice.check(selected).periods == {"ec": expected}
