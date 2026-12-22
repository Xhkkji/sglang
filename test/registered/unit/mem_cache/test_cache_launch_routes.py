"""Route selection must not silently relabel a baseline or touch hardware."""

import importlib.util
import json
from pathlib import Path
from unittest.mock import Mock

import pytest


@pytest.fixture
def launcher():
    path = Path(__file__).resolve().parents[4] / "scripts/run_cache_backend.py"
    spec = importlib.util.spec_from_file_location("cache_launch_routes_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_native_alias_preserves_command_and_dense_is_explicit_default(launcher):
    assert launcher.build_command("native") == launcher.build_command(
        "sglang", "native"
    )
    assert launcher.build_command("granulekv") == launcher.build_command(
        "granulekv", "dense"
    )
    assert launcher.resolve_route("granulekv", "mix")["scheduler"] == "sglang"


@pytest.mark.parametrize(
    "mode,policy",
    [
        ("sglang", "dense"),
        ("sglang", "mix"),
        ("sglang", "mixsparse_strata"),
        ("granulekv", "strata"),
        ("granulekv", "native"),
    ],
)
def test_cross_backend_policy_is_rejected(launcher, mode, policy):
    with pytest.raises(SystemExit):
        launcher.parse_args([mode, "--policy", policy])


@pytest.mark.parametrize(
    "mode,policy", [("sglang", "strata"), ("granulekv", "mixsparse_strata")]
)
def test_incomplete_strata_never_runs_baseline_or_touches_devices(
    launcher, monkeypatch, mode, policy
):
    monkeypatch.setattr(launcher.sys, "argv", ["launcher", mode, "--policy", policy])
    forbidden = Mock(
        side_effect=AssertionError("hardware/dependency touched before readiness gate")
    )
    monkeypatch.setattr(launcher.subprocess, "check_output", forbidden)
    monkeypatch.setattr(launcher.runpy, "run_path", forbidden)
    with pytest.raises(SystemExit, match="not implemented"):
        launcher.main()
    forbidden.assert_not_called()


@pytest.mark.parametrize(
    "mode,policy",
    [
        ("sglang", "native"),
        ("sglang", "strata"),
        ("granulekv", "dense"),
        ("granulekv", "mixsparse_strata"),
    ],
)
def test_dry_run_reports_route_without_imports_or_hardware(
    launcher, monkeypatch, capsys, mode, policy
):
    monkeypatch.setattr(
        launcher.sys, "argv", ["launcher", mode, "--policy", policy, "--dry-run"]
    )
    forbidden = Mock(side_effect=AssertionError("dry run touched hardware"))
    monkeypatch.setattr(launcher.subprocess, "check_output", forbidden)
    monkeypatch.setattr(launcher.runpy, "run_path", forbidden)
    launcher.main()
    report = json.loads(capsys.readouterr().out)
    assert report["route"]["mode"] == mode and report["route"]["policy"] == policy
    assert bool(report["command"]) == report["route"]["ready"]
    if not report["route"]["ready"]:
        assert report["route"]["missing"]
    forbidden.assert_not_called()


def test_baseline_environment_drops_old_policy_and_diagnostic_flags(launcher):
    original = dict(
        SGLANG_GRANULEKV_POLICY="mix",
        GRANULEKV_STRATA_SHADOW="/tmp/old",
        GRANULEKV_PRESSURE_GATE="1",
        GRANULEKV_SHARED_ORACLE="1",
        KEEP_ME="value",
    )
    native = launcher.route_environment(
        original, launcher.resolve_route("sglang", "native")
    )
    assert native == {"KEEP_ME": "value"}
    dense = launcher.route_environment(
        original, launcher.resolve_route("granulekv", "dense")
    )
    assert dense == {"KEEP_ME": "value", "SGLANG_GRANULEKV_POLICY": "dense"}
    assert original["SGLANG_GRANULEKV_POLICY"] == "mix"


def test_uuid_is_a_resource_parameter_not_a_new_strategy_switch(launcher):
    args = launcher.parse_args(["sglang", "--policy", "native", "--gpu", "GPU-test"])
    assert args.gpu == "GPU-test"
    with pytest.raises(SystemExit):
        launcher.parse_args(["--gpu", "0,1"])


@pytest.mark.parametrize(
    "tp,task,script",
    [
        (1, "compare", "bench_granulekv_mix.py"),
        (1, "loogle", "bench_granulekv_mix.py"),
        (2, "compare", "run_multigpu_model_gate.py"),
        (2, "loogle", "loogle_run.py"),
    ],
)
def test_replay_dispatch(launcher, tp, task, script, monkeypatch, capsys):
    monkeypatch.setattr(
        launcher.sys,
        "argv",
        [
            "launcher",
            "granulekv",
            "--policy",
            "mix",
            "--tp",
            str(tp),
            "--task",
            task,
            "--dry-run",
        ],
    )
    forbidden = Mock(side_effect=AssertionError("dry run must not access hardware"))
    monkeypatch.setattr(launcher.subprocess, "run", forbidden)
    monkeypatch.setattr(launcher.os, "execve", forbidden)
    launcher.main()
    report = json.loads(capsys.readouterr().out)
    assert Path(report["command"][1]).name == script
    assert report["tp"] == len(report["gpu"].split(",")) == tp
    assert report["dtype"] == ("float16" if tp == 1 else "bfloat16")
    assert not any("build" in word for word in report["command"])
    if task == "loogle":
        assert ("loogle-serve" if tp == 1 else "serve") in report["command"]
    forbidden.assert_not_called()


@pytest.mark.parametrize(
    "argv",
    [
        "sglang --tp 2",
        "sglang --task compare",
        "granulekv --task loogle",
        "granulekv --policy mix --tp 2",
        "granulekv --policy mix --dense-streaming",
        "granulekv --io-mode 32",
        "granulekv --task compare --tokens 131072",
        "granulekv --policy mix --tp 2 --task loogle --io-mode auto",
        "granulekv --policy mix --tp 2 --task compare --tokens 32768",
    ],
)
def test_reject_unavailable_profiles(launcher, argv):
    with pytest.raises(SystemExit):
        launcher.parse_args(argv.split())


def test_compare_streaming_and_no_diagnostic_leak(launcher):
    args = launcher.parse_args(
        "granulekv --task compare --dense-streaming --tokens 131072".split()
    )
    route = launcher.resolve_route(args.mode, args.policy)
    report = launcher.describe(args, route)
    assert "dense-streaming" in report["command"]
    assert report["gpu_token_slots"] > 131072
    env = launcher.route_environment(
        dict(
            GKV_TP1_BANK_BUILD="bad",
            GRANULEKV_TP_IO_TRACE="1",
            SGLANG_GRANULEKV_PREFIX_BUILD="bad",
            SGLANG_GRANULEKV_CONFIG="/etc/test",
        ),
        route,
    )
    assert env == dict(
        SGLANG_GRANULEKV_CONFIG="/etc/test", SGLANG_GRANULEKV_POLICY="dense"
    )


def test_checked_out_pairs(launcher):
    d = launcher.DEPLOY
    for pair in (
        (d["DEV"], d["DEV"]),
        (d["MULTI"], d["MULTI"]),
        (d["CONFIDENCE"], d["CONFIDENCE"]),
        (d["COLLAB"], "main"),
        ("main", "main"),
        (d["DEV"], "main"),
    ):
        d["check_pair"](*pair)
    for pair in (("", ""), ("main", d["DEV"]), (d["DEV"], d["MULTI"])):
        with pytest.raises(RuntimeError):
            d["check_pair"](*pair)


def test_dry_run_requires_no_storage_for_native(launcher):
    args = launcher.parse_args(["sglang"])
    report = launcher.describe(args, launcher.resolve_route(args.mode, args.policy))
    assert all("GranuleKV" not in p and "local-prefixes" not in p for p in report["missing_paths"])


def test_no_implicit_build_from_missing_or_partial_metadata(launcher, tmp_path, monkeypatch):
    deployment = launcher.DEPLOY
    path = tmp_path / "index.json"
    monkeypatch.setitem(deployment["check_ready"].__globals__, "required_metadata", lambda tp: [path])
    for value in (None, "BUILDING", "damaged"):
        if value:
            path.write_text(json.dumps({"state": value}))
        with pytest.raises(RuntimeError, match="No READY"):
            deployment["check_ready"](1)
    path.write_text(json.dumps({"state": "READY"}))
    deployment["check_ready"](2)

def test_confidence_pairs_are_explicit(launcher):
    d = launcher.DEPLOY
    pairs = {
        (d["DEV"], d["DEV"]),
        (d["CONFIDENCE"], d["CONFIDENCE"]),
        ("xhk/sglang-main", "main"),
    }
    for engine in ("", "main", d["MULTI"], d["DEV"], d["CONFIDENCE"], d["COLLAB"]):
        for storage in ("", "main", d["MULTI"], d["DEV"], d["CONFIDENCE"], d["COLLAB"]):
            if (engine, storage) in pairs:
                d["check_pair"](engine, storage, confidence=True)
            else:
                with pytest.raises(RuntimeError, match="Unreviewed"):
                    d["check_pair"](engine, storage, confidence=True)
    with pytest.raises(ValueError):
        launcher.resolve_route("granulekv", "confidence")
