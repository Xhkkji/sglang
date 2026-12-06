"""The reproducibility boundary: matching budgets and isolated policy selection."""

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[4]
spec = importlib.util.spec_from_file_location(
    "run_strata_experiment", ROOT / "benchmark/hicache/strata/run_experiment.py"
)
recipe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(recipe)


def args(route="native", ablation="none"):
    return recipe.parser().parse_args(
        [
            "--route",
            route,
            "--ablation",
            ablation,
            "--model",
            "/model",
            "--trace",
            "/trace.json",
            "--output",
            "/new-output",
            "--gpu",
            "GPU-test",
            "--rate",
            "0.5",
        ]
    )


def test_native_and_strata_share_hardware_and_workload_budgets():
    native, nc = recipe.commands(args(), 1)
    strata, sc = recipe.commands(args("strata"), 1)
    for option in (
        "--dtype",
        "--context-length",
        "--max-total-tokens",
        "--max-running-requests",
        "--chunked-prefill-size",
        "--attention-backend",
        "--mem-fraction-static",
        "--tp-size",
    ):
        assert native[native.index(option) + 1] == strata[strata.index(option) + 1]
    assert nc == sc
    assert nc[nc.index("--mooncake-slowdown-factor") + 1] == "2.0"
    assert "--enable-hierarchical-cache" not in native
    assert native[native.index("--schedule-policy") + 1] == "fcfs"
    assert "--enable-strata-bubble-filling" in strata
    assert strata[strata.index("--strata-delay-hit-threshold") + 1] == "100"
    assert "--hicache-storage-backend" not in strata


@pytest.mark.parametrize("execution", ["eager", "decode-graph", "graphs", "overlap"])
def test_shared_execution_profile_never_silently_weakens_native(execution):
    configurations = []
    for route in ("native", "strata"):
        config = args(route)
        config.execution = execution
        server, _ = recipe.commands(config, 1)
        configurations.append(
            tuple(
                flag in server
                for flag in (
                    "--disable-decode-cuda-graph",
                    "--disable-prefill-cuda-graph",
                    "--disable-overlap-schedule",
                )
            )
        )
    assert configurations[0] == configurations[1]
    assert (
        configurations[0]
        == {
            "eager": (True, True, True),
            "decode-graph": (False, True, True),
            "graphs": (False, False, True),
            "overlap": (False, False, False),
        }[execution]
    )


def test_controls_select_expected_io_and_incremental_mechanisms():
    memcpy, _ = recipe.commands(args(ablation="memcpy-hicache"), 1)
    kernel, _ = recipe.commands(args(ablation="kernel-hicache"), 1)
    balanced, _ = recipe.commands(args("strata", "balanced-only"), 1)
    delay, _ = recipe.commands(args("strata", "no-bubble"), 1)
    assert memcpy[memcpy.index("--page-size") + 1] == "32"
    assert memcpy[memcpy.index("--hicache-io-backend") + 1] == "direct"
    assert kernel[kernel.index("--page-size") + 1] == "1"
    assert kernel[kernel.index("--hicache-io-backend") + 1] == "kernel"
    assert kernel[kernel.index("--schedule-policy") + 1] == "fcfs"
    assert "--strata-delay-hit-threshold" not in balanced
    assert "--strata-delay-hit-threshold" in delay
    assert "--enable-strata-bubble-filling" not in delay


def test_io_control_is_not_labeled_as_paper_native_and_alias_stays_compatible():
    current = args("strata", "io-only")
    legacy = args("native", "kernel-hicache")
    assert recipe.commands(current, 1) == recipe.commands(legacy, 1)
    definition = recipe.route_definition(current)
    assert definition == recipe.route_definition(legacy)
    assert definition["role"] == "io_ablation" and definition["id"] == "strata-io"
    assert not definition["delay_hit"] and not definition["bubble"]


def test_runtime_gate_rejects_kernel_io_disguised_as_memcpy_baseline():
    definition = recipe.route_definition(args("native", "memcpy-hicache"))
    info = dict(
        enable_hierarchical_cache=True,
        page_size=32,
        schedule_policy="fcfs",
        enable_strata_bubble_filling=False,
        strata_delay_hit_threshold=None,
        hicache_io_backend="direct",
        hicache_mem_layout="layer_first",
        hicache_write_policy="write_through",
    )
    info.update(
        disable_radix_cache=False,
        disable_overlap_schedule=False,
        disable_decode_cuda_graph=False,
        disable_prefill_cuda_graph=False,
        cuda_graph_config=dict(
            decode=dict(backend="full"), prefill=dict(backend="breakable")
        ),
        enable_mixed_chunk=False,
        speculative_algorithm=None,
        hicache_storage_backend=None,
        enable_lmcache=False,
        enable_hisparse=False,
        enable_two_batch_overlap=False,
        enable_single_batch_overlap=False,
        strata_load_compute_ratio=None,
    )
    recipe.validate_server_route(info, definition)
    for key, wrong in [
        ("disable_radix_cache", True),
        ("enable_hisparse", True),
        ("enable_mixed_chunk", True),
        ("strata_load_compute_ratio", 87),
        ("disable_overlap_schedule", True),
        ("disable_decode_cuda_graph", True),
        ("cuda_graph_config", {}),
    ]:
        original = info[key]
        info[key] = wrong
        with pytest.raises(RuntimeError, match="labeled route"):
            recipe.validate_server_route(info, definition)
        info[key] = original
    info["hicache_io_backend"] = "kernel"
    with pytest.raises(RuntimeError, match="labeled route"):
        recipe.validate_server_route(info, definition)
    info["hicache_io_backend"] = "direct"
    del info["strata_delay_hit_threshold"]
    with pytest.raises(RuntimeError, match="labeled route"):
        recipe.validate_server_route(info, definition)


def test_explicit_host_budget_keeps_upstream_integer_cli_contract():
    parsed = recipe.parser().parse_args(
        [
            "--route",
            "strata",
            "--model",
            "/model",
            "--trace",
            "/trace.json",
            "--output",
            "/new-output",
            "--gpu",
            "GPU-test",
            "--host-gb",
            "8",
        ]
    )
    server, _ = recipe.commands(parsed, 1)
    assert server[server.index("--hicache-size") + 1] == "8"


@pytest.mark.parametrize(
    "route,ablation", [("native", "no-bubble"), ("strata", "memcpy-hicache")]
)
def test_reject_mislabeled_routes(route, ablation):
    with pytest.raises(ValueError, match="does not belong"):
        recipe.commands(args(route, ablation), 1)


def test_failed_requests_remain_visible_in_summary():
    result = dict(
        completed=1,
        duration=2,
        request_throughput=0.5,
        output_throughput=1,
        ttfts=[0.1, 0],
        ttfts_with_client_queue=[0.3, None],
        client_queue_waits=[0.2, 0],
        cached_tokens_details=[{"host": 12}, None],
        errors=["", "failed"],
    )
    summary = recipe.summarize(result)
    assert summary["errors"] == ["failed"]
    assert summary["host_hit_tokens"] == 12
    assert summary["ttft_with_client_queue"]["mean_s"] == 0.3


def test_shutdown_waits_only_for_its_owned_gpu_children(monkeypatch):
    rows = iter(["101\n999\n", "999\n"])
    monkeypatch.setattr(recipe.subprocess, "check_output", lambda *a, **kw: next(rows))
    monkeypatch.setattr(recipe.time, "sleep", lambda _: None)
    assert recipe.wait_owned_gpu_release({100, 101})
    monkeypatch.setattr(recipe.subprocess, "check_output", lambda *a, **kw: "101\n")
    assert not recipe.wait_owned_gpu_release({101}, timeout=0)


def test_port_preflight_still_refuses_a_live_listener():
    import socket

    with socket.socket() as listener:
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        port = listener.getsockname()[1]
        with pytest.raises(OSError):
            recipe.check_available_port(port)
    recipe.check_available_port(port)


def test_matrix_uses_achieved_native_rate_and_inherits_shared_budgets(tmp_path):
    spec = importlib.util.spec_from_file_location(
        "run_strata_matrix", ROOT / "benchmark/hicache/strata/run_matrix.py"
    )
    matrix = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(matrix)
    server, client = recipe.commands(args(), 1)
    manifest = dict(
        status="completed",
        route="native",
        ablation="none",
        expected_requests=2,
        server=server,
        client=client,
        requested_rate=1,
    )
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    (tmp_path / "summary.json").write_text(
        json.dumps(dict(errors=[], completed=2, request_throughput=0.2))
    )
    for seed in (42, 43, 44):
        (tmp_path / f"trace-{seed}.json").write_text(
            json.dumps(
                dict(
                    request_rate=1,
                    requests=[dict(timestamp_ms=0), dict(timestamp_ms=1000)],
                )
            )
        )
    params = SimpleNamespace(
        pilot=tmp_path,
        trace_dir=tmp_path,
        num_prompts=2,
        gpu="GPU-test",
        port=30000,
        host_gb=128,
        load_compute_ratio=87,
        output=tmp_path / "matrix",
        comparison="all",
        seeds=[42, 43, 44],
        rate_factors=[0.25, 0.5, 0.75, 1, 1.25],
    )
    rows = matrix.matrix(params)
    assert len(rows) == 90 and len({r["name"] for r in rows}) == 90
    assert rows[0]["minimum_arrival_span_s"] == 20
    for row in rows:
        command = row["command"]
        assert float(command[command.index("--rate") + 1]) == 0.2 * row["rate_factor"]
        assert command[command.index("--gpu-tokens") + 1] == "65536"
        assert command[command.index("--execution") + 1] == "overlap"
    # An old eager pilot must not silently inherit the new optimized default.
    old_args = args()
    old_args.execution = "eager"
    manifest["server"], _ = recipe.commands(old_args, 1)
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    for row in matrix.matrix(params):
        command = row["command"]
        assert command[command.index("--execution") + 1] == "eager"
    params.comparison = "scheduling"
    limited = matrix.matrix(params)
    assert len(limited) == 30
    assert all(r["name"].startswith(("strata-io-only", "strata-none")) for r in limited)
    params.seeds, params.rate_factors = [42], [0.5, 1.25]
    assert len(matrix.matrix(params)) == 4
    params.comparison = "paper"
    assert len(matrix.matrix(params)) == 6
    assert all("io-only" not in r["name"] for r in matrix.matrix(params))
    params.comparison = "paper-io"
    assert len(matrix.matrix(params)) == 8
    params.rate_factors = [0]
    with pytest.raises(ValueError, match="positive finite"):
        matrix.matrix(params)
    params.rate_factors = [0.5, 1.25]
    manifest["status"] = "failed"
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="fully completed"):
        matrix.matrix(params)
