"""Route selection must not silently relabel a baseline or touch hardware."""
import importlib.util
import json
from pathlib import Path
from unittest.mock import Mock

import pytest


@pytest.fixture
def launcher():
    path = Path(__file__).resolve().parents[4]/'scripts/run_cache_backend.py'
    spec = importlib.util.spec_from_file_location('cache_launch_routes_test',path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_native_alias_preserves_command_and_dense_is_explicit_default(launcher):
    assert launcher.build_command('native') == launcher.build_command('sglang','native')
    assert launcher.build_command('granulekv') == launcher.build_command('granulekv','dense')
    assert launcher.resolve_route('granulekv','mix')['scheduler'] == 'sglang'


@pytest.mark.parametrize('mode,policy', [('sglang','dense'),('sglang','mix'),
    ('sglang','mixsparse_strata'),('granulekv','strata'),('granulekv','native')])
def test_cross_backend_policy_is_rejected(launcher,mode,policy):
    with pytest.raises(SystemExit):
        launcher.parse_args([mode,'--policy',policy])


@pytest.mark.parametrize('mode,policy', [('sglang','strata'),('granulekv','mixsparse_strata')])
def test_incomplete_strata_never_runs_baseline_or_touches_devices(launcher,monkeypatch,mode,policy):
    monkeypatch.setattr(launcher.sys,'argv',['launcher',mode,'--policy',policy])
    forbidden = Mock(side_effect=AssertionError('hardware/dependency touched before readiness gate'))
    monkeypatch.setattr(launcher.subprocess,'check_output',forbidden)
    monkeypatch.setattr(launcher.runpy,'run_path',forbidden)
    with pytest.raises(SystemExit,match='not implemented'):
        launcher.main()
    forbidden.assert_not_called()


@pytest.mark.parametrize('mode,policy', [('sglang','native'),('sglang','strata'),
    ('granulekv','dense'),('granulekv','mixsparse_strata')])
def test_dry_run_reports_route_without_imports_or_hardware(launcher,monkeypatch,capsys,mode,policy):
    monkeypatch.setattr(launcher.sys,'argv',['launcher',mode,'--policy',policy,'--dry-run'])
    forbidden = Mock(side_effect=AssertionError('dry run touched hardware'))
    monkeypatch.setattr(launcher.subprocess,'check_output',forbidden)
    monkeypatch.setattr(launcher.runpy,'run_path',forbidden)
    launcher.main()
    report = json.loads(capsys.readouterr().out)
    assert report['route']['mode'] == mode and report['route']['policy'] == policy
    assert bool(report['command']) == report['route']['ready']
    if not report['route']['ready']:
        assert report['route']['missing']
    forbidden.assert_not_called()


def test_baseline_environment_drops_old_policy_and_diagnostic_flags(launcher):
    original = dict(SGLANG_GRANULEKV_POLICY='mix',GRANULEKV_STRATA_SHADOW='/tmp/old',
        GRANULEKV_PRESSURE_GATE='1',GRANULEKV_SHARED_ORACLE='1',KEEP_ME='value')
    native = launcher.route_environment(original,launcher.resolve_route('sglang','native'))
    assert native == {'KEEP_ME':'value'}
    dense = launcher.route_environment(original,launcher.resolve_route('granulekv','dense'))
    assert dense == {'KEEP_ME':'value','SGLANG_GRANULEKV_POLICY':'dense'}
    assert original['SGLANG_GRANULEKV_POLICY'] == 'mix'


def test_uuid_is_a_resource_parameter_not_a_new_strategy_switch(launcher):
    args = launcher.parse_args(['sglang','--policy','native','--gpu','GPU-test'])
    assert args.gpu == 'GPU-test'
    with pytest.raises(SystemExit):
        launcher.parse_args(['--gpu','0,1'])
