"""Offline tests for tools.kaggle: no network, no Kaggle account, fake CLI runner."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from tools.kaggle.cli import build_parser
from tools.kaggle.errors import ConfigurationError, KaggleCommandError
from tools.kaggle.executor import (
    KaggleKernelExecutor,
    parse_kernel_status,
    parse_kernel_submission,
    remote_output_file_pattern,
)
from tools.kaggle.models import CommandResult, KernelConfig, RunStatus
from tools.kaggle.workflow import execute_run, stage_kernel, validate_title_slug

KERNEL = "someone/facetrace-probe"


def make_config(**overrides) -> KernelConfig:
    values = {"id": KERNEL, "title": "FaceTrace Probe", "code_file": "run.py"}
    values.update(overrides)
    return KernelConfig.from_dict(values)


class FakeRunner:
    """Scripted stand-in for the Kaggle CLI process boundary."""

    def __init__(self, outputs: dict[str, object]) -> None:
        self.outputs = outputs
        self.calls: list[list[str]] = []

    def __call__(self, args, *, timeout_seconds):
        args = [str(arg) for arg in args]
        self.calls.append(args)
        verb = args[2] if args[1] == "kernels" else args[1]
        result = self.outputs[verb]
        if callable(result):
            return result(args)
        return result


def ok(stdout: str = "") -> CommandResult:
    return CommandResult(("kaggle",), 0, stdout, "")


def test_parse_kernel_status_variants():
    assert parse_kernel_status('x has status "complete"').status is RunStatus.SUCCESS
    running = parse_kernel_status('x has status "KernelWorkerStatus.RUNNING"')
    assert running.status is RunStatus.RUNNING
    failed = parse_kernel_status('x has status "error"\nFailure message: "OOM"')
    assert failed.status is RunStatus.ERROR and failed.failure_message == "OOM"
    with pytest.raises(KaggleCommandError):
        parse_kernel_status("garbage")


def test_parse_kernel_submission():
    pushed = parse_kernel_submission(
        ok("Kernel version 7 successfully pushed.  Please check progress at https://k/x.")
    )
    assert pushed.version == 7 and pushed.url == "https://k/x"
    with pytest.raises(KaggleCommandError, match="rejected"):
        parse_kernel_submission(ok("Kernel push error: bad slug"))
    with pytest.raises(KaggleCommandError, match="inputs"):
        parse_kernel_submission(
            ok("The following are not valid dataset sources and could not be added: a/b")
        )


def test_remote_output_file_pattern_is_literal_and_safe():
    assert remote_output_file_pattern([]) is None
    assert remote_output_file_pattern(["a.json", "a.json"]) == r"\A(?:a\.json)\Z"
    with pytest.raises(ConfigurationError):
        remote_output_file_pattern(["../x"])


def test_config_rejects_unsafe_paths_and_bad_ids():
    with pytest.raises(ConfigurationError):
        make_config(id="no-owner")
    with pytest.raises(ConfigurationError):
        make_config(code_file="../run.py")
    with pytest.raises(ConfigurationError):
        make_config(required_outputs=["/abs.json"])
    with pytest.raises(ConfigurationError):
        make_config(json_checks=[{"path": "a", "value": 1}])


def test_title_slug_must_match_id():
    validate_title_slug(make_config())
    with pytest.raises(ConfigurationError, match="slug mismatch"):
        validate_title_slug(make_config(title="Other Title"))


def test_stage_kernel_writes_metadata_and_parameter_wrapper(tmp_path: Path):
    source = tmp_path / "src_dir"
    source.mkdir()
    (source / "run.py").write_text("print(HARNESS_PARAMETERS['n'])\n", encoding="utf-8")
    config = make_config(
        parameters={"n": 3},
        enable_gpu=True,
        machine_shape="NvidiaTeslaT4",
        competition_sources=["generalist-gaming-agent"],
    )
    build = stage_kernel(source, tmp_path / "build", config)
    metadata = json.loads((build / "kernel-metadata.json").read_text(encoding="utf-8"))
    assert metadata["id"] == KERNEL
    assert metadata["machine_shape"] == "NvidiaTeslaT4"
    assert metadata["competition_sources"] == ["generalist-gaming-agent"]
    staged = subprocess.run(
        [sys.executable, str(build / "run.py")], capture_output=True, text=True, check=True
    )
    assert staged.stdout.strip() == "3"


def test_executor_wait_times_out_without_cancelling():
    runner = FakeRunner({"status": ok('x has status "running"')})
    executor = KaggleKernelExecutor(runner=runner)
    ticks = iter([0, 0, 5, 5, 11])
    result = executor.wait(
        KERNEL,
        timeout_seconds=10,
        poll_interval_seconds=5,
        clock=lambda: next(ticks),
        sleeper=lambda _: None,
    )
    assert result.status is RunStatus.TIMEOUT


def test_execute_run_end_to_end_with_fake_cli(tmp_path: Path):
    source = tmp_path / "job"
    source.mkdir()
    (source / "run.py").write_text("print('hi')\n", encoding="utf-8")

    def write_outputs(args):
        destination = Path(args[args.index("--path") + 1])
        (destination / "result.json").write_text(
            json.dumps({"gpu": "NVIDIA RTX PRO 6000", "auroc": 0.9}), encoding="utf-8"
        )
        (destination / "facetrace-probe.log").write_text("log\n", encoding="utf-8")
        return ok()

    runner = FakeRunner(
        {
            "push": ok("Kernel version 2 successfully pushed. Please check progress at https://k/x"),
            "status": ok('x has status "complete"'),
            "output": write_outputs,
        }
    )
    config = make_config(
        required_outputs=["result.json"],
        metrics_file="result.json",
        json_checks=[{"path": "auroc", "op": "gte", "value": 0.5}],
        expected_hardware_contains="RTX PRO 6000",
        poll_interval_seconds=1,
    )
    status, run_dir = execute_run(
        KaggleKernelExecutor(runner=runner),
        config,
        source,
        work_root=tmp_path / ".work",
        runs_root=tmp_path / "runs",
        kind="smoke",
    )
    metadata = json.loads((run_dir / "metadata.json").read_text(encoding="utf-8"))
    assert status is RunStatus.SUCCESS, metadata["error"]
    assert run_dir.name == "smoke_0001"
    assert metadata["kernel_version"] == 2
    assert metadata["observed_hardware"] == "NVIDIA RTX PRO 6000"
    assert (run_dir / "metrics.json").is_file()
    assert not list((tmp_path / ".work" / "locks").iterdir())


def test_execute_run_flags_wrong_hardware(tmp_path: Path):
    source = tmp_path / "job"
    source.mkdir()
    (source / "run.py").write_text("print('hi')\n", encoding="utf-8")

    def write_outputs(args):
        destination = Path(args[args.index("--path") + 1])
        (destination / "result.json").write_text(json.dumps({"gpu": "Tesla T4"}), encoding="utf-8")
        (destination / "x.log").write_text("log\n", encoding="utf-8")
        return ok()

    runner = FakeRunner(
        {
            "push": ok("Kernel version 1 successfully pushed."),
            "status": ok('x has status "complete"'),
            "output": write_outputs,
        }
    )
    config = make_config(metrics_file="result.json", expected_hardware_contains="RTX PRO 6000")
    status, run_dir = execute_run(
        KaggleKernelExecutor(runner=runner),
        config,
        source,
        work_root=tmp_path / ".work",
        runs_root=tmp_path / "runs",
        kind="smoke",
    )
    assert status is RunStatus.ERROR
    assert "RTX PRO 6000" in json.loads((run_dir / "metadata.json").read_text())["error"]


def test_cli_parser_knows_every_command():
    parser = build_parser()
    assert parser.parse_args(["kernel", "status", KERNEL]).action == "status"
    assert parser.parse_args(["kernel", "push", "--config", "a", "--source", "b"]).action == "push"
    passthrough = parser.parse_args(["exec", "--account", "me", "--", "datasets", "list", "-m"])
    assert passthrough.kaggle_args == ["--", "datasets", "list", "-m"]


def test_using_account_scopes_token_and_restores_environment(tmp_path, monkeypatch):
    import os

    from tools.kaggle import accounts

    (tmp_path / "me.token").write_text("secret-token\n", encoding="utf-8")
    monkeypatch.setenv("RESEARCH_KAGGLE_ACCOUNTS_DIR", str(tmp_path))
    monkeypatch.delenv("KAGGLE_API_TOKEN", raising=False)
    verified = []
    monkeypatch.setattr(accounts, "verify_account", verified.append)
    with accounts.using_account("me"):
        assert os.environ["KAGGLE_API_TOKEN"] == "secret-token"
    assert "KAGGLE_API_TOKEN" not in os.environ
    assert verified == ["me"]
    with accounts.using_account(None):
        assert "KAGGLE_API_TOKEN" not in os.environ


def test_auto_account_skips_accounts_without_competition_rules(tmp_path, monkeypatch):
    from tools.kaggle import accounts

    for name in ("alice", "bob"):
        (tmp_path / f"{name}.token").write_text(f"{name}-token\n", encoding="utf-8")
    monkeypatch.setenv("RESEARCH_KAGGLE_ACCOUNTS_DIR", str(tmp_path))
    monkeypatch.setattr(accounts, "verify_account", lambda name: None)
    import os

    class Executor:
        def entered_competitions(self):
            return {"generalist-gaming-agent"} if os.environ["KAGGLE_API_TOKEN"] == "bob-token" else set()

        def quota(self):
            hours = "30h" if os.environ["KAGGLE_API_TOKEN"] == "alice-token" else "5h"
            return ok(json.dumps([{"resource": "GPU", "remaining": hours}]))

    chosen = accounts.choose_account(
        Executor(), required_gpu_hours=1, required_competitions=("generalist-gaming-agent",)
    )
    assert chosen == "bob"
    with pytest.raises(ConfigurationError, match="has not accepted rules"):
        accounts.choose_account(
            Executor(), required_gpu_hours=10, required_competitions=("generalist-gaming-agent",)
        )
