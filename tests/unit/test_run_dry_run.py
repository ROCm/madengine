"""Unit tests for ``madengine run --dry-run``.

A run dry-run composes the same ``docker run`` command a real run would execute
and records it in ``build_manifest.json``, without starting a container, pulling
or loading an image, logging in to a registry, or writing to ``perf.csv``.
"""

import importlib
import json
import os
import shutil
import stat
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from typer.testing import CliRunner

from madengine.cli.app import app
from madengine.core import lifecycle
from madengine.core.context import Context
from madengine.core.docker import Docker
from madengine.core.errors import ConfigurationError
from madengine.execution.container_runner import ContainerRunner
from madengine.orchestration.run_orchestrator import RunOrchestrator

FIXTURES = Path(__file__).resolve().parent.parent / "fixtures"

SECRET = "hf_supersecretvalue"

MODEL = {
    "name": "dummy",
    "scripts": "scripts/dummy/run.sh",
    "args": "",
    "n_gpus": "1",
    "tags": [],
}


class FakeConsole:
    """Stands in for Console: answers ``id`` and records every shell command."""

    def __init__(self):
        self.commands = []

    def sh(self, command, **kwargs):
        self.commands.append(command)
        if command == "id -u":
            return "1000"
        if command == "id -g":
            return "1001"
        if command == "hostname":
            return "host1"
        return ""


class TestComposeRunCommand:
    """``Docker.compose_run_command`` is what ``Docker.__init__`` executes."""

    def _real_run_command(self, tmp_path, monkeypatch, **kwargs):
        monkeypatch.chdir(tmp_path)
        console = FakeConsole()
        with patch.object(lifecycle, "start_heartbeat"), patch.object(
            lifecycle, "container_state", return_value="running"
        ), patch.object(lifecycle, "register"), patch.object(
            Docker, "_resolve_container_id", return_value="abc"
        ), patch.object(
            Docker, "close"
        ):
            Docker("ci-img", "ci-box", console=console, **kwargs)
        (run,) = [c for c in console.commands if c.startswith("docker run")]
        return run

    @pytest.mark.parametrize("keep_alive", [False, True])
    def test_equals_what_a_real_container_start_runs(
        self, tmp_path, monkeypatch, keep_alive
    ):
        opts = "--network host -u root --env A=1"
        real = self._real_run_command(
            tmp_path, monkeypatch, dockerOpts=opts, keep_alive=keep_alive
        )

        composed = Docker.compose_run_command(
            "ci-img",
            "ci-box",
            opts,
            userid="1000",
            groupid="1001",
            cwd=str(tmp_path),
            keep_alive=keep_alive,
        )

        assert composed == real

    def test_adds_the_calling_user_when_options_have_none(self, tmp_path, monkeypatch):
        real = self._real_run_command(
            tmp_path, monkeypatch, dockerOpts="--network host"
        )

        composed = Docker.compose_run_command(
            "ci-img",
            "ci-box",
            "--network host",
            userid="1000",
            groupid="1001",
            cwd=str(tmp_path),
        )

        assert "-u 1000:1001 " in composed
        assert composed == real


def _context():
    context = MagicMock()
    context.ctx = {
        "gpu_vendor": "AMD",
        "guest_os": "UBUNTU",
        "docker_gpus": "0-7",
        "gpu_renderDs": list(range(128, 136)),
        "docker_env_vars": {
            "MAD_GPU_VENDOR": "AMD",
            "MAD_SYSTEM_NGPUS": "8",
            "MAD_SECRETS_HFTOKEN": SECRET,
        },
    }
    return context


def _runner():
    runner = ContainerRunner.__new__(ContainerRunner)
    runner.context = _context()
    runner.console = FakeConsole()
    runner.rich_console = MagicMock()
    runner.live_output = False
    runner.additional_context = {}
    runner.credentials = {}
    runner.data = None
    runner.perf_csv_path = "perf.csv"
    return runner


@pytest.fixture
def forbidden():
    """Anything that would touch an image, a container, or the registry."""

    def boom(name):
        def _raise(*args, **kwargs):
            raise AssertionError(f"dry-run must not call {name}")

        return _raise

    with patch.object(Docker, "__init__", boom("Docker()")), patch(
        "madengine.execution.container_runner._docker_image_exists_locally",
        boom("_docker_image_exists_locally"),
    ), patch(
        "madengine.utils.rocm_path_resolver.finalize_container_rocm_path",
        boom("finalize_container_rocm_path"),
    ), patch.object(
        ContainerRunner, "pull_image", boom("pull_image")
    ), patch.object(
        ContainerRunner, "login_to_registry", boom("login_to_registry")
    ), patch.object(
        ContainerRunner, "_ensure_local_image_available", boom("_ensure_local")
    ), patch.object(
        ContainerRunner, "ensure_perf_csv_exists", boom("ensure_perf_csv_exists")
    ), patch.object(
        ContainerRunner, "gather_system_env_details", boom("gather_system_env")
    ):
        yield


class TestRunContainerDryRun:
    def test_returns_the_command_without_starting_anything(
        self, tmp_path, monkeypatch, forbidden
    ):
        monkeypatch.chdir(tmp_path)

        result = _runner().run_container(
            dict(MODEL), "ci-dummy", dry_run=True, keep_alive=True
        )

        assert result["status"] == "DRY_RUN"
        command = result["docker_run_cmd"]
        assert command.startswith("docker run -t -d ")
        assert "--name container_ci-dummy " in command
        assert command.endswith("ci-dummy cat ")
        assert "--device=/dev/kfd " in command
        assert "--env MAD_MODEL_NAME='dummy'" in command
        assert list(tmp_path.glob("*.log")) == []

    def test_masks_secrets(self, tmp_path, monkeypatch, forbidden):
        monkeypatch.chdir(tmp_path)

        command = _runner().run_container(dict(MODEL), "ci-dummy", dry_run=True)[
            "docker_run_cmd"
        ]

        assert SECRET not in command
        assert "MAD_SECRETS_HFTOKEN=***REDACTED***" in command

    def test_default_command_runs_under_the_watchdog(
        self, tmp_path, monkeypatch, forbidden
    ):
        monkeypatch.chdir(tmp_path)

        command = _runner().run_container(dict(MODEL), "ci-dummy", dry_run=True)[
            "docker_run_cmd"
        ]

        assert "sh -c '" in command
        assert command.rstrip().endswith("'")

    def test_self_managed_launcher_has_no_container_command(
        self, tmp_path, monkeypatch, forbidden
    ):
        monkeypatch.chdir(tmp_path)
        runner = _runner()

        with patch(
            "madengine.execution.container_runner.is_self_managed_launcher",
            return_value=True,
        ), patch.object(
            ContainerRunner, "_run_self_managed", side_effect=AssertionError
        ):
            result = runner.run_container(dict(MODEL), "ci-dummy", dry_run=True)

        assert result["status"] == "DRY_RUN"
        assert result.get("docker_run_cmd", "") == ""


def _write_manifest(tmp_path, images):
    manifest = {
        "built_images": {name: dict(info) for name, info in images.items()},
        "built_models": {name: dict(MODEL, name=name) for name in images},
        "context": {},
    }
    path = tmp_path / "build_manifest.json"
    path.write_text(json.dumps(manifest))
    return str(path)


class TestPlanRunCommands:
    def test_records_the_command_per_image_and_at_top_level(
        self, tmp_path, monkeypatch, forbidden
    ):
        monkeypatch.chdir(tmp_path)
        path = _write_manifest(
            tmp_path,
            {"ci-a": {"docker_image": "ci-a"}, "ci-b": {"docker_image": "ci-b"}},
        )

        planned = _runner().plan_run_commands(path)

        manifest = json.loads(Path(path).read_text())
        assert manifest["built_images"]["ci-a"]["run_command"].rstrip().endswith("'")
        assert " ci-a " in manifest["built_images"]["ci-a"]["run_command"]
        assert " ci-b " in manifest["built_images"]["ci-b"]["run_command"]
        assert (
            manifest["docker_run_cmd"]
            == manifest["built_images"]["ci-a"]["run_command"]
        )
        assert [p["model"] for p in planned["planned_runs"]] == ["ci-a", "ci-b"]
        assert SECRET not in Path(path).read_text()
        assert not os.path.exists("perf.csv")

    def test_a_registry_image_is_planned_by_its_registry_reference(
        self, tmp_path, monkeypatch, forbidden
    ):
        monkeypatch.chdir(tmp_path)
        path = _write_manifest(
            tmp_path,
            {
                "ci-a": {
                    "docker_image": "ci-a",
                    "registry_image": "reg.example/team/ci-a:v1",
                }
            },
        )

        _runner().plan_run_commands(path)

        command = json.loads(Path(path).read_text())["built_images"]["ci-a"][
            "run_command"
        ]
        assert " reg.example/team/ci-a:v1 " in command

    def test_a_model_that_cannot_be_planned_fails_loudly(
        self, tmp_path, monkeypatch, forbidden
    ):
        monkeypatch.chdir(tmp_path)
        path = _write_manifest(tmp_path, {"ci-a": {"docker_image": "ci-a"}})
        runner = _runner()
        runner.context.ctx["docker_gpus"] = "0"  # 1 GPU visible, model wants 2
        manifest = json.loads(Path(path).read_text())
        manifest["built_models"]["ci-a"]["n_gpus"] = "2"
        Path(path).write_text(json.dumps(manifest))

        with pytest.raises(RuntimeError, match="Too many gpus"):
            runner.plan_run_commands(path)

    def test_a_manifest_without_images_plans_nothing(
        self, tmp_path, monkeypatch, forbidden
    ):
        monkeypatch.chdir(tmp_path)
        path = tmp_path / "build_manifest.json"
        path.write_text(json.dumps({"built_images": {}, "built_models": {}}))

        assert _runner().plan_run_commands(str(path))["planned_runs"] == []


class TestOrchestratorAcceptsDryRunManifest:
    def _orchestrator(self, dry_run):
        orch = object.__new__(RunOrchestrator)
        orch.additional_context = {}
        orch.args = MagicMock()
        orch.args.dry_run = dry_run
        return orch

    def test_a_dry_run_manifest_loads_when_running_dry(self, tmp_path):
        manifest = tmp_path / "build_manifest.json"
        manifest.write_text(json.dumps({"dry_run": True, "built_images": {}}))

        loaded = self._orchestrator(dry_run=True)._load_and_merge_manifest(
            str(manifest)
        )

        assert loaded == str(manifest)

    def test_a_dry_run_manifest_is_still_refused_by_a_real_run(self, tmp_path):
        manifest = tmp_path / "build_manifest.json"
        manifest.write_text(json.dumps({"dry_run": True, "built_images": {}}))

        with pytest.raises(ConfigurationError, match="dry-run"):
            self._orchestrator(dry_run=False)._load_and_merge_manifest(str(manifest))


HARDWARE = {
    "gpu_vendor": "AMD",
    "guest_os": "UBUNTU",
    "host_os": "HOST_UBUNTU",
    "ctx_test": "",
    "is_wsl": False,
    "numa_balancing": "0",
    "docker_gpus": "0-7",
    "gpu_renderDs": list(range(128, 136)),
    "docker_env_vars": {
        "MAD_GPU_VENDOR": "AMD",
        "MAD_SYSTEM_NGPUS": "8",
        "MAD_SYSTEM_GPU_ARCHITECTURE": "gfx942",
        "MAD_SYSTEM_HIP_VERSION": "6.4.0",
        "MAD_SYSTEM_GPU_PRODUCT_NAME": "MI300X",
    },
}


@pytest.fixture
def fake_docker(tmp_path, monkeypatch):
    """A ``docker`` on PATH that records every call and fails it."""
    bindir = tmp_path / "bin"
    bindir.mkdir()
    calls = tmp_path / "docker_calls.txt"
    fake = bindir / "docker"
    fake.write_text(f'#!/bin/sh\necho "$@" >> {calls}\nexit 1\n')
    fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("PATH", f"{bindir}{os.pathsep}{os.environ['PATH']}")
    return calls


class TestRunDryRunEndToEnd:
    def test_plans_the_run_without_calling_docker(
        self, tmp_path, monkeypatch, fake_docker
    ):
        """Real CLI and discovery; hardware comes from additional_context."""
        work = tmp_path / "work"
        shutil.copytree(FIXTURES / "dummy", work)
        monkeypatch.chdir(work)
        context = repr(HARDWARE)
        runner = CliRunner()

        built = runner.invoke(
            app,
            [
                "build",
                "--tags",
                "dummy",
                "--dry-run",
                "--manifest-output",
                "m.json",
                "--additional-context",
                context,
            ],
        )
        assert built.exit_code == 0, built.stdout

        result = runner.invoke(
            app,
            [
                "run",
                "--manifest-file",
                "m.json",
                "--dry-run",
                "--additional-context",
                context,
            ],
        )

        assert result.exit_code == 0, result.stdout
        assert not fake_docker.exists(), fake_docker.read_text()
        manifest = json.loads((work / "m.json").read_text())
        (image,) = manifest["built_images"].values()
        command = image["run_command"]
        assert command.startswith("docker run -t -d ")
        assert "--device=/dev/kfd " in command
        assert "--device=/dev/dri/renderD128 " in command
        assert "--env MAD_SYSTEM_GPU_ARCHITECTURE=gfx942 " in command
        assert manifest["docker_run_cmd"] == command
        assert manifest["dry_run"] is True
        assert not (work / "perf.csv").exists()
        assert list(work.glob("*.live.log")) == []
        assert not (work / "scripts" / "common").exists()

    def test_full_workflow_dry_run_plans_build_and_run_in_one_command(
        self, tmp_path, monkeypatch, fake_docker
    ):
        work = tmp_path / "work"
        shutil.copytree(FIXTURES / "dummy", work)
        monkeypatch.chdir(work)

        result = CliRunner().invoke(
            app,
            [
                "run",
                "--tags",
                "dummy",
                "--dry-run",
                "--additional-context",
                repr(HARDWARE),
            ],
        )

        assert result.exit_code == 0, result.stdout
        assert not fake_docker.exists(), fake_docker.read_text()
        manifest = json.loads((work / "build_manifest.json").read_text())
        (image,) = manifest["built_images"].values()
        assert image["build_command"].startswith("docker build")
        assert image["run_command"].startswith("docker run -t -d ")
        assert not (work / "perf.csv").exists()

    def test_a_real_run_still_refuses_a_dry_run_manifest(
        self, tmp_path, monkeypatch, fake_docker
    ):
        work = tmp_path / "work"
        shutil.copytree(FIXTURES / "dummy", work)
        monkeypatch.chdir(work)
        context = repr(HARDWARE)
        runner = CliRunner()
        runner.invoke(
            app,
            [
                "build",
                "--tags",
                "dummy",
                "--dry-run",
                "--manifest-output",
                "m.json",
                "--additional-context",
                context,
            ],
        )

        result = runner.invoke(
            app,
            ["run", "--manifest-file", "m.json", "--additional-context", context],
        )

        assert result.exit_code != 0
        assert not fake_docker.exists()


class TestDryRunPlansForTheStatedHardware:
    """A plan is for the hardware in --additional-context, not the machine it runs on."""

    def _plan(self, tmp_path, monkeypatch, fake_docker, stated, host, skip):
        work = tmp_path / "work"
        shutil.copytree(FIXTURES / "dummy", work)
        cards = json.loads((work / "models.json").read_text())
        cards[0]["skip_gpu_arch"] = skip
        (work / "models.json").write_text(json.dumps(cards))
        monkeypatch.chdir(work)
        hardware = json.loads(json.dumps(HARDWARE))
        hardware["docker_env_vars"]["MAD_SYSTEM_GPU_ARCHITECTURE"] = stated
        runner = CliRunner()
        build = runner.invoke(
            app,
            [
                "build",
                "--tags",
                "dummy",
                "--dry-run",
                "--manifest-output",
                "m.json",
                "--additional-context",
                repr(hardware),
            ],
        )
        assert build.exit_code == 0, build.stdout
        with patch.object(Context, "get_system_gpu_architecture", return_value=host):
            result = runner.invoke(
                app,
                [
                    "run",
                    "--manifest-file",
                    "m.json",
                    "--dry-run",
                    "--additional-context",
                    repr(hardware),
                ],
            )
        return work, result

    def test_the_machine_running_the_plan_does_not_decide_what_is_skipped(
        self, tmp_path, monkeypatch, fake_docker
    ):
        # The card skips gfx942. The plan is for gfx950; this machine happens to be gfx942.
        work, result = self._plan(
            tmp_path,
            monkeypatch,
            fake_docker,
            stated="gfx950",
            host="gfx942",
            skip="gfx942",
        )

        assert result.exit_code == 0, result.stdout
        (image,) = json.loads((work / "m.json").read_text())["built_images"].values()
        assert image["run_command"].startswith("docker run")

    def test_a_card_that_skips_the_stated_hardware_is_not_planned(
        self, tmp_path, monkeypatch, fake_docker
    ):
        work, result = self._plan(
            tmp_path,
            monkeypatch,
            fake_docker,
            stated="gfx942",
            host="gfx950",
            skip="gfx942",
        )

        assert result.exit_code == 0, result.stdout
        assert json.loads((work / "m.json").read_text())["built_images"] == {}

    def test_a_skipped_card_leaves_no_perf_csv_behind(
        self, tmp_path, monkeypatch, fake_docker
    ):
        work, result = self._plan(
            tmp_path,
            monkeypatch,
            fake_docker,
            stated="gfx942",
            host="gfx950",
            skip="gfx942",
        )

        assert result.exit_code == 0, result.stdout
        assert not (work / "perf.csv").exists()
        assert not (work / "perf_entry.csv").exists()


class TestRunCli:
    def _invoke(self, tmp_path, *extra):
        run_module = importlib.import_module("madengine.cli.commands.run")
        manifest = tmp_path / "build_manifest.json"
        manifest.write_text(json.dumps({"built_images": {}}))
        orchestrator = MagicMock()
        orchestrator.execute.return_value = {
            "dry_run": True,
            "planned_runs": [],
            "successful_runs": [],
            "failed_runs": [],
        }
        orchestrator_cls = MagicMock(return_value=orchestrator)
        with patch.object(run_module, "RunOrchestrator", orchestrator_cls):
            result = CliRunner().invoke(
                app,
                [
                    "run",
                    "--manifest-file",
                    str(manifest),
                    "--additional-context",
                    "{'gpu_vendor': 'AMD', 'guest_os': 'UBUNTU'}",
                    *extra,
                ],
            )
        return result, orchestrator_cls

    def test_dry_run_flag_is_forwarded_to_the_orchestrator(self, tmp_path):
        result, orchestrator_cls = self._invoke(tmp_path, "--dry-run")

        assert result.exit_code == 0, result.stdout
        assert orchestrator_cls.call_args.args[0].dry_run is True

    def test_dry_run_defaults_to_off(self, tmp_path):
        _, orchestrator_cls = self._invoke(tmp_path)

        assert orchestrator_cls.call_args.args[0].dry_run is False
