"""Unit tests for ``madengine build --dry-run``.

A dry-run composes the same ``docker build`` command a real build would run and
records it in ``build_manifest.json``, without building, pulling, logging in,
pushing, or touching the Docker daemon at all.
"""

import importlib
import json
import os
import shutil
import stat
from argparse import Namespace
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from typer.testing import CliRunner

from madengine.cli.app import app
from madengine.core.errors import ConfigurationError
from madengine.execution.docker_builder import DockerBuilder
from madengine.orchestration.build_orchestrator import BuildOrchestrator
from madengine.orchestration.run_orchestrator import RunOrchestrator

FIXTURES = Path(__file__).resolve().parent.parent / "fixtures"
MODEL = {"name": "test_model", "dockercontext": "./docker"}
DOCKERFILE = "./docker/dummy.ubuntu.amd.Dockerfile"


class RecordingConsole:
    """Stands in for madengine's Console: records every shell command, runs none."""

    def __init__(self):
        self.commands = []

    def sh(self, command, **kwargs):
        self.commands.append(command)
        return ""


def _builder(dry_run=False):
    context = MagicMock()
    context.ctx = {"docker_build_arg": {}}
    console = RecordingConsole()
    kwargs = {"dry_run": True} if dry_run else {}
    builder = DockerBuilder(context, console, **kwargs)
    builder.rich_console = MagicMock()
    return builder, console


def _docker_commands(console):
    return [c for c in console.commands if c.lstrip().startswith("docker")]


class TestDryRunBuildImage:
    def test_runs_no_docker_command(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        builder, console = _builder(dry_run=True)

        builder.build_image(MODEL, DOCKERFILE)

        assert _docker_commands(console) == []

    def test_returns_the_docker_build_command(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        builder, _ = _builder(dry_run=True)

        info = builder.build_image(MODEL, DOCKERFILE)

        command = info["build_command"]
        assert command.startswith("docker build")
        assert "-t ci-test_model_dummy.ubuntu.amd" in command
        assert "--pull" in command
        assert f"-f {DOCKERFILE}" in command
        assert command.endswith("./docker")

    def test_command_equals_the_one_a_real_build_executes(self, tmp_path, monkeypatch):
        """The recipe must not drift from what a real build runs."""
        monkeypatch.chdir(tmp_path)
        real, real_console = _builder()
        dry, _ = _builder(dry_run=True)

        real.build_image(MODEL, DOCKERFILE)
        dry_info = dry.build_image(MODEL, DOCKERFILE)

        executed = [c for c in real_console.commands if c.startswith("docker build")]
        assert executed == [dry_info["build_command"]]

    def test_marks_build_info_and_leaves_image_facts_empty(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        builder, _ = _builder(dry_run=True)

        info = builder.build_image(MODEL, DOCKERFILE)

        assert info["dry_run"] is True
        assert info["docker_image"] == "ci-test_model_dummy.ubuntu.amd"
        assert info["docker_sha"] == ""
        assert info["build_duration"] == 0
        assert "image_size_bytes" not in info

    def test_records_the_image_so_it_reaches_the_manifest(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        builder, _ = _builder(dry_run=True)

        info = builder.build_image(MODEL, DOCKERFILE)

        assert builder.built_images[info["docker_image"]] is info
        assert builder.built_models[info["docker_image"]] is MODEL

    def test_writes_no_build_log(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        builder, _ = _builder(dry_run=True)

        builder.build_image(MODEL, DOCKERFILE)

        assert list(tmp_path.glob("*.log")) == []

    def test_a_real_build_is_not_marked_dry_run(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        builder, _ = _builder()

        info = builder.build_image(MODEL, DOCKERFILE)

        assert "dry_run" not in info


class TestDryRunPush:
    def test_push_image_runs_no_command_and_returns_the_name(self):
        builder, console = _builder(dry_run=True)

        out = builder.push_image(
            "ci-x",
            "localhost:5000",
            {"dockerhub": {"username": "u", "password": "p"}},
            "localhost:5000/ci-x",
        )

        assert out == "localhost:5000/ci-x"
        assert console.commands == []

    def test_single_arch_build_with_registry_pushes_nothing(
        self, tmp_path, monkeypatch
    ):
        monkeypatch.chdir(tmp_path)
        builder, console = _builder(dry_run=True)

        with patch.object(
            builder, "_get_dockerfiles_for_model", return_value=[DOCKERFILE]
        ):
            results = builder._build_model_single_arch(
                MODEL, {}, False, "localhost:5000", "", None
            )

        assert _docker_commands(console) == []
        assert results[0]["dry_run"] is True
        assert "push_failed" not in results[0]


class TestManifestMarker:
    def test_dry_run_manifest_is_marked(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        builder, _ = _builder(dry_run=True)
        builder.build_image(MODEL, DOCKERFILE)

        builder.export_build_manifest(str(tmp_path / "m.json"))

        manifest = json.loads((tmp_path / "m.json").read_text())
        assert manifest["dry_run"] is True
        image = manifest["built_images"]["ci-test_model_dummy.ubuntu.amd"]
        assert image["build_command"].startswith("docker build")

    def test_real_manifest_has_no_marker(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        builder, _ = _builder()
        builder.build_image(MODEL, DOCKERFILE)

        builder.export_build_manifest(str(tmp_path / "m.json"))

        assert "dry_run" not in json.loads((tmp_path / "m.json").read_text())


class TestOrchestratorGuards:
    """Modes that would still build or create things must refuse --dry-run."""

    def _orchestrator(self, additional_context=None):
        orch = object.__new__(BuildOrchestrator)
        orch.args = Namespace(dry_run=True)
        orch.additional_context = additional_context or {}
        orch.rich_console = MagicMock()
        return orch

    def test_use_image_is_rejected(self):
        with pytest.raises(ConfigurationError, match="--dry-run"):
            self._orchestrator().execute(use_image="some/image:tag")

    def test_build_on_compute_is_rejected(self):
        with pytest.raises(ConfigurationError, match="--dry-run"):
            self._orchestrator().execute(build_on_compute=True)

    def test_bare_metal_is_rejected_before_any_env_is_created(self):
        orch = self._orchestrator({"platform": "bare_metal"})
        orch._execute_bare_metal_build = MagicMock()

        with pytest.raises(ConfigurationError, match="--dry-run"):
            orch.execute()

        orch._execute_bare_metal_build.assert_not_called()


class TestRunRefusesDryRunManifest:
    def test_a_dry_run_manifest_cannot_be_run(self, tmp_path):
        manifest = tmp_path / "build_manifest.json"
        manifest.write_text(json.dumps({"dry_run": True, "built_images": {}}))
        orch = object.__new__(RunOrchestrator)
        orch.additional_context = {}
        orch.args = Namespace(dry_run=False)

        with pytest.raises(ConfigurationError, match="dry-run"):
            orch._load_and_merge_manifest(str(manifest))


class TestBuildDryRunEndToEnd:
    def test_writes_the_manifest_without_ever_calling_docker(
        self, tmp_path, monkeypatch
    ):
        """Real CLI, real discovery; a fake ``docker`` records any invocation."""
        work = tmp_path / "work"
        shutil.copytree(FIXTURES / "dummy", work)
        bindir = tmp_path / "bin"
        bindir.mkdir()
        calls = tmp_path / "docker_calls.txt"
        fake = bindir / "docker"
        fake.write_text(f'#!/bin/sh\necho "$@" >> {calls}\nexit 1\n')
        fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
        monkeypatch.setenv("PATH", f"{bindir}{os.pathsep}{os.environ['PATH']}")
        monkeypatch.chdir(work)

        result = CliRunner().invoke(
            app,
            [
                "build",
                "--tags",
                "dummy",
                "--dry-run",
                "--manifest-output",
                "m.json",
                "--additional-context",
                '{"gpu_vendor": "AMD", "guest_os": "UBUNTU"}',
            ],
        )

        assert result.exit_code == 0, result.stdout
        assert not calls.exists(), calls.read_text()
        manifest = json.loads((work / "m.json").read_text())
        assert manifest["dry_run"] is True
        (image,) = manifest["built_images"].values()
        assert image["model"] == "dummy"
        assert image["build_command"].startswith("docker build")
        assert image["dockerfile"].endswith("dummy.ubuntu.amd.Dockerfile")
        assert list(work.glob("*.live.log")) == []


class TestBuildCli:
    def test_dry_run_flag_is_forwarded_to_the_orchestrator(self, tmp_path):
        build_module = importlib.import_module("madengine.cli.commands.build")
        manifest = tmp_path / "build_manifest.json"
        manifest.write_text(json.dumps({"summary": {"successful_builds": []}}))
        orchestrator_cls = MagicMock(return_value=MagicMock())

        with patch.object(build_module, "BuildOrchestrator", orchestrator_cls):
            CliRunner().invoke(
                app,
                [
                    "build",
                    "--tags",
                    "dummy",
                    "--dry-run",
                    "--manifest-output",
                    str(manifest),
                    "--additional-context",
                    '{"gpu_vendor": "AMD", "guest_os": "UBUNTU"}',
                ],
            )

        args = orchestrator_cls.call_args.args[0]
        assert args.dry_run is True

    def test_dry_run_defaults_to_off(self, tmp_path):
        build_module = importlib.import_module("madengine.cli.commands.build")
        manifest = tmp_path / "build_manifest.json"
        manifest.write_text(json.dumps({"summary": {"successful_builds": []}}))
        orchestrator_cls = MagicMock(return_value=MagicMock())

        with patch.object(build_module, "BuildOrchestrator", orchestrator_cls):
            CliRunner().invoke(
                app,
                [
                    "build",
                    "--tags",
                    "dummy",
                    "--manifest-output",
                    str(manifest),
                    "--additional-context",
                    '{"gpu_vendor": "AMD", "guest_os": "UBUNTU"}',
                ],
            )

        args = orchestrator_cls.call_args.args[0]
        assert args.dry_run is False
