"""Unit tests for madengine.execution.image_spec and its DockerBuilder hooks."""

import json
import os
from unittest.mock import MagicMock, patch

import pytest
import yaml

from madengine.execution import image_spec
from madengine.execution.docker_builder import DockerBuilder
from madengine.execution.image_spec import ImageSpecError

MATRIX = {
    "bare_os_base": "ubuntu:24.04",
    "default_release": "7.2",
    "indexes": {"therock": "https://therock.example/whl/",
                "nightly": "https://nightly.example/whl/"},
    "releases": {
        "7.2": {"default_install": "therock", "index": "therock", "pip_spec": ">=7.2,<7.3"},
        "7.1": {"default_install": "legacy"},
    },
    "components": {
        "torch": {"2.10.0+rocm7.2": {
            "index": "therock", "requirement": "torch[device-{gpu_arch}]==2.10.0+rocm7.2",
            "requires": ["rocm>=7.2,<7.3"]}},
    },
}
SPEC = {"rocm": "7.2", "python": "3.12", "components": {"torch": "2.10.0+rocm7.2"}}


def write_mad(root, folder_spec=None):
    (root / "compat").mkdir(exist_ok=True)
    (root / "compat" / "rocm.yaml").write_text(yaml.safe_dump(MATRIX))
    if folder_spec is not None:
        (root / "scripts" / "w").mkdir(parents=True, exist_ok=True)
        (root / "scripts" / "w" / "image_spec.yaml").write_text(yaml.safe_dump(folder_spec))


class TestCardSpec:
    @pytest.fixture
    def root(self, tmp_path):
        write_mad(tmp_path, SPEC)
        return tmp_path

    def card(self, value):
        return {"name": "w/m", "_fs_rel_path": "w", "image_spec": value}

    def test_no_spec_keeps_card_on_its_dockerfile(self, root):
        assert image_spec.effective_image_spec({"name": "m"}, {}, str(root)) is None
        assert image_spec.effective_image_spec(self.card({}), {}, str(root)) is None

    def test_reference_to_folder_spec(self, root):
        spec = image_spec.effective_image_spec(self.card("${image_spec}"), {}, str(root))
        assert spec == SPEC

    def test_extends_with_card_overrides(self, root):
        spec = image_spec.effective_image_spec(
            self.card({"extends": "${image_spec}", "gpu_arch": "gfx942",
                       "components": {"vllm": "x@y"}, "order": ["vllm", "torch"]}),
            {}, str(root))
        assert spec == {"rocm": "7.2", "python": "3.12", "gpu_arch": "gfx942", "order": ["vllm", "torch"],
                        "components": {"torch": "2.10.0+rocm7.2", "vllm": "x@y"}}

    def test_reference_into_compat(self, root):
        spec = image_spec.effective_image_spec(
            self.card({"extends": "${image_spec}",
                       "rocm": "${compat.default_release}"}), {}, str(root))
        assert spec["rocm"] == "7.2"

    def test_context_merges_over_card(self, root):
        spec = image_spec.effective_image_spec(
            self.card("${image_spec}"), {"image_spec": {"gpu_arch": "gfx950"}}, str(root))
        assert spec["gpu_arch"] == "gfx950" and spec["rocm"] == "7.2"

    def test_missing_folder_spec_is_reported(self, tmp_path):
        write_mad(tmp_path)
        with pytest.raises(ImageSpecError, match="no image_spec.yaml next to"):
            image_spec.effective_image_spec(self.card("${image_spec}"), {}, str(tmp_path))

    def test_unknown_key_is_rejected(self, root):
        with pytest.raises(ImageSpecError, match="rocm_version"):
            image_spec.effective_image_spec(
                self.card({"rocm_version": "7.2"}), {}, str(root))


class TestResolve:
    @pytest.fixture(autouse=True)
    def root(self, tmp_path, monkeypatch):
        write_mad(tmp_path)
        monkeypatch.chdir(tmp_path)
        monkeypatch.delenv("MODEL_DIR", raising=False)
        return tmp_path

    def test_generates_dockerfile_in_dependency_order(self, root):
        plan = image_spec.resolve(SPEC, "AMD", "gfx942", name="w/m")
        assert plan.dockerfile_prefix.startswith(".madengine/build/spec-w_m-")
        assert plan.resolved["order"] == ["rocm", "torch"]
        assert plan.resolved["pulled_in"] == {}
        text = (root / f"{plan.dockerfile_prefix}.ubuntu.amd.Dockerfile").read_text()
        assert text.index("# rocm 7.2") < text.index("# torch 2.10.0+rocm7.2")
        assert "rocm[libraries,devel,device-gfx942]>=7.2,<7.3" in text
        # only the indexes the plan installs from, never the whole matrix
        assert "nightly.example" not in text
        recorded = json.loads(plan.build_args[image_spec.BUILD_PLAN_ARG])
        assert recorded["digest"] == plan.digest()

    def test_spec_without_components(self, root):
        plan = image_spec.resolve({"rocm": "7.2", "python": "3.12"}, "AMD", name="m")
        assert plan.resolved["order"] == ["rocm"]
        assert plan.resolved["gpu_arch"] == "all"

    def test_unauthorized_build_is_rejected(self, root):
        with pytest.raises(ImageSpecError, match="not authorized"):
            image_spec.resolve({"rocm": "7.2", "components": {"torch": "9.9"}},
                               "AMD", name="m")

    def test_amd_only(self):
        with pytest.raises(ImageSpecError, match="vendor"):
            image_spec.resolve(SPEC, "OTHER")

    def test_digest_tracks_the_plan(self):
        a = image_spec.resolve(SPEC, "AMD", "gfx942")
        b = image_spec.resolve(SPEC, "AMD", "gfx950")
        assert a.digest() == image_spec.resolve(SPEC, "AMD", "gfx942").digest()
        assert a.digest() != b.digest()

    def test_missing_matrix_points_at_mad_root(self, tmp_path):
        with pytest.raises(ImageSpecError, match=r"compat[\\/]rocm\.yaml"):
            image_spec.load_matrix(str(tmp_path / "nowhere"))


class TestModelDir:
    @pytest.fixture
    def mad(self, tmp_path, monkeypatch):
        mad = tmp_path / "mad"
        mad.mkdir()
        write_mad(mad, SPEC)
        work = tmp_path / "work"
        work.mkdir()
        monkeypatch.chdir(work)
        monkeypatch.setenv("MODEL_DIR", str(mad))
        return mad

    def test_matrix_and_card_spec_come_from_model_dir(self, mad):
        assert image_spec.load_matrix() == MATRIX
        card = {"name": "w/m", "_fs_rel_path": "w", "image_spec": "${image_spec}"}
        assert image_spec.effective_image_spec(card, {}) == SPEC
        # The Dockerfile goes where docker build runs (cwd), not into MODEL_DIR.
        plan = image_spec.resolve(SPEC, "AMD", "gfx942", name="m")
        assert os.path.exists(f"{plan.dockerfile_prefix}.ubuntu.amd.Dockerfile")

    def test_stack_cli_uses_model_dir(self, mad):
        from typer.testing import CliRunner

        from madengine.cli.commands.stack import stack_app

        result = CliRunner().invoke(stack_app, ["show", str(mad / "scripts" / "w")])
        assert result.exit_code == 0, result.output
        assert "torch" in result.output

    def test_error_names_the_directory_searched(self, tmp_path, monkeypatch):
        monkeypatch.setenv("MODEL_DIR", str(tmp_path / "elsewhere"))
        with pytest.raises(ImageSpecError) as err:
            image_spec.load_matrix()
        assert str(tmp_path / "elsewhere") in str(err.value)


class TestDockerBuilderHooks:
    @pytest.fixture
    def mad_root(self, tmp_path, monkeypatch):
        write_mad(tmp_path)
        monkeypatch.chdir(tmp_path)
        monkeypatch.delenv("MODEL_DIR", raising=False)
        return tmp_path

    def _builder(self, ctx, sh):
        context = MagicMock()
        context.ctx = ctx
        console = MagicMock()
        console.sh.side_effect = sh
        builder = DockerBuilder(context, console)
        builder.rich_console = MagicMock()
        return builder, console

    def test_spec_card_builds_the_generated_dockerfile(self, mad_root):
        def sh(cmd, **kw):
            if cmd.startswith("ls .madengine/build/spec-m-"):
                prefix = cmd.split()[1].rstrip("*").rstrip(".")
                return f"{prefix}.ubuntu.amd.Dockerfile"
            return ""
        builder, console = self._builder({}, sh)
        builder.context.filter = lambda d: d
        builder._get_dockerfiles_for_model(
            {"name": "m", "dockerfile": "docker/ignored", "image_spec": {}}
        )
        # An empty card spec is "no spec": the hand-written Dockerfile is used.
        assert console.sh.call_args_list[0].args[0].startswith("ls docker/ignored.*")
        found = builder._get_dockerfiles_for_model({"name": "m", "image_spec": SPEC})
        assert len(found) == 1 and found[0].startswith(".madengine/build/spec-m-")
        assert (mad_root / found[0]).exists()

    def test_bad_spec_fails_instead_of_skipping(self, mad_root):
        builder, _ = self._builder({}, lambda cmd, **kw: "")
        with pytest.raises(ImageSpecError):
            builder._get_dockerfiles_for_model(
                {"name": "m", "image_spec": {"bogus": 1}}
            )

    def test_plan_and_image_info_are_recorded(self, mad_root):
        info = {"rocm_version": "7.2.0", "packages": {"rocm": "7.2.0"}}

        def sh(cmd, **kw):
            if cmd.startswith("docker run --rm --entrypoint cat"):
                return json.dumps(info)
            return ""

        ctx = {"docker_build_arg": {"BASE_DOCKER": "rocm/dev-ubuntu-24.04:7.2"}}
        builder, console = self._builder(ctx, sh)
        prefix = image_spec.dockerfile_prefix(SPEC, name="m")
        with patch.object(builder, "_local_image_size_bytes", return_value=None):
            build_info = builder.build_image(
                {"name": "m", "image_spec": SPEC}, f"{prefix}.ubuntu.amd.Dockerfile")

        build_cmd = next(c.args[0] for c in console.sh.call_args_list
                         if c.args[0].startswith("docker build"))
        # context docker_build_arg still wins (BASE_DOCKER is an ARG of the file)
        assert "--build-arg BASE_DOCKER=rocm/dev-ubuntu-24.04:7.2" in build_cmd
        assert "MAD_BUILD_PLAN=" in build_cmd
        plan = build_info["build_plan"]
        assert plan["vendor"] == "AMD"
        assert plan["resolved"]["order"] == ["rocm", "torch"]
        assert build_info["image_info"] == info

    def test_legacy_card_runs_no_probe_unless_asked(self, mad_root):
        def sh(cmd, **kw):
            if cmd.startswith("docker run --rm --entrypoint python3"):
                return '{"python": "3.12.3"}'
            return ""

        card = {"name": "m", "dockerfile": "docker/m"}
        probed = {"python": "3.12.3"}
        base = {"docker_build_arg": {"BASE_DOCKER": "rocm/base:1"}}
        for ctx, expected in ((base, None), (dict(base, image_probe=True), probed)):
            builder, console = self._builder(ctx, sh)
            with patch.object(builder, "_local_image_size_bytes", return_value=None):
                build_info = builder.build_image(card, "docker/m.ubuntu.amd.Dockerfile")
            ran = [c.args[0] for c in console.sh.call_args_list
                   if c.args[0].startswith("docker run")]
            assert bool(ran) == bool(expected)
            assert build_info.get("image_info") == expected
            assert "build_plan" not in build_info
            # its additions are the image less its base: the base is probed too
            assert build_info.get("base_info") == expected
            if expected:
                assert any("rocm/base:1" in c for c in ran)


class TestNamedImages:
    def test_a_card_extends_a_named_spec(self, tmp_path):
        write_mad(tmp_path)
        (tmp_path / "compat" / "images").mkdir()
        (tmp_path / "compat" / "images" / "stack-a.yaml").write_text(yaml.safe_dump({"base": "b", "gpu_arch": "gfx942"}))
        card = {"name": "w/m", "_fs_rel_path": "w",
                "image_spec": {"extends": "${images.stack-a}", "gpu_arch": "gfx950"}}
        assert image_spec.effective_image_spec(card, {}, str(tmp_path)) == {"base": "b", "gpu_arch": "gfx950"}

    def test_a_named_spec_may_extend_another(self, tmp_path):
        write_mad(tmp_path)
        images = tmp_path / "compat" / "images"
        images.mkdir()
        (images / "common.yaml").write_text(yaml.safe_dump({"env": {"A": "1", "B": "1"}, "finish": ["check"]}))
        (images / "stack.yaml").write_text("extends: ${images.common}\nbase: b\nenv: {B: '2'}\n")
        for value in ("${images.stack}", {"extends": "${images.stack}", "gpu_arch": "gfx950"}):
            spec = image_spec.effective_image_spec({"name": "w/m", "_fs_rel_path": "w", "image_spec": value}, {},
                                                   str(tmp_path))
            assert spec["env"] == {"A": "1", "B": "2"} and spec["finish"] == ["check"] and spec["base"] == "b"


class TestMalformedMatrix:
    """A broken compat/rocm.yaml is an ImageSpecError, not a KeyError or parser error."""

    @staticmethod
    def matrix(**changes):
        m = json.loads(json.dumps(MATRIX))
        for key, value in changes.items():
            if value is None:
                m.pop(key, None)
            else:
                m[key] = value
        return m

    @pytest.fixture(autouse=True)
    def root(self, tmp_path, monkeypatch):
        (tmp_path / "compat").mkdir()
        monkeypatch.chdir(tmp_path)
        monkeypatch.delenv("MODEL_DIR", raising=False)
        return tmp_path

    def write(self, root, matrix):
        text = matrix if isinstance(matrix, str) else yaml.safe_dump(matrix)
        (root / "compat" / "rocm.yaml").write_text(text)

    @pytest.mark.parametrize("matrix, message", [
        (lambda m: m["releases"]["7.2"].pop("index"), "release 7.2: index None"),
        (lambda m: m["components"]["torch"]["2.10.0+rocm7.2"].update(index="therok"),
         "index 'therok' is not in compat indexes"),
        (lambda m: m["components"]["torch"]["2.10.0+rocm7.2"].update(exclude="amd-quark"),
         "exclude is a list"),
        (lambda m: m["components"]["torch"]["2.10.0+rocm7.2"].update(requires="rocm"),
         "requires is a list"),
        (lambda m: m["components"].update(
            src={"1@x": {"source": "https://x/y.git"}}), "source is an object"),
        (lambda m: m.update(indexes=["https://x/"]), "indexes maps"),
        (lambda m: m["components"].update(torch="2.10.0"), "builds are an object"),
    ])
    def test_shape_errors_name_the_problem(self, root, matrix, message):
        m = self.matrix()
        matrix(m)
        self.write(root, m)
        with pytest.raises(ImageSpecError, match=message):
            image_spec.load_matrix()
        with pytest.raises(ImageSpecError, match=message):
            image_spec.resolve(SPEC, "AMD", name="m")

    def test_yaml_syntax_error_is_reported_with_the_file(self, root):
        self.write(root, "releases: [unclosed\n")
        with pytest.raises(ImageSpecError, match="rocm.yaml"):
            image_spec.load_matrix()
        card = {"name": "w/m", "image_spec": {"rocm": "7.2"}}
        with pytest.raises(ImageSpecError, match="rocm.yaml"):
            image_spec.effective_image_spec(card, {})

    def test_unresolvable_interpolation_is_reported(self, root):
        self.write(root, "default_release: ${nowhere}\n")
        with pytest.raises(ImageSpecError, match="compat/rocm.yaml"):
            image_spec.load_matrix()

    def test_valid_matrix_still_loads(self, root):
        self.write(root, self.matrix())
        assert image_spec.load_matrix() == MATRIX


class TestDependencyCompletion:
    """A plan with an exclude reads wheel metadata over the network."""

    WHEEL = "https://fw.example/whl/a/a-1.0-cp312-cp312-linux_x86_64.whl"

    @pytest.fixture(autouse=True)
    def root(self, tmp_path, monkeypatch):
        matrix = {"indexes": {}, "components": {"a": {"1.0@x": {
            "url": self.WHEEL, "exclude": [{"name": "b", "reason": "no build"}]}}}}
        (tmp_path / "compat").mkdir()
        (tmp_path / "compat" / "rocm.yaml").write_text(yaml.safe_dump(matrix))
        monkeypatch.chdir(tmp_path)
        monkeypatch.delenv("MODEL_DIR", raising=False)
        monkeypatch.setattr(image_spec, "_COMPLETION_CACHE", {})
        return tmp_path

    SPEC = {"python": "3.12", "components": {"a": "1.0@x"}}

    def test_offline_is_an_image_spec_error(self):
        import urllib.error

        with patch("madengine.stack.wheels.fetch_metadata",
                   side_effect=urllib.error.URLError("no route to host")):
            with pytest.raises(ImageSpecError, match="could not read the metadata.*no route"):
                image_spec.resolve(self.SPEC, "AMD", name="m")

    def test_bad_wheel_archive_is_an_image_spec_error(self):
        import zipfile

        with patch("madengine.stack.wheels.fetch_metadata",
                   side_effect=zipfile.BadZipFile("not a zip")):
            with pytest.raises(ImageSpecError, match="could not read the metadata"):
                image_spec.resolve(self.SPEC, "AMD", name="m")

    def test_metadata_is_read_once_per_plan(self):
        def fetch(wheel):
            wheel.requires = ["c>=1"]
            return wheel

        with patch("madengine.stack.wheels.fetch_metadata", side_effect=fetch) as fm:
            first = image_spec.resolve(self.SPEC, "AMD", name="m")
            image_spec.dockerfile_prefix(self.SPEC, name="m")
            image_spec.resolve(self.SPEC, "AMD", name="m")
        assert fm.call_count == 1
        with open(f"{first.dockerfile_prefix}.ubuntu.amd.Dockerfile") as f:
            assert "c>=1" in f.read()

    def test_a_different_plan_reads_again(self):
        def fetch(wheel):
            wheel.requires = []
            return wheel

        with patch("madengine.stack.wheels.fetch_metadata", side_effect=fetch) as fm:
            image_spec.resolve(self.SPEC, "AMD", name="m")
            image_spec.resolve({**self.SPEC, "python": "3.11"}, "AMD", name="m")
        assert fm.call_count == 2


class TestBuildOnCompute:
    """--build-on-compute builds an image_spec card from the generated Dockerfile."""

    CARD = {
        "name": "w/spec_card",
        "image_spec": SPEC,
        "scripts": "run.sh",
        "n_gpus": "-1",
        "tags": ["t"],
        "slurm": {"partition": "gpu", "time": "01:00:00"},
        "distributed": {"launcher": "slurm_multi"},
        "env_vars": {},
        "docker_build_arg": {"MAD_SYSTEM_GPU_ARCHITECTURE": "gfx942"},
    }

    def run(self, tmp_path, monkeypatch, card, ctx=None):
        from madengine.orchestration.build_orchestrator import BuildOrchestrator

        write_mad(tmp_path)
        monkeypatch.chdir(tmp_path)
        monkeypatch.delenv("MODEL_DIR", raising=False)
        orch = BuildOrchestrator.__new__(BuildOrchestrator)
        orch.args = MagicMock()
        orch.console = MagicMock()
        orch.rich_console = MagicMock()
        orch.context = MagicMock()
        orch.context.ctx = ctx or {}
        orch.additional_context = {"slurm": {"partition": "gpu", "time": "01:00:00"}}
        orch._original_user_slurm_keys = set()
        orch.credentials = {}
        manifest_path = tmp_path / "build_manifest.json"
        with patch("madengine.orchestration.build_orchestrator.DiscoverModels") as dm:
            dm.return_value.run.return_value = [card]
            with patch("subprocess.run") as run:
                run.return_value = MagicMock(returncode=0)
                orch._execute_build_on_compute(
                    registry="localhost:5000/repo", manifest_output=str(manifest_path))
        return json.loads(manifest_path.read_text()), (tmp_path / "madengine_build_job.sh").read_text()

    def test_spec_card_uses_generated_dockerfile_and_plan(self, tmp_path, monkeypatch):
        manifest, script = self.run(tmp_path, monkeypatch, dict(self.CARD))
        image = manifest["built_images"]["w/spec_card"]
        assert image["dockerfile"].startswith(".madengine/build/spec-w_spec_card-")
        assert (tmp_path / image["dockerfile"]).exists()
        assert image["build_plan"]["resolved"]["order"] == ["rocm", "torch"]
        assert image["build_plan"]["resolved"]["gpu_arch"] == "gfx942"
        assert "--build-arg MAD_BUILD_PLAN=" in script
        assert f"-f {image['dockerfile']} ./docker" in script

    def test_context_build_arg_still_wins(self, tmp_path, monkeypatch):
        ctx = {"docker_build_arg": {"MAD_BUILD_PLAN": "mine"}}
        _, script = self.run(tmp_path, monkeypatch, dict(self.CARD), ctx)
        assert "--build-arg MAD_BUILD_PLAN=mine" in script

    def test_card_without_spec_is_unchanged(self, tmp_path, monkeypatch):
        card = {**self.CARD, "name": "w/plain", "dockerfile": "docker/plain"}
        card.pop("image_spec")
        df = tmp_path / "docker" / "plain.ubuntu.amd.Dockerfile"
        df.parent.mkdir(parents=True)
        df.write_text("FROM scratch\n")
        manifest, script = self.run(tmp_path, monkeypatch, card)
        assert "build_plan" not in manifest["built_images"]["w/plain"]
        assert "MAD_BUILD_PLAN" not in script
        assert manifest["built_images"]["w/plain"]["dockerfile"] == (
            "docker/plain.ubuntu.amd.Dockerfile")
