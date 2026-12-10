#!/usr/bin/env python3
"""
Build Orchestrator - Coordinates Docker image building workflow.

Extracted from distributed_orchestrator.py build_phase() method.
Manages the discovery, building, and manifest generation for Docker images.

Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
"""

import json
import os
import shlex
from pathlib import Path
from typing import Dict, List, Optional

from rich.console import Console as RichConsole
from rich.panel import Panel

from madengine.core.additional_context_defaults import apply_build_context_defaults
from madengine.core.auth import (
    _PLACEHOLDER_CREDENTIAL_PATTERN,
    _usable_credentials,
    has_ambient_docker_auth,
    load_credentials,
)
from madengine.core.console import Console, manifest_safe_context
from madengine.core.context import Context
from madengine.core.errors import (
    BuildError,
    ConfigurationError,
    DiscoveryError,
    create_error_context,
)
from madengine.deployment.common import is_self_managed_launcher
from madengine.execution import image_spec
from madengine.execution.docker_builder import DockerBuilder
from madengine.execution.dockerfile_utils import (
    dockerfile_requires_explicit_mad_arch_build_arg,
)
from madengine.utils.discover_models import DiscoverModels


def _dockerhub_field_reader(field: str) -> str:
    """Python one-liner that prints a dockerhub field, or empty if it is a template.

    The compute-node build script runs this with the stdlib only. The pattern
    is the same one ``is_placeholder_credential`` uses.
    """
    return (
        "import json,re; "
        "e=json.load(open('credential.json')).get('dockerhub', {}) or {}; "
        f"v=str(e.get({field!r}) or '').strip(); "
        "print('' if re.fullmatch("
        f"{_PLACEHOLDER_CREDENTIAL_PATTERN!r}, v) else v)"
    )


class BuildOrchestrator:
    """
    Orchestrates the build workflow.

    Responsibilities:
    - Discover models by tags
    - Build Docker images
    - Push to registry (optional)
    - Generate build_manifest.json
    - Save deployment_config from --additional-context
    """

    def __init__(
        self,
        args,
        additional_context: Optional[Dict] = None,
        detect_local_gpu_arch: bool = False,
    ):
        """
        Initialize build orchestrator.

        Args:
            args: CLI arguments namespace
            additional_context: Dict from --additional-context (merged with args if present)
            detect_local_gpu_arch: When True, auto-detect MAD_SYSTEM_GPU_ARCHITECTURE from the
                local node before building. Intended for full workflow (build+run) on a local
                single node. Has no effect if the user already provided the value via
                --additional-context. Default False preserves existing standalone-build behavior.
        """
        self.args = args
        self.console = Console(live_output=getattr(args, "live_output", True))
        self.rich_console = RichConsole()

        # Merge additional_context from args and parameter
        merged_context = {}

        # Load from file first if provided
        if hasattr(args, "additional_context_file") and args.additional_context_file:
            try:
                with open(args.additional_context_file, "r") as f:
                    merged_context = json.load(f)
            except (FileNotFoundError, json.JSONDecodeError) as e:
                print(f"Warning: Could not load additional_context_file: {e}")

        # Then merge string additional_context (overrides file)
        if hasattr(args, "additional_context") and args.additional_context:
            try:
                if isinstance(args.additional_context, str):
                    # Use ast.literal_eval for Python dict syntax (single quotes)
                    # This matches what Context class expects
                    import ast

                    context_from_string = ast.literal_eval(args.additional_context)
                    merged_context.update(context_from_string)
                elif isinstance(args.additional_context, dict):
                    merged_context.update(args.additional_context)
            except (ValueError, SyntaxError) as e:
                print(f"Warning: Could not parse additional_context: {e}")
                pass

        # Finally merge parameter additional_context (overrides all)
        if additional_context:
            merged_context.update(additional_context)

        # Match CLI validate_additional_context: defaults so Context.filter() can select Dockerfiles
        apply_build_context_defaults(merged_context)

        self.additional_context = merged_context
        self._original_user_slurm_keys = set(merged_context.get("slurm", {}).keys())

        # Apply ConfigLoader to infer deploy type, validate, and apply defaults
        if self.additional_context:
            try:
                from madengine.deployment.config_loader import ConfigLoader

                # This will:
                # 1. Infer deploy type from k8s/slurm presence
                # 2. Validate for conflicts (e.g., both k8s and slurm)
                # 3. Apply appropriate defaults
                # 4. Add 'deploy' field for internal use
                self.additional_context = ConfigLoader.load_config(
                    self.additional_context
                )
            except ValueError as e:
                # Re-raise as ConfigurationError so the CLI layer handles the exit code
                raise ConfigurationError(str(e))
            except Exception as e:
                # Other errors during config loading - warn but continue
                self.rich_console.print(
                    f"[yellow]Warning: Could not apply config defaults: {e}[/yellow]"
                )

        self.rich_console.print("[bold blue]Build additional context[/bold blue]\n")
        self.rich_console.print(
            Panel(
                (
                    json.dumps(self.additional_context, indent=2)
                    if self.additional_context
                    else "(empty)"
                ),
                title="[bold]Context[/bold] (from --additional-context / --additional-context-file)",
                border_style="dim",
                padding=(0, 1),
            )
        )
        self.rich_console.print()

        # Initialize context in build-only mode (no GPU detection by default).
        # Pass detect_local_gpu_arch so Context.init_build_context() can optionally
        # auto-detect MAD_SYSTEM_GPU_ARCHITECTURE for full workflow (build+run) runs.
        # Context expects additional_context as a string representation of Python dict
        # Use repr() instead of json.dumps() because Context uses ast.literal_eval()
        # Use self.additional_context (post-ConfigLoader), not pre-defaults merged_context
        context_string = repr(self.additional_context)
        self.context = Context(
            additional_context=context_string,
            build_only_mode=True,
            detect_local_gpu_arch=detect_local_gpu_arch,
        )

        # Load credentials if available
        self.credentials = load_credentials()

    def _warn_if_mad_arch_unresolved_for_dockerfiles(
        self, models: List[Dict], builder: DockerBuilder
    ) -> None:
        """Warn when a selected Dockerfile needs MAD_SYSTEM_GPU_ARCHITECTURE and none is resolved."""
        from collections import defaultdict

        by_dockerfile: Dict[str, List[str]] = defaultdict(list)
        for model in models:
            for dockerfile in builder._get_dockerfiles_for_model(model):
                arch = builder._get_effective_gpu_architecture(model, dockerfile)
                if arch is not None:
                    continue
                try:
                    with open(dockerfile, "r", encoding="utf-8", errors="replace") as f:
                        content = f.read()
                except OSError:
                    continue
                if dockerfile_requires_explicit_mad_arch_build_arg(content):
                    by_dockerfile[dockerfile].append(model["name"])

        if not by_dockerfile:
            return

        self.rich_console.print(
            "[yellow]⚠️  Warning: MAD_SYSTEM_GPU_ARCHITECTURE is required for some "
            "Dockerfile(s) but was not set in additional context and has no default "
            "in the Dockerfile[/yellow]"
        )
        for df_path in sorted(by_dockerfile.keys()):
            names = ", ".join(sorted(set(by_dockerfile[df_path])))
            self.rich_console.print(f"  [dim]• models:[/dim] [cyan]{names}[/cyan]")
            self.rich_console.print(f"    [dim]Dockerfile:[/dim] {df_path}")
        self.rich_console.print(
            "[dim]  Provide GPU architecture via --additional-context, e.g.[/dim]"
        )
        self.rich_console.print(
            '[dim]  --additional-context \'{"docker_build_arg": '
            '{"MAD_SYSTEM_GPU_ARCHITECTURE": "gfx942"}}\'[/dim]\n'
        )

    def execute(
        self,
        registry: Optional[str] = None,
        clean_cache: bool = False,
        manifest_output: str = "build_manifest.json",
        batch_build_metadata: Optional[Dict] = None,
        use_image: Optional[str] = None,
        build_on_compute: bool = False,
    ) -> str:
        """
        Execute build workflow.

        Args:
            registry: Optional registry to push images to
            clean_cache: Whether to use --no-cache for Docker builds
            manifest_output: Output file for build manifest
            batch_build_metadata: Optional batch build metadata
            use_image: Pre-built Docker image to use (skip Docker build)
            build_on_compute: Build on SLURM compute node instead of login node

        Returns:
            Path to generated build_manifest.json

        Raises:
            DiscoveryError: If model discovery fails
            BuildError: If Docker build fails
        """
        # --dry-run only plans a local Docker build. These modes would still pull,
        # submit jobs or create environments, so refuse them rather than half-run.
        # `is True`: tests pass MagicMock args, whose attributes are truthy.
        if getattr(self.args, "dry_run", False) is True and (
            use_image or build_on_compute
        ):
            raise ConfigurationError(
                "--dry-run cannot be combined with --use-image or --build-on-compute",
                context=create_error_context(
                    operation="build",
                    component="BuildOrchestrator",
                ),
                suggestions=[
                    "--use-image has no build to plan; drop --dry-run",
                    "--build-on-compute submits a job; drop --dry-run",
                ],
            )

        # --use-image and --build-on-compute are mutually exclusive
        if use_image and build_on_compute:
            raise ConfigurationError(
                "--use-image and --build-on-compute cannot be used together",
                context=create_error_context(
                    operation="build",
                    component="BuildOrchestrator",
                ),
                suggestions=[
                    "Use --use-image to skip build and use an existing image",
                    "Use --build-on-compute to build on a compute node and push to registry",
                ],
            )

        # Handle bare-metal (conda) build: create conda envs, no Docker build.
        # platform "bare_metal" selects this path. Omitted platform stays Docker.
        from madengine.orchestration.platform import resolve_context_platform

        if resolve_context_platform(self.additional_context) == "bare_metal":
            if getattr(self.args, "dry_run", False) is True:
                raise ConfigurationError(
                    "--dry-run is not supported with platform bare_metal: "
                    "that build creates conda environments",
                    context=create_error_context(
                        operation="build",
                        component="BuildOrchestrator",
                    ),
                    suggestions=["Drop --dry-run, or use the Docker platform"],
                )
            return self._execute_bare_metal_build(manifest_output=manifest_output)

        # Handle pre-built image mode
        if use_image:
            # If use_image is "auto", resolve from model card
            if use_image == "auto":
                use_image = self._resolve_image_from_model_card()

            return self._execute_with_prebuilt_image(
                use_image=use_image,
                manifest_output=manifest_output,
            )

        # Handle build-on-compute mode
        if build_on_compute:
            return self._execute_build_on_compute(
                registry=registry,
                clean_cache=clean_cache,
                manifest_output=manifest_output,
                batch_build_metadata=batch_build_metadata,
            )

        # For normal build: check if slurm_multi launcher requires registry.
        # Discover models once here and reuse below for the actual build, so we
        # don't repeat dynamic get_models_json.py execution, MODEL_DIR copies,
        # or duplicate "Selected Models" output.
        _discovered_models = None
        _discovery_error: Optional[Exception] = None
        try:
            _disc = DiscoverModels(args=self.args)
            _discovered_models = _disc.run()
        except Exception as e:
            _discovery_error = e
            _discovered_models = []

        if _discovered_models:
            # When the discovered model card already declares an image via
            # env_vars.DOCKER_IMAGE_NAME, treat it as an implicit --use-image so
            # users do not have to repeat the image on the CLI for slurm_multi.
            slurm_multi_models = [
                m
                for m in _discovered_models
                if is_self_managed_launcher(
                    (m.get("distributed") or {}).get("launcher", "")
                )
            ]
            if slurm_multi_models and not registry:
                card_images = {
                    (m.get("env_vars") or {}).get("DOCKER_IMAGE_NAME", "")
                    for m in slurm_multi_models
                    if (m.get("env_vars") or {}).get("DOCKER_IMAGE_NAME")
                }
                if len(card_images) == 1:
                    implicit_image = next(iter(card_images))
                    # Reject "<supply-your-image>"-style markers here rather than
                    # letting them become the image name every compute node tries
                    # to pull.
                    self._reject_placeholder_image(
                        implicit_image,
                        [m.get("name", "unknown") for m in slurm_multi_models],
                    )
                    self.rich_console.print(
                        f"[dim]slurm_multi: no --registry/--use-image given; "
                        f"using DOCKER_IMAGE_NAME from model card -> {implicit_image}[/dim]"
                    )
                    return self._execute_with_prebuilt_image(
                        use_image=implicit_image,
                        manifest_output=manifest_output,
                    )
                # No card image (or divergent images across models): fall through to error.
            for model in _discovered_models:
                launcher = (model.get("distributed") or {}).get("launcher", "")
                if is_self_managed_launcher(launcher) and not registry:
                    model_name = model.get("name", "unknown")
                    raise ConfigurationError(
                        "slurm_multi launcher requires --registry or --use-image",
                        context=create_error_context(
                            operation="build",
                            component="BuildOrchestrator",
                            model_name=model_name,
                            additional_info={"launcher": launcher},
                        ),
                        suggestions=[
                            "Use --registry docker.io/myorg to push image (nodes will pull in parallel)",
                            "Use --use-image to use a pre-built image from registry",
                            "Use --build-on-compute --registry to build on compute and push",
                            "Or set DOCKER_IMAGE_NAME in the model card env_vars (auto-detected for slurm_multi)",
                        ],
                    )

        self.rich_console.print(f"\n[dim]{'=' * 60}[/dim]")
        self.rich_console.print("[bold blue]🔨 BUILD PHASE[/bold blue]")
        self.rich_console.print("[yellow](Build-only mode - no GPU detection)[/yellow]")
        self.rich_console.print(f"[dim]{'=' * 60}[/dim]\n")

        try:
            # Step 1: Discover models (reuse early discovery; retry only if it
            # failed or returned nothing, so a real discovery error still surfaces
            # as DiscoveryError rather than a swallowed Exception).
            self.rich_console.print("[bold cyan]🔍 Discovering models...[/bold cyan]")
            if _discovered_models:
                models = _discovered_models
            else:
                discover_models = DiscoverModels(args=self.args)
                models = discover_models.run()

            if not models:
                raise DiscoveryError(
                    "No models discovered",
                    context=create_error_context(
                        operation="discover_models",
                        component="BuildOrchestrator",
                        additional_info=(
                            {"early_discovery_error": str(_discovery_error)}
                            if _discovery_error
                            else None
                        ),
                    ),
                    suggestions=[
                        "Check if models.json exists",
                        "Verify --tags parameter is correct",
                        "Ensure model definitions have matching tags",
                    ],
                )

            self.rich_console.print(f"[green]✓ Found {len(models)} models[/green]\n")

            # Step 2: Per-model / per-Dockerfile MAD_SYSTEM_GPU_ARCHITECTURE hint (after discovery)
            builder = DockerBuilder(
                self.context,
                self.console,
                live_output=getattr(self.args, "live_output", False),
                dry_run=getattr(self.args, "dry_run", False) is True,
            )
            self._warn_if_mad_arch_unresolved_for_dockerfiles(models, builder)

            resolved_arch = self.context.ctx.get("docker_build_arg", {}).get(
                "MAD_SYSTEM_GPU_ARCHITECTURE"
            )
            if resolved_arch:
                self.rich_console.print(
                    f"[green]✓ MAD_SYSTEM_GPU_ARCHITECTURE resolved: {resolved_arch}[/green]\n"
                )

            # Step 3: Build Docker images
            self.rich_console.print(
                "[bold cyan]🏗️  Building Docker images...[/bold cyan]"
            )

            # Determine phase suffix for log files
            # Build phase always uses .build suffix to avoid conflicts with run logs
            phase_suffix = ".build"

            # Get target architectures from args if provided
            target_archs = getattr(self.args, "target_archs", [])
            if target_archs:
                processed_archs = []
                for arch_arg in target_archs:
                    # Split comma-separated values
                    processed_archs.extend(
                        [arch.strip() for arch in arch_arg.split(",") if arch.strip()]
                    )
                target_archs = processed_archs

            # Build all models (resilient to individual failures)
            build_summary = builder.build_all_models(
                models,
                self.credentials,
                clean_cache,
                registry,
                phase_suffix,
                batch_build_metadata=batch_build_metadata,
                target_archs=target_archs,
            )

            # Extract results
            failed_builds = build_summary.get("failed_builds", [])
            successful_builds = build_summary.get("successful_builds", [])

            # Report build results
            if len(successful_builds) > 0:
                self.rich_console.print(
                    f"\n[green]✓ Built {len(successful_builds)} images[/green]"
                )

            if len(failed_builds) > 0:
                self.rich_console.print(
                    f"[yellow]⚠️  {len(failed_builds)} model(s) failed to build:[/yellow]"
                )
                for failed in failed_builds:
                    model_name = failed.get("model", "unknown")
                    error_msg = failed.get("error", "unknown error")
                    self.rich_console.print(f"  [red]• {model_name}: {error_msg}[/red]")

            # Step 4: ALWAYS generate manifest (even with partial failures)
            self.rich_console.print(
                "\n[bold cyan]📄 Generating build manifest...[/bold cyan]"
            )
            builder.export_build_manifest(
                manifest_output, registry, batch_build_metadata
            )

            # Step 5: Save build summary to manifest
            self._save_build_summary(manifest_output, build_summary)

            # Step 6: Save deployment_config to manifest
            self._save_deployment_config(manifest_output)

            # Merge model card distributed/slurm config into deployment_config so
            # a slurm_multi launcher (or slurm.* fields) is visible at run time
            # even without --additional-context. See _merge_model_config_into_manifest.
            self._merge_model_config_into_manifest(manifest_output, models)

            self.rich_console.print(
                f"[green]✓ Build complete: {manifest_output}[/green]"
            )
            self.rich_console.print(f"[dim]{'=' * 60}[/dim]\n")

            # Step 7: Check if we should fail (only if ALL builds failed)
            if len(failed_builds) > 0:
                if len(successful_builds) == 0:
                    # All builds failed - this is critical
                    raise BuildError(
                        "All builds failed - no images available",
                        context=create_error_context(
                            operation="build_images",
                            component="BuildOrchestrator",
                        ),
                        suggestions=[
                            "Check Docker build logs in *.build.live.log files",
                            "Verify Dockerfile syntax",
                            "Ensure base images are accessible",
                        ],
                    )
                else:
                    # Partial success - log warning but don't raise
                    self.rich_console.print(
                        f"[yellow]⚠️  Warning: Partial build - "
                        f"{len(successful_builds)} succeeded, {len(failed_builds)} failed[/yellow]"
                    )

            return manifest_output

        except (DiscoveryError, BuildError):
            raise
        except Exception as e:
            context = create_error_context(
                operation="build_phase",
                component="BuildOrchestrator",
            )
            raise BuildError(
                f"Build phase failed: {e}",
                context=context,
                suggestions=[
                    "Check Docker daemon is running",
                    "Verify network connectivity for image pulls",
                    "Check disk space for Docker builds",
                ],
            ) from e

    def explain(self) -> List[Dict]:
        """Print how each selected model would be built, without building.

        For an ``image_spec`` card this is the backend Dockerfile and the resolved
        build plan; for any other card it is the hand-written Dockerfile.
        """
        models = DiscoverModels(args=self.args).run()
        builder = DockerBuilder(self.context, self.console)
        context_args = self.context.ctx.get("docker_build_arg", {})
        rows = []
        for model in models:
            spec = image_spec.effective_image_spec(model, self.context.ctx)
            for dockerfile in builder._get_dockerfiles_for_model(model):
                row = {"model": model["name"], "dockerfile": dockerfile}
                if spec:
                    plan = image_spec.resolve(
                        spec,
                        builder._infer_gpu_vendor_from_dockerfile(dockerfile),
                        context_args.get("MAD_SYSTEM_GPU_ARCHITECTURE"),
                        name=model["name"],
                    )
                    row["build_plan"] = plan.to_dict()
                    card_args = model.get("docker_build_arg") or {}
                    overridden = sorted(
                        k for k in plan.build_args
                        if k in context_args or k in card_args
                    )
                    if overridden:
                        row["build_plan"]["overridden_args"] = overridden
                rows.append(row)
        self.rich_console.print_json(json.dumps(rows))
        return rows

    def _execute_with_prebuilt_image(
        self,
        use_image: str,
        manifest_output: str = "build_manifest.json",
    ) -> str:
        """
        Generate manifest for a pre-built Docker image (skip Docker build).

        This is useful when using external images like:
        - lmsysorg/sglang:v0.5.2rc1-rocm700-mi30x
        - nvcr.io/nvidia/pytorch:24.01-py3

        Args:
            use_image: Pre-built Docker image name
            manifest_output: Output file for build manifest

        Returns:
            Path to generated build_manifest.json
        """
        self.rich_console.print(f"\n[dim]{'=' * 60}[/dim]")
        self.rich_console.print(
            "[bold blue]🔨 BUILD PHASE (Pre-built Image Mode)[/bold blue]"
        )
        self.rich_console.print(f"[cyan]Using pre-built image: {use_image}[/cyan]")
        self.rich_console.print(f"[dim]{'=' * 60}[/dim]\n")

        try:
            # Step 1: Discover models
            self.rich_console.print("[bold cyan]🔍 Discovering models...[/bold cyan]")
            discover_models = DiscoverModels(args=self.args)
            models = discover_models.run()

            if not models:
                raise DiscoveryError(
                    "No models discovered",
                    context=create_error_context(
                        operation="discover_models",
                        component="BuildOrchestrator",
                    ),
                    suggestions=[
                        "Check if models.json exists",
                        "Verify --tags parameter is correct",
                    ],
                )

            self.rich_console.print(f"[green]✓ Found {len(models)} models[/green]\n")

            # Step 2: Generate manifest with pre-built image
            self.rich_console.print(
                "[bold cyan]📄 Generating manifest for pre-built image...[/bold cyan]"
            )

            manifest = {
                # built_images and built_models MUST share the same key set so
                # ContainerRunner.run_models_from_manifest() can join them via
                # `built_models.get(image_name, {})`. Key both by model_name and
                # write one built_images entry per model (all pointing at the
                # same pre-built use_image) so multi-model --use-image runs work.
                "built_images": {},
                "built_models": {},
                "context": manifest_safe_context(getattr(self.context, "ctx", {})),
                "credentials_required": [],
                "summary": {
                    "successful_builds": [],
                    "failed_builds": [],
                    "total_build_time": 0,
                    "successful_pushes": [],
                    "failed_pushes": [],
                },
            }

            for model in models:
                model_name = model.get("name", "unknown")
                model_distributed = model.get("distributed", {})

                # Merge DOCKER_IMAGE_NAME into env_vars for parallel pull in run phase
                model_env_vars = model.get("env_vars", {}).copy()
                model_env_vars["DOCKER_IMAGE_NAME"] = use_image

                # `local_image: True` routes through the local-image branch in
                # ContainerRunner.run_models_from_manifest(), which uses
                # build_info["docker_image"] as run_image (and pulls it if not
                # present locally). Without this, the else branch would set
                # run_image = image_name -- which is now keyed by model_name --
                # and _resolve_docker_image() would fail to find any such image.
                manifest["built_images"][model_name] = {
                    "image_name": use_image,
                    "docker_image": use_image,
                    "local_image": True,
                    "dockerfile": "",
                    "build_time": 0,
                    "prebuilt": True,
                }

                # Start from the card, then overlay what this path computes. An explicit field
                # list silently dropped everything not named in it --
                # `additional_docker_run_options` among them, which is where a card declares
                # `--device=/dev/infiniband`, its cache mounts and its backend selection. The run
                # then proceeded against a different configuration than the card describes and
                # still labelled the results with that card.
                manifest["built_models"][model_name] = {
                    **model,
                    "name": model_name,
                    "image": use_image,
                    "docker_image": use_image,
                    "dockerfile": model.get("dockerfile", ""),
                    "scripts": model.get("scripts", ""),
                    "data": model.get("data", ""),
                    "n_gpus": model.get("n_gpus", "8"),
                    "owner": model.get("owner", ""),
                    "training_precision": model.get("training_precision", ""),
                    "multiple_results": model.get("multiple_results", ""),
                    "tags": model.get("tags", []),
                    # None (JSON null) = the card specified none; a card's -1 is
                    # a real value meaning "no timeout", not filler.
                    "timeout": model.get("timeout"),
                    "args": model.get("args", ""),
                    "slurm": model.get("slurm", {}),
                    "distributed": model_distributed,
                    "env_vars": model_env_vars,
                    "prebuilt": True,
                }
                manifest["summary"]["successful_builds"].append(model_name)

            # Save manifest
            with open(manifest_output, "w") as f:
                json.dump(manifest, f, indent=2)

            # Save deployment config
            self._save_deployment_config(manifest_output)

            # Merge model's distributed and slurm config into deployment_config.
            # This ensures launcher and slurm settings are in deployment_config even
            # if not in additional-context (see _merge_model_config_into_manifest).
            self._merge_model_config_into_manifest(manifest_output, models)

            self.rich_console.print(
                f"[green]✓ Generated manifest: {manifest_output}[/green]"
            )
            self.rich_console.print(f"  Pre-built image: {use_image}")
            self.rich_console.print(f"  Models: {len(models)}")
            self.rich_console.print(f"[dim]{'=' * 60}[/dim]\n")

            return manifest_output

        except (DiscoveryError, BuildError):
            raise
        except Exception as e:
            raise BuildError(
                f"Failed to generate manifest for pre-built image: {e}",
                context=create_error_context(
                    operation="prebuilt_manifest",
                    component="BuildOrchestrator",
                ),
            ) from e

    # Model cards ship DOCKER_IMAGE_NAME as an angle-bracketed placeholder
    # (e.g. "<supply-your-image>") to mark "you must supply this". A placeholder is
    # not a usable image reference, and silently accepting one produces a confusing
    # `docker pull <supply-your-image>` failure on every compute node instead of an
    # actionable message at submit time.
    @staticmethod
    def _is_placeholder_image(image: Optional[str]) -> bool:
        """Return True if the value is a fill-me-in marker rather than an image ref."""
        candidate = (image or "").strip()
        if not candidate:
            return True
        return candidate.startswith("<") or candidate.endswith(">")

    def _reject_placeholder_image(self, image: str, model_names: List[str]) -> None:
        """Raise a ConfigurationError if the resolved image is a placeholder."""
        if not self._is_placeholder_image(image):
            return
        raise ConfigurationError(
            f"Model card DOCKER_IMAGE_NAME is a placeholder, not an image: {image!r}",
            context=create_error_context(
                operation="resolve_image",
                component="BuildOrchestrator",
                additional_info={"image": image, "model_names": model_names},
            ),
            suggestions=[
                "Pass the real image explicitly: --use-image <registry>/<repo>:<tag>",
                "Or build and push from the model's dockerfile: --registry <registry>",
                "Or replace DOCKER_IMAGE_NAME in the model card env_vars with a real image",
            ],
        )

    def _resolve_image_from_model_card(self) -> str:
        """
        Resolve Docker image name from model card's DOCKER_IMAGE_NAME env var.

        This method discovers models and extracts the DOCKER_IMAGE_NAME from
        env_vars. If multiple models have different images, uses the first
        and prints a warning.

        Returns:
            Docker image name from model card

        Raises:
            ConfigurationError: If no DOCKER_IMAGE_NAME found in any model
        """
        self.rich_console.print(
            "[bold cyan]🔍 Auto-detecting image from model card...[/bold cyan]"
        )

        # Discover models to get their env_vars
        discover_models = DiscoverModels(args=self.args)
        models = discover_models.run()

        if not models:
            raise ConfigurationError(
                "No models discovered for image auto-detection",
                context=create_error_context(
                    operation="resolve_image",
                    component="BuildOrchestrator",
                ),
                suggestions=[
                    "Specify image name explicitly with --use-image <image>",
                    "Check if models.json exists",
                    "Verify --tags parameter is correct",
                ],
            )

        # Collect DOCKER_IMAGE_NAME from all models
        images_found = {}
        for model in models:
            model_name = model.get("name", "unknown")
            env_vars = model.get("env_vars", {})
            docker_image = env_vars.get("DOCKER_IMAGE_NAME")

            if docker_image:
                images_found[model_name] = docker_image

        if not images_found:
            model_names = [m.get("name", "unknown") for m in models]
            raise ConfigurationError(
                "No DOCKER_IMAGE_NAME found in model card env_vars",
                context=create_error_context(
                    operation="resolve_image",
                    component="BuildOrchestrator",
                    additional_info={"model_names": model_names},
                ),
                suggestions=[
                    "Add DOCKER_IMAGE_NAME to model's env_vars in models.json",
                    "Specify image name explicitly with --use-image <image>",
                    'Example: "env_vars": {"DOCKER_IMAGE_NAME": "myimage:tag"}',
                ],
            )

        # Use first model's image
        first_model = list(images_found.keys())[0]
        resolved_image = images_found[first_model]

        # Warn if multiple models have different images
        unique_images = set(images_found.values())
        if len(unique_images) > 1:
            self.rich_console.print(
                f"[yellow]⚠️  Warning: Multiple models have different DOCKER_IMAGE_NAME values:[/yellow]"
            )
            for model_name, image in images_found.items():
                self.rich_console.print(f"   - {model_name}: {image}")
            self.rich_console.print(
                f"[yellow]   Using image from '{first_model}': {resolved_image}[/yellow]\n"
            )
        else:
            self.rich_console.print(
                f"[green]✓ Auto-detected image: {resolved_image}[/green]\n"
            )

        self._reject_placeholder_image(resolved_image, list(images_found))

        return resolved_image

    def _execute_build_on_compute(
        self,
        registry: Optional[str] = None,
        clean_cache: bool = False,
        manifest_output: str = "build_manifest.json",
        batch_build_metadata: Optional[Dict] = None,
    ) -> str:
        """
        Execute Docker build on a SLURM compute node and push to registry.

        Build workflow:
        1. Build on 1 compute node only
        2. Push image to registry
        3. Store registry image name in manifest
        4. Run phase will pull image in parallel on all nodes

        Args:
            registry: Registry to push images to (REQUIRED)
            clean_cache: Whether to use --no-cache for Docker builds
            manifest_output: Output file for build manifest
            batch_build_metadata: Optional batch build metadata

        Returns:
            Path to generated build_manifest.json
        """
        import glob
        import os
        import subprocess

        self.rich_console.print(f"\n[dim]{'=' * 60}[/dim]")
        self.rich_console.print(
            "[bold blue]🔨 BUILD PHASE (Compute Node Mode)[/bold blue]"
        )
        self.rich_console.print(
            "[cyan]Building on 1 compute node, pushing to registry...[/cyan]"
        )
        self.rich_console.print(f"[dim]{'=' * 60}[/dim]\n")

        # registry is required for the build-on-compute flow (it must be pushed somewhere
        # so the run phase on other nodes can pull it). The signature accepts Optional[str]
        # to keep the call-site signature flexible, but we must reject None up front.
        if not registry:
            raise ConfigurationError(
                "Registry is required for --build-on-compute (image must be pushed for run-phase pull).",
                context=create_error_context(
                    operation="build_on_compute",
                    component="BuildOrchestrator",
                ),
                suggestions=[
                    "Pass --registry <host[/path]> on the build CLI",
                    'Or set "registry" in the model card / additional-context',
                ],
            )

        # Normalize and validate --registry input shape.
        #
        # Downstream code derives the registry HOST from `registry.split("/")[0]`
        # (used as the `docker login <host>` argument). Users routinely pass
        # Dockerhub-shorthand like `rocm/pytorch-private` without the
        # `docker.io/` prefix, and that would `docker login rocm` -> DNS NXDOMAIN.
        #
        # Auto-prepend `docker.io/` when the first path segment doesn't look
        # like an FQDN/host:port. Then validate the resulting first segment is
        # a plausible host (contains '.' or ':' or is 'localhost'), and reject
        # otherwise with an actionable error.
        _registry_invalid_msg = lambda r, fs: ConfigurationError(  # noqa: E731
            f"Invalid --registry value: {r!r}. "
            + (
                f"First segment '{fs}' is not a valid registry host."
                if fs
                else "Registry value is empty after whitespace/trailing-slash trim."
            ),
            context=create_error_context(
                operation="build_on_compute",
                component="BuildOrchestrator",
                additional_info={"registry": r},
            ),
            suggestions=[
                "Dockerhub: --registry docker.io/<namespace>(/<repo>)",
                "GHCR:      --registry ghcr.io/<owner>(/<repo>)",
                "Quay:      --registry quay.io/<namespace>(/<repo>)",
                "NGC:       --registry nvcr.io/<org>(/<team>)",
                "Self-hosted: --registry <fqdn>(:<port>)(/<path>)",
                "Local:     --registry localhost:5000(/<path>)",
            ],
        )
        normalized = registry.strip().rstrip("/")
        if not normalized:
            raise _registry_invalid_msg(registry, "")
        first_seg = normalized.split("/", 1)[0]
        # Reject blatantly invalid characters BEFORE the auto-prepend step,
        # because auto-prepend would overwrite first_seg to "docker.io" and
        # mask path-side garbage. `@` and whitespace are never valid in a
        # Dockerhub-style namespace/repo; subtler cases (uppercase letters,
        # other illegal chars deeper in the path) get caught later by
        # `docker push` itself.
        if " " in normalized or "@" in normalized:
            raise _registry_invalid_msg(registry, first_seg)
        looks_like_host = (
            "." in first_seg or ":" in first_seg or first_seg == "localhost"
        )
        if not looks_like_host:
            # Treat as Dockerhub shorthand: prepend docker.io/.
            self.rich_console.print(
                f"  [dim]Registry: {registry!r} has no host segment; "
                f"auto-prefixing 'docker.io/' (treat as Dockerhub).[/dim]"
            )
            normalized = f"docker.io/{normalized}"
            first_seg = "docker.io"
        if not first_seg:
            raise _registry_invalid_msg(registry, first_seg)
        if normalized != registry:
            registry = normalized

        # Discover models first to get SLURM config from model card
        self.rich_console.print("[bold cyan]🔍 Discovering models...[/bold cyan]")
        discover_models = DiscoverModels(args=self.args)
        models = discover_models.run()

        if not models:
            raise DiscoveryError(
                "No models discovered for build-on-compute",
                context=create_error_context(
                    operation="build_on_compute",
                    component="BuildOrchestrator",
                ),
                suggestions=[
                    "Check if models.json exists",
                    "Verify --tags parameter is correct",
                ],
            )

        # SLURM config is derived from the first model card + --additional-context overrides.
        # All models are built in a single sbatch job, so one SLURM config applies to all.
        first_model = models[0]
        model_slurm_config = first_model.get("slurm", {})
        # self.additional_context is post-ConfigLoader, so it carries preset defaults
        # (e.g. nodes=1) alongside anything the user actually passed. Only the keys
        # captured before defaulting may outrank the model card — otherwise a preset
        # default silently beats a declared slurm.* field. Same precedence rule as
        # _merge_model_config_into_manifest.
        context_slurm_config = self.additional_context.get("slurm", {})
        slurm_config = {
            **context_slurm_config,
            **{
                key: value
                for key, value in model_slurm_config.items()
                if key not in self._original_user_slurm_keys
            },
        }

        self.rich_console.print(f"[green]✓ Found {len(models)} model(s)[/green]\n")
        self.rich_console.print(
            "[bold cyan]📋 SLURM Configuration (merged):[/bold cyan]"
        )
        if model_slurm_config:
            self.rich_console.print(
                f"  [dim]From model card:[/dim] {list(model_slurm_config.keys())}"
            )
        if self._original_user_slurm_keys:
            self.rich_console.print(
                f"  [dim]From --additional-context (overrides):[/dim] "
                f"{sorted(self._original_user_slurm_keys)}"
            )

        # Validate required fields
        partition = slurm_config.get("partition")
        if not partition:
            raise ConfigurationError(
                "Missing required SLURM field: partition",
                context=create_error_context(
                    operation="build_on_compute",
                    component="BuildOrchestrator",
                ),
                suggestions=[
                    'Add "partition" to model card\'s slurm section',
                    'Or specify via --additional-context \'{"slurm": {"partition": "gpu"}}\'',
                ],
            )

        reservation = slurm_config.get("reservation", "")
        time_limit = slurm_config.get("time", "02:00:00")
        # The build job is submitted under the same account and QoS as the run job (the
        # job template and the slurm_multi wrapper both honour them): on a cluster whose
        # default QoS cannot get a node, a build without them was refused while the run
        # would have been accepted. A build needs no GPUs, so it requests none unless
        # build_gpus_per_node is set -- for schedulers that refuse a job without a GPU
        # request (e.g. Spur).
        build_directives = []
        if slurm_config.get("account"):
            build_directives.append(f"#SBATCH --account={slurm_config['account']}")
        if slurm_config.get("qos"):
            build_directives.append(f"#SBATCH --qos={slurm_config['qos']}")
        if slurm_config.get("build_gpus_per_node"):
            build_directives.append(f"#SBATCH --gpus-per-node={slurm_config['build_gpus_per_node']}")

        self.rich_console.print(f"  Partition: {partition}")
        self.rich_console.print(f"  Time limit: {time_limit}")
        if reservation:
            self.rich_console.print(f"  Reservation: {reservation}")
        self.rich_console.print("")

        # Validate registry credentials
        self.rich_console.print("[bold cyan]🔐 Registry Configuration:[/bold cyan]")
        self.rich_console.print(f"  Registry: {registry}")

        # Check for credentials - either from environment or credential.json
        dockerhub_user = os.environ.get("MAD_DOCKERHUB_USER", "")
        dockerhub_password = os.environ.get("MAD_DOCKERHUB_PASSWORD", "")

        # Try to load from credential.json if env vars not set
        credential_file = Path("credential.json")
        if not dockerhub_user and credential_file.exists():
            try:
                with open(credential_file) as f:
                    creds = json.load(f)
                    dockerhub_creds = creds.get("dockerhub", {})
                    if _usable_credentials(dockerhub_creds):
                        dockerhub_user = str(dockerhub_creds.get("username") or "")
                        dockerhub_password = str(dockerhub_creds.get("password") or "")
                        self.rich_console.print(
                            "  Credentials: Found in credential.json"
                        )
            except (json.JSONDecodeError, IOError) as e:
                self.rich_console.print(
                    f"  [yellow]Warning: Could not read credential.json: {e}[/yellow]"
                )
        elif dockerhub_user:
            self.rich_console.print(
                f"  Credentials: Found in environment (MAD_DOCKERHUB_USER)"
            )

        # Determine if registry requires authentication
        public_registries = ["docker.io", "ghcr.io", "gcr.io", "quay.io", "nvcr.io"]
        registry_lower = registry.lower() if registry else ""

        # For docker.io pushes, authentication is always required
        # Per-registry guidance for the missing-credentials error message.
        # Today only Docker Hub credentials (MAD_DOCKERHUB_USER/PASSWORD or credential.json)
        # are wired into this code path, but the error suggestion should at least name the
        # right token type for ghcr.io / quay.io / nvcr.io / gcr.io users.
        _registry_hints = {
            "docker.io": [
                "Set environment variables: MAD_DOCKERHUB_USER and MAD_DOCKERHUB_PASSWORD",
                'Or create credential.json: {"dockerhub": {"username": "...", "password": "..."}}',
                "For Docker Hub, use a Personal Access Token (PAT) as password",
                "Example: export MAD_DOCKERHUB_USER=myuser",
                "Example: export MAD_DOCKERHUB_PASSWORD=dckr_pat_xxxxx",
            ],
            "ghcr.io": [
                "GitHub Container Registry: use a GitHub PAT with read:packages (and write:packages to push)",
                "Set MAD_DOCKERHUB_USER=<github-username>, MAD_DOCKERHUB_PASSWORD=<ghp_xxx>",
            ],
            "gcr.io": [
                "Google Container Registry: use a service-account JSON key as password",
                'Set MAD_DOCKERHUB_USER=_json_key, MAD_DOCKERHUB_PASSWORD="$(cat key.json)"',
            ],
            "quay.io": [
                "Quay.io: use a robot account or encrypted password",
                "Set MAD_DOCKERHUB_USER=<robot-account>, MAD_DOCKERHUB_PASSWORD=<robot-token>",
            ],
            "nvcr.io": [
                "NVIDIA NGC: use $oauthtoken as username and an NGC API key as password",
                "Set MAD_DOCKERHUB_USER=\\$oauthtoken, MAD_DOCKERHUB_PASSWORD=<ngc-api-key>",
            ],
        }
        _matched_hints = next(
            (
                hints
                for reg_key, hints in _registry_hints.items()
                if reg_key in registry_lower
            ),
            _registry_hints["docker.io"],
        )
        if any(pub_reg in registry_lower for pub_reg in public_registries):
            if not dockerhub_user or not dockerhub_password:
                # An existing `docker login` (e.g. an organisation access token)
                # is a valid substitute for explicit credentials, so do not hard
                # fail on it. The generated sbatch script already falls back to
                # "assume pre-authenticated" when no credentials are supplied.
                if has_ambient_docker_auth(registry.split("/")[0]):
                    self.rich_console.print(
                        "  [yellow]Auth: No explicit credentials; relying on the "
                        "existing docker login[/yellow]"
                    )
                    self.rich_console.print(
                        "  [dim]Note: this login was detected on the submit node. "
                        "The compute node only shares it if $HOME (or $DOCKER_CONFIG) "
                        "is on shared storage.[/dim]"
                    )
                else:
                    raise ConfigurationError(
                        f"Registry credentials required for pushing to {registry}",
                        context=create_error_context(
                            operation="build_on_compute",
                            component="BuildOrchestrator",
                            additional_info={"registry": registry},
                        ),
                        suggestions=_matched_hints
                        + ["Or run `docker login` on the build node"],
                    )
            else:
                self.rich_console.print(f"  Auth: Will login to registry before push")
        else:
            # Private/internal registry - may not need auth
            self.rich_console.print(
                f"  Auth: Private registry (auth may not be required)"
            )

        self.rich_console.print("")

        # Check if we're inside an existing allocation
        inside_allocation = os.environ.get("SLURM_JOB_ID") is not None
        existing_job_id = os.environ.get("SLURM_JOB_ID", "")

        # Determine registry host for docker login (shared across all models)
        registry_host = registry.split("/")[0] if "/" in registry else registry
        registry_parts = registry.replace("docker.io/", "").split("/")

        # Collect per-model build data (Dockerfile, image names) for all discovered models
        per_model_data: List[Dict] = []
        self.rich_console.print("[bold cyan]🐳 Docker Configuration:[/bold cyan]")
        for model in models:
            model_name = model.get("name", "unknown")
            dockerfile = model.get("dockerfile", "")
            # An image_spec card builds the Dockerfile madengine generates for it
            # (under .madengine/build/ of this directory, which the compute node
            # shares with the submit node), with the same MAD_BUILD_PLAN arg as a
            # local build.
            card_spec = image_spec.effective_image_spec(model, self.context.ctx)
            spec_plan = None
            if card_spec:
                spec_plan = image_spec.resolve(
                    card_spec,
                    "AMD",
                    (self.context.ctx.get("docker_build_arg") or {}).get(
                        "MAD_SYSTEM_GPU_ARCHITECTURE"
                    )
                    or (model.get("docker_build_arg") or {}).get(
                        "MAD_SYSTEM_GPU_ARCHITECTURE"
                    ),
                    name=model_name,
                )
                dockerfile = spec_plan.dockerfile_prefix
            dockerfile_path = ""
            for pattern in [
                f"{dockerfile}.ubuntu.amd.Dockerfile",
                f"{dockerfile}.Dockerfile",
                f"{dockerfile}",
            ]:
                matches = glob.glob(pattern)
                if matches:
                    dockerfile_path = matches[0]
                    break
            if not dockerfile_path:
                raise ConfigurationError(
                    f"Dockerfile not found for model {model_name}",
                    context=create_error_context(
                        operation="build_on_compute",
                        component="BuildOrchestrator",
                        additional_info={"dockerfile": dockerfile},
                    ),
                    suggestions=[
                        f"Check if {dockerfile}.ubuntu.amd.Dockerfile exists",
                        "Verify the dockerfile path in models.json",
                    ],
                )
            # Docker repository names must be lowercase; cover the edge case where the
            # Dockerfile filename is just `Dockerfile` (no suffix to strip).
            dockerfile_basename = (
                Path(dockerfile_path)
                .name.replace(".Dockerfile", "")
                .replace(".ubuntu.amd", "")
            )
            # Cards discovered under scripts/<dir>/ are named "<dir>/<name>", and an
            # image tag cannot contain a slash.
            image_model_name = model_name.replace("/", "_")
            local_image_name = f"ci-{image_model_name}_{dockerfile_basename}".lower()
            if len(registry_parts) >= 2:
                registry_image_name = f"{registry}:{image_model_name}"
            else:
                registry_image_name = f"{registry}/{image_model_name}:latest"
            # Build args as the local build passes them (DockerBuilder.build_image):
            # --additional-context docker_build_arg, then the card's own docker_build_arg
            # for keys the context does not set.
            build_arg = dict(self.context.ctx.get("docker_build_arg", {}) or {})
            for card_arg, card_value in (model.get("docker_build_arg") or {}).items():
                build_arg.setdefault(card_arg, card_value)
            if spec_plan:
                # Lowest layer, as in DockerBuilder.build_image: context and card win.
                for plan_arg, plan_value in spec_plan.build_args.items():
                    build_arg.setdefault(plan_arg, plan_value)
            build_arg_flags = " ".join(
                f"--build-arg {shlex.quote(str(k))}={shlex.quote(str(v))}"
                for k, v in build_arg.items()
            )
            self.rich_console.print(
                f"  {model_name}: {dockerfile_path} -> {registry_image_name}"
            )
            if build_arg:
                self.rich_console.print(f"    build args: {build_arg_flags}")
            per_model_data.append(
                {
                    "model": model,
                    "model_name": model_name,
                    "dockerfile_path": dockerfile_path,
                    "local_image_name": local_image_name,
                    "registry_image_name": registry_image_name,
                    "build_arg_flags": build_arg_flags,
                    "build_plan": spec_plan.to_dict() if spec_plan else None,
                }
            )
        self.rich_console.print("")

        # Shell-quote values that end up inside bash commands (defense-in-depth,
        # consistent with _run_self_managed and the v2.0.3 shlex hardening pass).
        registry_host_q = shlex.quote(str(registry_host))
        cwd_q = shlex.quote(str(Path.cwd().absolute()))
        no_cache_flag = "--no-cache" if clean_cache else ""

        # Build one build+tag+push block per model, all in a single sbatch job.
        build_steps = ""
        for idx, pmd in enumerate(per_model_data, start=1):
            # All values destined for the bash script are shell-quoted, including
            # those embedded only in echo lines: a `"` or `$` in model_name or
            # dockerfile_path would otherwise break the surrounding bash string
            # or trigger expansion. The leading comment line is the only raw
            # interpolation; `#` starts a shell comment so its contents are
            # ignored by bash regardless of metacharacters.
            local_q = shlex.quote(str(pmd["local_image_name"]))
            reg_img_q = shlex.quote(str(pmd["registry_image_name"]))
            df_q = shlex.quote(str(pmd["dockerfile_path"]))
            model_q = shlex.quote(str(pmd["model_name"]))
            build_steps += f"""
# --- Model {idx}/{len(per_model_data)} ---
echo "=== Building" {model_q} "==="
echo "Dockerfile:" {df_q}
echo "Local image:" {local_q}
docker build --network=host -t {local_q} {no_cache_flag} {pmd["build_arg_flags"]} --pull -f {df_q} ./docker 2>&1
BUILD_RC=$?
if [ $BUILD_RC -ne 0 ]; then
    echo "❌ Docker build FAILED for" {model_q} "(exit $BUILD_RC)"
    exit $BUILD_RC
fi
echo "✅ Build OK:" {model_q}
echo "Tagging:" {local_q} "->" {reg_img_q}
docker tag {local_q} {reg_img_q}
echo "Pushing:" {reg_img_q}
docker push {reg_img_q} 2>&1
PUSH_RC=$?
if [ $PUSH_RC -ne 0 ]; then
    echo "❌ Docker push FAILED for" {model_q} "(exit $PUSH_RC)"
    exit $PUSH_RC
fi
echo "✅ Push OK:" {reg_img_q}
echo ""
"""

        # Build script content — runs on 1 compute node, builds+pushes all models.
        # The node may not have madengine imported, so the template check is
        # inlined from the same pattern _usable_credentials uses.
        read_user = shlex.quote(_dockerhub_field_reader("username"))
        read_pass = shlex.quote(_dockerhub_field_reader("password"))
        build_script_content = f"""#!/bin/bash
#SBATCH --job-name=madengine-build
#SBATCH --partition={partition}
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --time={time_limit}
{f'#SBATCH --reservation={reservation}' if reservation else ''}
{chr(10).join(build_directives)}
#SBATCH --output=madengine_build_%j.out
#SBATCH --error=madengine_build_%j.err

echo "============================================================"
echo "=== MADENGINE BUILD ON COMPUTE NODE ==="
echo "============================================================"
echo "Job ID: $SLURM_JOB_ID"
echo "Build Node: $(hostname)"
echo "Registry: {registry}"
echo ""

# Change to submission directory
cd {cwd_q}

# Step 0: Docker login for registry push
echo "=== Step 0: Docker Registry Authentication ==="
DOCKER_USER="${{MAD_DOCKERHUB_USER:-}}"
DOCKER_PASS="${{MAD_DOCKERHUB_PASSWORD:-}}"

if [ -z "$DOCKER_USER" ] && [ -f "credential.json" ]; then
    echo "Reading credentials from credential.json..."
    # Blank and template values (your-docker-username) are not a login.
    DOCKER_USER=$(python3 -c {read_user} 2>/dev/null || echo "")
    DOCKER_PASS=$(python3 -c {read_pass} 2>/dev/null || echo "")
fi

if [ -n "$DOCKER_USER" ] && [ -n "$DOCKER_PASS" ]; then
    echo "Logging in as $DOCKER_USER..."
    echo "$DOCKER_PASS" | docker login {registry_host_q} -u "$DOCKER_USER" --password-stdin
    LOGIN_RC=$?
    if [ $LOGIN_RC -ne 0 ]; then
        echo "❌ Docker login FAILED (exit $LOGIN_RC)"
        exit $LOGIN_RC
    fi
    echo "✅ Docker login SUCCESS"
else
    echo "No credentials found - assuming public registry or pre-authenticated"
fi
echo ""

# Steps 1-N: Build, tag, and push each model image
{build_steps}
echo "============================================================"
echo "✅ ALL BUILDS COMPLETE"
echo "============================================================"
echo "Build Node: $(hostname)"
echo "Run phase will pull images in parallel on all nodes."
echo "============================================================"

exit 0
"""

        build_script_path = Path("madengine_build_job.sh")
        build_script_path.write_text(build_script_content)
        build_script_path.chmod(0o755)

        if inside_allocation:
            self.rich_console.print(
                f"[cyan]Running build via srun (inside allocation {existing_job_id})...[/cyan]"
            )
            cmd = ["srun", "-N1", "--ntasks=1", "bash", str(build_script_path)]
        else:
            self.rich_console.print("[cyan]Submitting build job via sbatch...[/cyan]")
            cmd = ["sbatch", "--wait", str(build_script_path)]

        self.rich_console.print(f"  Build script: {build_script_path}")
        self.rich_console.print(f"  Command: {' '.join(cmd)}")
        self.rich_console.print("")

        try:
            result = subprocess.run(
                cmd,
                capture_output=False,
                text=True,
            )

            if result.returncode != 0:
                raise BuildError(
                    f"Build on compute node failed with exit code {result.returncode}",
                    context=create_error_context(
                        operation="build_on_compute",
                        component="BuildOrchestrator",
                    ),
                    suggestions=[
                        "Check the build log files (madengine_build_*.out/err)",
                        "Verify SLURM partition and reservation settings",
                        "Ensure Docker is available on compute nodes",
                        "Verify registry credentials are configured",
                    ],
                )

            # Generate manifest keyed by model_name — same shape as _execute_with_prebuilt_image
            # so ContainerRunner.run_models_from_manifest() can join via built_models.get(key).
            self.rich_console.print(
                f"\n[bold cyan]📄 Generating manifest...[/bold cyan]"
            )

            built_images: Dict = {}
            built_models: Dict = {}
            for pmd in per_model_data:
                mn = pmd["model_name"]
                rim = pmd["registry_image_name"]
                m = pmd["model"]
                built_images[mn] = {
                    "image_name": rim,
                    "docker_image": rim,
                    "local_image": pmd["local_image_name"],
                    "dockerfile": pmd["dockerfile_path"],
                    "build_time": 0,
                    "built_on_compute": True,
                    "registry": registry,
                }
                if pmd["build_plan"]:
                    built_images[mn]["build_plan"] = pmd["build_plan"]
                built_models[mn] = {
                    "name": mn,
                    "image": rim,
                    "docker_image": rim,
                    "dockerfile": pmd["dockerfile_path"],
                    "scripts": m.get("scripts", ""),
                    "data": m.get("data", ""),
                    "n_gpus": m.get("n_gpus", "8"),
                    "tags": m.get("tags", []),
                    # Same field set as _execute_with_prebuilt_image: without this a
                    # model card's declared results CSV is lost, and the run falls
                    # back to log scraping with nothing to scrape.
                    "multiple_results": m.get("multiple_results", ""),
                    "slurm": slurm_config,
                    "distributed": m.get("distributed", {}),
                    "env_vars": {**m.get("env_vars", {}), "DOCKER_IMAGE_NAME": rim},
                    "built_on_compute": True,
                }

            manifest = {
                "built_images": built_images,
                "built_models": built_models,
                "context": manifest_safe_context(getattr(self.context, "ctx", {})),
                "deployment_config": {
                    "slurm": slurm_config,
                    "distributed": first_model.get("distributed", {}),
                },
                "credentials_required": [],
                "summary": {
                    "successful_builds": list(built_models.keys()),
                    "failed_builds": [],
                    "total_build_time": 0,
                    "successful_pushes": [
                        pmd["registry_image_name"] for pmd in per_model_data
                    ],
                    "failed_pushes": [],
                },
            }

            with open(manifest_output, "w") as f:
                json.dump(manifest, f, indent=2)

            # Route this path through the same model-field/provenance handling as the
            # other build paths, so a model card's distributed.* lands in
            # deployment_config and "_explicit_slurm_keys" records which slurm.* keys
            # were really set (vs. a ConfigLoader preset default). Without it, run
            # would infer explicitness from the persisted keys and let a default
            # nodes=1 outrank the card's distributed.nnodes.
            self._merge_model_config_into_manifest(manifest_output, models)

            self.rich_console.print(f"[green]✓ Build completed on compute node[/green]")
            for pmd in per_model_data:
                self.rich_console.print(
                    f"[green]✓ Image pushed: {pmd['registry_image_name']}[/green]"
                )
            self.rich_console.print(f"[green]✓ Manifest: {manifest_output}[/green]")
            self.rich_console.print(f"[dim]{'=' * 60}[/dim]\n")

            return manifest_output

        except subprocess.TimeoutExpired:
            raise BuildError(
                "Build on compute node timed out",
                context=create_error_context(
                    operation="build_on_compute",
                    component="BuildOrchestrator",
                ),
            )
        except (DiscoveryError, ConfigurationError, BuildError):
            raise
        except Exception as e:
            raise BuildError(
                f"Failed to build on compute node: {e}",
                context=create_error_context(
                    operation="build_on_compute",
                    component="BuildOrchestrator",
                ),
            ) from e

    def _execute_bare_metal_build(
        self, manifest_output: str = "build_manifest.json"
    ) -> str:
        """Create conda environments for discovered models (no Docker build).

        The conda env replaces the Docker image as the dependency-isolation unit.
        For each model this creates/updates the env (via CondaEnvManager) and
        writes a synthetic manifest whose entries mark ``bare_metal: True`` so the
        run phase routes to BareMetalRunner.
        """
        from madengine.execution.conda_env import CondaEnvManager
        from madengine.utils.gpu_validator import (
            GPUInstallationError,
            validate_gpu_installation,
        )

        self.rich_console.print(f"\n[dim]{'=' * 60}[/dim]")
        self.rich_console.print(
            "[bold blue]🔨 BUILD PHASE (Bare-Metal / Conda)[/bold blue]"
        )
        self.rich_console.print(f"[dim]{'=' * 60}[/dim]\n")

        bm_config = self.additional_context.get("conda", {}) or {}

        # Preflight: bare-metal runs the workload directly on the host, so the
        # GPU driver/runtime must be healthy before we spend time solving conda
        # envs.
        self.context.init_gpu_context()
        gpu_vendor = self.context.ctx.get("gpu_vendor")
        gpu_arch = (self.context.ctx.get("docker_env_vars") or {}).get(
            "MAD_SYSTEM_GPU_ARCHITECTURE"
        )
        rocm_path = getattr(self.context, "_rocm_path", None)
        self.rich_console.print(
            "[bold cyan]🔍 Validating GPU installation...[/bold cyan]"
        )
        try:
            validate_gpu_installation(
                rocm_path=rocm_path,
                raise_on_error=True,
            )
        except GPUInstallationError as gpu_err:
            raise BuildError(
                str(gpu_err),
                context=create_error_context(
                    operation="bare_metal_build",
                    component="BuildOrchestrator",
                ),
                suggestions=[
                    "Check that GPU drivers and the ROCm/CUDA runtime are installed",
                    "Verify ROCM_PATH points at a valid ROCm installation (AMD)",
                ],
            ) from gpu_err
        self.rich_console.print("[green]✓ GPU installation validated[/green]\n")

        self.rich_console.print("[bold cyan]🔍 Discovering models...[/bold cyan]")
        discover_models = DiscoverModels(args=self.args)
        models = discover_models.run()
        if not models:
            raise DiscoveryError(
                "No models discovered for bare-metal build",
                context=create_error_context(
                    operation="bare_metal_build",
                    component="BuildOrchestrator",
                ),
                suggestions=[
                    "Check if models.json exists",
                    "Verify --tags parameter is correct",
                ],
            )
        self.rich_console.print(f"[green]✓ Found {len(models)} model(s)[/green]\n")

        conda = CondaEnvManager(
            console=self.console,
            bm_config=bm_config,
            gpu_vendor=gpu_vendor,
            gpu_arch=gpu_arch,
        )

        manifest = {
            "built_images": {},
            "built_models": {},
            "context": self.context.ctx if hasattr(self.context, "ctx") else {},
            "bare_metal": True,
            "credentials_required": [],
            "summary": {
                "successful_builds": [],
                "failed_builds": [],
                "total_build_time": 0,
                "successful_pushes": [],
                "failed_pushes": [],
            },
        }

        for model in models:
            model_name = model.get("name", "unknown")
            try:
                import time

                build_started = time.time()
                env_name = conda.create_or_update(model)
                build_duration = round(time.time() - build_started, 2)
            except Exception as e:
                self.rich_console.print(
                    f"[red]✗ Conda env setup failed for {model_name}: {e}[/red]"
                )
                manifest["summary"]["failed_builds"].append(
                    {"model": model_name, "error": str(e)}
                )
                continue

            manifest["built_images"][model_name] = {
                "docker_image": "",
                "dockerfile": "N/A (bare-metal mode)",
                "build_status": "SUCCESS",
                "build_time": build_duration,
                "build_duration": build_duration,
                "bare_metal": True,
                "conda_env": env_name,
            }

            data_field = model.get("data", [])
            if isinstance(data_field, list):
                data_str = ",".join(data_field) if data_field else ""
            else:
                data_str = data_field if data_field else ""

            manifest["built_models"][model_name] = {
                "name": model_name,
                "tags": model.get("tags", []),
                "scripts": model.get("scripts", ""),
                "n_gpus": model.get("n_gpus", "1"),
                "owner": model.get("owner", ""),
                "training_precision": model.get("training_precision", ""),
                "args": model.get("args", ""),
                "timeout": model.get("timeout", None),
                "data": data_str,
                "cred": model.get("cred", ""),
                "multiple_results": model.get("multiple_results", ""),
                "skip_gpu_arch": model.get("skip_gpu_arch", []),
                "env_vars": model.get("env_vars", {}),
                "conda_env": env_name,
                "environment_file": model.get("environment_file", ""),
                "requirements_file": model.get("requirements_file", ""),
                "python_version": model.get("python_version", ""),
                "setup_script": model.get("setup_script", ""),
                "rocm": model.get("rocm", {}),
                "distributed": model.get("distributed", {}),
                "bare_metal": True,
            }
            manifest["summary"]["successful_builds"].append(model_name)
            self.rich_console.print(
                f"[green]✓ {model_name} -> conda env '{env_name}'[/green]"
            )

        with open(manifest_output, "w") as f:
            json.dump(manifest, f, indent=2)

        self._save_deployment_config(manifest_output)

        if not manifest["summary"]["successful_builds"]:
            raise BuildError(
                "All bare-metal env setups failed - no models ready to run",
                context=create_error_context(
                    operation="bare_metal_build",
                    component="BuildOrchestrator",
                ),
                suggestions=[
                    "Check conda/mamba is installed and on PATH",
                    "Verify environment_file / setup_script paths in models.json",
                ],
            )

        self.rich_console.print(
            f"[green]✓ Bare-metal build complete: {manifest_output}[/green]"
        )
        self.rich_console.print(f"[dim]{'=' * 60}[/dim]\n")
        return manifest_output

    def _save_build_summary(self, manifest_file: str, build_summary: Dict):
        """Save build summary to manifest for display purposes."""
        try:
            with open(manifest_file, "r") as f:
                manifest = json.load(f)

            # Add summary to manifest
            manifest["summary"] = build_summary

            with open(manifest_file, "w") as f:
                json.dump(manifest, f, indent=2)

        except Exception as e:
            self.rich_console.print(
                f"[yellow]Warning: Could not save build summary: {e}[/yellow]"
            )

    def _merge_model_config_into_manifest(self, manifest_output: str, models: list):
        """Merge model card distributed/slurm config into manifest deployment_config.

        Used by every build path (normal Docker build, prebuilt-image, implicit
        DOCKER_IMAGE_NAME) so a model card's ``distributed.launcher`` and ``slurm.*``
        fields land in ``deployment_config`` regardless of how the image was built.
        Without this, only the prebuilt-image path populated ``deployment_config``,
        so a model card declaring ``distributed.launcher: slurm_multi`` was invisible
        to ``run --manifest-file`` target inference for a normal build.
        """
        if not models:
            return

        try:
            with open(manifest_output, "r") as f:
                saved_manifest = json.load(f)
        except Exception as e:
            # Best-effort, same as the _save_build_summary/_save_deployment_config
            # steps that run just before this one: export_build_manifest() may have
            # written nothing (no manifest, or an unreadable one). That is already
            # surfaced by those steps' warnings, so don't escalate it to a BuildError
            # and lose the build results.
            self.rich_console.print(
                f"[yellow]Warning: Could not merge model config into manifest: {e}[/yellow]"
            )
            return

        # `models` is the full discovery list, but the manifest's built_models only
        # holds models whose build succeeded. Take deployment metadata from those
        # alone, so a failed model that happens to be discovered first cannot
        # decide the launcher / allocation for a run of the models that did build.
        built_names = {
            bm.get("name") for bm in (saved_manifest.get("built_models") or {}).values()
        }
        models = [m for m in models if m.get("name") in built_names]
        if not models:
            self.rich_console.print(
                "[yellow]Warning: none of the discovered models were built; "
                "not merging model config into deployment_config.[/yellow]"
            )
            return

        if "deployment_config" not in saved_manifest:
            saved_manifest["deployment_config"] = {}

        # Merge model's distributed config from the first model.
        # If multiple models have differing distributed configs, warn — only the first wins here.
        # Use json.dumps for the hash key so nested dicts (e.g. sglang_disagg / vllm_disagg)
        # don't trigger TypeError: unhashable type: 'dict' from `tuple(sorted(items()))`.
        if len(models) > 1:
            distinct_distributed = {
                json.dumps(m.get("distributed") or {}, sort_keys=True, default=str)
                for m in models
            }
            if len(distinct_distributed) > 1:
                self.rich_console.print(
                    "[yellow]Warning: discovered models have differing distributed configs; "
                    f"using {models[0].get('name', '<unknown>')}'s config.[/yellow]"
                )
        model_distributed = models[0].get("distributed", {})
        if model_distributed:
            if "distributed" not in saved_manifest["deployment_config"]:
                saved_manifest["deployment_config"]["distributed"] = {}

            # Copy launcher and other critical fields from model config
            for key in [
                "launcher",
                "nnodes",
                "nproc_per_node",
                "backend",
                "port",
                "sglang_disagg",
                "vllm_disagg",
            ]:
                if (
                    key in model_distributed
                    and key not in saved_manifest["deployment_config"]["distributed"]
                ):
                    saved_manifest["deployment_config"]["distributed"][key] = (
                        model_distributed[key]
                    )

        # Merge model's slurm config into deployment_config.slurm from the first model.
        # This enables run phase to auto-detect SLURM deployment without --additional-context.
        # Warn when multiple models have differing slurm configs (only the first wins here).
        # json.dumps key for the same unhashable-nested-dict reason as above.
        if len(models) > 1:
            distinct_slurm = {
                json.dumps(m.get("slurm") or {}, sort_keys=True, default=str)
                for m in models
            }
            if len(distinct_slurm) > 1:
                self.rich_console.print(
                    "[yellow]Warning: discovered models have differing slurm configs; "
                    f"using {models[0].get('name', '<unknown>')}'s config.[/yellow]"
                )
        model_slurm = models[0].get("slurm", {})
        explicit_slurm_keys = set(self._original_user_slurm_keys)
        if model_slurm:
            if "slurm" not in saved_manifest["deployment_config"]:
                saved_manifest["deployment_config"]["slurm"] = {}

            # Copy slurm settings from model config (model card fills in
            # values not explicitly set by --additional-context).
            # Use _original_user_slurm_keys (captured before ConfigLoader
            # applies defaults) so model card values override defaults
            # but user's explicit CLI values still win.
            for key in [
                "partition",
                "nodes",
                "gpus_per_node",
                "time",
                "exclusive",
                "reservation",
                "output_dir",
                "nodelist",
                "account",
                "qos",
                "modules",
                "skip_gpus_directive",
                "results_dir",
            ]:
                if key in model_slurm and key not in self._original_user_slurm_keys:
                    saved_manifest["deployment_config"]["slurm"][key] = model_slurm[key]
                    explicit_slurm_keys.add(key)

        # Record which slurm keys are explicit (user --additional-context or model
        # card) as opposed to ConfigLoader preset defaults, so a later `run
        # --manifest-file` can tell a real distributed.nnodes-vs-slurm.nodes
        # conflict apart from a preset default silently outranking the model card.
        if "slurm" in saved_manifest["deployment_config"] or explicit_slurm_keys:
            saved_manifest["deployment_config"]["_explicit_slurm_keys"] = sorted(
                explicit_slurm_keys
            )

        with open(manifest_output, "w") as f:
            json.dump(saved_manifest, f, indent=2)

    def _save_deployment_config(self, manifest_file: str):
        """Save deployment_config from --additional-context to manifest."""
        if not self.additional_context:
            self.rich_console.print(
                "[dim]No additional_context provided, skipping deployment config[/dim]"
            )
            return

        try:
            with open(manifest_file, "r") as f:
                manifest = json.load(f)

            # Extract deployment configuration
            # Auto-detect target from config presence if not explicitly set
            target = self.additional_context.get("deploy")
            if not target:
                # Auto-detect based on config presence
                # llm-d is checked first: its config also carries a "k8s" block,
                # which configures the benchmark-client Job.
                from madengine.orchestration.platform import resolve_context_platform

                if resolve_context_platform(self.additional_context) == "bare_metal":
                    target = "bare_metal"
                elif self.additional_context.get("llm_d"):
                    target = "llm-d"
                elif self.additional_context.get("slurm"):
                    # Spur reuses the "slurm" block; slurm.scheduler picks the flavor.
                    scheduler = str(
                        self.additional_context["slurm"].get("scheduler", "") or ""
                    ).lower()
                    target = "spur" if scheduler == "spur" else "slurm"
                elif self.additional_context.get("k8s") or self.additional_context.get(
                    "kubernetes"
                ):
                    target = "k8s"
                else:
                    target = "local"

            # Get env_vars and filter out MIOPEN_USER_DB_PATH
            # This variable must be set per-process in multi-GPU training to avoid database conflicts
            env_vars = self.additional_context.get("env_vars", {}).copy()

            # Save what the USER supplied, not what a SLURM preset profile filled
            # in. The run phase re-applies the presets itself; saved here, their
            # values came back as this run's additional_context.env_vars and could
            # no longer be told apart from the user's -- which is exactly the
            # distinction a slurm_multi card needs (see
            # slurm_multi_env.user_env_vars).
            from madengine.deployment.config_loader import PRESET_ENV_KEYS

            for key in self.additional_context.get(PRESET_ENV_KEYS, []):
                env_vars.pop(key, None)

            if "MIOPEN_USER_DB_PATH" in env_vars:
                del env_vars["MIOPEN_USER_DB_PATH"]
                print(
                    "ℹ️  Filtered MIOPEN_USER_DB_PATH from env_vars (will be set per-process in training)"
                )

            deployment_config = {
                "target": target,
                "platform": self.additional_context.get("platform"),
                "conda": self.additional_context.get("conda"),
                "slurm": self.additional_context.get("slurm"),
                "k8s": self.additional_context.get("k8s"),
                "kubernetes": self.additional_context.get("kubernetes"),
                "llm_d": self.additional_context.get("llm_d"),
                "distributed": self.additional_context.get("distributed"),
                "vllm": self.additional_context.get("vllm"),
                "env_vars": env_vars,
                "debug": self.additional_context.get("debug", False),
            }

            # Remove None values
            deployment_config = {
                k: v for k, v in deployment_config.items() if v is not None
            }

            if deployment_config and deployment_config != {
                "target": "local",
                "env_vars": {},
            }:
                manifest["deployment_config"] = deployment_config

                with open(manifest_file, "w") as f:
                    json.dump(manifest, f, indent=2)

                self.rich_console.print(
                    f"[green]✓ Saved deployment config to {manifest_file}[/green]"
                )
            else:
                self.rich_console.print(
                    "[dim]No deployment config to save (local execution)[/dim]"
                )

        except Exception as e:
            # Non-fatal - just warn
            self.rich_console.print(
                f"[yellow]Warning: Could not save deployment config: {e}[/yellow]"
            )
