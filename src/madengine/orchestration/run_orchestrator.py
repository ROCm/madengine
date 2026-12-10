#!/usr/bin/env python3
"""
Run Orchestrator - Coordinates model execution workflow.

Supports:
1. Run-only (with manifest): Run pre-built images
2. Full workflow (with tags): Build + Run
3. Local execution: Direct container execution
4. Distributed deployment: SLURM or Kubernetes

Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
"""

import json
import os
import shlex
import subprocess
import uuid
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

from rich.console import Console as RichConsole
from rich.panel import Panel

from madengine.core.auth import load_credentials
from madengine.core.console import Console
from madengine.core.context import Context
from madengine.core.dataprovider import Data
from madengine.core.errors import (
    BuildError,
    ConfigurationError,
    ExecutionError,
    create_error_context,
)
from madengine.core.timeout import resolve_run_timeout
from madengine.deployment.common import (
    is_self_managed_launcher,
    resolve_launcher_from_sources,
)
from madengine.orchestration.image_filtering import (
    filter_images_by_gpu_compatibility as _filter_by_gpu_compat,
)
from madengine.orchestration.image_filtering import (
    filter_images_by_skip_gpu_arch as _filter_by_skip_gpu_arch,
)
from madengine.utils.session_tracker import SessionTracker


# The perf CSV the SLURM and k8s deployments append to. It is also what an
# in-allocation madengine writes on a shared workspace, which is why the
# deployment layer keeps it rather than following --output.
DEPLOYMENT_PERF_CSV = "perf.csv"


def _csv_data_row_count(path: str) -> int:
    """Data records (excluding the header) in a CSV, 0 if it does not exist.

    Counts records the way ``csv.DictReader`` does. A quoted field that contains
    a newline is one record, and counting physical lines would make the session
    offset skip rows that were actually written.
    """
    import csv

    try:
        with open(path, "r", encoding="utf-8", errors="ignore", newline="") as f:
            return sum(1 for _ in csv.DictReader(f))
    except OSError:
        return 0


def _export_session_rows(src: str, start_row: int, dst: Optional[str]) -> int:
    """
    Append the rows src gained since start_row to dst, so --output holds this run.

    No-op when dst is unset or is src. dst keeps its own column order when it
    already exists; columns it lacks are dropped rather than shifting the row.
    Returns the number of rows written.
    """
    import csv

    if not dst or not os.path.exists(src):
        return 0
    # abspath misses a symlink or hard link to the working CSV. Appending
    # those rows back onto the same file duplicates the session.
    try:
        if os.path.samefile(src, dst):
            return 0
    except OSError:
        if os.path.abspath(dst) == os.path.abspath(src):
            return 0
    with open(src, "r", encoding="utf-8", errors="ignore", newline="") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames or []
        rows = list(reader)[start_row:]
    if not rows:
        return 0
    if os.path.exists(dst) and os.path.getsize(dst) > 0:
        with open(dst, "r", encoding="utf-8", errors="ignore", newline="") as f:
            dst_fields = csv.DictReader(f).fieldnames or fields
        with open(dst, "a", encoding="utf-8", newline="") as f:
            csv.DictWriter(f, fieldnames=dst_fields, extrasaction="ignore").writerows(
                rows
            )
    else:
        with open(dst, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)
    return len(rows)


def _skip_gpu_arch_manifest_path(manifest_file: str) -> str:
    """A new path beside the build manifest for this run's filtered copy.

    The deployment reads the path back, including from a job script, so the
    file has to stay. A fixed suffix would let a concurrent run of the same
    manifest replace it before that read.
    """
    source = Path(manifest_file)
    token = f"{os.getpid()}.{uuid.uuid4().hex}"
    return str(source.with_name(f"{source.stem}.skip_gpu_arch.{token}.json"))


class RunOrchestrator:
    """
    Orchestrates the run workflow.

    Responsibilities:
    - Load manifest or trigger build
    - Determine execution target (local vs distributed)
    - Delegate to appropriate executor (container_runner or deployment)
    - Collect and aggregate results
    """

    def __init__(self, args, additional_context: Optional[Dict] = None):
        """
        Initialize run orchestrator.

        Args:
            args: CLI arguments namespace
            additional_context: Dict from --additional-context
        """
        self.args = args
        self.console = Console(live_output=getattr(args, "live_output", True))
        self.rich_console = RichConsole()

        # Merge additional_context from args and parameter
        merged_context = {}
        if hasattr(args, "additional_context") and args.additional_context:
            try:
                if isinstance(args.additional_context, str):
                    # Use ast.literal_eval for Python dict syntax (single quotes)
                    # This matches what Context class expects
                    import ast

                    parsed = ast.literal_eval(args.additional_context)
                    merged_context = parsed if isinstance(parsed, dict) else {}
                elif isinstance(args.additional_context, dict):
                    merged_context = args.additional_context
            except (ValueError, SyntaxError) as e:
                self.rich_console.print(
                    f"[yellow]Warning: Could not parse additional_context: {e}[/yellow]"
                )
                if args.additional_context:
                    self.rich_console.print(
                        f"[dim]Raw (first 200 chars): {str(args.additional_context)[:200]}[/dim]"
                    )
                pass

        if additional_context:
            merged_context.update(additional_context)

        self.additional_context = merged_context

        # The CLI flag and the require_pinned_image context key are equivalent;
        # the key lets CI pipelines that drive madengine through
        # --additional-context opt in the same way as for k8s/slurm/tools.
        if getattr(args, "require_pinned_image", False):
            self.additional_context["require_pinned_image"] = True

        keys_str = (
            ", ".join(sorted(self.additional_context.keys()))
            if self.additional_context
            else "(none)"
        )
        self.rich_console.print(
            f"[dim]Run additional context (CLI):[/dim] [cyan]{keys_str}[/cyan]"
        )

        # Track if we copied MODEL_DIR contents (for cleanup)
        self._copied_from_model_dir = False

        # Track if we ran build phase in this workflow (for log combination)
        self._did_build_phase = False

        # Initialize session tracker for filtering current run results
        perf_csv_path = getattr(args, "output", "perf.csv")
        self.session_tracker = SessionTracker(perf_csv_path)

        # Initialize context in runtime mode (with GPU detection for local)
        # This will be lazy-initialized only when needed
        self.context = None
        self.data = None

    def _init_runtime_context(self):
        """Initialize runtime context (with GPU detection)."""
        # Always reinitialize context in runtime mode for run phase
        # This ensures GPU detection and proper runtime context even after build phase

        # Context expects additional_context as a string representation of Python dict
        # Use repr() instead of json.dumps() because Context uses ast.literal_eval()
        if self.additional_context:
            context_string = repr(self.additional_context)
        else:
            context_string = None

        self.context = Context(
            additional_context=context_string,
            build_only_mode=False,
        )

        # Initialize data provider if data config exists
        data_json_file = getattr(self.args, "data_config_file_name", "data.json")
        if os.path.exists(data_json_file):
            self.data = Data(
                self.context,
                filename=data_json_file,
                force_mirrorlocal=getattr(self.args, "force_mirror_local", False),
            )

    def _is_dry_run(self) -> bool:
        """Whether this is a ``--dry-run``; strict, since tests pass mock args."""
        return getattr(self.args, "dry_run", False) is True

    def _runtime_gpu_arch(self) -> str:
        """The architecture local runs are filtered for.

        A dry run plans for the hardware ``--additional-context`` states
        (``docker_env_vars.MAD_SYSTEM_GPU_ARCHITECTURE``), not for the machine
        it happens to run on; without a stated one it probes like a real run.
        """
        if self._is_dry_run():
            stated = self.context.ctx.get("docker_env_vars", {}).get(
                "MAD_SYSTEM_GPU_ARCHITECTURE"
            )
            if stated:
                return stated
        return self.context.get_system_gpu_architecture()

    def execute(
        self,
        manifest_file: Optional[str] = None,
        tags: Optional[list] = None,
        registry: Optional[str] = None,
        timeout: int = -1,
    ) -> Dict:
        """
        Execute run workflow.

        Supports two modes:
        1. Run-only: If manifest_file provided
        2. Full workflow: If tags provided (build + run)

        When args.skip_model_run is True, the model script inside each container
        is skipped (container still starts, pre_scripts still run). Use with
        --keep-alive to leave a live container for manual exec.

        Args:
            manifest_file: Path to build_manifest.json
            tags: Model tags to build (triggers build phase if no manifest)
            registry: Optional registry override
            timeout: Execution timeout in seconds; -1 (unspecified) defers to
                the model card, then to DEFAULT_RUN_TIMEOUT

        Returns:
            Execution results dict

        Raises:
            ConfigurationError: If neither manifest nor tags provided
            ExecutionError: If execution fails
        """
        self.rich_console.print(f"\n[dim]{'=' * 60}[/dim]")
        self.rich_console.print("[bold blue]🚀 RUN PHASE[/bold blue]")
        self.rich_console.print(f"[dim]{'=' * 60}[/dim]\n")

        # Track session start for filtering current run results
        # The marker file is automatically saved in same directory as perf.csv
        # A dry-run writes no perf rows, so it has no session to track.
        session_start_row = (
            None if self._is_dry_run() else self.session_tracker.start_session()
        )

        try:
            # Check for MAD_CONTAINER_IMAGE (local image mode)
            # This must be checked before normal build/manifest flow
            mad_container_image = None
            if self.additional_context:
                mad_container_image = self.additional_context.get("MAD_CONTAINER_IMAGE")

            if mad_container_image:
                # Local image mode: Skip build, create synthetic manifest
                if not tags:
                    raise ConfigurationError(
                        "Tags required for MAD_CONTAINER_IMAGE mode",
                        context=create_error_context(
                            operation="local_image_mode",
                            component="RunOrchestrator",
                        ),
                        suggestions=[
                            "Provide --tags to specify which models to run",
                            "Example: --tags model_name --additional-context \"{'MAD_CONTAINER_IMAGE': 'rocm/tensorflow:latest'}\"",
                        ],
                    )

                # Generate synthetic manifest using the provided image
                manifest_file = self._create_manifest_from_local_image(
                    image_name=mad_container_image,
                    tags=tags,
                    manifest_output=getattr(
                        self.args, "manifest_output", "build_manifest.json"
                    ),
                )

            # Step 1: Ensure we have a manifest (build if needed)
            elif not manifest_file or not os.path.exists(manifest_file):
                if not tags:
                    raise ConfigurationError(
                        "Either --manifest-file or --tags required",
                        context=create_error_context(
                            operation="run_phase",
                            component="RunOrchestrator",
                        ),
                        suggestions=[
                            "Provide --manifest-file path to run pre-built images",
                            "Provide --tags to build and run models",
                        ],
                    )

                self.rich_console.print(
                    "[cyan]No manifest found, building first...[/cyan]\n"
                )
                manifest_file = self._build_phase(tags, registry)
                self._did_build_phase = True  # Mark that we built in this workflow

            # Step 2: Load manifest and merge with runtime context
            manifest_file = self._load_and_merge_manifest(manifest_file)

            # Step 3: Determine execution target from manifest's deployment_config
            # (with optional runtime override)
            with open(manifest_file) as f:
                manifest = json.load(f)

            deployment_config = manifest.get("deployment_config", {})

            # Update additional_context with deployment_config for deployment layer
            if not self.additional_context:
                self.additional_context = {}

            # Merge deployment_config into additional_context (for deployment layer to use).
            # "_explicit_slurm_keys" carries provenance for slurm.* fields (user/model-card
            # explicit vs. ConfigLoader preset default) captured at build time — see
            # BuildOrchestrator._merge_model_config_into_manifest.
            for key in [
                "slurm",
                "k8s",
                "kubernetes",
                "llm_d",
                "platform",
                "conda",
                "distributed",
                "vllm",
                "env_vars",
                "debug",
                "_explicit_slurm_keys",
            ]:
                if key in deployment_config and key not in self.additional_context:
                    self.additional_context[key] = deployment_config[key]

            # Display manifest entries: context (from build) and deployment_config (run/deploy)
            self.rich_console.print("[bold blue]Build manifest breakdown[/bold blue]\n")
            manifest_context = manifest.get("context", {})
            self.rich_console.print(
                Panel(
                    (
                        json.dumps(manifest_context, indent=2)
                        if manifest_context
                        else "(empty)"
                    ),
                    title="[bold]Manifest context[/bold] (from build additional context)",
                    border_style="dim",
                    padding=(0, 1),
                )
            )
            self.rich_console.print(
                Panel(
                    (
                        json.dumps(deployment_config, indent=2)
                        if deployment_config
                        else "(empty)"
                    ),
                    title="[bold]Manifest deployment_config[/bold]",
                    border_style="dim",
                    padding=(0, 1),
                )
            )
            self.rich_console.print()

            # Infer deployment target from config structure (Convention over Configuration)
            # No explicit "deploy" field needed - presence of k8s/slurm indicates deployment type
            # SlurmDeployment sizes and launches from the first built model, so that
            # is the card whose launcher decides the target as well.
            first_model = next(
                iter((manifest.get("built_models") or {}).values()), None
            )
            target = self._infer_deployment_target(self.additional_context, first_model)
            # Legacy support: check manifest for explicit target
            if not target or target == "local":
                target = deployment_config.get("target", "local")

            self.rich_console.print(
                f"[bold cyan]Deployment target: {target}[/bold cyan]\n"
            )

            # Step 4: Execute based on target
            if self._is_dry_run():
                if target not in ("local", "docker"):
                    raise ConfigurationError(
                        f"--dry-run plans local Docker runs only, not '{target}'",
                        context=create_error_context(
                            operation="dry_run",
                            component="RunOrchestrator",
                        ),
                        suggestions=[
                            "Drop the k8s/slurm/bare_metal keys from the "
                            "additional context to plan a local Docker run",
                        ],
                    )
                return self._plan_local(manifest_file)

            try:
                if target == "bare_metal":
                    results = self._execute_bare_metal(manifest_file, timeout)
                elif target == "local" or target == "docker":
                    results = self._execute_local(manifest_file, timeout)
                else:
                    results = self._execute_distributed(target, manifest_file)

                # Combine build and run logs for full workflow
                if self._did_build_phase and (target == "local" or target == "docker"):
                    self._combine_build_and_run_logs(manifest_file)

                # Add session information to results for filtering
                results["session_start_row"] = session_start_row
                results["session_row_count"] = (
                    self.session_tracker.get_session_row_count()
                )

                # Always cleanup madengine package files after execution
                self.rich_console.print(
                    "\n[dim]🧹 Cleaning up madengine package files...[/dim]"
                )
                self._cleanup_model_dir_copies()

                # NOTE: Do NOT cleanup session marker here!
                # It's needed by display functions in CLI layer
                # Cleanup happens in CLI after display (via perf_csv_path)

                return results

            except Exception as e:
                # Always cleanup madengine package files even on error
                self.rich_console.print(
                    "\n[dim]🧹 Cleaning up madengine package files...[/dim]"
                )
                self._cleanup_model_dir_copies()
                raise

        except (ConfigurationError, ExecutionError, BuildError):
            raise
        except Exception as e:
            context = create_error_context(
                operation="run_phase",
                component="RunOrchestrator",
            )
            raise ExecutionError(
                f"Run phase failed: {e}",
                context=context,
                suggestions=[
                    "Check manifest file exists and is valid",
                    "Verify Docker daemon is running",
                    "Check network connectivity",
                ],
            ) from e

    def _build_phase(self, tags: list, registry: Optional[str] = None) -> str:
        """Trigger build phase if needed."""
        from .build_orchestrator import BuildOrchestrator

        # Update args with tags
        self.args.tags = tags

        # detect_local_gpu_arch=True: full workflow on a local single node — auto-detect
        # MAD_SYSTEM_GPU_ARCHITECTURE before the build so Dockerfiles that require it
        # (ARG MAD_SYSTEM_GPU_ARCHITECTURE with no default) are built correctly without
        # requiring the user to manually pass --additional-context.
        # The user's explicitly provided value (if any) is still respected and not overridden.
        build_orch = BuildOrchestrator(
            self.args,
            self.additional_context,
            detect_local_gpu_arch=True,
        )
        manifest_file = build_orch.execute(
            registry=registry,
            clean_cache=getattr(self.args, "clean_docker_cache", False),
        )

        return manifest_file

    def _create_manifest_from_local_image(
        self, image_name: str, tags: list, manifest_output: str = "build_manifest.json"
    ) -> str:
        """
        Create a synthetic manifest for a user-provided local image.

        This enables MAD_CONTAINER_IMAGE functionality where users can skip
        the build phase and directly run models using a pre-existing Docker image.

        Args:
            image_name: Docker image name/tag (e.g., 'rocm/tensorflow:latest')
            tags: Model tags to discover
            manifest_output: Output path for the manifest file

        Returns:
            Path to the generated manifest file

        Raises:
            DiscoveryError: If no models are found
            RuntimeError: If image validation fails
        """
        from madengine.core.errors import DiscoveryError
        from madengine.utils.discover_models import DiscoverModels

        self.rich_console.print(
            f"[yellow]🏠 Local Image Mode: Using {image_name}[/yellow]"
        )
        self.rich_console.print(
            f"[dim]Skipping build phase, creating synthetic manifest...[/dim]\n"
        )

        # Validate that the image exists locally or can be pulled.
        # image_name is interpolated into shell commands run with shell=True,
        # so shell-escape it to avoid command injection / breakage on special chars.
        quoted_image_name = shlex.quote(image_name)
        try:
            self.console.sh(
                f"docker image inspect {quoted_image_name} > /dev/null 2>&1"
            )
            self.rich_console.print(
                f"[green]✓ Image {image_name} found locally[/green]"
            )
        except (subprocess.CalledProcessError, RuntimeError) as e:
            self.rich_console.print(
                f"[yellow]⚠️  Image {image_name} not found locally, attempting to pull...[/yellow]"
            )
            try:
                self.console.sh(f"docker pull {quoted_image_name}")
                self.rich_console.print(
                    f"[green]✓ Successfully pulled {image_name}[/green]"
                )
            except Exception as e:
                raise RuntimeError(
                    f"Failed to find or pull image {image_name}. "
                    f"Ensure the image exists locally or can be pulled from a registry. "
                    f"Error: {e}"
                )

        # Discover models by tags (without building)
        self.args.tags = tags
        discover_models = DiscoverModels(args=self.args)
        models = discover_models.run()

        if not models:
            raise DiscoveryError(
                "No models discovered for local image mode",
                context=create_error_context(
                    operation="create_local_image_manifest",
                    component="RunOrchestrator",
                ),
                suggestions=[
                    "Check if models.json exists",
                    "Verify --tags parameter is correct",
                    "Ensure model definitions have matching tags",
                ],
            )

        self.rich_console.print(
            f"[green]✓ Discovered {len(models)} model(s) for tags: {tags}[/green]\n"
        )

        # Initialize build-only context for manifest generation
        # (we need context structure, but skip GPU detection since we're not building)
        context_string = (
            repr(self.additional_context) if self.additional_context else None
        )
        build_context = Context(
            additional_context=context_string,
            build_only_mode=True,
        )

        # Create manifest structure
        manifest = {
            "built_images": {},
            "built_models": {},
            "context": build_context.ctx,
            "local_image_mode": True,
            "local_image_name": image_name,
            "deployment_config": self.additional_context.get("deployment_config", {}),
            "summary": {
                "successful_builds": [],
                "failed_builds": [],
                "skipped_builds": [],
            },
        }

        # For each model, create a synthetic entry using the provided image
        for model in models:
            model_name = model["name"]
            # Create a synthetic image identifier (not an actual built image)
            synthetic_image_id = f"local-{model_name.replace('/', '_')}"

            manifest["built_images"][synthetic_image_id] = {
                "docker_image": image_name,  # Use user-provided image
                "dockerfile": "N/A (local image mode)",
                "build_status": "SKIPPED",
                "build_time": 0,
                "local_image": True,
                # Kubernetes cannot see a node-local Docker image. The name the
                # user passed is what the cluster pulls, so it is the registry
                # image as well.
                "registry_image": image_name,
            }

            # Convert data list to comma-separated string (required by dataprovider)
            data_field = model.get("data", [])
            if isinstance(data_field, list):
                data_str = ",".join(data_field) if data_field else ""
            else:
                data_str = data_field if data_field else ""

            # Build model info dict with all fields that ContainerRunner expects
            # Use exact field names from models.json format
            manifest["built_models"][synthetic_image_id] = {
                "name": model_name,
                "tags": model.get("tags", []),
                "dockerfile": "N/A (local image mode)",
                "scripts": model.get(
                    "scripts", ""
                ),  # models.json uses "scripts" (plural)
                "n_gpus": model.get(
                    "n_gpus", "1"
                ),  # models.json uses "n_gpus" (string format)
                "owner": model.get("owner", ""),
                "training_precision": model.get("training_precision", ""),
                "args": model.get("args", ""),  # Required field for docker run
                # None (JSON null) = the card specified none; a card's -1 is a
                # real value meaning "no timeout", so it cannot double as filler.
                "timeout": model.get("timeout"),
                "data": data_str,
                "cred": model.get("cred", ""),
                "deprecated": model.get("deprecated", False),
                "skip_gpu_arch": model.get("skip_gpu_arch", []),
                "additional_docker_run_options": model.get(
                    "additional_docker_run_options", ""
                ),
                "multiple_results": model.get("multiple_results", ""),
            }
            manifest["summary"]["skipped_builds"].append(
                {
                    "model": model_name,
                    "docker_image": image_name,
                    "status": "SKIPPED",
                }
            )
            # Write manifest to file
        with open(manifest_output, "w") as f:
            json.dump(manifest, f, indent=2)

        self.rich_console.print(
            f"[green]✓ Generated synthetic manifest: {manifest_output}[/green]"
        )
        self.rich_console.print(
            f"[yellow]⚠️  Warning: User-provided image {image_name}. Model support not guaranteed.[/yellow]\n"
        )

        return manifest_output

    def _load_and_merge_manifest(self, manifest_file: str) -> str:
        """Load manifest and merge with runtime --additional-context."""
        if not os.path.exists(manifest_file):
            raise FileNotFoundError(f"Build manifest not found: {manifest_file}")

        with open(manifest_file, "r") as f:
            manifest = json.load(f)

        if manifest.get("dry_run") and not self._is_dry_run():
            raise ConfigurationError(
                f"{manifest_file} was written by 'madengine build --dry-run': "
                "its images were never built, so it cannot be run",
                context=create_error_context(
                    operation="load_manifest",
                    component="RunOrchestrator",
                ),
                suggestions=[
                    "Run 'madengine build' without --dry-run first",
                    "Or pass --dry-run to plan the run without executing it",
                ],
            )

        print(f"Loaded manifest with {len(manifest.get('built_images', {}))} images")

        # Merge deployment configs and context (runtime overrides build-time)
        if self.additional_context:
            # Merge deployment_config
            if "deployment_config" in manifest:
                stored_config = manifest["deployment_config"]
                # Runtime --additional-context overrides stored config
                for key in [
                    "deploy",
                    "slurm",
                    "k8s",
                    "kubernetes",
                    "llm_d",
                    "platform",
                    "conda",
                    "distributed",
                    "vllm",
                    "env_vars",
                    "debug",
                ]:
                    if key in self.additional_context:
                        stored_config[key] = self.additional_context[key]
                # "_explicit_slurm_keys" describes the slurm block it was recorded
                # against. Replacing that block above makes the build-time
                # provenance stale: a manifest built with an explicit slurm.nodes
                # would keep "nodes" marked explicit even though the runtime slurm
                # block never sets it, so SlurmDeployment would treat its own
                # default nodes=1 as deliberate and ignore distributed.nnodes.
                # RunOrchestrator does not run --additional-context through
                # ConfigLoader, so the runtime keys are exactly what the user set.
                if "slurm" in self.additional_context:
                    stored_config["_explicit_slurm_keys"] = sorted(
                        self.additional_context.get("slurm") or {}
                    )
                manifest["deployment_config"] = stored_config

            # Merge context (tools, pre_scripts, post_scripts, encapsulate_script)
            if "context" not in manifest:
                manifest["context"] = {}

            merge_keys = [
                "tools",
                "pre_scripts",
                "post_scripts",
                "encapsulate_script",
                # Persisted so nested runs on SLURM compute nodes (which re-enter
                # `madengine run --manifest-file`) inherit the enforcement setting.
                "require_pinned_image",
            ]
            context_updated = False
            for key in merge_keys:
                if key in self.additional_context:
                    manifest["context"][key] = self.additional_context[key]
                    context_updated = True

            if context_updated or "deployment_config" in manifest:
                # Write back merged config
                with open(manifest_file, "w") as f:
                    json.dump(manifest, f, indent=2)
                print("Merged runtime context and deployment config with manifest")

        return manifest_file

    def _gpu_memory_wait_seconds(self) -> Optional[int]:
        """Return --wait-for-gpu-memory when it is a real integer.

        MagicMock-style objects and omitted attributes count as unset so
        tests and callers that never passed the flag do not query GPUs.
        """
        raw = getattr(self.args, "wait_for_gpu_memory", None)
        if isinstance(raw, bool) or not isinstance(raw, int):
            return None
        return raw

    def _wait_for_gpu_memory(self) -> None:
        """Block local execution until GPU memory is under the threshold."""
        timeout_s = self._gpu_memory_wait_seconds()
        if timeout_s is None:
            return

        from madengine.utils.gpu_memory_gate import check_gpu_memory_free
        from madengine.utils.gpu_tool_factory import get_gpu_tool_manager

        try:
            tool_manager = get_gpu_tool_manager()
        except Exception as exc:
            raise ExecutionError(
                "Refusing to run: unable to query GPU memory before the run.",
                context=create_error_context(
                    operation="check_gpu_memory_free",
                    component="RunOrchestrator",
                ),
                suggestions=[
                    "Confirm the GPU vendor tools are installed "
                    "(amd-smi, rocm-smi, or nvidia-smi).",
                ],
            ) from exc

        check_gpu_memory_free(tool_manager, timeout_s=timeout_s)

    def _prepare_local_run(self, manifest_file: str) -> Dict:
        """Prepare a local run: runtime context, manifest context, GPU filtering.

        Shared by ``_execute_local`` and ``_plan_local``, so a dry-run sees the
        same context a real run would.

        Returns:
            The credentials loaded for the run.
        """
        # Load manifest first to check if we have Docker images
        with open(manifest_file, "r") as f:
            manifest = json.load(f)

        has_docker_images = bool(manifest.get("built_images", {}))

        if has_docker_images:
            # Using Docker containers - containers have GPU support built-in
            self.rich_console.print(
                "[dim cyan]Using Docker containers with built-in GPU support[/dim cyan]\n"
            )

        # Initialize runtime context (runs full GPU detection on compute nodes)
        self._init_runtime_context()

        # Show node info
        self._show_node_info()

        # Load credentials
        credentials = load_credentials()

        # Restore context from manifest if present
        if "context" in manifest:
            manifest_context = manifest["context"]
            # Restore host-level runtime context fields from manifest.
            # Keep runtime-detected values as priority; bring missing keys from manifest
            # (especially docker_mounts for host path visibility on compute nodes).
            if "docker_mounts" in manifest_context:
                if "docker_mounts" not in self.context.ctx:
                    self.context.ctx["docker_mounts"] = {}
                for container_path, host_path in manifest_context[
                    "docker_mounts"
                ].items():
                    if container_path not in self.context.ctx["docker_mounts"]:
                        self.context.ctx["docker_mounts"][container_path] = host_path
            if "docker_build_arg" in manifest_context:
                if "docker_build_arg" not in self.context.ctx:
                    self.context.ctx["docker_build_arg"] = {}
                for key, value in manifest_context["docker_build_arg"].items():
                    if key not in self.context.ctx["docker_build_arg"]:
                        self.context.ctx["docker_build_arg"][key] = value
            if (
                "docker_gpus" in manifest_context
                and "docker_gpus" not in self.context.ctx
            ):
                self.context.ctx["docker_gpus"] = manifest_context["docker_gpus"]
            if (
                "gpu_vendor" in manifest_context
                and "gpu_vendor" not in self.context.ctx
            ):
                self.context.ctx["gpu_vendor"] = manifest_context["gpu_vendor"]
            if "guest_os" in manifest_context and "guest_os" not in self.context.ctx:
                self.context.ctx["guest_os"] = manifest_context["guest_os"]
            if "tools" in manifest_context:
                self.context.ctx["tools"] = manifest_context["tools"]
            if "pre_scripts" in manifest_context:
                self.context.ctx["pre_scripts"] = manifest_context["pre_scripts"]
            if "post_scripts" in manifest_context:
                self.context.ctx["post_scripts"] = manifest_context["post_scripts"]
            if "encapsulate_script" in manifest_context:
                self.context.ctx["encapsulate_script"] = manifest_context[
                    "encapsulate_script"
                ]
            # Restore docker_env_vars from build context (e.g. MAD_SECRETS_HFTOKEN for Primus HF-backed configs).
            # Keep runtime-detected values as priority (consistent with docker_mounts / docker_build_arg):
            # values already populated by Context (e.g. MAD_SECRETS_* read from os.environ) must not be
            # overwritten by manifest entries that may still contain unexpanded "${VAR}" placeholders.
            if (
                "docker_env_vars" in manifest_context
                and manifest_context["docker_env_vars"]
            ):
                if "docker_env_vars" not in self.context.ctx:
                    self.context.ctx["docker_env_vars"] = {}
                for k, v in manifest_context["docker_env_vars"].items():
                    if k not in self.context.ctx["docker_env_vars"]:
                        self.context.ctx["docker_env_vars"][k] = v

            # Leave additional_context alone. The loop above already fills keys
            # the runtime context does not have. Copying the manifest into
            # additional_context.docker_env_vars would undo that: run_container
            # copies that map over the context unconditionally, so a token saved
            # at build time would replace the one Context just read.

        # Merge runtime additional_context (takes precedence over manifest)
        # This allows users to override tools/scripts at runtime
        if self.additional_context:
            if "tools" in self.additional_context:
                self.context.ctx["tools"] = self.additional_context["tools"]
                self.rich_console.print(
                    f"[dim]  Using tools from runtime --additional-context[/dim]"
                )
            if "pre_scripts" in self.additional_context:
                self.context.ctx["pre_scripts"] = self.additional_context["pre_scripts"]
            if "post_scripts" in self.additional_context:
                self.context.ctx["post_scripts"] = self.additional_context[
                    "post_scripts"
                ]
            if "encapsulate_script" in self.additional_context:
                self.context.ctx["encapsulate_script"] = self.additional_context[
                    "encapsulate_script"
                ]

        # Filter images by GPU vendor and architecture
        # Filter images by GPU compatibility
        try:
            # Always filter by runtime GPU compatibility (both Docker and bare-metal)
            runtime_gpu_vendor = self.context.get_gpu_vendor()
            runtime_gpu_arch = self._runtime_gpu_arch()
            print(f"Runtime GPU vendor: {runtime_gpu_vendor}")
            print(f"Runtime GPU architecture detected: {runtime_gpu_arch}")

            if has_docker_images:
                # Docker images: filter by GPU vendor at runtime to avoid cross-vendor execution
                self.rich_console.print(
                    "[dim cyan]Filtering Docker images by runtime GPU compatibility...[/dim cyan]"
                )
            else:
                # Bare-metal execution: filter by runtime GPU
                self.rich_console.print(
                    "[dim cyan]Filtering bare-metal images by runtime GPU compatibility...[/dim cyan]"
                )

            compatible_images = self._filter_images_by_gpu_compatibility(
                manifest["built_images"], runtime_gpu_vendor, runtime_gpu_arch
            )

            if not compatible_images:
                raise ExecutionError(
                    f"No compatible images for GPU vendor '{runtime_gpu_vendor}' and architecture '{runtime_gpu_arch}'",
                    context=create_error_context(
                        operation="filter_images",
                        component="RunOrchestrator",
                    ),
                    suggestions=[
                        f"Build images for {runtime_gpu_vendor} GPU",
                        f"Build images for {runtime_gpu_arch} using --target-archs",
                        "Check manifest contains images for your GPU",
                    ],
                )

            manifest["built_images"] = compatible_images
            print(f"Filtered to {len(compatible_images)} compatible images\n")

            # Filter by skip_gpu_arch from model definitions (applies to both Docker and bare-metal)
            runtime_gpu_arch = self._runtime_gpu_arch()
            if "built_models" in manifest and compatible_images:
                self.rich_console.print(
                    "[cyan]Checking skip_gpu_arch model restrictions...[/cyan]"
                )
                compatible_images = self._filter_images_by_skip_gpu_arch(
                    compatible_images, manifest["built_models"], runtime_gpu_arch
                )
            manifest["built_images"] = compatible_images
            print(
                f"After skip_gpu_arch filtering: {len(compatible_images)} images to run\n"
            )

            # NOTE: Dockerfile context filtering is already done during build phase
            # Re-filtering during run phase causes issues because:
            # 1. The build phase already filtered dockerfiles based on build-time context
            # 2. All built images should be runnable on the runtime node
            # 3. Legacy behavior: filtering happens once (either build or run, not both)

            # Write filtered manifest back to file so runner sees the filtered list
            with open(manifest_file, "w") as f:
                json.dump(manifest, f, indent=2)

        except Exception as e:
            import traceback

            self.rich_console.print(
                f"[yellow]Warning: GPU/Context filtering failed: {e}[/yellow]"
            )
            self.rich_console.print(f"[red]Traceback: {traceback.format_exc()}[/red]")
            self.rich_console.print("[yellow]Proceeding with all images[/yellow]\n")

        return credentials

    def _plan_local(self, manifest_file: str) -> Dict:
        """Record the ``docker run`` command of each model; start nothing."""
        self.rich_console.print("[cyan]Planning local run (dry-run)...[/cyan]\n")
        credentials = self._prepare_local_run(manifest_file)

        from madengine.execution.container_runner import ContainerRunner

        runner = ContainerRunner(
            self.context,
            self.data,
            self.console,
            live_output=getattr(self.args, "live_output", False),
            additional_context=self.additional_context,
        )
        runner.set_credentials(credentials)
        # The package's own tools.json: scripts/common is only populated by
        # _copy_scripts, which a dry-run does not do.
        tools_json = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "scripts",
            "common",
            "tools.json",
        )
        results = runner.plan_run_commands(
            manifest_file,
            keep_alive=getattr(self.args, "keep_alive", False) is True,
            tools_json_file=tools_json,
        )
        results["dry_run"] = True
        results["manifest_file"] = manifest_file
        self.rich_console.print(
            f"\n[green]✓ Planned {len(results['planned_runs'])} run(s)[/green]"
        )
        return results

    def _execute_local(self, manifest_file: str, timeout: int) -> Dict:
        """Execute locally using container_runner."""
        self.rich_console.print("[cyan]Executing locally...[/cyan]\n")
        credentials = self._prepare_local_run(manifest_file)

        from madengine.execution.container_runner import ContainerRunner

        # Copy scripts
        self._copy_scripts()

        # Initialize runner
        runner = ContainerRunner(
            self.context,
            self.data,
            self.console,
            live_output=getattr(self.args, "live_output", False),
            additional_context=self.additional_context,
        )
        runner.set_credentials(credentials)

        if hasattr(self.args, "output") and self.args.output:
            runner.set_perf_csv_path(self.args.output)

        # Run phase always uses .run suffix
        # For full workflow, logs are combined later by _combine_build_and_run_logs()
        phase_suffix = ".run"

        # After the image build, and before any container starts. A slow
        # driver release from the previous job is the failure this waits out.
        self._wait_for_gpu_memory()

        # Run models
        results = runner.run_models_from_manifest(
            manifest_file=manifest_file,
            registry=getattr(self.args, "registry", None),
            timeout=timeout,
            keep_alive=getattr(self.args, "keep_alive", False),
            keep_model_dir=getattr(self.args, "keep_model_dir", False),
            phase_suffix=phase_suffix,
            skip_model_run=getattr(self.args, "skip_model_run", False),
        )

        self.rich_console.print(f"\n[green]✓ Local execution complete[/green]")
        self.rich_console.print(f"[dim]{'=' * 60}[/dim]\n")

        return results

    def _execute_bare_metal(self, manifest_file: str, timeout: int) -> Dict:
        """Execute models on bare metal (conda env, no Docker).

        Like ``_execute_local`` but skips Docker-image GPU filtering (images are
        synthetic bare-metal entries) and uses ``BareMetalRunner`` instead of
        ``ContainerRunner``.
        """
        self.rich_console.print("[cyan]Executing on bare metal (conda)...[/cyan]\n")

        with open(manifest_file, "r") as f:
            manifest = json.load(f)

        self._init_runtime_context()
        self._show_node_info()

        from madengine.core.auth import load_credentials
        from madengine.execution.bare_metal_runner import BareMetalRunner

        credentials = load_credentials()

        if "context" in manifest:
            manifest_context = manifest["context"]
            for key in (
                "tools",
                "pre_scripts",
                "post_scripts",
                "encapsulate_script",
                "guest_os",
            ):
                if key in manifest_context and key not in self.context.ctx:
                    self.context.ctx[key] = manifest_context[key]

        if self.additional_context:
            for key in ("tools", "pre_scripts", "post_scripts", "encapsulate_script"):
                if key in self.additional_context:
                    self.context.ctx[key] = self.additional_context[key]

        self._copy_scripts()

        runner = BareMetalRunner(
            self.context,
            self.data,
            self.console,
            live_output=getattr(self.args, "live_output", False),
            additional_context=self.additional_context,
        )
        runner.set_credentials(credentials)
        if hasattr(self.args, "output") and self.args.output:
            runner.set_perf_csv_path(self.args.output)

        results = runner.run_models_from_manifest(
            manifest_file=manifest_file,
            timeout=timeout,
            skip_model_run=getattr(self.args, "skip_model_run", False),
            phase_suffix=".run",
        )

        self.rich_console.print("\n[green]✓ Bare-metal execution complete[/green]")
        self.rich_console.print(f"[dim]{'=' * 60}[/dim]\n")
        return results

    def _execute_distributed(self, target: str, manifest_file: str) -> Dict:
        """Execute on distributed infrastructure."""
        self.rich_console.print(f"[cyan]Deploying to {target}...[/cyan]\n")

        # Warn about local-only flags that have no effect on distributed targets
        _local_only_flags = {
            "--keep-alive": getattr(self.args, "keep_alive", False),
            "--keep-model-dir": getattr(self.args, "keep_model_dir", False),
            "--skip-model-run": getattr(self.args, "skip_model_run", False),
            "--wait-for-gpu-memory": self._gpu_memory_wait_seconds() is not None,
        }
        _active_local_flags = [name for name, val in _local_only_flags.items() if val]
        if _active_local_flags:
            self.rich_console.print(
                f"[yellow]⚠️  The following flags have no effect on distributed "
                f"({target}) targets and will be ignored: "
                f"{', '.join(_active_local_flags)}[/yellow]\n"
            )

        # skip_gpu_arch used to be enforced only by _execute_local, so a card
        # declaring `skip_gpu_arch: gfx950` was sbatched onto gfx950 nodes and
        # failed there instead of being skipped. It has to be decided before
        # submission, and for every launcher -- slurm_multi runs the card's own
        # script with no madengine on the compute node to catch it later.
        skipped_runs = []
        # A missing manifest is the deployment's error to report, with its own
        # message; this check only filters one that exists. An unreadable
        # manifest returns (None, []) from the filter. A failure to save the
        # filtered copy is not that case: it propagates, so incompatible cards
        # are not submitted from the original file.
        if target == "slurm" and os.path.exists(manifest_file):
            remaining, skipped = self._apply_skip_gpu_arch_for_slurm(manifest_file)
            if remaining is not None:
                # Same shape container_runner reports a skipped run in, so the
                # Execution Results table lists the model instead of omitting it.
                skipped_runs = [
                    {
                        "model": name,
                        "status": "SKIPPED",
                        "performance": None,
                        "duration": None,
                    }
                    for name in skipped
                ]
                if not remaining and not skipped:
                    # Nothing was skipped because there was nothing to run: the
                    # build produced no images. A run reported this as "All
                    # models skipped by skip_gpu_arch", an empty results table,
                    # and exit 0.
                    self.rich_console.print(
                        f"[red]✗ {manifest_file} has no built images; "
                        "nothing to submit.[/red]\n"
                    )
                    return {
                        "successful_runs": [],
                        "failed_runs": [
                            {
                                "model": (
                                    f"build manifest "
                                    f"{os.path.basename(manifest_file)}"
                                ),
                                "status": "FAILURE",
                                "performance": None,
                                "duration": None,
                                "error": "the manifest has no built images",
                            }
                        ],
                    }
                if not remaining:
                    self.rich_console.print(
                        "[yellow]All models skipped by skip_gpu_arch; "
                        "nothing to submit.[/yellow]\n"
                    )
                    return {"successful_runs": skipped_runs, "failed_runs": []}

        # Import from deployment layer
        from madengine.deployment.base import DeploymentConfig
        from madengine.deployment.factory import DeploymentFactory

        # Add runtime flags to additional_context for deployment layer
        if "live_output" not in self.additional_context:
            self.additional_context["live_output"] = getattr(
                self.args, "live_output", False
            )

        # The deployment layer writes its rows to the working perf.csv (the file the
        # in-allocation madengine also writes on a shared workspace), whatever --output
        # says. The session tracker counts rows in --output, so its start row described a
        # different file: with -o perf_<arch>.csv it was 0, and collect_results sliced
        # the cumulative perf.csv from row 0 -- every earlier build's rows counted as this
        # run's -- while the file --output named was never written at all. Measure the
        # file the deployment actually appends to, and hand this session's rows to
        # --output afterwards (_export_session_rows).
        working_start = _csv_data_row_count(DEPLOYMENT_PERF_CSV)
        if "session_start_row" not in self.additional_context:
            self.additional_context["session_start_row"] = working_start

        # Manifest-only docker_env_vars (NCCL_IB_HCA and the like) are copied
        # into context on the local path. SLURM and Kubernetes never enter that
        # path, and the deployment reads additional_context, so the copy has to
        # happen here as well. A runtime key still wins.
        try:
            with open(manifest_file, "r") as f:
                self._handoff_manifest_docker_env_vars(json.load(f))
        except (OSError, ValueError):
            pass

        # skip_gpu_arch may have written a filtered copy. The build manifest
        # itself is left as the build wrote it, so a later run can still see
        # the models this one skipped.
        submit_manifest = getattr(self, "_slurm_submit_manifest", manifest_file)

        # Create deployment configuration
        deployment_config = DeploymentConfig(
            target=target,
            manifest_file=submit_manifest,
            additional_context=self.additional_context,
            # Two different values, deliberately. `timeout` is the CLI value
            # resolved against the default, for consumers that see no model
            # card, hence the empty dict. `cli_timeout` is what the generated
            # job script forwards to the madengine it re-invokes, and must stay
            # verbatim: that inner run resolves against the model card itself,
            # and a concrete value here would read as an explicit --timeout and
            # outrank the card.
            timeout=resolve_run_timeout({}, getattr(self.args, "timeout", -1)),
            cli_timeout=getattr(self.args, "timeout", -1),
            monitor=self.additional_context.get("monitor", True),
            cleanup_on_failure=self.additional_context.get("cleanup_on_failure", True),
        )

        # Create and execute deployment
        deployment = DeploymentFactory.create(deployment_config)
        try:
            result = deployment.execute()
        finally:
            _export_session_rows(
                DEPLOYMENT_PERF_CSV, working_start, getattr(self.args, "output", None)
            )

        if result.is_success:
            self.rich_console.print(f"[green]✓ Deployment to {target} complete[/green]")
            self.rich_console.print(f"  Deployment ID: {result.deployment_id}")
            if result.logs_path:
                self.rich_console.print(f"  Logs: {result.logs_path}")
        else:
            self.rich_console.print(f"[red]✗ Deployment to {target} failed[/red]")
            self.rich_console.print(f"  Error: {result.message}")

        self.rich_console.print(f"[dim]{'=' * 60}[/dim]\n")

        # Return metrics in the format expected by display_results_table
        # Extract successful_runs and failed_runs from metrics if available
        if result.metrics:
            summary = {
                "successful_runs": skipped_runs
                + list(result.metrics.get("successful_runs", [])),
                "failed_runs": list(result.metrics.get("failed_runs", [])),
            }
        else:
            summary = {"successful_runs": list(skipped_runs), "failed_runs": []}

        # A scheduler that never got far enough to report per-model metrics still
        # failed. The CLI decides the exit code from len(failed_runs), so leaving
        # this empty reports a failed SLURM job as a successful run.
        if not result.is_success and not summary["failed_runs"]:
            error = result.message or f"Deployment to {target} failed"
            reported = {
                run.get("model")
                for run in summary["successful_runs"]
                if isinstance(run, dict) and isinstance(run.get("model"), str)
            }
            models = [
                model
                for model in self._manifest_model_names(manifest_file)
                if not self._model_reported(model, reported)
            ]
            summary["failed_runs"] = [
                {"model": model, "status": "FAILURE", "error": error}
                for model in models or [f"{target} deployment"]
            ]

        return summary

    @staticmethod
    def _model_reported(model: str, reported: Set[str]) -> bool:
        """Did this manifest model appear among the successful runs?

        A model with a multiple-results CSV is reported once per row, under the
        manifest name decorated with the row's own model: ``<model>_<row>`` in
        both ``slurm.py`` and ``k8s_results.py``. Matching the name alone would
        blame a model that did run.
        """
        return any(name == model or name.startswith(f"{model}_") for name in reported)

    def _manifest_model_names(self, manifest_file: str) -> List[str]:
        """Models listed in the build manifest, empty if it cannot be read."""
        try:
            with open(manifest_file) as f:
                manifest = json.load(f)
        except (OSError, ValueError):
            return []

        # built_images is keyed by docker image when the model was built here and
        # by model name when it was pre-built, so the key is only a last resort.
        built_models = manifest.get("built_models", {})
        names = []
        for key, build_info in manifest.get("built_images", {}).items():
            name = build_info.get("model") if isinstance(build_info, dict) else None
            if not name:
                model_info = built_models.get(key)
                name = model_info.get("name") if isinstance(model_info, dict) else None
            name = name or key
            # One model can own several images (multi-arch, several Dockerfiles),
            # and blaming it once per image would inflate the failure count.
            if name not in names:
                names.append(name)
        return names

    def _show_node_info(self):
        """Show node ROCm information."""
        self.console.sh("echo 'MAD Run Models'")

        host_os = self.context.ctx.get("host_os", "")
        # This is purely informational, but a package manager can block forever on
        # an interactive prompt (e.g. yum asking to import a repo GPG key) with no
        # tty to answer it, so every query is capped.
        if "HOST_UBUNTU" in host_os:
            print(self.console.sh("timeout 10 apt show rocm-libs -a", canFail=True))
        elif "HOST_CENTOS" in host_os:
            print(self.console.sh("timeout 10 yum info rocm-libs", canFail=True))
        elif "HOST_SLES" in host_os:
            print(self.console.sh("timeout 10 zypper info rocm-libs", canFail=True))
        elif "HOST_AZURE" in host_os:
            print(self.console.sh("timeout 10 tdnf info rocm-libs", canFail=True))
        else:
            self.rich_console.print(
                "[yellow]Warning: Unable to detect host OS[/yellow]"
            )

    def _cleanup_model_dir_copies(self):
        """Clean up only madengine package files from scripts/common directory.

        This cleanup removes ONLY the files that were copied from madengine package:
        - scripts/common/tools.json
        - scripts/common/test_echo.sh
        - scripts/common/pre_scripts/
        - scripts/common/post_scripts/
        - scripts/common/tools/
        - scripts/common/entrypoints/
        This preserves the user's actual scripts/ and docker/ directories in MAD project.
        """
        import shutil
        import subprocess

        # Only clean up scripts/common/ subdirectories that came from madengine package
        common_dir = Path("scripts/common")
        if not common_dir.exists():
            return

        # List of items to clean up (from madengine package)
        items_to_cleanup = [
            "tools.json",
            "test_echo.sh",
            "pre_scripts",
            "post_scripts",
            "tools",
            "entrypoints",
        ]

        for item_name in items_to_cleanup:
            item_path = common_dir / item_name
            if item_path.exists():
                try:
                    if item_path.is_dir():
                        # Fix permissions first for directories
                        try:
                            subprocess.run(
                                ["chmod", "-R", "+w", str(item_path)],
                                capture_output=True,
                                timeout=10,
                            )
                        except (
                            subprocess.TimeoutExpired,
                            subprocess.CalledProcessError,
                            OSError,
                        ) as e:
                            print(f"Warning: chmod failed for {item_path}: {e}")
                        shutil.rmtree(item_path)
                    else:
                        item_path.unlink()
                    self.rich_console.print(
                        f"[dim]  Cleaned up: scripts/common/{item_name}[/dim]"
                    )
                except Exception as e:
                    # Try with sudo for permission issues
                    try:
                        subprocess.run(
                            ["sudo", "rm", "-rf", str(item_path)],
                            check=True,
                            capture_output=True,
                            timeout=10,
                        )
                        self.rich_console.print(
                            f"[dim]  Cleaned up: scripts/common/{item_name} (elevated)[/dim]"
                        )
                    except Exception as e2:
                        self.rich_console.print(
                            f"[yellow]⚠️  Warning: Could not clean up {item_path}: {e2}[/yellow]"
                        )

    def _combine_build_and_run_logs(self, manifest_file: str):
        """Combine build.live.log and run.live.log into live.log for full workflow.

        For full workflow (build + run), this creates a unified log file by:
        1. Reading the manifest to find models that were actually executed in this session
        2. Finding corresponding *.build.live.log and *.run.live.log files for those models
        3. Concatenating them into *.live.log
        4. Keeping the original build and run logs for reference

        Args:
            manifest_file: Path to the manifest file containing executed models
        """
        import json

        # Load manifest to get list of build log files
        try:
            with open(manifest_file, "r") as f:
                manifest = json.load(f)

            built_images = manifest.get("built_images", {})
            if not built_images:
                return  # No models to process
        except Exception as e:
            self.rich_console.print(
                f"[yellow]⚠️  Warning: Could not load manifest for log combining: {e}[/yellow]"
            )
            return

        self.rich_console.print("\n[dim]📝 Combining build and run logs...[/dim]")
        combined_count = 0

        # Process each built image
        for image_name, image_info in built_images.items():
            # Get build log file name from manifest
            build_log = image_info.get("log_file")
            if not build_log or not os.path.exists(build_log):
                continue  # Skip if build log doesn't exist

            # Derive the base name and corresponding run log
            base_name = build_log.replace(".build.live.log", "")
            run_log = f"{base_name}.run.live.log"
            combined_log = f"{base_name}.live.log"

            # Check if run log exists
            if not os.path.exists(run_log):
                continue  # Skip if run log doesn't exist

            try:
                # Combine build and run logs
                with open(combined_log, "w") as outfile:
                    # Add build log
                    with open(build_log, "r") as infile:
                        outfile.write(infile.read())

                    # Add separator
                    outfile.write("\n" + "=" * 80 + "\n")
                    outfile.write("RUN PHASE LOG\n")
                    outfile.write("=" * 80 + "\n\n")

                    # Add run log
                    with open(run_log, "r") as infile:
                        outfile.write(infile.read())

                combined_count += 1
                self.rich_console.print(f"[dim]  Combined: {combined_log}[/dim]")

            except Exception as e:
                self.rich_console.print(
                    f"[yellow]⚠️  Warning: Could not combine logs for {base_name}: {e}[/yellow]"
                )

        if combined_count > 0:
            self.rich_console.print(
                f"[dim]✓ Combined {combined_count} log file(s)[/dim]"
            )

    def _copy_scripts(self):
        """Copy common scripts to model directories.

        Handles scenarios:
        1. MAD Project: scripts/ already exists in current directory - just add madengine common files
        2. External MODEL_DIR: Copy from external path to current directory
        3. madengine Testing: Copy from src/madengine/scripts/common

        NOTE: Does NOT delete existing scripts/ or docker/ directories in current working directory.
        """
        import shutil

        # Define ignore function for cache files (used for all copy operations)
        def ignore_cache_files(directory, files):
            """Ignore Python cache files and directories."""
            return [
                f
                for f in files
                if f.endswith(".pyc") or f == "__pycache__" or f.endswith(".pyo")
            ]

        # Step 1: Check if MODEL_DIR points to external directory and copy if needed
        # MODEL_DIR default is "." (current directory), so only copy if it's different
        model_dir_env = os.environ.get("MODEL_DIR", ".")
        model_dir_abs = os.path.abspath(model_dir_env)
        current_dir_abs = os.path.abspath(".")

        # Only copy if MODEL_DIR points to a different directory (not current dir)
        if model_dir_abs != current_dir_abs and os.path.exists(model_dir_env):
            self.rich_console.print(
                f"[yellow]📁 External MODEL_DIR detected: {model_dir_env}[/yellow]"
            )
            self.rich_console.print(
                "[yellow]Copying MODEL_DIR contents for run phase...[/yellow]"
            )

            # Copy docker/ and scripts/ from MODEL_DIR (without deleting existing ones first)
            for subdir in ["docker", "scripts"]:
                src_path = Path(model_dir_env) / subdir
                if src_path.exists():
                    dest_path = Path(subdir)
                    # Use copytree with dirs_exist_ok=True to merge instead of replace
                    if dest_path.exists():
                        # Only warn, don't delete existing directories
                        self.rich_console.print(
                            f"[dim]  Note: Merging {subdir}/ from MODEL_DIR with existing directory[/dim]"
                        )
                    shutil.copytree(
                        src_path,
                        dest_path,
                        dirs_exist_ok=True,
                        ignore=ignore_cache_files,
                    )

            self.rich_console.print(
                "[green]✓ MODEL_DIR structure copied (docker/, scripts/)[/green]"
            )
        elif not os.path.exists(model_dir_env):
            self.rich_console.print(
                f"[yellow]⚠️  Warning: MODEL_DIR '{model_dir_env}' does not exist, using current directory[/yellow]"
            )

        # Step 2: Copy madengine's common scripts (pre_scripts, post_scripts, tools)
        # This provides the execution framework scripts
        # Find madengine installation path (works for both development and installed package)
        madengine_common = None

        # Option 1: Development mode - check if running from source
        dev_path = Path("src/madengine/scripts/common")
        if dev_path.exists():
            madengine_common = dev_path
            print(f"Found madengine scripts in development mode: {madengine_common}")
        else:
            # Option 2: Installed package - find via module location
            try:
                import madengine

                madengine_module_path = Path(madengine.__file__).parent
                installed_path = madengine_module_path / "scripts" / "common"
                if installed_path.exists():
                    madengine_common = installed_path
                    print(
                        f"Found madengine scripts in installed package: {madengine_common}"
                    )
            except Exception as e:
                print(f"Could not locate madengine scripts: {e}")

        if madengine_common and madengine_common.exists():
            print(
                f"Copying madengine common scripts from {madengine_common} to scripts/common"
            )

            dest_common = Path("scripts/common")
            # Ensure the destination directory exists before copying
            dest_common.mkdir(parents=True, exist_ok=True)
            # Copy pre_scripts, post_scripts, tools, entrypoints if they exist
            for item in [
                "pre_scripts",
                "post_scripts",
                "tools",
                "entrypoints",
                "tools.json",
                "test_echo.sh",
            ]:
                src_item = madengine_common / item
                if src_item.exists():
                    dest_item = dest_common / item
                    if dest_item.exists():
                        if dest_item.is_dir():
                            shutil.rmtree(dest_item)
                        else:
                            dest_item.unlink()

                    if src_item.is_dir():
                        shutil.copytree(src_item, dest_item, ignore=ignore_cache_files)
                    else:
                        shutil.copy2(src_item, dest_item)
                    print(f"  Copied {item}")
        else:
            self.rich_console.print(
                "[yellow]⚠️  Could not find madengine scripts directory[/yellow]"
            )

        # Step 3: REMOVED - Distribution to model directories is incorrect
        # scripts/common should remain at <cwd>/scripts/common/ for proper relative path access
        # Model scripts reference it via ../scripts/common/ from their directory (e.g., scripts/dummy/)
        #
        # This ensures compatibility with legacy workflow where:
        # - scripts/common/ stays at working directory root
        # - Model scripts use ../scripts/common/ relative paths
        # - ContainerRunner mounts the entire working directory preserving structure
        #
        # Note: K8s and Slurm deployments have their own script handling mechanisms
        # and do not rely on this local filesystem operation

    def _filter_images_by_gpu_compatibility(
        self, built_images: Dict, runtime_gpu_vendor: str, runtime_gpu_arch: str
    ) -> Dict:
        """Filter images compatible with runtime GPU vendor and architecture."""
        compatible_images = {}
        for model_name, image_info in built_images.items():
            if not image_info.get("gpu_vendor", ""):
                self.rich_console.print(
                    f"[yellow]  Warning: {model_name} has no gpu_vendor, treating as compatible (legacy)[/yellow]"
                )
                compatible_images[model_name] = image_info
                continue
        built_with_vendor = {
            k: v for k, v in built_images.items() if v.get("gpu_vendor")
        }
        compat, skipped = _filter_by_gpu_compat(
            built_with_vendor, runtime_gpu_vendor, runtime_gpu_arch
        )
        compatible_images.update(compat)
        for model_name, reason in skipped:
            self.rich_console.print(f"[dim]  Skipping {model_name}: {reason}[/dim]")
        return compatible_images

    def _filter_images_by_gpu_architecture(
        self, built_images: Dict, runtime_gpu_arch: str
    ) -> Dict:
        """Legacy method for backward compatibility."""
        # Get runtime GPU vendor
        runtime_gpu_vendor = self.context.get_gpu_vendor() if self.context else "NONE"
        return self._filter_images_by_gpu_compatibility(
            built_images, runtime_gpu_vendor, runtime_gpu_arch
        )

    def _filter_images_by_skip_gpu_arch(
        self, built_images: Dict, built_models: Dict, runtime_gpu_arch: str
    ) -> Dict:
        """Filter out models that should skip the current GPU architecture."""
        disable = getattr(self.args, "disable_skip_gpu_arch", False)
        if disable:
            self.rich_console.print(
                "[dim]  --disable-skip-gpu-arch flag set, skipping GPU architecture checks[/dim]"
            )
            return built_images
        compatible_images, skipped = _filter_by_skip_gpu_arch(
            built_images, built_models, runtime_gpu_arch, disable_skip=False
        )
        for key, image_info, gpu_arch in skipped:
            # built_images is keyed by the Docker image tag. The card name is
            # what the execution summary and perf.csv both have to record.
            card = built_models.get(key) or {}
            model_name = card.get("name") or key
            self.rich_console.print(
                f"[yellow]  Skipping model {model_name} as it is not supported on {gpu_arch} architecture.[/yellow]"
            )
            if not self._is_dry_run():
                self._write_skipped_status(model_name, image_info, gpu_arch)
        return compatible_images

    def _resolve_slurm_gpu_arch(self, slurm_config: Dict) -> Optional[str]:
        """
        GPU architecture of the compute nodes a SLURM job will run on.

        get_system_gpu_architecture() is what the local path uses, and on a SLURM
        login node it describes a machine with no GPUs. So: slurm.gpu_arch if the
        caller states it, otherwise one srun of rocminfo on the target partition.

        Returns None when neither yields an answer. The caller must treat that as
        unknown -- skipping a model because its arch could not be read would drop
        it from a run with no evidence it was unsupported.
        """
        explicit = str(slurm_config.get("gpu_arch") or "").strip()
        if explicit:
            self.rich_console.print(
                f"[dim]  Target GPU architecture from slurm.gpu_arch: {explicit}[/dim]"
            )
            return explicit

        from madengine.deployment.slurm_node_selector import SlurmNodeSelector

        partition = slurm_config.get("partition", "")
        self.rich_console.print(
            f"[dim]  Probing a node in partition {partition or '(default)'} "
            f"for its GPU architecture (set slurm.gpu_arch to skip this)...[/dim]"
        )
        selector = SlurmNodeSelector(
            console=self.rich_console,
            reservation=slurm_config.get("reservation"),
            timeout=int(slurm_config.get("node_check_timeout", 120)),
        )
        arch = selector.probe_gpu_arch(
            partition=partition,
            constraint=slurm_config.get("constraint"),
            exclude=slurm_config.get("exclude"),
            nodelist=slurm_config.get("nodelist"),
        )
        if arch:
            self.rich_console.print(
                f"[dim]  Compute node GPU architecture: {arch}[/dim]"
            )
        return arch

    def _apply_skip_gpu_arch_for_slurm(
        self, manifest_file: str
    ) -> Tuple[int, List[str]]:
        """
        Drop models whose skip_gpu_arch names the SLURM nodes' architecture.

        Same rule and same SKIPPED rows as the local path, applied before sbatch.
        The deployment reads the manifest back and submits built_models' first
        entry, so a skipped model has to leave both built_models and
        built_images. That filtered view is a per-run copy. The build manifest
        stays as the build wrote it: rewriting it in place made the next run,
        and ``--disable-skip-gpu-arch``, see an empty manifest.

        Returns:
            (number of models left to submit, names of the models skipped)
        """
        self._slurm_submit_manifest = manifest_file
        try:
            with open(manifest_file, "r") as f:
                manifest = json.load(f)
        except (OSError, ValueError):
            # Unreadable is the deployment's error to report, same as a
            # missing file. Filtering cannot run, so do not abort here.
            return None, []
        built_images = manifest.get("built_images", {})
        built_models = manifest.get("built_models", {})

        if getattr(self.args, "disable_skip_gpu_arch", False):
            self.rich_console.print(
                "[dim]  --disable-skip-gpu-arch flag set, skipping GPU architecture checks[/dim]"
            )
            return len(built_images), []

        # The probe costs an srun that may queue for minutes; spend it only when
        # some card actually restricts its architecture.
        if not any(built_models.get(k, {}).get("skip_gpu_arch") for k in built_images):
            return len(built_images), []

        from madengine.deployment.config_loader import ConfigLoader

        # Resolved through the same loader SlurmDeployment uses, so the probe
        # targets the partition the job will be submitted to, defaults included.
        slurm_config = ConfigLoader.load_slurm_config(self.additional_context).get(
            "slurm", {}
        )

        self.rich_console.print(
            "[cyan]Checking skip_gpu_arch model restrictions...[/cyan]"
        )
        gpu_arch = self._resolve_slurm_gpu_arch(slurm_config)
        if not gpu_arch:
            restricted = [
                k for k in built_images if built_models.get(k, {}).get("skip_gpu_arch")
            ]
            self.rich_console.print(
                "[bold yellow]⚠️  skip_gpu_arch could NOT be enforced: the compute nodes' "
                "GPU architecture is unknown (probe failed or found no gfx agent). "
                f"Submitting anyway: {', '.join(restricted)}. "
                "Set slurm.gpu_arch in --additional-context to enforce it.[/bold yellow]"
            )
            return len(built_images), []

        compatible = self._filter_images_by_skip_gpu_arch(
            built_images, built_models, gpu_arch
        )
        skipped = [k for k in built_images if k not in compatible]
        if not skipped:
            return len(compatible), []

        skipped_names = [built_models.get(k, {}).get("name", k) for k in skipped]
        if not compatible:
            # Nothing is submitted, so there is no filtered copy to hand over.
            return 0, skipped_names

        filtered = dict(manifest)
        filtered["built_images"] = compatible
        filtered["built_models"] = {
            k: v for k, v in built_models.items() if k not in skipped
        }
        # A shared name lets two runs of this manifest overwrite each other's
        # submission copy. The write is outside the read handler above: if it
        # fails, the caller must not fall through to the original manifest.
        filtered_path = _skip_gpu_arch_manifest_path(manifest_file)
        with open(filtered_path, "w") as f:
            json.dump(filtered, f, indent=2)
        self._slurm_submit_manifest = filtered_path
        return len(compatible), skipped_names

    def _handoff_manifest_docker_env_vars(self, manifest: Dict) -> None:
        """Copy ``context.docker_env_vars`` into ``additional_context``.

        The deployment layer never sees the manifest context. Keys already set
        at runtime stay; keys that exist only in the manifest are filled in.
        """
        context = manifest.get("context") if isinstance(manifest, dict) else None
        manifest_env = (
            context.get("docker_env_vars") if isinstance(context, dict) else None
        )
        if not isinstance(manifest_env, dict) or not manifest_env:
            return
        dest = self.additional_context.get("docker_env_vars")
        if not isinstance(dest, dict):
            self.additional_context["docker_env_vars"] = dict(manifest_env)
            return
        for key, value in manifest_env.items():
            dest.setdefault(key, value)

    def _write_skipped_status(
        self, model_name: str, image_info: Dict, gpu_arch: str
    ) -> None:
        """Write SKIPPED status to perf CSV for models that were skipped.

        Args:
            model_name: Name of the model that was skipped
            image_info: Image information dictionary
            gpu_arch: GPU architecture that caused the skip
        """
        try:
            import json
            import tempfile

            from madengine.reporting.update_perf_csv import update_perf_csv

            # Create a perf entry for the skipped model
            perf_entry = {
                "model": model_name,
                "status": "SKIPPED",
                "reason": f"Model not supported on {gpu_arch} architecture",
                "gpu_architecture": gpu_arch,
            }

            # Write to temporary JSON file
            with tempfile.NamedTemporaryFile(
                mode="w", suffix=".json", delete=False
            ) as f:
                json.dump(perf_entry, f)
                temp_file = f.name

            # Get output CSV path from args
            output_csv = getattr(self.args, "output", "perf.csv")

            # Update perf CSV with skipped entry
            update_perf_csv(exception_result=temp_file, perf_csv=output_csv)

            # Clean up temp file
            import os

            os.unlink(temp_file)

        except Exception as e:
            self.rich_console.print(
                f"[dim]  Warning: Could not write SKIPPED status to CSV: {e}[/dim]"
            )

    def _infer_deployment_target(
        self, config: Dict, model_info: Optional[Dict] = None
    ) -> str:
        """
        Infer deployment target from configuration structure.

        Convention over Configuration:
        - ``platform`` of ``bare_metal`` → bare-metal (conda, no Docker).
          Omitted ``platform`` means Docker. A ``bare_metal`` key is rejected.
        - Presence of "llm_d" field → llm-d deployment
        - Presence of "k8s" or "kubernetes" field → k8s deployment
        - Presence of "slurm" field → slurm deployment
          - ...with slurm.scheduler == "spur" (or deploy == "spur") → spur deployment
        - A self-managed SLURM launcher (slurm_multi) → slurm deployment
        - None of the above → local execution

        Args:
            config: Configuration dictionary
            model_info: The manifest's model card, consulted for the launcher when
                ``config`` does not name one. A runtime ``distributed`` override
                replaces the stored block wholesale, so ``config`` alone can lose a
                launcher the model card declared.

        Returns:
            Deployment target: "bare_metal", "llm-d", "k8s", "spur", "slurm", or "local"
        """
        from madengine.orchestration.platform import resolve_context_platform

        if resolve_context_platform(config) == "bare_metal":
            return "bare_metal"
        # Checked next: an llm-d config also carries a "k8s" block, which
        # configures the benchmark-client Job.
        if "llm_d" in config:
            return "llm-d"
        elif "k8s" in config or "kubernetes" in config:
            return "k8s"
        elif "slurm" in config:
            # Spur reuses the "slurm" config block (it ships SLURM-compatible
            # CLI shims), so the flavor is distinguished by an inner key rather
            # than by a top-level one.
            slurm_config = config.get("slurm") or {}
            # An explicit deploy == "spur" is accepted too: ConfigLoader validates
            # that form (build honours it), so the run path must agree or the same
            # config would build for spur and run the stock SLURM template.
            if (
                str(slurm_config.get("scheduler", "")).lower() == "spur"
                or str(config.get("deploy", "")).lower() == "spur"
            ):
                return "spur"
            return "slurm"
        # slurm_multi runs the model's own .slurm script through sbatch/srun, so it is
        # a SLURM deployment by construction. Without this a model card that declared
        # the launcher but no `slurm` block inferred "local" and was handed to the
        # container runner, which never reaches the slurm_multi path at all.
        # Resolve the launcher exactly as SlurmDeployment._resolve_launcher does
        # (deployment config first, model card second) so the two cannot disagree.
        launcher = resolve_launcher_from_sources(
            (config.get("distributed") or {}).get("launcher"),
            ((model_info or {}).get("distributed") or {}).get("launcher"),
            default="",
        )
        if is_self_managed_launcher(launcher):
            return "slurm"
        return "local"
