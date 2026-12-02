#!/usr/bin/env python3
"""
Docker Container Runner Module for madengine

This module handles the Docker container execution phase separately from building,
enabling distributed workflows where containers are run on remote nodes
using pre-built images.
"""

import hashlib
import json
import os
import re
import shlex
import shutil
import socket
import subprocess
import time
import typing
import warnings
from contextlib import redirect_stderr, redirect_stdout

from rich.console import Console as RichConsole

from madengine.core.additional_context_defaults import DEFAULT_GUEST_OS
from madengine.core.auth import (
    _usable_credentials,
    github_clone_identity,
    login_to_registry,
)
from madengine.core.console import Console, redact_secrets
from madengine.core.context import Context
from madengine.core.dataprovider import Data
from madengine.core.docker import Docker
from madengine.core.image_digest import resolve_pinned_image
from madengine.core.timeout import Timeout, subprocess_timeout
from madengine.deployment.base import PERFORMANCE_LOG_PATTERN
from madengine.deployment.common import (
    canonicalize_distributed_launcher,
    is_cumulative_report,
    is_self_managed_launcher,
)
from madengine.execution.container_runner_helpers import (
    container_name_from_image_ref,
    log_text_has_error_pattern,
    make_run_log_file_path,
    resolve_log_error_scan_config,
    resolve_run_status,
    resolve_run_timeout,
)
from madengine.reporting.update_perf_csv import (
    PERF_CSV_HEADER,
    flatten_tags,
    update_perf_csv,
)
from madengine.reporting.update_perf_super import (
    update_perf_super_csv,
    update_perf_super_json,
)
from madengine.utils.config_parser import ConfigParser
from madengine.utils.gpu_config import resolve_runtime_gpus
from madengine.utils.ops import PythonicTee, file_print
from madengine.utils.path_utils import get_madengine_root, scripts_base_dir_from
from madengine.utils.run_details import get_build_number, get_pipeline
from madengine.utils.therock_markers import is_therock_tree


# Shell environment variables forwarded into the container for SLURM jobs.
# A launcher's variables must be listed here or they never reach the model
# script, which then silently falls back to its single-node defaults.
SLURM_PASSTHROUGH_ENV_VARS = [
    'MASTER_ADDR', 'MASTER_PORT', 'WORLD_SIZE', 'RANK', 'NODE_RANK',
    'NNODES', 'NPROC_PER_NODE', 'MAD_MULTI_NODE_RUNNER',
    'MAD_COLLECT_METRICS', 'NCCL_SOCKET_IFNAME', 'GLOO_SOCKET_IFNAME',
    'NCCL_DEBUG', 'NCCL_IB_DISABLE', 'NCCL_NET_GDR_LEVEL',
    # Primus launcher (config path and optional CLI extra args)
    'PRIMUS_CONFIG_PATH', 'PRIMUS_CLI_EXTRA',
    # Rendezvous timeout so all nodes can join after pull
    'TORCH_ELASTIC_RDZV_TIMEOUT',
    # GPU visibility variables for Ray-based launchers (vLLM, SGLang)
    # CRITICAL: These must be passed to Docker for proper GPU device mapping
    'HIP_VISIBLE_DEVICES', 'ROCR_VISIBLE_DEVICES', 'CUDA_VISIBLE_DEVICES',
    # SGLang disaggregated topology and peer list, exported by the SLURM job
    # script. Without them the model run.sh falls back to a single-node default
    # (xP=1/yD=1, IPADDRS=localhost) and multi-node bring-up silently degrades.
    'SGLANG_DISAGG_MODE', 'SGLANG_DISAGG_PREFILL_NODES',
    'SGLANG_DISAGG_DECODE_NODES', 'SGLANG_DISAGG_TOTAL_NODES',
    'SGLANG_NODE_IPS', 'SGLANG_NODE_RANK', 'SGLANG_TP_SIZE',
]


def _print_run_env_table(
    gpu_vendor: str,
    context,
    model_docker,
    rich_console,
) -> None:
    """Print a side-by-side environment table for host and container.

    Covers AMD (installation type, ROCm root, ROCm version) and NVIDIA
    (installation type, CUDA root, CUDA version) for both sides.
    Follows container_runner.py convention: rich_console for styled borders,
    plain print() for data rows (so they appear in the run log file).
    """
    from pathlib import Path

    COL_W = 36  # width of each data column

    def row(label: str, host_val: str, container_val: str) -> str:
        return f"  {label:<26}  {host_val:<{COL_W}}  {container_val:<{COL_W}}"

    def separator() -> str:
        return "  " + "-" * (26 + 2 + COL_W + 2 + COL_W)

    def _sh(cmd: str) -> str:
        """Run a command in the container and return stripped output."""
        try:
            return (model_docker.sh(cmd) or "").strip()
        except Exception:
            return "N/A"

    rich_console.print("\n[bold blue]🖥️   RUN PHASE ENVIRONMENT[/bold blue]")
    rich_console.print(f"[dim]{'=' * 80}[/dim]")
    print(row("", "HOST", "CONTAINER"))
    print(separator())

    if "AMD" in gpu_vendor:
        # ── Host side ──────────────────────────────────────────────
        host_rocm_root = getattr(context, "_rocm_path", None) or "unknown"
        _host_rocm_path = Path(host_rocm_root)
        host_install_type = (
            "therock"
            if _host_rocm_path.is_dir() and is_therock_tree(_host_rocm_path)
            else "apt install" if _host_rocm_path.is_dir() else "unknown"
        )
        try:
            host_rocm_ver = context._get_tool_manager().get_version() or "unknown"
        except Exception:
            host_rocm_ver = "unknown"

        # ── Container side ─────────────────────────────────────────
        # Installation type: if rocm-sdk resolves a root it is TheRock;
        # otherwise fall back to the traditional .info/version marker.
        # Avoids nested quoting issues by not embedding $(...) inside [ -f "..." ].
        ctr_install_type = _sh(
            "if command -v rocm-sdk >/dev/null 2>&1 "
            "&& rocm-sdk path --root >/dev/null 2>&1; "
            "then echo therock; "
            "elif [ -f /opt/rocm/.info/version ]; then echo 'apt install'; "
            "else echo unknown; fi"
        )

        # ROCm root: prefer rocm-sdk, then ROCM_PATH env, then /opt/rocm
        ctr_rocm_root = _sh(
            "rocm-sdk path --root 2>/dev/null " '|| echo "${ROCM_PATH:-/opt/rocm}"'
        )

        # ROCm version: prefer rocm-sdk, then .info/version, then rocminfo
        ctr_rocm_ver = _sh(
            "rocm-sdk version 2>/dev/null "
            '|| cat "${ROCM_PATH:-/opt/rocm}/.info/version" 2>/dev/null '
            "|| rocminfo 2>/dev/null | grep -i 'ROCm Version' | head -n1 | sed 's/.*[Vv]ersion:[[:space:]]*//;s/[[:space:]].*//;s/[^0-9.]//g' 2>/dev/null "
            "|| echo unknown"
        )

        print(row("GPU Vendor", "AMD", "AMD"))
        print(row("Installation Type", host_install_type, ctr_install_type))
        print(row("ROCm Root", host_rocm_root, ctr_rocm_root))
        print(row("ROCm Version", host_rocm_ver, ctr_rocm_ver))

    elif "NVIDIA" in gpu_vendor:
        # ── Host side ──────────────────────────────────────────────
        def _host_sh(cmd: str) -> str:
            try:
                return subprocess.check_output(
                    cmd, shell=True, stderr=subprocess.DEVNULL, text=True
                ).strip()
            except Exception:
                return "unknown"

        host_cuda_root = _host_sh(
            "nvcc --version 2>/dev/null | sed -n 's/.*release \\([0-9][0-9.]*\\).*/\\1/p' | head -1 | "
            "xargs -I{} dirname $(which nvcc 2>/dev/null) 2>/dev/null | xargs dirname 2>/dev/null "
            '|| echo "${CUDA_PATH:-${CUDA_HOME:-/usr/local/cuda}}"'
        )
        host_cuda_ver = _host_sh(
            "nvcc --version 2>/dev/null | sed -n 's/.*release \\([0-9][0-9.]*\\).*/\\1/p' | head -1 "
            "|| nvidia-smi 2>/dev/null | sed -n 's/.*CUDA Version: \\([0-9][0-9.]*\\).*/\\1/p' | head -1 "
            "|| echo unknown"
        )

        # ── Container side ─────────────────────────────────────────
        ctr_cuda_root = _sh(
            "dirname $(which nvcc 2>/dev/null) 2>/dev/null | xargs dirname 2>/dev/null "
            '|| echo "${CUDA_PATH:-${CUDA_HOME:-/usr/local/cuda}}"'
        )
        ctr_cuda_ver = _sh(
            "nvcc --version 2>/dev/null | sed -n 's/.*release \\([0-9][0-9.]*\\).*/\\1/p' | head -1 "
            "|| nvidia-smi 2>/dev/null | sed -n 's/.*CUDA Version: \\([0-9][0-9.]*\\).*/\\1/p' | head -1 "
            "|| echo unknown"
        )

        print(row("GPU Vendor", "NVIDIA", "NVIDIA"))
        print(row("Installation Type", "CUDA toolkit", "CUDA toolkit"))
        print(row("CUDA Root", host_cuda_root, ctr_cuda_root))
        print(row("CUDA Version", host_cuda_ver, ctr_cuda_ver))

    print(separator())
    rich_console.print(f"[dim]{'=' * 80}[/dim]\n")


# Marker echoed by the container when the stale results file survives the
# unlink; kept out of the command string so both sides cannot drift.
_STALE_LEFT = "MAD_STALE_RESULTS_LEFT"


def _resolve_multiple_results_path(multiple_results: str, model_dir: str) -> typing.Optional[str]:
    """Resolve multiple_results CSV path: try cwd then model_dir. Return first that exists."""
    if not multiple_results:
        return None
    if os.path.isfile(multiple_results):
        return multiple_results
    path_in_model_dir = os.path.join(model_dir, multiple_results)
    if os.path.isfile(path_in_model_dir):
        return path_in_model_dir
    return None


def _docker_image_exists_locally(image: str) -> bool:
    """Return True if ``docker image inspect`` succeeds for *image* (argv list; no shell)."""
    try:
        subprocess.run(
            ["docker", "image", "inspect", image],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=True,
        )
        return True
    except (subprocess.CalledProcessError, OSError):
        return False


def _bash_quote_path(path: str) -> str:
    """Shell-escape a path for ``bash -c`` in the container (POSIX)."""
    return shlex.quote(os.path.normpath((path or "").replace("\\", "/")))


def git_safe_directory_command(path: str) -> str:
    """Return a shell command that marks ``path`` as a git safe.directory.

    TheRock images do not ship git. Skipping the config when git is absent
    keeps the run going. When git is installed, a failing ``git config``
    still fails the command.

    ``-C /`` keeps git from resolving the workspace's ``.git`` first. A
    worktree checkout is a ``.git`` file whose gitdir lives outside the
    bind mount, and ``git config --global`` otherwise exits 128 before it
    writes the setting.
    """
    quoted = _bash_quote_path(path)
    return (
        "if command -v git >/dev/null 2>&1; then "
        f"git -C / config --global --add safe.directory {quoted}; "
        "fi"
    )


def _cp_model_dir_file_to_cwd_cmd(model_dir: str, relative_path: str) -> str:
    """``cp --`` from ``model_dir/relative`` to ``.`` with quoted paths (no injection)."""
    rel = (relative_path or "").strip()
    src = os.path.normpath(os.path.join(model_dir, rel)).replace("\\", "/")
    return f"cp -- {_bash_quote_path(src)} {_bash_quote_path('.')} 2>/dev/null || true"


class ContainerRunner:
    """Class responsible for running Docker containers with models."""

    def _merge_slurm_env_from_shell(self) -> int:
        """Copy the allowlisted SLURM/launcher variables from the shell into
        ``docker_env_vars``. Returns how many were found."""
        merged = 0
        for var_name in SLURM_PASSTHROUGH_ENV_VARS:
            if var_name in os.environ:
                self.context.ctx["docker_env_vars"][var_name] = os.environ[var_name]
                merged += 1
        return merged

    def __init__(
        self,
        context: Context = None,
        data: Data = None,
        console: Console = None,
        live_output: bool = False,
        additional_context: typing.Dict = None,
    ):
        """Initialize the Container Runner.

        Args:
            context: The madengine context
            data: The data provider instance
            console: Optional console instance
            live_output: Whether to show live output
            additional_context: Additional configuration context (for GPU resolution)
        """
        self.context = context
        self.data = data
        self.console = console or Console(live_output=live_output)
        self.live_output = live_output
        self.rich_console = RichConsole()
        self.credentials = None
        self.perf_csv_path = "perf.csv"  # Default output path
        self.additional_context = additional_context or {}

        # Ensure runtime context is initialized for container operations
        if self.context:
            self.context.ensure_runtime_context()

    def set_perf_csv_path(self, path: str):
        """Set the path for the performance CSV output file.

        Args:
            path: Path to the performance CSV file
        """
        self.perf_csv_path = path

    def ensure_perf_csv_exists(self):
        """Ensure the performance CSV file exists with proper headers."""
        if not os.path.exists(self.perf_csv_path):
            file_print(
                PERF_CSV_HEADER,
                filename=self.perf_csv_path,
                mode="w",
            )
            print(f"Created performance CSV file: {self.perf_csv_path}")

    def create_run_details_dict(
        self, model_info: typing.Dict, build_info: typing.Dict, run_results: typing.Dict
    ) -> typing.Dict:
        """Create a run details dictionary similar to RunDetails class in run_models.py.

        Args:
            model_info: Model information dictionary
            build_info: Build information from manifest
            run_results: Container execution results

        Returns:
            dict: Run details dictionary for CSV generation
        """
        import os

        # Resolve GPU count using hierarchical resolution
        resolved_gpu_count = resolve_runtime_gpus(model_info, self.additional_context)

        # Convert -1 (all GPUs) to actual system GPU count for accurate reporting
        if resolved_gpu_count == -1 and self.context:
            try:
                system_ngpus = int(
                    self.context.ctx["docker_env_vars"]["MAD_SYSTEM_NGPUS"]
                )
                resolved_gpu_count = system_ngpus
                print(
                    f"ℹ️  Converted n_gpus=-1 to actual system GPU count: {system_ngpus}"
                )
            except (KeyError, ValueError, TypeError):
                # If system GPU count not available, keep -1
                pass

        # Determine number of nodes and GPUs per node
        # Priority: 1. SLURM env vars, 2. additional_context, 3. model_info, 4. default (1)
        nnodes = "1"  # Default for local execution
        gpus_per_node = str(resolved_gpu_count)

        # Check for SLURM multi-node environment
        if os.environ.get("MAD_DEPLOYMENT_TYPE") == "slurm":
            # Get from SLURM environment variables (most accurate for SLURM jobs)
            slurm_nnodes = os.environ.get("NNODES") or os.environ.get("SLURM_NNODES")
            slurm_gpus_per_node = os.environ.get("GPUS_PER_NODE") or os.environ.get(
                "SLURM_GPUS_PER_NODE"
            )

            if slurm_nnodes:
                nnodes = str(slurm_nnodes)
                print(f"ℹ️  Detected SLURM multi-node: {nnodes} nodes")

            if slurm_gpus_per_node:
                gpus_per_node = str(slurm_gpus_per_node)
                print(f"ℹ️  GPUs per node: {gpus_per_node}")

        # Fallback to additional_context (for non-SLURM or if env vars not set)
        if nnodes == "1" and self.additional_context:
            slurm_config = self.additional_context.get("slurm", {})
            if slurm_config:
                ctx_nodes = slurm_config.get("nodes")
                ctx_gpus = slurm_config.get("gpus_per_node")
                if ctx_nodes:
                    nnodes = str(ctx_nodes)
                if ctx_gpus:
                    gpus_per_node = str(ctx_gpus)

        # Final fallback to model_info
        if nnodes == "1":
            nnodes = model_info.get("nnodes", "1")

        # Calculate total GPUs
        try:
            total_gpus = int(nnodes) * int(gpus_per_node)
        except (ValueError, TypeError):
            total_gpus = resolved_gpu_count
        
        launcher = self._resolve_launcher(model_info, announce=True)

        # Apply deployment-specific defaults if no launcher specified
        deployment_type = os.environ.get("MAD_DEPLOYMENT_TYPE", "local")
        if not launcher:
            if deployment_type == "kubernetes":
                launcher = "native"
                print(f"🚀 Launcher defaulted to 'native' for kubernetes deployment")
            elif deployment_type == "slurm":
                # For SLURM, try to get launcher type from environment or default to torchrun
                # Note: "slurm" is the deployment type, not the launcher
                launcher = os.environ.get("MAD_LAUNCHER_TYPE", "torchrun")
                print(f"🚀 Launcher defaulted to '{launcher}' for slurm deployment")
            elif deployment_type == "local":
                launcher = "docker"
                print(f"🚀 Launcher defaulted to 'docker' for local deployment")

        # Print final launcher selection
        if launcher:
            print(
                f"✅ Final launcher selected: '{launcher}' (deployment_type: {deployment_type})"
            )
        else:
            print(f"⚠️  No launcher specified (deployment_type: {deployment_type})")

        # Create run details dict with all required fields
        run_details = {
            "model": model_info["name"],
            "n_gpus": str(total_gpus),  # Total GPUs across all nodes
            "nnodes": nnodes,
            "gpus_per_node": gpus_per_node,
            "training_precision": model_info.get("training_precision", ""),
            "pipeline": get_pipeline(),
            "args": model_info.get("args", ""),
            "tags": model_info.get("tags", ""),
            "docker_file": build_info.get("dockerfile", ""),
            "base_docker": build_info.get("base_docker", ""),
            "docker_sha": build_info.get("docker_sha", ""),
            "docker_image": run_results.get(
                "docker_image", build_info.get("docker_image", "")
            ),
            "git_commit": run_results.get("git_commit", ""),
            "machine_name": run_results.get("machine_name", ""),
            "deployment_type": os.environ.get(
                "MAD_DEPLOYMENT_TYPE", "local"
            ),  # local, slurm, etc.
            "launcher": launcher,  # Distributed launcher: torchrun, vllm, sglang, deepspeed, etc.
            "gpu_architecture": (
                (self.context.ctx.get("docker_env_vars") or {}).get(
                    "MAD_SYSTEM_GPU_ARCHITECTURE", ""
                )
                if self.context
                else ""
            ),
            "performance": run_results.get("performance", ""),
            "metric": run_results.get("metric", ""),
            "relative_change": "",
            "status": run_results.get("status", "FAILURE"),
            "build_duration": build_info.get("build_duration", ""),
            "test_duration": run_results.get("test_duration", ""),
            "dataname": run_results.get("dataname", ""),
            "data_provider_type": run_results.get("data_provider_type", ""),
            "data_size": run_results.get("data_size", ""),
            "data_download_duration": run_results.get("data_download_duration", ""),
            "build_number": get_build_number(),
            "additional_docker_run_options": model_info.get(
                "additional_docker_run_options", ""
            ),
        }

        # Flatten tags if they are in list format
        flatten_tags(run_details)

        # Parse and load config file if present in args for perf_entry_super.json
        try:
            scripts_path = model_info.get("scripts", "")
            scripts_base_dir = scripts_base_dir_from(scripts_path)
            config_parser = ConfigParser(scripts_base_dir=scripts_base_dir)
            run_details["configs"] = config_parser.parse_and_load(
                model_info.get("args", ""), scripts_path
            )
        except Exception as e:
            print(f"⚠️  Warning: Could not parse config file: {e}")
            run_details["configs"] = None

        return run_details

    def _create_setup_failure_perf_entry(
        self,
        model_info: typing.Dict,
        build_info: typing.Dict,
        image_name: str,
        error_message: str,
    ) -> typing.Dict:
        """Build a minimal perf entry for failures that occur before run_container (e.g. pull failed).

        Used so that every failed model is recorded in the performance table with status FAILURE.
        """
        machine_name = ""
        if self.console:
            try:
                machine_name = self.console.sh("hostname")
            except Exception:
                pass

        tags = model_info.get("tags", "")
        if isinstance(tags, list):
            tags = ",".join(str(t) for t in tags)

        return {
            "model": model_info.get("name", image_name),
            "n_gpus": str(model_info.get("n_gpus", "1")),
            "nnodes": "1",
            "gpus_per_node": str(model_info.get("n_gpus", "1")),
            "training_precision": model_info.get("training_precision", ""),
            "pipeline": get_pipeline(),
            "args": model_info.get("args", ""),
            "tags": tags,
            "docker_file": build_info.get("dockerfile", ""),
            "base_docker": build_info.get("base_docker", ""),
            "docker_sha": build_info.get("docker_sha", ""),
            "docker_image": build_info.get("docker_image", image_name),
            "git_commit": "",
            "machine_name": machine_name,
            "deployment_type": os.environ.get("MAD_DEPLOYMENT_TYPE", "local"),
            "launcher": "",
            "gpu_architecture": (
                self.context.ctx.get("docker_env_vars", {}).get(
                    "MAD_SYSTEM_GPU_ARCHITECTURE", ""
                )
                if self.context
                else ""
            ),
            "performance": "",
            "metric": "",
            "relative_change": "",
            "status": "FAILURE",
            "build_duration": build_info.get("build_duration", ""),
            "test_duration": "",
            "dataname": "",
            "data_provider_type": "",
            "data_size": "",
            "data_download_duration": "",
            "build_number": get_build_number(),
            "additional_docker_run_options": model_info.get(
                "additional_docker_run_options", ""
            ),
        }

    def load_build_manifest(
        self, manifest_file: str = "build_manifest.json"
    ) -> typing.Dict:
        """Load build manifest from file.

        Args:
            manifest_file: Path to build manifest file

        Returns:
            dict: Build manifest data
        """
        with open(manifest_file, "r") as f:
            manifest = json.load(f)

        print(f"Loaded build manifest from: {manifest_file}")
        return manifest

    def login_to_registry(self, registry: str, credentials: typing.Dict = None) -> None:
        """Login to a Docker registry for pulling images.

        Delegates to :func:`madengine.core.auth.login_to_registry`.
        Does not raise on failure so public images can still be pulled.
        """
        login_to_registry(
            registry,
            credentials,
            console=self.console,
            rich_console=self.rich_console,
            raise_on_failure=False,
        )

    def _pull_timeout_secs(self) -> int:
        """Seconds allowed for ``docker pull``.

        ``MAD_DOCKER_PULL_TIMEOUT_SECS`` overrides the 1800s default. A missing,
        blank, non-integer, or non-positive value keeps the default and, when a
        value was set, says so. It does not raise: the caller treats any
        exception from :meth:`pull_image` as a failed pull.
        """
        default = 1800
        raw = os.environ.get("MAD_DOCKER_PULL_TIMEOUT_SECS", "").strip()
        if not raw:
            return default
        try:
            value = int(raw)
        except ValueError:
            value = 0
        if value > 0:
            return value
        self.rich_console.print(
            "[yellow]Warning: MAD_DOCKER_PULL_TIMEOUT_SECS="
            f"{raw!r} is not a positive number of seconds; "
            f"using {default}.[/yellow]"
        )
        return default

    def pull_image(
        self,
        registry_image: str,
        local_name: str = None,
        registry: str = None,
        credentials: typing.Dict = None,
    ) -> str:
        """Pull an image from registry.

        Args:
            registry_image: Full registry image name
            local_name: Optional local name to tag the image
            registry: Optional registry URL for authentication
            credentials: Optional credentials dictionary for authentication

        Returns:
            str: Local image name
        """
        # Login to registry if credentials are provided
        if registry and credentials:
            self.login_to_registry(registry, credentials)

        self.rich_console.print(
            f"\n[bold blue]📥 Starting docker pull from registry...[/bold blue]"
        )
        print(f"📍 Registry: {registry or 'Default'}")
        print(f"🏷️  Image: {registry_image}")

        # Force fresh pull on SLURM compute nodes to avoid corrupted cached layers
        # This prevents "permission denied" errors from corrupted image layers
        deployment_type = os.environ.get("MAD_DEPLOYMENT_TYPE", "local")
        in_slurm_job = os.environ.get("MAD_IN_SLURM_JOB", "0") == "1"

        # A pull is not a 60-second command. console.sh defaults to that, and a
        # multi-gigabyte serving image never finishes inside it, so every such
        # pull raised "Console script timeout" regardless of how healthy the
        # registry was.
        # A bad value must not raise. The caller catches every exception from
        # this function and reports it as a failed pull, then falls back to the
        # local tag. int("30m") does that before the pull starts. 0 and negative
        # values are worse: they parse, the fresh-pull policy below deletes the
        # cached image, and console.sh then rejects the timeout.
        pull_timeout = self._pull_timeout_secs()
        attempted_cache_removal = False

        if deployment_type == "slurm" and in_slurm_job:
            print(
                "🔄 Using fresh pull policy for SLURM compute node "
                "(prevents cached layer corruption)"
            )
            # Set before the call, not after. `console.sh` can raise -- its own
            # timeout, for one -- and the removal may already have deleted the
            # image by then; recording the attempt afterwards would skip the
            # diagnostic for exactly the interrupted case that most needs it.
            # The consequence outlives this function: the caller treats a failed
            # pull as "fall back to the local image", and this path has just
            # tried to delete the copy that fallback might have used.
            attempted_cache_removal = True
            # Remove any existing cached image to force fresh pull
            try:
                self.console.sh(
                    f"docker rmi -f {shlex.quote(registry_image)} 2>/dev/null || true"
                )
                print(f"✓ Removed cached image layers")
            except Exception:
                pass  # It's okay if image doesn't exist

        try:
            self.console.sh(
                f"docker pull {shlex.quote(registry_image)}", timeout=pull_timeout
            )

            if local_name:
                self.console.sh(
                    f"docker tag {shlex.quote(registry_image)} {shlex.quote(local_name)}"
                )
                print(f"🏷️  Tagged as: {local_name}")
                self.rich_console.print(
                    f"[bold green]✅ Successfully pulled and tagged image[/bold green]"
                )
                self.rich_console.print(f"[dim]{'='*80}[/dim]")
                return local_name

            self.rich_console.print(
                f"[bold green]✅ Successfully pulled image:[/bold green] [cyan]{registry_image}[/cyan]"
            )
            self.rich_console.print(f"[dim]{'='*80}[/dim]")
            return registry_image

        except Exception as e:
            self.rich_console.print(
                f"[red]❌ Failed to pull image {registry_image}: {e}[/red]"
            )
            if attempted_cache_removal:
                # Deliberately not "there is no fallback": `docker rmi -f` runs
                # with `|| true` and its result is not inspected, and it names
                # the registry reference rather than the separate local tag the
                # caller falls back to. What is certain is that removal was
                # attempted, which is enough for a reader to know where to look.
                self.rich_console.print(
                    "[red]   The fresh-pull policy attempted `docker rmi -f` on "
                    "this reference before pulling, so a cached copy may no "
                    "longer be on this node. The caller's fallback uses a "
                    "separate local tag, which may also be absent. Raise "
                    f"MAD_DOCKER_PULL_TIMEOUT_SECS (currently {pull_timeout}s) "
                    "if the pull was still running when it was cut off.[/red]"
                )
            raise

    #: Docker is started with `--workdir /myworkspace/` (core/docker.py), so every relative path
    #: in the copy below is relative to this.
    CONTAINER_WORKDIR = "/myworkspace"

    @classmethod
    def _scripts_dir(cls, scripts_arg: str, model_dir: str, model_name: str = "") -> str:
        """The directory holding a model's scripts, refusing one that contains the destination.

        The caller runs `cp -vLR --preserve=all {dir}/. {model_dir}/` in the container. The one
        property that must hold is that the source neither equals the destination nor contains
        it, because either copies the destination into itself:

        * `cp ./. run_directory/` exits 1 with "cannot copy a directory into itself".
        * `cp /. run_directory/` does not refuse -- it walks the filesystem. Measured at 1.8 GB in
          two minutes before it was interrupted. That is what a bare filename produced, since
          `os.path.dirname("run.sh")` is `""`.

        Both paths are resolved against the container's working directory first, so the comparison
        is about what is copied rather than how it is spelled: `../myworkspace/scripts/m` and
        `scripts/m` name the same directory and both pass, while `/myworkspace` and
        `run_directory` are refused however they are written.

        Lexical, not resolved: this runs on the host while the copy runs in the container, so
        symlinks cannot be followed from here. It therefore judges paths, not inodes.

        Args:
            scripts_arg: the card's `scripts` entry.
            model_dir: the copy destination, as passed to the same command.
            model_name: for the message only.

        Raises:
            ValueError: the entry names no directory, or one holding the destination.
        """
        dir_path = os.path.dirname(scripts_arg)
        if not dir_path:
            raise ValueError(
                f"model {model_name or '<unnamed>'}: 'scripts' is {scripts_arg!r}, which names "
                f"no directory, so the scripts would be copied from the filesystem root. Give a "
                f"path to the directory holding it, e.g. "
                f"'scripts/<model>/{os.path.basename(scripts_arg) or 'run.sh'}'."
            )

        def _under_workdir(path: str) -> str:
            joined = os.path.normpath(os.path.join(cls.CONTAINER_WORKDIR, path))
            # POSIX normpath keeps exactly two leading slashes, so "//" would survive as a
            # distinct spelling of the root.
            while joined.startswith("//"):
                joined = joined[1:]
            return joined

        src = _under_workdir(dir_path)
        dst = _under_workdir(model_dir)
        if src == dst or dst.startswith(src.rstrip(os.sep) + os.sep):
            raise ValueError(
                f"model {model_name or '<unnamed>'}: 'scripts' is {scripts_arg!r}, whose "
                f"directory resolves to {src!r}, which holds the destination {dst!r}. Copying it "
                f"would copy the destination into itself. Give a path to the model's own script "
                f"directory."
            )
        return dir_path

    def get_gpu_arg(self, requested_gpus: str) -> str:
        """Get the GPU arguments for docker run.

        Args:
            requested_gpus: The requested GPUs.

        Returns:
            str: The GPU arguments.
        """
        gpu_arg = ""
        gpu_vendor = self.context.ctx["docker_env_vars"]["MAD_GPU_VENDOR"]
        n_system_gpus = self.context.ctx["docker_env_vars"]["MAD_SYSTEM_NGPUS"]
        gpu_strings = self.context.ctx["docker_gpus"].split(",")

        # Parse GPU string, example: '{0-4}' -> [0,1,2,3,4]
        docker_gpus = []
        for gpu_string in gpu_strings:
            if "-" in gpu_string:
                gpu_range = gpu_string.split("-")
                docker_gpus += [
                    item for item in range(int(gpu_range[0]), int(gpu_range[1]) + 1)
                ]
            else:
                docker_gpus.append(int(gpu_string))
        docker_gpus.sort()

        # Check GPU range is valid for system
        if requested_gpus == "-1":
            print("NGPUS requested is ALL (" + ",".join(map(str, docker_gpus)) + ").")
            requested_gpus = len(docker_gpus)

        print(
            "NGPUS requested is "
            + str(requested_gpus)
            + " out of "
            + str(n_system_gpus)
        )

        if int(requested_gpus) > int(n_system_gpus) or int(requested_gpus) > len(
            docker_gpus
        ):
            raise RuntimeError(
                f"Too many gpus requested({requested_gpus}). System has {n_system_gpus} gpus. Context has {len(docker_gpus)} gpus."
            )

        # Expose number of requested gpus
        self.context.ctx["docker_env_vars"]["MAD_RUNTIME_NGPUS"] = str(requested_gpus)

        # Create docker arg to assign requested GPUs
        if gpu_vendor.find("AMD") != -1:
            if self.context.ctx.get("is_wsl"):
                gpu_arg = self.get_wsl_gpu_arg()
            else:
                gpu_arg = "--device=/dev/kfd "
            gpu_renderDs = self.context.ctx["gpu_renderDs"]
            if gpu_renderDs is not None:
                for idx in range(0, int(requested_gpus)):
                    gpu_arg += (
                        f"--device=/dev/dri/renderD{gpu_renderDs[docker_gpus[idx]]} "
                    )

        elif gpu_vendor.find("NVIDIA") != -1:
            gpu_str = ""
            for idx in range(0, int(requested_gpus)):
                gpu_str += str(docker_gpus[idx]) + ","
            gpu_arg += f"--gpus '\"device={gpu_str}\"' "
        else:
            raise RuntimeError("Unable to determine gpu vendor.")

        print(f"GPU arguments: {gpu_arg}")
        return gpu_arg

    def get_wsl_gpu_arg(self) -> str:
        """Get the GPU arguments for docker run on a WSL2 host.

        Returns:
            str: The docker device, mount and env arguments for /dev/dxg access.

        Note:
            WSL2 has no KFD device, so ROCm routes compute through the DXG driver
            via libdxcore (host) and librocdxg (ROCm). Both must be visible inside
            the container. See https://github.com/ROCm/librocdxg for the flags.
        """
        gpu_arg = "--device=/dev/dxg "

        rocm_path = self.context.ctx.get("rocm_path") or "/opt/rocm"
        dids_conf = os.path.join(rocm_path, "share", "rocdxg", "dids.conf")
        wsl_lib_mounts = {
            "/usr/lib/wsl/lib/libdxcore.so": "/usr/lib/libdxcore.so",
            os.path.join(rocm_path, "lib", "librocdxg.so"): "/usr/lib/librocdxg.so",
            dids_conf: "/usr/share/rocdxg/dids.conf",
        }
        for host_path, container_path in wsl_lib_mounts.items():
            # Docker silently creates a directory when the mount source is
            # missing, which would shadow any copy already in the image.
            if os.path.isfile(host_path):
                gpu_arg += f"-v {shlex.quote(host_path)}:{shlex.quote(container_path)} "
            else:
                print(f"Warning: WSL GPU library not found on host: {host_path}")

        # Required by ROCm runtimes older than 7.13 to probe /dev/dxg; newer
        # releases detect DXG automatically and ignore it.
        gpu_arg += "--env HSA_ENABLE_DXG_DETECTION=1 "
        return gpu_arg

    def get_cpu_arg(self) -> str:
        """Get the CPU arguments for docker run."""
        if "docker_cpus" not in self.context.ctx:
            return ""
        cpus = self.context.ctx["docker_cpus"].replace(" ", "")
        return f"--cpuset-cpus {cpus} "

    def _requires_fuse_mount_for_data(self, datanames: str) -> bool:
        """Return whether selected data providers need an in-container SSHFS mount.

        NAS data without ``mirrorlocal`` is mounted through SSHFS in
        ``NASDataProvider.prepare_data``. That path needs both ``/dev/fuse`` and
        ``CAP_SYS_ADMIN``. Local, object-store, mirrored NAS, and custom data
        providers do not.
        """
        if not datanames or not self.data:
            return False

        for dataname in datanames.split(","):
            provider = self.data.find_dataprovider(dataname)
            if (
                getattr(provider, "provider_type", None) == "nas"
                and "mirrorlocal" not in getattr(provider, "config", {})
            ):
                return True
        return False

    @staticmethod
    def _get_fuse_mount_options(requires_fuse_mount: bool) -> str:
        """Return the least-privilege Docker options for the SSHFS data path."""
        if not requires_fuse_mount:
            return ""
        return "--cap-add SYS_ADMIN --device /dev/fuse "

    @staticmethod
    def _requires_sys_admin_for_tools(tools: typing.Any) -> bool:
        """Return whether selected profiling tools need kernel performance access."""
        if not isinstance(tools, list):
            return False

        for tool in tools:
            if not isinstance(tool, dict):
                continue
            name = str(tool.get("name", "")).lower()
            if name.startswith(("rocprof", "perf")):
                return True
        return False

    def _resolve_launcher(
        self, model_info: typing.Dict, announce: bool = False
    ) -> str:
        """Resolve the configured launcher for this run, in source priority order.

        1. ``additional_context.distributed.launcher`` (the --additional-context CLI arg)
        2. ``model_info.distributed.launcher`` (models.json)
        3. ``MAD_LAUNCHER_TYPE`` / ``MAD_LAUNCHER`` (exported by the SLURM job script)

        Does not validate. Launchers are validated at the config boundary — in
        ``cli/validators.py`` for the CLI and ``BaseDeployment.__init__`` for
        SLURM/K8s — so anything arriving here is already canonical. Callers on the
        local Docker path warn and default rather than fail, which is why this
        returns the value as given instead of raising on it.

        Args:
            model_info: The model card being run.
            announce: Print which source supplied the launcher.

        Returns:
            The launcher name, or ``""`` if none is configured.
        """
        sources = [
            (
                (self.additional_context or {}).get("distributed", {}).get("launcher", ""),
                "additional_context",
            ),
            ((model_info.get("distributed") or {}).get("launcher", ""), "model_info"),
            (os.environ.get("MAD_LAUNCHER_TYPE", ""), "MAD_LAUNCHER_TYPE env"),
            (os.environ.get("MAD_LAUNCHER", ""), "MAD_LAUNCHER env"),
        ]
        for value, label in sources:
            if not value:
                continue
            if announce:
                print(f"🚀 Launcher from {label}: {value}")
            return value
        return ""

    def _generate_local_launcher_command(self, launcher_type: str, nproc_per_node: int) -> str:
        """Generate distributed process launcher command for Docker local deployment.

        Docker local is always single-node. This parallels
        SlurmDeployment._generate_launcher_command() and
        KubernetesLauncherMixin._generate_torchrun_command() for the
        Docker local path.

        Args:
            launcher_type: Distributed launcher (torchrun, megatron, deepspeed, etc.)
            nproc_per_node: Number of GPUs (processes) per node.

        Returns:
            Launcher command string, or empty string for launchers that
            manage their own process spawning (vllm, sglang).
        """
        if launcher_type in ("torchrun", "megatron", "megatron-lm", "torchtitan"):
            return f"torchrun --standalone --nproc_per_node={nproc_per_node}"
        elif launcher_type == "deepspeed":
            return f"deepspeed --num_gpus={nproc_per_node}"
        elif launcher_type in ("vllm", "sglang", "sglang-disagg", "primus"):
            return ""
        else:
            return f"torchrun --standalone --nproc_per_node={nproc_per_node}"

    # Deployment-mode sentinels meaning "no real launcher". Users may pass these
    # explicitly; defaulting them to torchrun is expected, not an error, so they
    # should not trigger an unrecognized warning.
    _NON_LAUNCHER_SENTINELS = ("docker", "native")

    def _resolve_local_multi_node_runner_env(
        self, model_info: typing.Dict, resolved_gpu_count: int
    ) -> None:
        """Set ``docker_env_vars["MAD_MULTI_NODE_RUNNER"]`` for local Docker runs.

        No-op if the env var is already set. Resolves the launcher via
        :meth:`_resolve_launcher`, falling back to ``torchrun``. Self-managing
        launchers (vllm/sglang/sglang-disagg/primus) set the var to an empty
        string so downstream scripts under ``set -u`` don't fail.
        """
        if "MAD_MULTI_NODE_RUNNER" in self.context.ctx["docker_env_vars"]:
            return
        launcher = canonicalize_distributed_launcher(
            self._resolve_launcher(model_info)
        ) or ""
        valid_local_launchers = (
            "torchrun",
            "megatron",
            "megatron-lm",
            "torchtitan",
            "deepspeed",
            "vllm",
            "sglang",
            "sglang-disagg",
            "primus",
        )
        if launcher in valid_local_launchers:
            dist_launcher = launcher
        else:
            if launcher and launcher not in self._NON_LAUNCHER_SENTINELS:
                print(
                    f"⚠️  Unrecognized launcher '{launcher}'; "
                    f"defaulting to torchrun for local deployment"
                )
            dist_launcher = "torchrun"
        runtime_ngpus = int(
            self.context.ctx["docker_env_vars"].get(
                "MAD_RUNTIME_NGPUS", str(resolved_gpu_count)
            )
        )
        launcher_cmd = self._generate_local_launcher_command(
            dist_launcher, runtime_ngpus
        )
        self.context.ctx["docker_env_vars"]["MAD_MULTI_NODE_RUNNER"] = launcher_cmd
        if launcher_cmd:
            print(
                f"ℹ️  Set MAD_MULTI_NODE_RUNNER for local deployment "
                f"(launcher={dist_launcher}): {launcher_cmd}"
            )

    _ENV_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")

    def get_env_arg(self, run_env: typing.Dict) -> str:
        """Get the environment arguments for docker run."""
        env_args = ""

        # Add custom environment variables
        if run_env:
            for env_arg in run_env:
                if not self._ENV_KEY_RE.match(env_arg):
                    raise ValueError(f"Invalid environment variable name: {env_arg!r}")
                env_args += f"--env {env_arg}={shlex.quote(str(run_env[env_arg]))} "

        # Add context environment variables
        if "docker_env_vars" in self.context.ctx:
            for env_arg in self.context.ctx["docker_env_vars"].keys():
                if not self._ENV_KEY_RE.match(env_arg):
                    raise ValueError(f"Invalid environment variable name: {env_arg!r}")
                value = self.context.ctx["docker_env_vars"][env_arg]
                env_args += f"--env {env_arg}={shlex.quote(str(value))} "

        return env_args

    def get_mount_arg(
        self,
        mount_datapaths: typing.List,
        excluded_container_targets: typing.Optional[typing.Set[str]] = None,
    ) -> str:
        """Get the mount arguments for docker run.

        excluded_container_targets lists container-side paths already mounted via
        additional_docker_run_options so we do not emit a duplicate -v (docker
        rejects \"Duplicate mount point\").
        """
        mount_args = ""
        excluded_container_targets = excluded_container_targets or set()

        # Mount data paths
        if mount_datapaths:
            for mount_datapath in mount_datapaths:
                if mount_datapath:
                    if mount_datapath["home"] in excluded_container_targets:
                        continue
                    mount_args += f"-v {shlex.quote(mount_datapath['path'])}:{shlex.quote(mount_datapath['home'])}"
                    if (
                        "readwrite" in mount_datapath
                        and mount_datapath["readwrite"] == "true"
                    ):
                        mount_args += " "
                    else:
                        mount_args += ":ro "

        # Mount context paths
        if "docker_mounts" in self.context.ctx:
            for mount_arg in self.context.ctx["docker_mounts"].keys():
                if mount_arg in excluded_container_targets:
                    continue
                mount_args += f"-v {shlex.quote(self.context.ctx['docker_mounts'][mount_arg])}:{shlex.quote(mount_arg)} "

        return mount_args

    def apply_tools(
        self,
        pre_encapsulate_post_scripts: typing.Dict,
        run_env: typing.Dict,
        tools_json_file: str,
    ) -> None:
        """Apply tools configuration to the runtime environment."""
        if "tools" not in self.context.ctx:
            return

        # Read tool settings from tools.json
        with open(tools_json_file) as f:
            tool_file = json.load(f)

        # Track commands that have been added to avoid duplicates
        # Some tools (like trace tools) share the same wrapper script
        added_cmds = set()

        # Iterate over tools in context, apply tool settings
        for ctx_tool_config in self.context.ctx["tools"]:
            tool_name = ctx_tool_config["name"]
            tool_config = tool_file["tools"][tool_name]

            if "cmd" in ctx_tool_config:
                tool_config.update({"cmd": ctx_tool_config["cmd"]})

            if "env_vars" in ctx_tool_config:
                for env_var in ctx_tool_config["env_vars"]:
                    tool_config["env_vars"].update(
                        {env_var: ctx_tool_config["env_vars"][env_var]}
                    )

            print(f"Selected Tool, {tool_name}. Configuration : {str(tool_config)}.")

            # Setup tool before other existing scripts
            if "pre_scripts" in tool_config:
                pre_encapsulate_post_scripts["pre_scripts"] = (
                    tool_config["pre_scripts"]
                    + pre_encapsulate_post_scripts["pre_scripts"]
                )
            # Cleanup tool after other existing scripts
            if "post_scripts" in tool_config:
                pre_encapsulate_post_scripts["post_scripts"] += tool_config[
                    "post_scripts"
                ]
            # Update environment variables (always apply, even if cmd is duplicate)
            if "env_vars" in tool_config:
                run_env.update(tool_config["env_vars"])

            # Only add cmd if it hasn't been added yet
            # This prevents duplicate wrappers like get_library_trace.py
            if "cmd" in tool_config:
                cmd = tool_config["cmd"]
                if cmd not in added_cmds:
                    # Prepend encapsulate cmd
                    pre_encapsulate_post_scripts["encapsulate_script"] = (
                        cmd + " " + pre_encapsulate_post_scripts["encapsulate_script"]
                    )
                    added_cmds.add(cmd)
                else:
                    print(
                        f"  Note: Command '{cmd}' already added by another tool, skipping duplicate."
                    )

    def _drop_stale_results_file(
        self, model_info: typing.Dict, directory: str
    ) -> None:
        """Delete a leftover ``multiple_results`` file from *directory*.

        Args:
            model_info: Model card; ``multiple_results`` names the file.
            directory: Directory the model script appends the file in.
        """
        stale_results = (model_info.get("multiple_results") or "").strip()
        if not stale_results or is_cumulative_report(
            stale_results, self.perf_csv_path
        ):
            return
        stale_path = os.path.join(directory, stale_results)
        try:
            os.remove(stale_path)
            print(f"🧹 Removed stale results file: {stale_path}")
        except FileNotFoundError:
            pass
        except OSError as exc:
            print(
                f"⚠️  Could not delete the stale results file {stale_path}: "
                f"{exc}; rows from an earlier run may be reported as this "
                "run's."
            )

    def _run_self_managed(
        self,
        model_info: typing.Dict,
        build_info: typing.Dict,
        log_file_path: str,
        timeout: int,
        run_results: typing.Dict,
        pre_encapsulate_post_scripts: typing.Dict,
        run_env: typing.Dict,
    ) -> typing.Dict:
        """
        Run script directly on the host (self-managed launcher, not inside madengine Docker).

        Used for slurm_multi launchers that manage their own Docker containers
        via SLURM srun commands. The script is executed directly on the node.

        Args:
            model_info: Model configuration from manifest
            build_info: Build information from manifest
            log_file_path: Path to log file
            timeout: Execution timeout in seconds
            run_results: Dictionary to store run results
            pre_encapsulate_post_scripts: Pre/post script configuration
            run_env: Environment variables for the script

        Returns:
            Dictionary with run results
        """
        self.rich_console.print(f"[dim]{'='*80}[/dim]")

        # Prepare script path
        scripts_arg = model_info["scripts"]

        # Get the current working directory (might be temp workspace)
        cwd = os.getcwd()
        print(f"📂 Current directory: {cwd}")

        if (
            scripts_arg.endswith(".sh")
            or scripts_arg.endswith(".slurm")
            or scripts_arg.endswith(".py")
        ):
            script_path = scripts_arg
        else:
            # Directory specified - look for run.sh
            script_path = os.path.join(scripts_arg, "run.sh")

        # If script path is relative, make it absolute from cwd
        if not os.path.isabs(script_path):
            script_path = os.path.join(cwd, script_path)

        # Check script exists
        if not os.path.exists(script_path):
            print(f"⚠️ Script not found at: {script_path}")
            # Try alternative locations
            alt_path = os.path.join(cwd, os.path.basename(scripts_arg))
            if os.path.exists(alt_path):
                script_path = alt_path
                print(f"✓ Found at alternative location: {script_path}")
            else:
                raise FileNotFoundError(f"Script not found: {script_path}")

        script_dir = os.path.dirname(script_path) or cwd
        print(f"📜 Script: {script_path}")
        print(f"📁 Working directory: {script_dir}")

        # Prepare model arguments
        model_args = self.context.ctx.get("model_args", model_info.get("args", ""))
        print(f"📝 Arguments: {model_args}")

        # Build command. The eventual `subprocess.run(..., shell=True)` below
        # interprets shell metacharacters in `script_path` and `model_args`,
        # so quote each piece explicitly. `model_args` is a CLI/manifest-
        # supplied free-form string -- shlex.split + per-arg shlex.quote
        # passes literal arguments to the script even when the input contains
        # `$()`, backticks, `;`, etc.
        _script_q = shlex.quote(script_path)
        _args_q = (
            " ".join(shlex.quote(a) for a in shlex.split(model_args))
            if model_args
            else ""
        )
        if script_path.endswith(".py"):
            cmd = f"python3 {_script_q} {_args_q}".rstrip()
        else:
            cmd = f"bash {_script_q} {_args_q}".rstrip()

        print(f"🔧 Command: {cmd}")

        # Prepare environment
        env = os.environ.copy()
        env.update(run_env)

        # Add model-specific env vars from model_info.
        # Log keys only (not values) so credentials in env_vars (HF_TOKEN, MAD_DOCKERHUB_PASSWORD,
        # CONNECT_*_TOKEN, etc.) carried via the model card don't leak into the run log.
        if "env_vars" in model_info and model_info["env_vars"]:
            for key, value in model_info["env_vars"].items():
                env[key] = str(value)
                print(f"  ENV: {key}=<set>")

        # Add env vars from additional_context.
        # Log keys only (not values) for consistency with model_info env vars and to avoid
        # leaking sensitive values while still showing operators what was applied.
        if self.additional_context and "env_vars" in self.additional_context:
            for key, value in self.additional_context["env_vars"].items():
                env[key] = str(value)
                print(f"  ENV: {key}=<set>")

        # Same stale results file as in run_container, one directory further
        # out: the script runs on the host here, appends when the file exists,
        # and slurm.collect_results falls back to this copy when no per-node CSV
        # was collected. Unlink it directly -- there is no container to do it.
        # Both directories the run touches: the script is launched with
        # cwd=script_dir below, so a relative multiple_results lands there,
        # while the collector looks for it next to the manifest.
        self._drop_stale_results_file(model_info, cwd)
        if script_dir != cwd:
            self._drop_stale_results_file(model_info, script_dir)

        # Run script with logging
        test_start_time = time.time()
        self.rich_console.print(
            "\n[bold blue]Running script (self-managed launcher)...[/bold blue]"
        )

        try:
            with open(log_file_path, mode="w", buffering=1) as outlog:
                with redirect_stdout(
                    PythonicTee(outlog, self.live_output)
                ), redirect_stderr(PythonicTee(outlog, self.live_output)):
                    print(f"⏰ Setting timeout to {timeout} seconds.")
                    print(f"🚀 Executing: {cmd}")
                    print(f"📂 Working directory: {script_dir}")
                    print(f"{'='*80}")

                    # NOTE: shell=True is required because cmd embeds shell features
                    # (pipes, redirects, env-var substitution) constructed earlier in this
                    # method. cmd is built from validated model card / manifest fields and
                    # any user-provided model_args are routed through shlex-quoted assembly
                    # in the caller — do NOT concatenate raw user input directly into cmd.
                    result = subprocess.run(  # noqa: S602 (shell=True intentional, see comment above)
                        cmd,
                        shell=True,
                        cwd=script_dir,
                        env=env,
                        timeout=subprocess_timeout(timeout),
                    )

                    run_results["test_duration"] = time.time() - test_start_time
                    print(f"\n{'='*80}")
                    print(
                        f"⏱️ Test Duration: {run_results['test_duration']:.2f} seconds"
                    )

                    if result.returncode == 0:
                        run_results["status"] = "SUCCESS"
                        self.rich_console.print(
                            "[bold green]✓ Script completed successfully[/bold green]"
                        )
                    else:
                        run_results["status"] = "FAILURE"
                        run_results["status_detail"] = f"Exit code {result.returncode}"
                        self.rich_console.print(
                            f"[bold red]✗ Script failed with exit code {result.returncode}[/bold red]"
                        )
                        raise subprocess.CalledProcessError(result.returncode, cmd)

        except subprocess.TimeoutExpired:
            run_results["status"] = "FAILURE"
            run_results["status_detail"] = f"Timeout after {timeout}s"
            run_results["test_duration"] = time.time() - test_start_time
            self.rich_console.print(
                f"[bold red]✗ Script timed out after {timeout}s[/bold red]"
            )
            raise
        except Exception as e:
            run_results["status"] = "FAILURE"
            run_results["status_detail"] = str(e)
            run_results["test_duration"] = time.time() - test_start_time
            raise

        return run_results

    def run_pre_post_script(
        self,
        model_docker: Docker,
        model_dir: str,
        pre_post: typing.List,
        best_effort: bool = False,
    ) -> None:
        """Run pre/post scripts in the container.

        A script entry may set "timeout" in seconds (default 600; 0 means none),
        e.g. for trace analysis whose runtime grows with trace size.

        When ``best_effort`` is true, a failing script is logged and later
        scripts still run. The failed-model path uses this so one collector
        cannot skip the remaining trace scripts; the model failure stays the
        run result.
        """
        for script in pre_post:
            try:
                script_path = script["path"].strip()
                model_docker.sh(
                    f"cp -vLR --preserve=all {script_path} {model_dir}", timeout=600
                )
                script_name = os.path.basename(script_path)
                script_args = ""
                if "args" in script:
                    script_args = script["args"].strip()
                model_docker.sh(
                    f"cd {model_dir} && bash {script_name} {script_args}",
                    timeout=subprocess_timeout(int(script.get("timeout", 600))),
                )
            except Exception as script_err:
                if not best_effort:
                    raise
                print(
                    f"Script {script.get('path', script)} failed after the model "
                    f"failed; continuing with the remaining scripts: {script_err}"
                )

    def _ensure_rocenv_script(self, script_rel: str) -> bool:
        """Make the rocenv script reachable from the container, or skip it.

        The script is copied INSIDE the container, whose working directory is the
        host CWD bind-mounted at /myworkspace (core/docker.py:98-108), so the path
        has to resolve relative to the host CWD. Three cases:

            the model repo carries its own copy    use it, unchanged
            only madengine's packaged copy exists  stage it into the CWD
            neither                                skip, and say so

        Skipping is the point. This is optional diagnostics that nobody asked for:
        gather_system_env_details is called on a default, not on a card's request.
        Before this, an absent copy made the `cp` fail and took the whole run with
        it -- after the image was built and the container was already up, ten
        minutes into a two-node job. madengine ships the script inside its own
        package but named it by a CWD-relative path, so it only resolved when the
        model repo happened to carry a duplicate; MAD's develop and mad-rccl
        branches carry none, and ROCm/rocm-systems' RCCL CI failed on exactly this.

        The tools block four lines above the caller already guards with
        os.path.exists before applying tools.json. This is that same guard, for
        the same class of optional input.
        """
        packaged = get_madengine_root() / script_rel
        # The script is not self-contained: run_rocenv_tool.sh:73-90 either finds
        # rocEnvTool/ beside itself or copies it from ../scripts/common/pre_scripts.
        # Staging the .sh alone would move the failure from the cp to the run, so
        # the sibling directory travels with it.
        deps = packaged.parent / "rocEnvTool"
        want = [(packaged, script_rel)]
        if deps.is_dir():
            want.append((deps, os.path.join(os.path.dirname(script_rel), "rocEnvTool")))

        missing = [(src, dst) for src, dst in want if not os.path.exists(dst)]
        if not missing:
            return True
        if not packaged.exists():
            print(
                f"Warning: {script_rel} not found in the working directory and not "
                "present in the madengine package; skipping system environment "
                "collection. Set gen_sys_env_details to false to silence this."
            )
            return False

        try:
            os.makedirs(os.path.dirname(script_rel), exist_ok=True)
            for src, dst in missing:
                if src.is_dir():
                    shutil.copytree(str(src), dst)
                else:
                    shutil.copy2(str(src), dst)
        except OSError as exc:
            # A read-only or unwritable working directory is not a reason to end
            # a run that was otherwise ready to go.
            print(
                f"Warning: could not stage {script_rel} ({exc}); "
                "skipping system environment collection."
            )
            return False
        print(f"Staged system environment script from {packaged.parent}")
        return True

    def gather_system_env_details(
        self, pre_encapsulate_post_scripts: typing.Dict, model_name: str
    ) -> None:
        """Gather system environment details.

        Appends ``run_rocenv_tool.sh`` to pre_scripts with args:
        ``<output_basename> <rocenv_mode> <guest_os>`` (e.g. ``my_model_env lite UBUNTU``).
        ``guest_os`` comes from ``docker_env_vars.MAD_GUEST_OS`` (if set) else
        ``context.ctx['guest_os']``, defaulting to ``UBUNTU`` — aligned with
        ``MAD_GUEST_OS`` injected for the container before this runs.

        Args:
            pre_encapsulate_post_scripts: The pre, encapsulate and post scripts.
            model_name: The model name.

        Returns:
            None

        Raises:
            Exception: An error occurred while gathering system environment details.

        Note:
            This function is used to gather system environment details.
        """
        # initialize pre_env_details
        pre_env_details = {}
        script_rel = "scripts/common/pre_scripts/run_rocenv_tool.sh"
        if not self._ensure_rocenv_script(script_rel):
            return
        pre_env_details["path"] = script_rel
        output_name = model_name.replace("/", "_") + "_env"
        rocenv_mode = self.context.ctx.get("rocenv_mode", "lite")
        if rocenv_mode not in ("lite", "full"):
            print(f"Warning: Unknown rocenv_mode '{rocenv_mode}', defaulting to 'lite'")
            rocenv_mode = "lite"
        dv = self.context.ctx.get("docker_env_vars") or {}
        guest_os = (
            str(
                dv.get("MAD_GUEST_OS")
                or self.context.ctx.get("guest_os", DEFAULT_GUEST_OS)
            )
            .strip()
            .upper()
        )
        pre_env_details["args"] = f"{output_name} {rocenv_mode} {guest_os}"
        pre_encapsulate_post_scripts["pre_scripts"].append(pre_env_details)
        print(f"pre encap post scripts: {pre_encapsulate_post_scripts}")

    def _resolve_docker_image(self, docker_image: str, model_name: str) -> str:
        """Resolve Docker image: use requested image if present, else primus_pretrain fallback with clear error."""
        if _docker_image_exists_locally(docker_image):
            return docker_image
        if model_name.startswith("primus_pretrain/"):
            fallback = "ci-primus_pretrain_primus.ubuntu.amd"
            if _docker_image_exists_locally(fallback):
                print(
                    f"ℹ️  Using shared Primus image (one build for all primus_pretrain configs): {fallback}"
                )
                return fallback
            raise RuntimeError(
                f"Docker image '{docker_image}' not found and fallback '{fallback}' not found. "
                "Build the Primus image first: madengine build --tags primus_pretrain --additional-context-file <config>.json"
            ) from None
        raise RuntimeError(
            f"Docker image '{docker_image}' not found. "
            "Build it first: madengine build --tags <model_tag> --additional-context-file <config>.json"
        ) from None

    def run_container(
        self,
        model_info: typing.Dict,
        docker_image: str,
        build_info: typing.Dict = None,
        keep_alive: bool = False,
        keep_model_dir: bool = False,
        skip_model_run: bool = False,
        timeout: int = -1,
        tools_json_file: str = "scripts/common/tools.json",
        phase_suffix: str = "",
        generate_sys_env_details: bool = True,
        dry_run: bool = False,
    ) -> typing.Dict:
        """Run a model in a Docker container.

        Args:
            model_info: Model information dictionary
            docker_image: Docker image name to run
            build_info: Optional build information from manifest
            keep_alive: Whether to keep container alive after execution
            keep_model_dir: Whether to keep model directory after execution
            skip_model_run: Whether to skip the model script invocation
            timeout: Execution timeout in seconds; -1 (unspecified) defers to
                the model card, then to DEFAULT_RUN_TIMEOUT
            tools_json_file: Path to tools configuration file
            phase_suffix: Suffix for log file name (e.g., ".run" or "")
            generate_sys_env_details: Whether to collect system environment details
            dry_run: Compose the ``docker run`` command and return it in
                ``docker_run_cmd`` (status ``DRY_RUN``) without starting a
                container. The image is not looked up, so the in-image ROCm
                path probe is skipped and ``ROCM_PATH`` is left out unless the
                user supplied it.

        Returns:
            dict: Execution results including performance metrics
        """
        action = "Planning" if dry_run else "Running"
        self.rich_console.print(
            f"[bold green]🏃 {action} model:[/bold green] [bold cyan]{model_info['name']}[/bold cyan] [dim]in container[/dim] [yellow]{docker_image}[/yellow]"
        )

        # Resolve image: if model-specific image is missing, try shared primus_pretrain image (one build for all configs)
        if not dry_run:
            docker_image = self._resolve_docker_image(docker_image, model_info["name"])

        timeout = resolve_run_timeout(model_info, timeout)
        log_file_path = make_run_log_file_path(model_info, docker_image, phase_suffix)
        print(f"Run log will be written to: {log_file_path}")

        # get machine name
        machine_name = self.console.sh("hostname")
        print(f"MACHINE NAME is {machine_name}")

        # Initialize results
        run_results = {
            "model": model_info["name"],
            "docker_image": docker_image,
            "status": "FAILURE",
            "performance": "",
            "metric": "",
            "test_duration": 0,
            "machine_name": machine_name,
            "log_file": log_file_path,
        }

        # If build info provided, merge it
        if build_info:
            run_results.update(build_info)
        # Preserve actual image used (resolved, possibly fallback) for perf reporting
        run_results["docker_image"] = docker_image

        # Prepare docker run options
        gpu_vendor = self.context.ctx["gpu_vendor"]
        docker_options = ""

        if gpu_vendor.find("AMD") != -1:
            docker_options = (
                "--network host -u root --group-add video "
                "--cap-add=SYS_PTRACE "
                "--security-opt seccomp=unconfined --security-opt apparmor=unconfined --ipc=host "
            )
        elif gpu_vendor.find("NVIDIA") != -1:
            docker_options = (
                "-u root --cap-add=SYS_PTRACE --cap-add SYS_NICE "
                "--security-opt seccomp=unconfined --security-opt apparmor=unconfined "
                "--network host --ipc=host "
            )
        else:
            raise RuntimeError("Unable to determine gpu vendor.")

        # Initialize scripts
        pre_encapsulate_post_scripts = {
            "pre_scripts": [],
            "encapsulate_script": "",
            "post_scripts": [],
        }

        if "pre_scripts" in self.context.ctx:
            pre_encapsulate_post_scripts["pre_scripts"] = list(
                self.context.ctx["pre_scripts"]
            )
        if "post_scripts" in self.context.ctx:
            pre_encapsulate_post_scripts["post_scripts"] = list(
                self.context.ctx["post_scripts"]
            )
        if "encapsulate_script" in self.context.ctx:
            pre_encapsulate_post_scripts["encapsulate_script"] = self.context.ctx[
                "encapsulate_script"
            ]

        # Add environment variables
        docker_options += f"--env MAD_MODEL_NAME='{model_info['name']}' "
        if model_info.get("multiple_results"):
            docker_options += (
                f"--env MAD_OUTPUT_CSV='{model_info['multiple_results']}' "
            )
        docker_options += f"--env JENKINS_BUILD_NUMBER='{get_build_number()}' "

        # Gather data and environment
        run_env = {}
        mount_datapaths = None
        requires_fuse_mount = False
        # Keep SYS_ADMIN for an explicit user pre-script, whose requirements
        # cannot be inferred by madengine, and for the built-in performance
        # profiling tools below. The default rocenv pre-script is added later
        # and intentionally does not affect this decision.
        requires_sys_admin_for_profiling = bool(
            self.context.ctx.get("pre_scripts")
        ) or self._requires_sys_admin_for_tools(self.context.ctx.get("tools"))

        # Merge docker_env_vars from additional_context into context
        # Also check shell environment for SLURM-passed variables
        if "docker_env_vars" not in self.context.ctx:
            self.context.ctx["docker_env_vars"] = {}

        # For SLURM jobs, check shell environment and populate additional_context with GPU info
        # This ensures GPU resolution works correctly
        if os.environ.get("MAD_DEPLOYMENT_TYPE") == "slurm":
            if "NPROC_PER_NODE" in os.environ or "GPUS_PER_NODE" in os.environ:
                gpus_per_node_str = os.environ.get("NPROC_PER_NODE") or os.environ.get(
                    "GPUS_PER_NODE"
                )
                if gpus_per_node_str:
                    try:
                        gpus = int(gpus_per_node_str)
                        # Add gpus_per_node to additional_context for GPU resolution
                        # resolve_runtime_gpus looks for this field name
                        if not self.additional_context:
                            self.additional_context = {}
                        if "gpus_per_node" not in self.additional_context:
                            self.additional_context["gpus_per_node"] = gpus
                            print(
                                f"ℹ️  SLURM GPU override: {gpus} GPUs per node (from shell environment)"
                            )
                    except ValueError:
                        pass
        
        # Check shell environment and add to docker_env_vars
        merged_from_env = self._merge_slurm_env_from_shell()
        
        # CRITICAL FIX for rocm/vllm image: Override RAY_EXPERIMENTAL_NOSET_HIP_VISIBLE_DEVICES
        # The rocm/vllm Docker image has RAY_EXPERIMENTAL_NOSET_HIP_VISIBLE_DEVICES=1 baked in,
        # which tells Ray to IGNORE HIP_VISIBLE_DEVICES. We must explicitly override it.
        # This is only needed if HIP_VISIBLE_DEVICES is set (indicating AMD GPU usage with Ray)
        if "HIP_VISIBLE_DEVICES" in self.context.ctx["docker_env_vars"]:
            # Set to empty string to disable Ray's behavior of ignoring HIP_VISIBLE_DEVICES
            self.context.ctx["docker_env_vars"][
                "RAY_EXPERIMENTAL_NOSET_HIP_VISIBLE_DEVICES"
            ] = ""
            print(
                "ℹ️  Overriding RAY_EXPERIMENTAL_NOSET_HIP_VISIBLE_DEVICES to enable HIP_VISIBLE_DEVICES"
            )

        if merged_from_env > 0:
            print(
                f"ℹ️  Inherited {merged_from_env} environment variables from shell for Docker"
            )

        # Also merge from additional_context if present
        if self.additional_context and "docker_env_vars" in self.additional_context:
            merged_count = 0
            for key, value in self.additional_context["docker_env_vars"].items():
                self.context.ctx["docker_env_vars"][key] = value
                merged_count += 1
            if merged_count > 0:
                print(
                    f"ℹ️  Merged {merged_count} environment variables from additional_context"
                )

        # rocEnvTool full-mode installs: align container with madengine guest_os (after docker_env_vars merge)
        if "MAD_GUEST_OS" not in self.context.ctx["docker_env_vars"]:
            self.context.ctx["docker_env_vars"]["MAD_GUEST_OS"] = (
                str(self.context.ctx.get("guest_os", DEFAULT_GUEST_OS)).strip().upper()
            )

        if (
            not dry_run
            and self.context
            and str(self.context.ctx.get("gpu_vendor", "")).upper().find("AMD") != -1
        ):
            from madengine.utils.rocm_path_resolver import finalize_container_rocm_path

            # Determine whether the user explicitly supplied ROCM_PATH for the container.
            # If they did (via docker_env_vars.ROCM_PATH in additional_context), the
            # re-merge above already restored it — keep it so finalize uses it directly.
            # If they did not, clear any ROCM_PATH left from a previous model run so
            # finalize always re-resolves for the current docker_image (OCI config →
            # in-image probe → /opt/rocm default).
            user_supplied_rocm_path = str(
                (self.additional_context or {})
                .get("docker_env_vars", {})
                .get("ROCM_PATH", "")
            ).strip()
            if not user_supplied_rocm_path:
                self.context.ctx["docker_env_vars"].pop("ROCM_PATH", None)

            finalize_container_rocm_path(
                self.context.ctx["docker_env_vars"],
                docker_image,
            )

        if "data" in model_info and model_info["data"] != "" and self.data:
            mount_datapaths = self.data.get_mountpaths(model_info["data"])
            model_dataenv = self.data.get_env(model_info["data"])
            requires_fuse_mount = self._requires_fuse_mount_for_data(
                model_info["data"]
            )
            if model_dataenv is not None:
                run_env.update(model_dataenv)
            run_env["MAD_DATANAME"] = model_info["data"]

        # Add credentials to environment
        if "cred" in model_info and model_info["cred"] != "" and self.credentials:
            if model_info["cred"] not in self.credentials:
                raise RuntimeError(f"Credentials({model_info['cred']}) not found")
            for key_cred, value_cred in self.credentials[model_info["cred"]].items():
                run_env[model_info["cred"] + "_" + key_cred.upper()] = value_cred

        # Apply tools if configured
        if os.path.exists(tools_json_file):
            self.apply_tools(pre_encapsulate_post_scripts, run_env, tools_json_file)

        # Add system environment collection script to pre_scripts
        # Context can explicitly disable via gen_sys_env_details: false in additional_context
        ctx_sys_env = self.context.ctx.get("gen_sys_env_details")
        should_collect_sys_env = (
            ctx_sys_env if ctx_sys_env is not None else generate_sys_env_details
        )
        if should_collect_sys_env and not dry_run:
            self.gather_system_env_details(
                pre_encapsulate_post_scripts, model_info["name"]
            )

        # Build docker options
        # Use hierarchical GPU resolution: runtime > deployment > model > default
        resolved_gpu_count = resolve_runtime_gpus(model_info, self.additional_context)
        docker_options += self.get_gpu_arg(str(resolved_gpu_count))
        docker_options += self.get_cpu_arg()
        docker_options += self._get_fuse_mount_options(requires_fuse_mount)
        if requires_sys_admin_for_profiling and not requires_fuse_mount:
            docker_options += "--cap-add SYS_ADMIN "

        # Generate MAD_MULTI_NODE_RUNNER for Docker local deployment.
        # SLURM and K8s generate this in their deployment layers (slurm.py,
        # kubernetes_launcher_mixin.py). Docker local has no such layer, so
        # we generate it here after GPU resolution provides MAD_RUNTIME_NGPUS.
        self._resolve_local_multi_node_runner_env(model_info, resolved_gpu_count)

        # Filter out MIOPEN_USER_DB_PATH from run_env if it exists
        # It should be passed via docker_env_vars in context instead
        if "MIOPEN_USER_DB_PATH" in run_env:
            del run_env["MIOPEN_USER_DB_PATH"]
            print(
                "ℹ️  Removed MIOPEN_USER_DB_PATH from run_env (will use context.docker_env_vars)"
            )

        # Add MIOPEN_USER_DB_PATH from shell environment to context.docker_env_vars
        # This is set by SLURM script with ${LOCAL_RANK} variable for per-process paths
        if (
            "MIOPEN_USER_DB_PATH" in os.environ
            and "MIOPEN_USER_DB_PATH" not in self.context.ctx["docker_env_vars"]
        ):
            self.context.ctx["docker_env_vars"]["MIOPEN_USER_DB_PATH"] = os.environ[
                "MIOPEN_USER_DB_PATH"
            ]
            print(
                f"ℹ️  Added MIOPEN_USER_DB_PATH to docker_env_vars: {os.environ['MIOPEN_USER_DB_PATH']}"
            )

        additional_opts = model_info.get("additional_docker_run_options", "")
        excluded_mount_targets = self._extract_additional_mount_targets(additional_opts)
        docker_options += self.get_env_arg(run_env)
        docker_options += self.get_mount_arg(
            mount_datapaths, excluded_container_targets=excluded_mount_targets
        )
        docker_options += f" {additional_opts}"

        # Generate container name. docker_image may be digest-pinned
        # (repo@sha256:...) under require_pinned_image, and "@" is not a legal
        # container-name character, so this must not use the raw reference.
        base_container_name = container_name_from_image_ref(docker_image)

        # For multi-node SLURM jobs, add node rank to avoid name conflicts
        node_rank = os.environ.get("SLURM_PROCID") or os.environ.get("RANK")
        if node_rank is not None:
            container_name = f"{base_container_name}_node{node_rank}"
        else:
            container_name = base_container_name

        print(f"Docker options: {redact_secrets(docker_options)}")

        # ========== CHECK FOR SELF-MANAGED LAUNCHERS ==========
        # slurm_multi launchers run scripts directly on the host,
        # not inside a madengine-managed Docker. The script manages its own containers via srun.
        launcher = self._resolve_launcher(model_info)
        if is_self_managed_launcher(launcher):
            if dry_run:
                # No madengine-managed container, so there is no command to plan.
                run_results["status"] = "DRY_RUN"
                return run_results
            self.rich_console.print(
                f"\n[bold cyan]🖥️ Self-managed launcher (launcher: {launcher})[/bold cyan]"
            )
            self.rich_console.print(
                "[dim]Script will manage its own Docker containers via SLURM[/dim]"
            )
            return self._run_self_managed(
                model_info=model_info,
                build_info=build_info,
                log_file_path=log_file_path,
                timeout=timeout,
                run_results=run_results,
                pre_encapsulate_post_scripts=pre_encapsulate_post_scripts,
                run_env=run_env,
            )
        # ========== END SELF-MANAGED CHECK ==========

        if dry_run:
            # The same command Docker() would start; masked like the real one.
            run_results["docker_run_cmd"] = redact_secrets(
                Docker.compose_run_command(
                    docker_image,
                    container_name,
                    docker_options,
                    userid=self.console.sh("id -u"),
                    groupid=self.console.sh("id -g"),
                    cwd=os.getcwd(),
                    keep_alive=keep_alive,
                )
            )
            run_results["status"] = "DRY_RUN"
            return run_results

        self.rich_console.print(
            f"\n[bold blue]🏃 Starting Docker container execution...[/bold blue]"
        )
        print(f"🏷️  Image: {docker_image}")
        print(f"📦 Container: {container_name}")
        print(f"📝 Log file: {log_file_path}")
        print(f"🎮 GPU Vendor: {gpu_vendor}")
        self.rich_console.print(f"[dim]{'='*80}[/dim]")

        # Run the container with logging
        model_docker = None
        try:
            with open(log_file_path, mode="w", buffering=1) as outlog:
                with redirect_stdout(
                    PythonicTee(outlog, self.live_output)
                ), redirect_stderr(PythonicTee(outlog, self.live_output)):
                    # set timeout (print inside log redirection so it appears in log file)
                    print(f"⏰ Setting timeout to {str(timeout)} seconds.")

                    with Timeout(timeout):
                        model_docker = Docker(
                            docker_image,
                            container_name,
                            docker_options,
                            keep_alive=keep_alive,
                            console=self.console,
                        )
                        # Recorded for the manifest and run summary, which CI archives;
                        # the real command has MAD_SECRETS_* values, so mask them.
                        run_cmd = model_docker.docker_run_cmd
                        run_results["docker_run_cmd"] = (
                            redact_secrets(run_cmd)
                            if isinstance(run_cmd, str)
                            else run_cmd
                        )

                        # Check user
                        whoami = model_docker.sh("whoami")
                        print(f"👤 Running as user: {whoami}")

                        # Show GPU info — let the container resolve its own tool paths via
                        # PATH rather than using host-resolved paths, which break on
                        # TheRock images where amd-smi/rocm-smi live in a Python venv
                        # (e.g. /opt/python/bin/) rather than /opt/rocm/bin/.
                        if gpu_vendor.find("AMD") != -1:
                            print(f"🎮 Checking AMD GPU status...")
                            model_docker.sh(
                                "amd-smi 2>/dev/null || rocm-smi 2>/dev/null || "
                                "echo 'GPU SMI tool not available in container PATH'"
                            )
                        elif gpu_vendor.find("NVIDIA") != -1:
                            print(f"🎮 Checking NVIDIA GPU status...")
                            model_docker.sh("/usr/bin/nvidia-smi || true")

                        # Print host vs container environment summary table
                        _print_run_env_table(
                            gpu_vendor, self.context, model_docker, self.rich_console
                        )

                        # Prepare model directory
                        model_dir = "run_directory"
                        if "url" in model_info and model_info["url"] != "":
                            model_dir = model_info["url"].rstrip("/").split("/")[-1]

                            # Validate model_dir
                            special_char = r"[^a-zA-Z0-9\-\_]"
                            if re.search(special_char, model_dir) is not None:
                                warnings.warn(
                                    "Model url contains special character. Fix url."
                                )

                        model_docker.sh(f"rm -rf {model_dir}", timeout=240)

                        # run_directory above is recreated per run, but the
                        # workspace root is not: it is the submission directory
                        # for a single-node SLURM job, and plain cwd for a local
                        # run. Several models write multiple_results there
                        # (run_directory/..) and append when the file already
                        # exists -- scripts/pytorch_train and
                        # scripts/primus_megatron-lm both do -- so a leftover
                        # from an earlier run is read back as part of this one,
                        # and _resolve_multiple_results_path prefers it over
                        # run_directory. Delete it from inside the container:
                        # the file was written as root and the caller may not be
                        # able to unlink it. Not on --skip-model-run, where
                        # nothing would write a replacement.
                        stale_results = (
                            model_info.get("multiple_results") or ""
                        ).strip()
                        if (
                            stale_results
                            and not skip_model_run
                            and not is_cumulative_report(
                                stale_results, self.perf_csv_path
                            )
                        ):
                            # Keep a failed unlink non-fatal, but do not keep it
                            # quiet: the file is still what
                            # _resolve_multiple_results_path picks, so the run
                            # would merge the old rows without a word.
                            quoted = _bash_quote_path(stale_results)
                            probe = model_docker.sh(
                                f"rm -f -- {quoted} 2>/dev/null; "
                                f"if [ -e {quoted} ]; then echo {_STALE_LEFT}; fi"
                            )
                            if _STALE_LEFT in (probe or ""):
                                print(
                                    "⚠️  Could not delete the stale results file "
                                    f"{stale_results}; rows from an earlier run "
                                    "may be reported as this run's."
                                )

                        model_docker.sh(git_safe_directory_command("/myworkspace"))

                        # Clone model repo if needed
                        if "url" in model_info and model_info["url"] != "":
                            cred_name = model_info.get("cred") or ""
                            cred_entry = {}
                            if cred_name and self.credentials:
                                cred_entry = self.credentials.get(cred_name) or {}
                            if (
                                model_info["url"].startswith("ssh://")
                                and cred_entry.get("ssh_key_file")
                                and cred_entry.get("username")
                            ):
                                print(f"Using credentials for {cred_name}")
                                model_docker.sh(
                                    f"git -c core.sshCommand='ssh -l "
                                    f"{cred_entry['username']} "
                                    f"-i {cred_entry['ssh_key_file']} "
                                    f"-o IdentitiesOnly=yes "
                                    f"-o UserKnownHostsFile=/dev/null "
                                    f"-o StrictHostKeyChecking=no' "
                                    f"clone {model_info['url']}",
                                    timeout=240,
                                )
                            else:
                                identity = github_clone_identity(cred_entry)
                                if identity and not model_info["url"].startswith(
                                    "ssh://"
                                ):
                                    username, password = identity
                                    if _usable_credentials(cred_entry):
                                        print(f"Using credentials for {cred_name}")
                                    else:
                                        print("Using gh auth token for git clone")
                                    model_docker.sh(
                                        "git clone -c credential.helper='!f() { "
                                        f"echo username={username}; "
                                        f"echo password={password}; }};f' "
                                        f"{model_info['url']}",
                                        timeout=240,
                                        secret=f"git clone {model_info['url']}",
                                    )
                                else:
                                    model_docker.sh(
                                        f"git clone {model_info['url']}", timeout=240
                                    )

                            model_docker.sh(
                                git_safe_directory_command(f"/myworkspace/{model_dir}")
                            )
                            run_results["git_commit"] = model_docker.sh(
                                f"cd {model_dir} && git rev-parse HEAD"
                            )
                            print(f"MODEL GIT COMMIT is {run_results['git_commit']}")
                            model_docker.sh(
                                f"cd {model_dir}; git submodule update --init --recursive"
                            )
                        else:
                            model_docker.sh(f"mkdir -p {model_dir}")

                        # Run pre-scripts
                        if pre_encapsulate_post_scripts["pre_scripts"]:
                            self.run_pre_post_script(
                                model_docker,
                                model_dir,
                                pre_encapsulate_post_scripts["pre_scripts"],
                            )

                        # Prepare script execution
                        scripts_arg = model_info["scripts"]
                        if scripts_arg.endswith(".sh") or scripts_arg.endswith(
                            ".slurm"
                        ):
                            # Shell script specified directly (.sh or .slurm for SLURM batch scripts)
                            dir_path = self._scripts_dir(scripts_arg, model_dir, model_info.get("name", ""))
                            script_name = "bash " + os.path.basename(scripts_arg)
                        elif scripts_arg.endswith(".py"):
                            # Python script specified directly
                            dir_path = self._scripts_dir(scripts_arg, model_dir, model_info.get("name", ""))
                            script_name = "python3 " + os.path.basename(scripts_arg)
                        else:
                            # Directory specified (legacy behavior). Through the same helper: an
                            # empty entry here produced `cp ... /. run_directory/` by the same
                            # route the filename branches did.
                            dir_path = self._scripts_dir(
                                os.path.join(scripts_arg, "run.sh"),
                                model_dir,
                                model_info.get("name", ""),
                            )
                            script_name = "bash run.sh"

                        # Add script prepend command
                        script_name = (
                            pre_encapsulate_post_scripts["encapsulate_script"]
                            + " "
                            + script_name
                        )

                        # print repo hash
                        commit = model_docker.sh(
                            f"cd {dir_path}; git rev-parse HEAD || true"
                        )
                        print("======================================================")
                        print("MODEL REPO COMMIT: ", commit)
                        print("======================================================")

                        model_docker.sh(
                            f'for f in {dir_path}/*; do '
                            f'if [ -e "{model_dir}/$(basename $f)" ]; then '
                            f'echo "ERROR: $f already exists in {model_dir}"; exit 1; fi; '
                            'done'
                        )

                        # Copy scripts to model directory
                        model_docker.sh(
                            f"cp -vLR --preserve=all {dir_path}/. {model_dir}/"
                        )

                        # Prepare data if needed
                        if (
                            "data" in model_info
                            and model_info["data"] != ""
                            and self.data
                        ):
                            self.data.prepare_data(model_info["data"], model_docker)

                            # Capture data provider information from selected_data_provider
                            if (
                                hasattr(self.data, "selected_data_provider")
                                and self.data.selected_data_provider
                            ):
                                if "dataname" in self.data.selected_data_provider:
                                    run_results["dataname"] = (
                                        self.data.selected_data_provider["dataname"]
                                    )
                                if (
                                    "data_provider_type"
                                    in self.data.selected_data_provider
                                ):
                                    run_results["data_provider_type"] = (
                                        self.data.selected_data_provider[
                                            "data_provider_type"
                                        ]
                                    )
                                if "duration" in self.data.selected_data_provider:
                                    run_results["data_download_duration"] = (
                                        self.data.selected_data_provider["duration"]
                                    )
                                if "size" in self.data.selected_data_provider:
                                    run_results["data_size"] = (
                                        self.data.selected_data_provider["size"]
                                    )
                                print(
                                    f"Data Provider Details: {run_results.get('dataname', '')}, "
                                    f"{run_results.get('data_provider_type', '')}, "
                                    f"{run_results.get('data_size', '')}, "
                                    f"{run_results.get('data_download_duration', '')}s"
                                )

                        # Set permissions
                        model_docker.sh(f"chmod -R a+rw {model_dir}")

                        # Run the model (or skip, leaving container alive for manual exec)
                        test_start_time = time.time()
                        model_args = self.context.ctx.get(
                            "model_args", model_info["args"]
                        )
                        if skip_model_run:
                            self.rich_console.print(
                                "[bold cyan]Skipping model run (--skip-model-run).[/bold cyan]"
                            )
                            if keep_alive:
                                self.rich_console.print(
                                    f"[dim]To run model manually:[/dim] cd {model_dir} && {script_name} {model_args}"
                                )
                            else:
                                self.rich_console.print(
                                    "[dim]Tip: re-run with --keep-alive to keep the container and model dir for manual exec.[/dim]"
                                )
                        else:
                            self.rich_console.print(
                                "[bold blue]Running model...[/bold blue]"
                            )
                            # Use the container timeout (default 7200s) for script execution
                            # to prevent indefinite hangs. A resolved timeout of 0 means
                            # "no timeout", which communicate() spells as None.
                            try:
                                model_output = model_docker.sh(
                                    f"cd {model_dir} && {script_name} {model_args}",
                                    timeout=subprocess_timeout(timeout),
                                )
                            except RuntimeError as run_err:
                                # On script failure, collect lightweight diagnostics from the
                                # running container (process table, listening ports, log tails).
                                # These are printed via Console.sh so they land in the run log
                                # alongside the failure. Failures here are non-fatal.
                                run_err_str = str(run_err)
                                container_id_match = re.search(
                                    r"docker exec\s+([a-f0-9]+)\s+bash",
                                    run_err_str,
                                )
                                failed_container_id = (
                                    container_id_match.group(1)
                                    if container_id_match
                                    else None
                                )
                                if failed_container_id:
                                    try:
                                        self.console.sh(
                                            f"docker exec {failed_container_id} bash -lc "
                                            f"\"ps -eo pid,ppid,stat,etime,cmd | sed -n '1,160p'\"",
                                            timeout=20,
                                        )
                                    except Exception:
                                        pass
                                    try:
                                        self.console.sh(
                                            f"docker exec {failed_container_id} bash -lc "
                                            f'"(ss -lntp 2>/dev/null || netstat -lntp 2>/dev/null '
                                            f"|| lsof -nP -iTCP -sTCP:LISTEN 2>/dev/null || true) "
                                            f"| sed -n '1,200p'\"",
                                            timeout=20,
                                        )
                                    except Exception:
                                        pass
                                    try:
                                        _md_q = _bash_quote_path(model_dir)
                                        self.console.sh(
                                            f"docker exec {failed_container_id} bash -lc "
                                            f'"for d in /run_logs /run_logs/${{SLURM_JOB_ID:-}} '
                                            f"/myworkspace/{_md_q}; do "
                                            f'if [ -d \\"$d\\" ]; then echo ===DIR:$d===; '
                                            f"ls -lah \\\"$d\\\" | sed -n '1,80p'; fi; done; "
                                            f"for f in /run_logs/*.log /run_logs/${{SLURM_JOB_ID:-}}/*.log "
                                            f"/myworkspace/{_md_q}/*.log; do "
                                            f'if [ -f \\"$f\\" ]; then echo ===$f===; '
                                            f'tail -n 80 \\"$f\\"; fi; done"',
                                            timeout=30,
                                        )
                                    except Exception:
                                        pass
                                # Profiler post-scripts collect and analyze traces; a failed
                                # run's profile is still needed to diagnose it. Each script
                                # is best-effort so one failure cannot skip the rest. The
                                # model error is re-raised and the run stays failed.
                                if pre_encapsulate_post_scripts["post_scripts"]:
                                    self.run_pre_post_script(
                                        model_docker,
                                        model_dir,
                                        pre_encapsulate_post_scripts["post_scripts"],
                                        best_effort=True,
                                    )
                                raise
                            # When live_output is True, Console.sh() already streamed the output; avoid duplicate print.
                            if not self.live_output:
                                print(model_output)

                        run_results["test_duration"] = time.time() - test_start_time
                        print(f"Test Duration: {run_results['test_duration']} seconds")
                        # Parser-friendly line for SLURM log collection (test_duration: Xs)
                        print(f"test_duration: {run_results['test_duration']:.2f}s")

                        # Run post-scripts
                        if pre_encapsulate_post_scripts["post_scripts"]:
                            self.run_pre_post_script(
                                model_docker,
                                model_dir,
                                pre_encapsulate_post_scripts["post_scripts"],
                            )

                        if skip_model_run:
                            run_results["status"] = "SKIPPED"
                            self.rich_console.print(
                                "[bold cyan]Status: SKIPPED (--skip-model-run)[/bold cyan]"
                            )
                        else:
                            # When model writes performance to a file in run_directory, copy to cwd
                            # so the host can read it (e.g. bind-mounted workspace) before extraction.
                            multiple_results_file = (
                                model_info.get("multiple_results") or ""
                            ).strip()
                            if multiple_results_file:
                                try:
                                    model_docker.sh(
                                        _cp_model_dir_file_to_cwd_cmd(
                                            model_dir, multiple_results_file
                                        )
                                    )
                                except Exception:
                                    pass

                            # Extract performance metrics from logs
                            # Look for performance data in the log output similar to original run_models.py
                            try:
                                # Check if multiple results file is specified in model_info
                                multiple_results = model_info.get(
                                    "multiple_results", None
                                )
                                if multiple_results:
                                    multiple_results = multiple_results.strip()

                                if multiple_results:
                                    resolved_path = _resolve_multiple_results_path(
                                        multiple_results, model_dir
                                    )
                                    if not resolved_path:
                                        self.rich_console.print(
                                            f"[yellow]Warning: Could not find multiple results file "
                                            f"(tried cwd and {model_dir}/): {multiple_results}[/yellow]"
                                        )
                                        run_results["performance"] = None
                                    else:
                                        run_results["performance"] = resolved_path
                                        # Validate multiple results file format using proper CSV parsing
                                        try:
                                            import csv

                                            with open(resolved_path, "r") as f:
                                                csv_reader = csv.DictReader(f)

                                                # Strip whitespace from fieldnames to handle headers like "model, performance, metric"
                                                csv_reader.fieldnames = [
                                                    f.strip()
                                                    for f in csv_reader.fieldnames
                                                ]

                                                # Check if 'performance' column exists
                                                if (
                                                    "performance"
                                                    not in csv_reader.fieldnames
                                                ):
                                                    print(
                                                        "Error: 'performance' column not found in multiple results file."
                                                    )
                                                    run_results["performance"] = None
                                                else:
                                                    # Check if at least one row has a non-empty performance value
                                                    has_valid_perf = False
                                                    for row in csv_reader:
                                                        if row.get(
                                                            "performance", ""
                                                        ).strip():
                                                            has_valid_perf = True
                                                            break

                                                    if not has_valid_perf:
                                                        run_results["performance"] = (
                                                            None
                                                        )
                                                        print(
                                                            "Error: Performance metric is empty in all rows of multiple results file."
                                                        )
                                        except Exception as e:
                                            self.rich_console.print(
                                                f"[yellow]Warning: Could not validate multiple results file: {e}[/yellow]"
                                            )
                                            run_results["performance"] = None
                                else:
                                    # Match the actual output format: "performance: 14164 samples_per_second"
                                    # Simple pattern to capture number and metric unit

                                    # Extract from log file
                                    try:
                                        # Note: re and os are already imported at module level (lines 10, 15)

                                        # Verify log file exists and is readable
                                        if not os.path.exists(log_file_path):
                                            print(
                                                f"Warning: Log file not found: {log_file_path}"
                                            )
                                            run_results["performance"] = None
                                            run_results["metric"] = None
                                        else:
                                            # Read the log file once (avoids rocprofv3 crash from shell pipelines)
                                            # This approach matches the Kubernetes implementation pattern
                                            with open(
                                                log_file_path,
                                                "r",
                                                encoding="utf-8",
                                                errors="ignore",
                                            ) as f:
                                                log_content = f.read()

                                            # Try multiple patterns to match different log formats

                                            # Pattern 1: "performance: <value>[<unit>][,] <metric>"
                                            # See PERFORMANCE_LOG_PATTERN in deployment.base for accepted formats.
                                            match = re.search(
                                                PERFORMANCE_LOG_PATTERN, log_content
                                            )

                                            if match:
                                                run_results["performance"] = (
                                                    match.group(1).strip()
                                                )
                                                run_results["metric"] = match.group(
                                                    2
                                                ).strip()
                                                print(
                                                    f"✓ Extracted performance: {run_results['performance']} {run_results['metric']}"
                                                )
                                            else:
                                                # Pattern 2: HuggingFace format - "'train_samples_per_second': 4.23" or "train_samples_per_second = 4.23"
                                                # This matches the actual output from HuggingFace Trainer
                                                hf_pattern = r'train_samples_per_second[\'"\s:=]+([0-9][0-9.eE+-]*)'
                                                hf_match = re.search(
                                                    hf_pattern, log_content
                                                )

                                                if hf_match:
                                                    run_results["performance"] = (
                                                        hf_match.group(1).strip()
                                                    )
                                                    run_results["metric"] = (
                                                        "samples_per_second"
                                                    )
                                                    print(
                                                        f"✓ Extracted performance (HuggingFace format): {run_results['performance']} {run_results['metric']}"
                                                    )
                                                else:
                                                    # No performance metrics found
                                                    print(
                                                        "Warning: Performance metric not found in expected format 'performance: NUMBER METRIC' or 'train_samples_per_second'"
                                                    )
                                                    run_results["performance"] = None
                                                    run_results["metric"] = None

                                    except Exception as e:
                                        print(
                                            f"Warning: Error extracting performance metrics: {e}"
                                        )
                                        run_results["performance"] = None
                                        run_results["metric"] = None
                                        # Performance extraction is optional - don't fail the entire run
                            except Exception as e:
                                print(
                                    f"Warning: Could not extract performance metrics: {e}"
                                )

                            # Set status based on performance and error patterns
                            # First check for obvious failure patterns in the logs
                            try:
                                scan_logs, error_patterns, extra_benign = (
                                    resolve_log_error_scan_config(
                                        model_info, self.additional_context
                                    )
                                )

                                has_errors = False
                                if (
                                    scan_logs
                                    and log_file_path
                                    and os.path.exists(log_file_path)
                                ):
                                    try:
                                        # Benign: literal substrings (incl. user extra_benign) vs regex (ROCProf lines).
                                        benign_substrings = [
                                            "Failed to establish connection to the metrics exporter agent",
                                            "RpcError: Running out of retries to initialize the metrics agent",
                                            "Metrics will not be exported",
                                            "FutureWarning",
                                            "Opened result file:",
                                            "SQLite3 generation ::",
                                            "rocpd_op:",
                                            "rpd_tracer:",
                                        ]
                                        benign_substrings.extend(extra_benign)
                                        benign_regexes = [
                                            # ROCProf/glog: E/W prefixes are log levels, not app errors
                                            r"^E[0-9]{8}.*generateRocpd\.cpp",
                                            r"^W[0-9]{8}.*simple_timer\.cpp",
                                            r"^W[0-9]{8}.*generateRocpd\.cpp",
                                            r"^E[0-9]{8}.*tool\.cpp",
                                            r"\[rocprofv3\]",
                                        ]

                                        # Scan in Python (no shell; literals vs regex benign rules are explicit).
                                        with open(
                                            log_file_path,
                                            "r",
                                            encoding="utf-8",
                                            errors="ignore",
                                        ) as _lf:
                                            log_scan_text = _lf.read()

                                        for pattern in error_patterns:
                                            if log_text_has_error_pattern(
                                                log_scan_text,
                                                pattern,
                                                benign_substrings,
                                                benign_regexes,
                                            ):
                                                has_errors = True
                                                print(
                                                    f"Found error pattern '{pattern}' in logs"
                                                )
                                                break
                                    except Exception:
                                        pass  # Error checking is optional
                                elif not scan_logs:
                                    self.rich_console.print(
                                        "[dim]ℹ️  Log error pattern scan disabled "
                                        "(log_error_pattern_scan).[/dim]"
                                    )

                                # Status logic: valid performance metrics take priority over a log
                                # error-pattern match, since the scan cannot tell framework/harness
                                # diagnostics apart from a model's own generated stdout (ROCM-27774).
                                # Exception: Worker nodes in multi-node training (MAD_COLLECT_METRICS=false)
                                # are not expected to report global performance metrics
                                performance_value = run_results.get("performance")
                                has_performance = bool(
                                    performance_value
                                    and performance_value.strip()
                                    and performance_value.strip() != "N/A"
                                )

                                # Check if this is a worker node (not collecting metrics)
                                is_worker_node = (
                                    os.environ.get(
                                        "MAD_COLLECT_METRICS", "true"
                                    ).lower()
                                    == "false"
                                )

                                # Multi-node/SLURM in-job run: the login node aggregates the richest
                                # per-node multiple_results CSV and writes the authoritative perf/status
                                # record (slurm.collect_results + _select_best_multiple_results_csv).
                                # Primus emits throughput only on the last global rank, which may land on a
                                # different node than the designated collector (MAD_COLLECT_METRICS=true),
                                # so an empty local perf here is not authoritative and must not fail the job.
                                skip_perf_collection = bool(
                                    self.additional_context.get(
                                        "skip_perf_collection", False
                                    )
                                )

                                status, status_reason = resolve_run_status(
                                    has_performance=has_performance,
                                    has_errors=has_errors,
                                    is_worker_node=is_worker_node,
                                    skip_perf_collection=skip_perf_collection,
                                )
                                run_results["status"] = status

                                if status == "FAILURE":
                                    self.rich_console.print(
                                        f"[red]Status: FAILURE ({status_reason})[/red]"
                                    )
                                elif has_errors:
                                    # SUCCESS despite a log error-pattern match: performance metrics
                                    # were valid, so the match is likely benign model-generated text.
                                    # Surfaced in yellow (rather than plain green) for triage visibility.
                                    self.rich_console.print(
                                        f"[yellow]Status: SUCCESS ({status_reason})[/yellow]"
                                    )
                                else:
                                    self.rich_console.print(
                                        f"[green]Status: SUCCESS ({status_reason})[/green]"
                                    )

                            except Exception as e:
                                self.rich_console.print(
                                    f"[yellow]Warning: Error in status determination: {e}[/yellow]"
                                )
                                # Fallback to simple performance check
                                # Worker nodes don't need performance metrics
                                is_worker_node = (
                                    os.environ.get(
                                        "MAD_COLLECT_METRICS", "true"
                                    ).lower()
                                    == "false"
                                )
                                run_results["status"] = (
                                    "SUCCESS"
                                    if run_results.get("performance")
                                    or is_worker_node
                                    or self.additional_context.get(
                                        "skip_perf_collection", False
                                    )
                                    else "FAILURE"
                                )

                            print(
                                f"{model_info['name']} performance is {run_results.get('performance', 'N/A')} {run_results.get('metric', '')}"
                            )

                            # =============================================================================
                            # Multi-Node Performance Collection (Master Node Only)
                            # =============================================================================
                            # For distributed training, only master node should collect metrics
                            # Check skip_perf_collection flag from additional_context
                            skip_perf = self.additional_context.get(
                                "skip_perf_collection", False
                            )

                            if skip_perf:
                                self.rich_console.print(
                                    "[cyan]ℹ️  Worker node: Skipping performance metric collection "
                                    "(master node will collect results)[/cyan]"
                                )
                            else:
                                # Generate performance results and update perf.csv
                                self.ensure_perf_csv_exists()
                                try:
                                    # Create run details dictionary for CSV generation
                                    run_details_dict = self.create_run_details_dict(
                                        model_info, build_info, run_results
                                    )

                                    # Handle multiple results if specified
                                    multiple_results = model_info.get(
                                        "multiple_results", None
                                    )
                                    resolved_multiple_results = (
                                        _resolve_multiple_results_path(
                                            multiple_results, model_dir
                                        )
                                        if multiple_results
                                        else None
                                    )
                                    if (
                                        resolved_multiple_results
                                        and run_results.get("status") == "SUCCESS"
                                    ):
                                        # Generate common info JSON for multiple results
                                        common_info = run_details_dict.copy()
                                        # Remove model-specific fields for common info
                                        for key in [
                                            "model",
                                            "performance",
                                            "metric",
                                            "status",
                                        ]:
                                            common_info.pop(key, None)

                                        with open("common_info.json", "w") as f:
                                            json.dump(common_info, f)

                                        # Update perf.csv with multiple results
                                        update_perf_csv(
                                            multiple_results=resolved_multiple_results,
                                            perf_csv=self.perf_csv_path,
                                            model_name=run_details_dict["model"],
                                            common_info="common_info.json",
                                        )
                                        print(
                                            f"Updated perf.csv with multiple results for {model_info['name']}"
                                        )

                                        # Update perf_super.json with multiple results
                                        try:
                                            scripts_path = model_info.get("scripts", "")
                                            scripts_base_dir = scripts_base_dir_from(
                                                scripts_path
                                            )

                                            # Reuse common_info.json for super files (no need for duplicate)
                                            num_entries = update_perf_super_json(
                                                multiple_results=resolved_multiple_results,
                                                perf_super_json="perf_super.json",
                                                model_name=run_details_dict["model"],
                                                common_info="common_info.json",
                                                scripts_base_dir=scripts_base_dir,
                                            )

                                            # Generate CSV and JSON files from perf_super.json
                                            update_perf_super_csv(
                                                perf_super_json="perf_super.json",
                                                perf_super_csv="perf_super.csv",
                                                num_entries=num_entries,
                                            )
                                        except Exception as e:
                                            print(
                                                f"⚠️  Warning: Could not update perf_super files: {e}"
                                            )
                                    else:
                                        # Generate single result JSON
                                        with open("perf_entry.json", "w") as f:
                                            json.dump(run_details_dict, f)

                                        # Update perf.csv with single result
                                        if run_results.get("status") == "SUCCESS":
                                            update_perf_csv(
                                                single_result="perf_entry.json",
                                                perf_csv=self.perf_csv_path,
                                            )
                                        else:
                                            update_perf_csv(
                                                exception_result="perf_entry.json",
                                                perf_csv=self.perf_csv_path,
                                            )
                                        print(
                                            f"Updated perf.csv with result for {model_info['name']}"
                                        )

                                        # Update perf_super.json with single result
                                        try:
                                            scripts_path = model_info.get("scripts", "")
                                            scripts_base_dir = scripts_base_dir_from(
                                                scripts_path
                                            )

                                            # Use perf_entry.json as input (already created above)
                                            if run_results.get("status") == "SUCCESS":
                                                num_entries = update_perf_super_json(
                                                    single_result="perf_entry.json",
                                                    perf_super_json="perf_super.json",
                                                    scripts_base_dir=scripts_base_dir,
                                                )
                                            else:
                                                num_entries = update_perf_super_json(
                                                    exception_result="perf_entry.json",
                                                    perf_super_json="perf_super.json",
                                                    scripts_base_dir=scripts_base_dir,
                                                )

                                            # Generate CSV and JSON files from perf_super.json
                                            update_perf_super_csv(
                                                perf_super_json="perf_super.json",
                                                perf_super_csv="perf_super.csv",
                                                num_entries=num_entries,
                                            )
                                        except Exception as e:
                                            print(
                                                f"⚠️  Warning: Could not update perf_super files: {e}"
                                            )

                                except Exception as e:
                                    self.rich_console.print(
                                        f"[yellow]Warning: Could not update perf.csv: {e}[/yellow]"
                                    )

                            # Copy profiler/trace output files from run_directory to base directory before cleanup
                            # This ensures test files like gpu_info_power_profiler_output.csv and library_trace.csv are accessible
                            try:
                                _md = model_dir.replace("\\", "/")
                                model_docker.sh(
                                    f"cp -- {_bash_quote_path(_md)}/*_profiler_output.csv "
                                    f"{_bash_quote_path('.')} 2>/dev/null || true"
                                )
                                model_docker.sh(
                                    f"cp -- {_bash_quote_path(_md)}/*_output.csv "
                                    f"{_bash_quote_path('.')} 2>/dev/null || true"
                                )
                                model_docker.sh(
                                    f"cp -- {_bash_quote_path(_md)}/*_trace.csv "
                                    f"{_bash_quote_path('.')} 2>/dev/null || true"
                                )
                                model_docker.sh(
                                    _cp_model_dir_file_to_cwd_cmd(
                                        model_dir, "library_trace.csv"
                                    )
                                )
                            except Exception as e:
                                # Ignore errors if no profiler/trace output files exist
                                pass

                            # Copy multiple_results CSV to workspace root before run_directory is removed
                            # so SLURM single-node copy can find it at $WORKSPACE/{{ multiple_results }}
                            mult_res = (
                                model_info.get("multiple_results") or ""
                            ).strip()
                            if mult_res:
                                try:
                                    model_docker.sh(
                                        _cp_model_dir_file_to_cwd_cmd(
                                            model_dir, mult_res
                                        )
                                    )
                                except Exception:
                                    pass

                        # Cleanup if not keeping alive and not keeping model directory
                        if not keep_alive and not keep_model_dir:
                            model_docker.sh(f"rm -rf {model_dir}", timeout=240)
                        else:
                            model_docker.sh(f"chmod -R a+rw {model_dir}")
                            reason = "keep_alive" if keep_alive else "keep_model_dir"
                            print(
                                f"{reason} specified; model_dir({model_dir}) is not removed"
                            )

                        # Explicitly stop and remove the container. The
                        # finally below repeats this on the failure paths;
                        # close() is idempotent.
                        model_docker.close()

        except Exception as e:
            self.rich_console.print("[bold red]===== EXCEPTION =====[/bold red]")
            self.rich_console.print(f"[red]Exception: {e}[/red]")
            import traceback

            traceback.print_exc()
            self.rich_console.print("[bold red]=============== =====[/bold red]")
            run_results["status"] = "FAILURE"

            # Also update perf.csv for failures
            self.ensure_perf_csv_exists()
            try:
                # Create run details dictionary for failed runs
                run_details_dict = self.create_run_details_dict(
                    model_info, build_info, run_results
                )

                # Generate exception result JSON
                with open("perf_entry.json", "w") as f:
                    json.dump(run_details_dict, f)

                # Update perf.csv with exception result
                update_perf_csv(
                    exception_result="perf_entry.json",
                    perf_csv=self.perf_csv_path,
                )
                print(
                    f"Updated perf.csv with exception result for {model_info['name']}"
                )

                # Update perf_super.json with exception result
                try:
                    scripts_path = model_info.get("scripts", "")
                    scripts_base_dir = scripts_base_dir_from(scripts_path)

                    # Use perf_entry.json as input (already created above)
                    num_entries = update_perf_super_json(
                        exception_result="perf_entry.json",
                        perf_super_json="perf_super.json",
                        scripts_base_dir=scripts_base_dir,
                    )

                    # Generate CSV and JSON files from perf_super.json
                    update_perf_super_csv(
                        perf_super_json="perf_super.json",
                        perf_super_csv="perf_super.csv",
                        num_entries=num_entries,
                    )
                except Exception as e:
                    print(f"⚠️  Warning: Could not update perf_super files: {e}")

            except Exception as csv_e:
                self.rich_console.print(
                    f"[yellow]Warning: Could not update perf.csv with exception: {csv_e}[/yellow]"
                )

        finally:
            # Reached on every path out of the block above, including the
            # SIGALRM timeout, so a failed run never leaves the container
            # holding the GPU.
            if model_docker is not None:
                model_docker.close()

        return run_results

    def set_credentials(self, credentials: typing.Dict) -> None:
        """Set credentials for model execution.

        Args:
            credentials: Credentials dictionary
        """
        self.credentials = credentials

    def _get_build_args(self) -> str:
        """Build ``docker build --build-arg`` string from ``docker_build_arg`` context.

        Values are passed to ``Console.sh`` (``shell=True``); the key and the
        value of each ``--build-arg`` are wrapped with :func:`shlex.quote`
        individually so quotes / whitespace / shell metacharacters in either
        component cannot break the build command or be injected when
        ``docker_build_arg`` comes from manifests or user context.
        """
        docker_build_arg = (
            self.context.ctx.get("docker_build_arg", {}) if self.context else {}
        )
        if not docker_build_arg:
            return ""
        build_args = ""
        for key, value in docker_build_arg.items():
            build_args += (
                "--build-arg "
                + shlex.quote(str(key))
                + "="
                + shlex.quote(str(value))
                + " "
            )
        return build_args

    def _get_node_rank(self) -> int:
        """Return the current node rank for distributed runs.

        Raises RuntimeError when NODE_RANK / RANK is set but cannot be parsed
        as an integer. Treating a malformed rank as 0 would let a worker take
        the primary code path (image build, tar save) and diverge.
        """
        node_rank_raw = os.environ.get("NODE_RANK") or os.environ.get("RANK") or "0"
        try:
            return int(node_rank_raw)
        except (TypeError, ValueError) as e:
            raise RuntimeError(
                f"Invalid NODE_RANK/RANK env value {node_rank_raw!r}: {e}"
            )

    def _local_image_exists(self, run_image: str) -> bool:
        """Check whether a Docker image already exists locally."""
        try:
            self.console.sh(
                f"docker image inspect {shlex.quote(run_image)} > /dev/null 2>&1"
            )
            return True
        except (subprocess.CalledProcessError, RuntimeError):
            return False

    # Label baked into locally-built images so the run phase can tell whether an
    # image found under a reused tag was built from the *current* manifest inputs
    # (Dockerfile + build args) rather than a stale build sharing the same tag.
    BUILD_FINGERPRINT_LABEL = "mad.build_fingerprint"

    def _local_image_id(self, run_image: str) -> typing.Optional[str]:
        """Return the local Docker image ID (``sha256:...``) for *run_image*, or None.

        Used to compare image identity across nodes: two images sharing a tag may
        still differ in content (e.g. built from different RCCL commits), so the
        tag alone is not a safe equality check.
        """
        try:
            out = self.console.sh(
                f"docker image inspect --format '{{{{.Id}}}}' {shlex.quote(run_image)} 2>/dev/null",
                canFail=True,
                secret=True,
            )
        except (subprocess.CalledProcessError, RuntimeError):
            return None
        for line in reversed((out or "").splitlines()):
            stripped = line.strip()
            if stripped.startswith("sha256:"):
                return stripped
        return None

    def _image_label(self, run_image: str, label: str) -> typing.Optional[str]:
        """Return the value of *label* on *run_image*, or None if absent/unset."""
        fmt = "{{ index .Config.Labels " + json.dumps(label) + " }}"
        try:
            out = self.console.sh(
                f"docker image inspect --format {shlex.quote(fmt)} {shlex.quote(run_image)} 2>/dev/null",
                canFail=True,
                secret=True,
            )
        except (subprocess.CalledProcessError, RuntimeError):
            return None
        lines = [ln.strip() for ln in (out or "").splitlines() if ln.strip()]
        if not lines:
            return None
        value = lines[-1]
        if not value or value == "<no value>":
            return None
        return value

    def _build_fingerprint(self, build_info: typing.Dict) -> str:
        """Deterministic fingerprint of the build inputs (Dockerfile + build args).

        Returns "" when there is no buildable dockerfile (e.g. pull/registry or
        local-image-mode entries) so callers skip content-staleness checks for
        images madengine does not build.
        """
        dockerfile = (build_info or {}).get("dockerfile", "")
        if not dockerfile or dockerfile == "N/A (local image mode)":
            return ""
        payload: typing.Dict[str, typing.Any] = {
            "docker_build_arg": (
                self.context.ctx.get("docker_build_arg", {}) if self.context else {}
            ),
        }
        try:
            with open(dockerfile, "rb") as handle:
                payload["dockerfile_sha256"] = hashlib.sha256(handle.read()).hexdigest()
        except OSError:
            payload["dockerfile_sha256"] = ""
        blob = json.dumps(payload, sort_keys=True, default=str)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    def _get_local_image_tar_path(self, run_image: str) -> typing.Optional[str]:
        """Resolve the shared tar path for a local image, if configured.

        When MAD_DOCKER_BUILDS points at a shared directory (e.g. a network
        filesystem visible to all nodes), this path is used to stage a
        ``docker save`` tar of the pre-built local image so that worker nodes
        can ``docker load`` it instead of rebuilding or pulling.
        """
        builds_dir = (os.environ.get("MAD_DOCKER_BUILDS") or "").strip()
        if not builds_dir:
            return None
        safe_image_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", run_image).strip("._")
        if not safe_image_name:
            safe_image_name = "docker_image"
        return os.path.join(builds_dir, f"{safe_image_name}.tar")

    def _load_local_image_from_tar(self, run_image: str, tar_path: str) -> None:
        """Load a Docker image from a previously saved tar archive."""
        if not os.path.exists(tar_path):
            raise RuntimeError(f"Image tar not found for {run_image}: {tar_path}")
        self.rich_console.print(
            f"[yellow]📦 Loading local image tar:[/yellow] {tar_path}"
        )
        self.console.sh(f"docker load -i {shlex.quote(tar_path)}", timeout=None)
        self.console.sh(
            f"docker image inspect {shlex.quote(run_image)} > /dev/null 2>&1"
        )
        self.rich_console.print(
            f"[green]✅ Loaded local image from tar:[/green] {run_image}"
        )

    def _save_local_image_to_tar(self, run_image: str, tar_path: str) -> None:
        """Persist a local Docker image into the shared tar cache.

        Written atomically: ``docker save`` streams into a sibling tmp file
        which is renamed into place only on success, so peers never load a
        half-written tar (POSIX rename is atomic within a single filesystem).
        """
        tar_dir = os.path.dirname(tar_path)
        if tar_dir:
            os.makedirs(tar_dir, exist_ok=True)
        tmp_path = f"{tar_path}.tmp.{os.getpid()}"
        self.rich_console.print(
            f"[yellow]💾 Saving local image tar:[/yellow] {tar_path}"
        )
        try:
            self.console.sh(
                f"docker save -o {shlex.quote(tmp_path)} {shlex.quote(run_image)}",
                timeout=None,
            )
            os.replace(tmp_path, tar_path)
        except Exception:
            try:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)
            except Exception:
                pass
            raise
        self.rich_console.print(f"[green]✅ Saved local image tar:[/green] {tar_path}")

    def _build_or_pull_local_image(
        self, run_image: str, build_info: typing.Dict, model_info: typing.Dict
    ) -> None:
        """Ensure the local image exists by building it first and pulling as fallback."""
        self.rich_console.print(
            f"[yellow]⚠️  Image {run_image} not found on this node.[/yellow]"
        )
        try:
            self._build_local_image_from_manifest(
                run_image=run_image, build_info=build_info, model_info=model_info
            )
        except Exception as build_error:
            self.rich_console.print(
                "[yellow]⚠️  Local build failed, attempting pull as fallback...[/yellow]"
            )
            try:
                self.pull_image(run_image)
            except Exception as pull_error:
                raise RuntimeError(
                    f"Failed to build or pull local image {run_image}: "
                    f"build_error={build_error}; pull_error={pull_error}"
                )

    def _build_local_image_from_manifest(
        self, run_image: str, build_info: typing.Dict, model_info: typing.Dict
    ) -> None:
        """Build run_image on the current compute node using its manifest dockerfile.

        Used by ``run --manifest-file`` in distributed mode when the local image
        is not present on a compute node and pulling is not desired or possible.
        """
        dockerfile = build_info.get("dockerfile", "")
        if not dockerfile or dockerfile == "N/A (local image mode)":
            raise RuntimeError(
                f"Cannot build image {run_image}: dockerfile is missing in manifest"
            )
        if not os.path.exists(dockerfile):
            raise RuntimeError(
                f"Cannot build image {run_image}: dockerfile not found at {dockerfile!r}"
            )
        docker_context = model_info.get("dockercontext", "") or "./docker"
        if not os.path.exists(docker_context):
            docker_context = os.path.dirname(dockerfile) or "."
        build_args = self._get_build_args()
        # Bake a content fingerprint so a later run can detect a stale image that
        # reuses this tag but was built from different inputs (e.g. RCCL commit).
        fingerprint = self._build_fingerprint(build_info)
        label_arg = ""
        if fingerprint:
            label_arg = f"--label {shlex.quote(self.BUILD_FINGERPRINT_LABEL + '=' + fingerprint)} "
        build_command = (
            f"docker build --network=host -t {shlex.quote(run_image)} {label_arg}--pull "
            f"-f {shlex.quote(dockerfile)} {build_args}{shlex.quote(docker_context)}"
        )
        self.rich_console.print(
            f"[yellow]🔨 Building missing local image on this node:[/yellow] {run_image}"
        )
        self.rich_console.print(f"[dim]  Dockerfile: {dockerfile}[/dim]")
        self.rich_console.print(f"[dim]  Context: {docker_context}[/dim]")
        self.console.sh(build_command, timeout=None)
        self.console.sh(
            f"docker image inspect {shlex.quote(run_image)} > /dev/null 2>&1"
        )
        self.rich_console.print(
            f"[green]✅ Built local image on this node:[/green] {run_image}"
        )

    def _sync_after_local_image_ready(
        self,
        run_image: str,
        master_image_id: typing.Optional[str] = None,
        timeout_s: int = 1800,
    ) -> typing.Optional[str]:
        """Barrier for multi-node local-image runs so all nodes continue together.

        Uses a TCP rendezvous between NODE_RANK=0 and worker nodes so no shared
        filesystem visibility is required (more robust than the Stage B shared-FS
        poll under NFS/Weka metadata lag). No-op for single-node runs (NNODES<=1).

        Rank 0 broadcasts *master_image_id* (the ID of the image it ensured) over
        the same rendezvous; the return value is that ID as seen by every node, so
        workers can verify their local image matches rank 0 before the run starts.
        """
        nnodes_raw = os.environ.get("NNODES") or os.environ.get("WORLD_SIZE") or "1"
        node_rank = os.environ.get("NODE_RANK") or os.environ.get("RANK") or "0"
        try:
            nnodes = int(nnodes_raw)
        except (TypeError, ValueError) as e:
            raise RuntimeError(
                f"Invalid NNODES/WORLD_SIZE env value {nnodes_raw!r}: {e}"
            )
        if nnodes <= 1:
            return master_image_id
        return self._tcp_image_ready_barrier(
            nnodes=nnodes,
            node_rank=node_rank,
            timeout_s=timeout_s,
            master_image_id=master_image_id,
        )

    def _image_is_stale(self, run_image: str, want_fingerprint: str) -> bool:
        """True when *run_image* exists but was built from different inputs.

        Only reports stale when a fingerprint label is present AND differs from
        *want_fingerprint*. Images without the label (pulled, or built before this
        feature) are treated as not-stale so we never force spurious rebuilds.
        """
        if not want_fingerprint:
            return False
        have = self._image_label(run_image, self.BUILD_FINGERPRINT_LABEL)
        return bool(have) and have != want_fingerprint

    def _ensure_local_image_available(
        self, run_image: str, build_info: typing.Dict, model_info: typing.Dict
    ) -> None:
        """Prepare a correct local image on this node, optionally via a shared tar.

        Two correctness guarantees:

        * Content freshness (single- and multi-node): a tag reused for a different
          build (e.g. a new RCCL commit) is detected via the
          ``mad.build_fingerprint`` label and rebuilt instead of silently run.
        * Cross-node identity (multi-node): rank 0 broadcasts the ID of the image
          it ensured over the rendezvous barrier. When a shared tar cache
          (MAD_DOCKER_BUILDS) is configured, workers whose local image ID differs
          from rank 0 (e.g. a stale image already present under the same tag)
          force-reload rank 0's tar so every node runs the identical image.

        Multi-node invariant: every rank reaches ``_sync_after_local_image_ready``
        exactly once.
        """
        tar_path = self._get_local_image_tar_path(run_image)
        node_rank = self._get_node_rank()
        is_primary_node = node_rank == 0
        want_fingerprint = self._build_fingerprint(build_info)

        master_image_id: typing.Optional[str] = None
        if is_primary_node:
            image_exists = self._local_image_exists(run_image)
            tar_exists = bool(tar_path) and os.path.exists(tar_path)
            tar_dirty = False
            if image_exists and self._image_is_stale(run_image, want_fingerprint):
                self.rich_console.print(
                    f"[yellow]♻️  Local image {run_image} is stale "
                    f"(build inputs changed under the same tag); rebuilding.[/yellow]"
                )
                self._build_or_pull_local_image(
                    run_image=run_image, build_info=build_info, model_info=model_info
                )
                tar_dirty = True  # any existing tar is now stale
            elif not image_exists:
                if tar_path and tar_exists:
                    self._load_local_image_from_tar(run_image, tar_path)
                    if self._image_is_stale(run_image, want_fingerprint):
                        self.rich_console.print(
                            f"[yellow]♻️  Tar image for {run_image} is stale; rebuilding.[/yellow]"
                        )
                        self._build_or_pull_local_image(
                            run_image=run_image,
                            build_info=build_info,
                            model_info=model_info,
                        )
                        tar_dirty = True
                else:
                    self._build_or_pull_local_image(
                        run_image=run_image,
                        build_info=build_info,
                        model_info=model_info,
                    )
                    tar_dirty = True
            if tar_path and (not tar_exists or tar_dirty):
                self._save_local_image_to_tar(run_image, tar_path)
            master_image_id = self._local_image_id(run_image)

        master_image_id = self._sync_after_local_image_ready(
            run_image=run_image, master_image_id=master_image_id
        )

        if is_primary_node:
            return

        local_id = self._local_image_id(run_image)
        if tar_path:
            need_reload = (master_image_id and local_id != master_image_id) or (
                not master_image_id and local_id is None
            )
            if need_reload:
                if not os.path.exists(tar_path):
                    raise RuntimeError(
                        f"Node 0 did not produce image tar for {run_image}: {tar_path}"
                    )
                self.rich_console.print(
                    f"[yellow]🔁 Worker image for {run_image} differs from rank 0 "
                    f"(local={local_id or 'none'}, master={master_image_id or 'unknown'}); "
                    f"reloading from master tar.[/yellow]"
                )
                self._load_local_image_from_tar(run_image, tar_path)
                local_id = self._local_image_id(run_image)
                if master_image_id and local_id != master_image_id:
                    raise RuntimeError(
                        f"Image mismatch persists after tar reload for {run_image}: "
                        f"local={local_id} master={master_image_id}"
                    )
        else:
            # No shared tar to reconcile by ID: keep each worker content-correct
            # via the build fingerprint instead.
            stale = (local_id is not None) and self._image_is_stale(
                run_image, want_fingerprint
            )
            if local_id is None or stale:
                self._build_or_pull_local_image(
                    run_image=run_image, build_info=build_info, model_info=model_info
                )
            elif master_image_id and local_id != master_image_id:
                self.rich_console.print(
                    f"[yellow]⚠️  Worker image for {run_image} differs from rank 0 and "
                    f"MAD_DOCKER_BUILDS is unset, so it cannot be reconciled by tar. "
                    f"Proceeding with the content-verified local image.[/yellow]"
                )

    @staticmethod
    def _recv_line(sock: "socket.socket", max_len: int = 128) -> str:
        """Read one newline-terminated line from a socket.

        socket.recv may return a partial read (TCP is a byte stream), so using
        it directly to parse a protocol line can reject valid peers when the
        line is split across reads, manifesting as flaky barrier timeouts. This
        loops on recv until a newline or max_len bytes, honoring the socket
        timeout. Trailing newline and surrounding whitespace are stripped; an
        empty string is returned on EOF before any data.
        """
        buf = bytearray()
        while len(buf) < max_len:
            chunk = sock.recv(max_len - len(buf))
            if not chunk:
                break
            buf.extend(chunk)
            nl = buf.find(b"\n")
            if nl != -1:
                buf = buf[:nl]
                break
        return buf.decode("utf-8", errors="ignore").strip()

    @staticmethod
    def _parse_go_image_id(
        ack: str, expected_prefix: str
    ) -> typing.Tuple[bool, typing.Optional[str]]:
        """Parse a barrier ``GO`` line, returning (matched, master_image_id).

        Accepts both the bare ``GO <token> <rank>`` form and the extended
        ``GO <token> <rank> <image_id>`` form; ``-`` (or an empty trailer) maps
        to None so callers treat the master image ID as unknown.
        """
        if ack == expected_prefix or ack.startswith(expected_prefix + " "):
            image_id = ack[len(expected_prefix) :].strip()
            return True, (image_id if (image_id and image_id != "-") else None)
        return False, None

    def _tcp_image_ready_barrier(
        self,
        nnodes: int,
        node_rank: str,
        timeout_s: int,
        master_image_id: typing.Optional[str] = None,
    ) -> typing.Optional[str]:
        """TCP rendezvous barrier that does not require shared filesystem visibility.

        Node 0 listens on one of candidate_ports derived from MASTER_PORT and
        SLURM_JOB_ID; workers send "READY <token> <rank>" and wait for
        "GO <token> <rank> <image_id>". The port range and token defend against
        multiple concurrent jobs reusing the same master host. MAD_BARRIER_TOKEN
        can set an opaque secret token; otherwise it defaults to JOB<SLURM_JOB_ID>.
        The listener binds to MASTER_ADDR resolved IP first (skipping loopback)
        and only falls back to 0.0.0.0.

        Rank 0 appends its ensured image ID (or ``-`` when unknown) to the GO
        line; the method returns that ID on every rank so callers can reconcile
        worker images against rank 0.
        """
        master_addr = os.environ.get("MASTER_ADDR", "127.0.0.1")
        job_id_raw = os.environ.get("SLURM_JOB_ID", "0")
        try:
            job_id = int(job_id_raw)
        except Exception:
            job_id = 0
        token = (os.environ.get("MAD_BARRIER_TOKEN") or "").strip() or f"JOB{job_id}"
        master_port_raw = os.environ.get("MASTER_PORT", "29500")
        try:
            master_port = int(master_port_raw)
        except Exception:
            master_port = 29500
        base_port = 43000 + ((master_port + job_id) % 1000)
        candidate_ports = [base_port + i for i in range(0, 16)]
        deadline = time.time() + timeout_s
        try:
            rank_int = int(node_rank)
        except (TypeError, ValueError) as e:
            raise RuntimeError(
                f"TCP barrier: invalid NODE_RANK/RANK value {node_rank!r}: {e}"
            )

        if rank_int == 0:
            accepted = 0
            peers: typing.Dict[int, str] = {}
            waiting: typing.Dict[int, "socket.socket"] = {}
            server = None
            port = None
            try:
                master_ip = socket.gethostbyname(master_addr)
            except Exception:
                master_ip = ""
            bind_hosts: typing.List[str] = []

            def _is_loopback(ip: str) -> bool:
                if not ip:
                    return True
                if ip in ("0.0.0.0", "::"):
                    return True
                if ip.startswith("127.") or ip == "::1":
                    return True
                return False

            if master_ip and not _is_loopback(master_ip):
                bind_hosts.append(master_ip)
            if "0.0.0.0" not in bind_hosts:
                bind_hosts.append("0.0.0.0")
            try:
                bind_errors = []
                for bind_host in bind_hosts:
                    for candidate in candidate_ports:
                        trial = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                        try:
                            trial.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                            trial.bind((bind_host, candidate))
                            server = trial
                            port = candidate
                            break
                        except Exception as e:
                            bind_errors.append(
                                {"host": bind_host, "port": candidate, "error": str(e)}
                            )
                            try:
                                trial.close()
                            except Exception:
                                pass
                    if server is not None:
                        break
                if server is None or port is None:
                    raise RuntimeError(
                        f"TCP barrier bind failed on all candidate ports: {bind_errors}"
                    )
                server.listen(max(1, nnodes - 1))
                server.settimeout(2.0)
                while accepted < max(0, nnodes - 1) and time.time() < deadline:
                    try:
                        conn, addr = server.accept()
                        conn.settimeout(2.0)
                        try:
                            payload = self._recv_line(conn)
                        except Exception:
                            conn.close()
                            continue
                        parts = payload.split()
                        if len(parts) != 3 or parts[0] != "READY" or parts[1] != token:
                            conn.close()
                            continue
                        try:
                            worker_rank = int(parts[2])
                        except Exception:
                            conn.close()
                            continue
                        if worker_rank <= 0 or worker_rank >= nnodes:
                            conn.close()
                            continue
                        if worker_rank in waiting:
                            try:
                                waiting[worker_rank].close()
                            except Exception:
                                pass
                        waiting[worker_rank] = conn
                        peers[worker_rank] = f"{addr[0]}:r{worker_rank}"
                        accepted = len(waiting)
                    except socket.timeout:
                        continue
                if accepted < max(0, nnodes - 1):
                    for conn in waiting.values():
                        try:
                            conn.close()
                        except Exception:
                            pass
                    raise RuntimeError(
                        f"TCP barrier timeout on master: accepted={accepted}/{max(0, nnodes - 1)} port={port}"
                    )
                go_payload = master_image_id if master_image_id else "-"
                for worker_rank, conn in waiting.items():
                    try:
                        conn.sendall(
                            f"GO {token} {worker_rank} {go_payload}\n".encode("utf-8")
                        )
                    finally:
                        try:
                            conn.close()
                        except Exception:
                            pass
                if peers:
                    pretty = ", ".join(peers[r] for r in sorted(peers))
                    self.rich_console.print(
                        f"[dim]TCP barrier master: released {accepted} peer(s): {pretty} (port={port})[/dim]"
                    )
                return master_image_id
            finally:
                try:
                    if server is not None:
                        server.close()
                except Exception:
                    pass

        expected_prefix = f"GO {token} {rank_int}"
        last_error = ""
        connect_attempts = 0
        while time.time() < deadline:
            for candidate in candidate_ports:
                sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                connect_attempts += 1
                try:
                    sock.settimeout(1.5)
                    sock.connect((master_addr, candidate))
                    sock.sendall(f"READY {token} {rank_int}\n".encode("utf-8"))
                    remaining_s = max(1.0, deadline - time.time())
                    sock.settimeout(remaining_s)
                    ack = self._recv_line(sock, max_len=256)
                    matched, image_id = self._parse_go_image_id(ack, expected_prefix)
                    if matched:
                        return image_id
                    last_error = f"unexpected_ack={ack!r} port={candidate}"
                except Exception as e:
                    last_error = f"{e} port={candidate}"
                finally:
                    try:
                        sock.close()
                    except Exception:
                        pass
            time.sleep(1)

        raise RuntimeError(
            f"TCP barrier timeout on worker rank={rank_int} master={master_addr} "
            f"ports={candidate_ports} attempts={connect_attempts} last_error={last_error}"
        )

    def _extract_additional_mount_targets(
        self, additional_opts: str
    ) -> typing.Set[str]:
        """Extract container-side mount targets from free-form docker run options.

        Parses -v / --volume tokens from additional_docker_run_options and
        returns the container paths already being mounted, so get_mount_arg can
        skip duplicates that docker would reject ("Duplicate mount point").
        """
        targets: typing.Set[str] = set()
        if not additional_opts:
            return targets
        try:
            tokens = shlex.split(additional_opts)
        except Exception:
            return targets
        i = 0
        while i < len(tokens):
            token = tokens[i]
            if token in ("-v", "--volume") and i + 1 < len(tokens):
                spec = tokens[i + 1]
                i += 2
            elif token.startswith("-v") and len(token) > 2:
                spec = token[2:]
                i += 1
            elif token.startswith("--volume="):
                spec = token.split("=", 1)[1]
                i += 1
            else:
                i += 1
                continue
            parts = spec.split(":")
            if len(parts) >= 2:
                targets.add(parts[1])
        return targets


    def _update_manifest_with_run_cmd(
        self,
        manifest_file: str,
        successful_runs: typing.List[typing.Dict],
        failed_runs: typing.List[typing.Dict],
    ) -> None:
        """Append docker_run_cmd to build_manifest.json after the run.

        The manifest already contains build info (build_command, base_docker,
        docker_sha, dockerfile). This adds the docker run command which is
        only known at run time on the GPU node. Downstream tools
        (model_runner) then have everything in one file.

        Best-effort: failures are logged but never block the run.
        """
        try:
            all_runs = successful_runs + failed_runs
            docker_run_cmd = ""
            for run_info in all_runs:
                cmd = run_info.get("docker_run_cmd", "")
                if cmd:
                    docker_run_cmd = cmd
                    break

            if not docker_run_cmd:
                return

            with open(manifest_file, "r") as f:
                manifest = json.load(f)

            manifest["docker_run_cmd"] = docker_run_cmd

            with open(manifest_file, "w") as f:
                json.dump(manifest, f, indent=2)
            self.rich_console.print(
                f"[dim]Added docker_run_cmd to {manifest_file}[/dim]"
            )
        except Exception as e:
            self.rich_console.print(
                f"[yellow]Warning: Could not update {manifest_file} "
                f"with docker_run_cmd: {e}[/yellow]"
            )

    def _merge_manifest_context(self, manifest: typing.Dict) -> None:
        """Fold the manifest's deployment_config and context into additional_context."""
        # Load deployment_config from manifest for GPU resolution
        if "deployment_config" in manifest and not self.additional_context:
            self.additional_context = {
                "deployment_config": manifest["deployment_config"]
            }
        # Merge manifest context (e.g. skip_perf_collection for multi-node SLURM aggregation)
        if "context" in manifest and isinstance(manifest["context"], dict):
            self.additional_context = {
                **(self.additional_context or {}),
                **manifest["context"],
            }

    def _planned_run_image(
        self, image_name: str, build_info: typing.Dict, model_info: typing.Dict
    ) -> str:
        """Return the image a real run would start, without pulling or loading it."""
        require_pinned = bool(
            (self.additional_context or {}).get("require_pinned_image")
        )
        if build_info.get("local_image"):
            return resolve_pinned_image(
                build_info.get("docker_image"),
                build_info.get("image_digest"),
                require_pinned,
                model_name=model_info.get("name", ""),
            )
        if build_info.get("registry_image"):
            return resolve_pinned_image(
                build_info["registry_image"],
                build_info.get("image_digest"),
                require_pinned,
                model_name=model_info.get("name", ""),
            )
        return image_name

    def plan_run_commands(
        self,
        manifest_file: str,
        keep_alive: bool = False,
        tools_json_file: str = "scripts/common/tools.json",
    ) -> typing.Dict:
        """Record the ``docker run`` command of every model in a manifest.

        Nothing is started: no image is looked up, pulled or loaded, no registry
        login happens, and neither ``perf.csv`` nor a log file is written. Each
        image gains a ``run_command`` entry, and the manifest's top-level
        ``docker_run_cmd`` is set from the first one, as a real run does.

        Args:
            manifest_file: Path to build_manifest.json
            keep_alive: Plan the ``cat`` command instead of the watchdog
            tools_json_file: Tools configuration to apply

        Returns:
            dict: ``planned_runs``, one entry per planned model

        Raises:
            RuntimeError: If a model's command cannot be composed, for example
                when it asks for more GPUs than the context describes.
        """
        self.rich_console.print(
            f"[bold blue]📦 Loading manifest:[/bold blue] {manifest_file}"
        )
        manifest = self.load_build_manifest(manifest_file)
        built_images = manifest.get("built_images", {})
        built_models = manifest.get("built_models", {})
        self._merge_manifest_context(manifest)

        planned_runs = []
        for image_name, build_info in built_images.items():
            model_info = built_models.get(image_name, {})
            if not model_info:
                self.rich_console.print(
                    f"[yellow]⚠️  No model info for {image_name}, skipping[/yellow]"
                )
                continue
            run_image = self._planned_run_image(image_name, build_info, model_info)
            results = self.run_container(
                model_info=model_info,
                docker_image=run_image,
                build_info=build_info,
                keep_alive=keep_alive,
                tools_json_file=tools_json_file,
                dry_run=True,
            )
            command = results.get("docker_run_cmd", "")
            if command:
                build_info["run_command"] = command
            planned_runs.append(
                {
                    "model": model_info["name"],
                    "image": run_image,
                    "docker_run_cmd": command,
                }
            )

        first_command = next(
            (p["docker_run_cmd"] for p in planned_runs if p["docker_run_cmd"]), ""
        )
        if first_command:
            manifest["docker_run_cmd"] = first_command
        with open(manifest_file, "w") as f:
            json.dump(manifest, f, indent=2)
        return {"planned_runs": planned_runs}

    def run_models_from_manifest(
        self,
        manifest_file: str,
        registry: str = None,
        timeout: int = -1,
        keep_alive: bool = False,
        keep_model_dir: bool = False,
        skip_model_run: bool = False,
        phase_suffix: str = "",
    ) -> typing.Dict:
        """Run all models from a build manifest file.

        This is the main entry point for running pre-built containers from a manifest.

        Args:
            manifest_file: Path to build_manifest.json
            registry: Optional registry override
            timeout: Execution timeout per model in seconds; -1 (unspecified)
                defers to each model card, then to DEFAULT_RUN_TIMEOUT
            keep_alive: Whether to keep containers alive after execution
            keep_model_dir: Whether to keep model directory after execution
            skip_model_run: Whether to skip the model script invocation
            phase_suffix: Suffix for log files (e.g., ".run")

        Returns:
            dict: Execution summary with successful and failed runs
        """
        self.rich_console.print(
            f"[bold blue]📦 Loading manifest:[/bold blue] {manifest_file}"
        )

        # Load manifest
        manifest = self.load_build_manifest(manifest_file)
        built_images = manifest.get("built_images", {})
        built_models = manifest.get("built_models", {})

        self._merge_manifest_context(manifest)

        if not built_images:
            self.rich_console.print("[yellow]⚠️  No images found in manifest[/yellow]")
            return {"successful_runs": [], "failed_runs": []}

        self.rich_console.print(
            f"[green]Found {len(built_images)} image(s) to run[/green]\n"
        )

        # Login to registry if needed
        if registry or any(img.get("registry") for img in built_images.values()):
            effective_registry = registry or next(
                (
                    img.get("registry")
                    for img in built_images.values()
                    if img.get("registry")
                ),
                None,
            )
            if effective_registry:
                try:
                    self.login_to_registry(effective_registry, self.credentials)
                except Exception as e:
                    self.rich_console.print(
                        f"[yellow]Warning: Registry login failed: {e}[/yellow]"
                    )
                    self.rich_console.print(
                        "[yellow]Proceeding with local images only[/yellow]\n"
                    )

        # Track results
        successful_runs = []
        failed_runs = []

        # Run each model
        for image_name, build_info in built_images.items():
            model_info = built_models.get(image_name, {})
            if not model_info:
                self.rich_console.print(
                    f"[yellow]⚠️  No model info for {image_name}, skipping[/yellow]"
                )
                continue

            try:
                # Handle different image sources
                if build_info.get("local_image"):
                    # Local image mode (MAD_CONTAINER_IMAGE): Use the provided image directly
                    run_image = build_info.get("docker_image")
                    self.rich_console.print(
                        f"[yellow]🏠 Using local image: {run_image}[/yellow]"
                    )

                    # This branch also covers build-on-compute-node manifests,
                    # whose docker_image is a registry reference. Enforce here
                    # too, otherwise those manifests would silently bypass the
                    # flag by never reaching the registry branch below.
                    run_image = resolve_pinned_image(
                        run_image,
                        build_info.get("image_digest"),
                        bool(
                            (self.additional_context or {}).get("require_pinned_image")
                        ),
                        model_name=model_info.get("name", ""),
                    )

                    # Ensure the local image is available on this node. In a
                    # multi-node SLURM run only the primary may have the
                    # locally-built image; the shared-tar cache
                    # (MAD_DOCKER_BUILDS) lets workers load it instead of
                    # pulling (local images are not in any registry).
                    self._ensure_local_image_available(
                        run_image=run_image,
                        build_info=build_info,
                        model_info=model_info,
                    )

                elif build_info.get("registry_image"):
                    # Registry image: Pull from registry. Under
                    # require_pinned_image this resolves to repo@sha256:... and
                    # raises (outside the pull try/except, so there is no tag
                    # fallback) when the manifest recorded no digest.
                    pull_target = resolve_pinned_image(
                        build_info["registry_image"],
                        build_info.get("image_digest"),
                        bool(
                            (self.additional_context or {}).get("require_pinned_image")
                        ),
                        model_name=model_info.get("name", ""),
                    )
                    try:
                        self.pull_image(pull_target)
                        # Update docker_image to use registry image
                        run_image = pull_target
                    except Exception as pull_error:
                        if (self.additional_context or {}).get("require_pinned_image"):
                            # The local tag is mutable too, so falling back to it
                            # would break the very guarantee the flag exists for.
                            raise RuntimeError(
                                f"require_pinned_image: failed to pull "
                                f"{pull_target} for model "
                                f"{model_info.get('name', image_name)}: {pull_error}"
                            ) from pull_error
                        # Named, because "using local image" reads as a recovery
                        # and often is not one: the local tag may never have
                        # existed on this node, and on a SLURM compute node the
                        # fresh-pull policy will have deleted the cached copy
                        # before the pull was attempted. The run then fails
                        # further on with "image not found", several steps away
                        # from the pull that caused it.
                        self.rich_console.print(
                            "[yellow]Warning: could not pull "
                            f"{pull_target}: {pull_error}[/yellow]"
                        )
                        self.rich_console.print(
                            "[yellow]Falling back to local image "
                            f"'{image_name}'. If that tag is not present on "
                            "this node, the run will fail at container start."
                            "[/yellow]"
                        )
                        run_image = image_name
                else:
                    # Normal built image: Use the image name directly
                    run_image = image_name

                # Run the container
                run_results = self.run_container(
                    model_info=model_info,
                    docker_image=run_image,
                    build_info=build_info,
                    keep_alive=keep_alive,
                    keep_model_dir=keep_model_dir,
                    skip_model_run=skip_model_run,
                    timeout=timeout,
                    phase_suffix=phase_suffix,
                )

                # Check actual status and track accordingly
                status = run_results.get("status", "SUCCESS")
                if status == "SUCCESS":
                    successful_runs.append({
                        "model": model_info["name"],
                        "image": run_image,
                        "status": status,
                        "performance": run_results.get("performance"),
                        "duration": run_results.get("test_duration"),
                        "docker_run_cmd": run_results.get("docker_run_cmd", ""),
                    })
                elif status == "SKIPPED":
                    successful_runs.append(
                        {
                            "model": model_info["name"],
                            "image": run_image,
                            "status": "SKIPPED",
                            "performance": None,
                            "duration": run_results.get("test_duration"),
                        }
                    )
                    self.rich_console.print(
                        f"[cyan]⏭️  Skipped model run for {model_info['name']}[/cyan]"
                    )
                else:
                    # Status is FAILURE - track as failed
                    failed_runs.append(
                        {
                            "model": model_info["name"],
                            "image": run_image,
                            "status": status,
                            "error": "Container execution failed - check logs for details",
                        }
                    )
                    self.rich_console.print(
                        f"[red]❌ Run failed for {model_info['name']}: Status={status}[/red]"
                    )

            except Exception as e:
                self.rich_console.print(
                    f"[red]❌ Failed to run {model_info['name']}: {e}[/red]"
                )
                error_msg = str(e)
                failed_runs.append(
                    {
                        "model": model_info.get("name", image_name),
                        "image": image_name,
                        "error": error_msg,
                    }
                )
                # Record failure in performance table so status is consistent and table is complete
                try:
                    import tempfile

                    self.ensure_perf_csv_exists()
                    perf_entry = self._create_setup_failure_perf_entry(
                        model_info=model_info,
                        build_info=build_info,
                        image_name=image_name,
                        error_message=error_msg,
                    )
                    with tempfile.NamedTemporaryFile(
                        mode="w", suffix=".json", delete=False
                    ) as f:
                        json.dump(perf_entry, f)
                        temp_path = f.name
                    try:
                        update_perf_csv(
                            exception_result=temp_path,
                            perf_csv=self.perf_csv_path,
                        )
                        print(
                            f"Updated perf.csv with setup failure for {model_info.get('name', image_name)}"
                        )
                    finally:
                        os.unlink(temp_path)
                except Exception as csv_e:
                    self.rich_console.print(
                        f"[yellow]Warning: Could not record setup failure to perf CSV: {csv_e}[/yellow]"
                    )
        
        # Append docker_run_cmd to manifest (SRS-DL-001 DL-CAP-001)
        self._update_manifest_with_run_cmd(manifest_file, successful_runs, failed_runs)

        # Summary
        self.rich_console.print(f"\n[bold]📊 Execution Summary:[/bold]")
        self.rich_console.print(
            f"  [green]✓ Successful:[/green] {len(successful_runs)}"
        )
        self.rich_console.print(f"  [red]✗ Failed:[/red] {len(failed_runs)}")

        return {
            "successful_runs": successful_runs,
            "failed_runs": failed_runs,
            "total_runs": len(successful_runs) + len(failed_runs),
        }
