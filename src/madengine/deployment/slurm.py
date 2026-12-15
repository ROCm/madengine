#!/usr/bin/env python3
"""
SLURM Deployment - HPC cluster deployment using CLI commands.

Uses subprocess to call SLURM CLI commands (sbatch, squeue, scancel).
No Python SLURM library required (zero dependencies).

**Assumption**: User has already SSH'd to SLURM login node manually.
madengine is executed ON the login node, not remotely.

Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
"""

import json
import os
import re
import secrets
import shlex
import shutil
import signal
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from madengine.core import lifecycle
from madengine.core.errors import ConfigurationError
from madengine.core.image_digest import resolve_pinned_image
from madengine.core.timeout import resolve_run_timeout, subprocess_timeout
from madengine.deployment.layered_config import LayeredConfigError
from madengine.deployment.slurm_multi_env import (
    SOURCES_VAR, placement_directives, recipe_precheck, submit_env, user_env_vars,
)
from madengine.utils.gpu_config import resolve_runtime_gpus
from madengine.utils.path_utils import scripts_base_dir_from
from madengine.utils.run_details import get_build_number, get_pipeline

from .base import (
    BaseDeployment,
    DeploymentConfig,
    DeploymentResult,
    DeploymentStatus,
    create_jinja_env,
)
from .common import (
    configure_multi_node_profiling,
    is_cumulative_report,
    is_self_managed_launcher,
    launcher_for_reporting,
    resolve_launcher_from_sources,
    resolve_node_count,
    validate_launcher,
)
from .config_loader import ConfigLoader, apply_deployment_config
from .primus_backend import infer_primus_backend_from_model_name, merged_primus_config
from .slurm_node_selector import SlurmNodeSelector


class SlurmDeployment(BaseDeployment):
    """
    SLURM HPC cluster deployment using CLI commands.

    **Workflow**:
    1. User: ssh login_node@hpc.example.com
    2. User: madengine run --tags model --additional-context '{"deploy": "slurm", ...}'
    3. madengine: Runs sbatch locally (no SSH needed)

    Uses subprocess to call SLURM CLI commands locally:
    - sbatch: Submit jobs to SLURM scheduler
    - squeue: Monitor job status
    - scancel: Cancel jobs
    - scontrol: Get cluster info

    No Python SLURM library required (zero dependencies).
    No SSH handling needed (user is already on login node).
    """

    DEPLOYMENT_TYPE = "slurm"
    REQUIRED_TOOLS = ["sbatch", "squeue", "scontrol"]  # Must be available locally
    # Set by the spur subclass. When True, multi-node fan-out is achieved with a
    # job array (one single-node task per node) instead of `srun`, because spur's
    # srun cannot dispatch tasks to other nodes. See SpurDeployment.
    IS_SPUR = False

    # Result-file mtimes are stamped by the compute node / shared filesystem while
    # the submit time comes from the login node, so allow for clock skew.
    _DECLARED_CSV_MTIME_SLACK_S = 30

    def __init__(self, config: DeploymentConfig):
        """
        Initialize SLURM deployment.

        Args:
            config: Deployment configuration
        """
        # Capture which slurm keys were actually supplied (by --additional-context or
        # by the model card, which BuildOrchestrator merges into the manifest's
        # deployment_config) BEFORE ConfigLoader layers its presets on top. Once the
        # defaults are applied every key looks "set", and nodes=1 from a preset is
        # indistinguishable from nodes=1 the user asked for.
        #
        # A build_manifest.json persists the slurm dict *after* BuildOrchestrator's
        # own ConfigLoader defaulting, so inferring explicitness from present keys
        # here would treat a persisted preset default (e.g. nodes=1) as explicit.
        # Prefer the "_explicit_slurm_keys" provenance BuildOrchestrator recorded at
        # build time when present; only fall back to inferring from dict keys for a
        # config that never went through a manifest (e.g. direct --additional-context).
        explicit_keys_from_manifest = (config.additional_context or {}).get(
            "_explicit_slurm_keys"
        )
        if explicit_keys_from_manifest is not None:
            self._explicit_slurm_keys = set(explicit_keys_from_manifest)
        else:
            self._explicit_slurm_keys = set(
                (config.additional_context or {}).get("slurm") or {}
            )

        apply_deployment_config(config, ConfigLoader.load_slurm_config)
        super().__init__(config)

        # Parse SLURM configuration (now with defaults applied)
        self.slurm_config = config.additional_context.get("slurm", {})
        self.distributed_config = config.additional_context.get("distributed", {})

        # SLURM parameters
        self.partition = self.slurm_config.get("partition", "gpu")
        self.nodes = self.slurm_config.get("nodes", 1)

        # Baseline allocation size, before any distributed.nnodes reconciliation.
        # _resolve_nodes() always recomputes from this so that prepare(), which
        # deploy() re-runs after node preflight, stays idempotent.
        self._configured_nodes = self.nodes
        self._resolve_nodes()
        # Set by deploy(); lets collection tell this job's results from files a
        # previous run left in a preserved directory.
        self._job_submitted_at: Optional[float] = None
        self.gpus_per_node = self.slurm_config.get("gpus_per_node", 8)
        self.time_limit = self.slurm_config.get("time", "24:00:00")
        self.output_dir = Path(self.slurm_config.get("output_dir", "./slurm_results"))
        self.reservation = self.slurm_config.get("reservation", None)
        # Some clusters expose no GPU GRES, so sbatch rejects --gpus-per-node.
        self.skip_gpus_directive = self.slurm_config.get("skip_gpus_directive", False)

        # Setup Jinja2 template engine
        template_dir = Path(__file__).parent / "templates" / "slurm"
        self.jinja_env = create_jinja_env(template_dir)

        # Generated script path
        self.script_path = None

        # ========== OPTION 2: Detect existing SLURM allocation ==========
        # If SLURM_JOB_ID exists, we're inside an salloc allocation
        self.inside_allocation = os.environ.get("SLURM_JOB_ID") is not None
        self.existing_job_id = os.environ.get("SLURM_JOB_ID", "")
        self.allocation_nodes = self._get_allocation_node_count()

        # Everything the job script writes -- node workspaces, per-node logs, the
        # task script, the collection directory -- is keyed on the job id, and so
        # is collect_results() on this side. That is unique per sbatch, but every
        # run inside one allocation shares a single SLURM_JOB_ID, so a second run
        # would land on the first one's paths. Add a per-run discriminator there,
        # and only there: a run that gets its own sbatch keeps the bare job id
        # and the rendered script is unchanged. The random part keeps two runs
        # started within the same second apart.
        self._run_discriminator = (
            f"_{time.strftime('%Y%m%d%H%M%S')}_{secrets.token_hex(3)}"
        )
        if self.inside_allocation:
            self.console.print(
                f"[cyan]✓ Detected existing SLURM allocation: Job {self.existing_job_id}[/cyan]"
            )
            self.console.print(
                f"  Allocation has {self.allocation_nodes} nodes available"
            )

    @staticmethod
    def _expand_nodelist(nodelist: str) -> List[str]:
        """Expand a SLURM nodelist string into a list of hostnames.

        Stock SLURM emits a compressed form (e.g. "node[01-03,05]") that needs
        `scontrol show hostnames` to expand. Spur (Crusoe) instead already
        exposes an expanded comma-separated form (e.g. "nodeA,nodeB") in
        SLURM_NODELIST and does NOT implement `scontrol show hostname[s]`.

        Strategy: if the string has no range/brace syntax, just split on commas
        (works on spur). Otherwise try `scontrol show hostnames` and fall back to
        a naive comma split if that is unavailable.
        """
        if not nodelist:
            return []
        nodelist = nodelist.strip()
        if "[" not in nodelist:
            return [h for h in re.split(r"[,\s]+", nodelist) if h]
        try:
            result = subprocess.run(
                ["scontrol", "show", "hostnames", nodelist],
                capture_output=True,
                text=True,
                timeout=10,
            )
            if result.returncode == 0 and result.stdout.strip():
                return [h for h in result.stdout.split("\n") if h.strip()]
        except Exception:
            pass
        # Best-effort fallback (cannot expand ranges without scontrol).
        return [h for h in re.split(r"[,\s]+", nodelist) if h]

    # Evaluated on use rather than in __init__: prepare() may still change
    # self.nodes from the model card.
    @property
    def runs_in_place(self) -> bool:
        """True if deploy() runs the templated script inside this allocation.

        Only a multi-node run does; a single-node one submits its own sbatch.
        """
        return self.inside_allocation and self.nodes > 1

    # One discriminator, two renderings: job_tag for the paths the script writes,
    # and run_id for what those expand to once it runs, which is what
    # collect_results() needs to find this run's artifacts.
    @property
    def run_suffix(self) -> str:
        return self._run_discriminator if self.runs_in_place else ""

    @property
    def job_tag(self) -> str:
        return "${SLURM_JOB_ID}" + self.run_suffix

    @property
    def run_id(self) -> str:
        return self.existing_job_id + self.run_suffix

    @property
    def _launch_nodelist_var(self) -> str:
        """Variable a launcher reads its hosts from inside the srun step.

        An in-place step may cover only part of the allocation.
        """
        return "SLURM_STEP_NODELIST" if self.runs_in_place else "SLURM_JOB_NODELIST"

    def _get_allocation_node_count(self) -> int:
        """
        Get number of nodes in current SLURM allocation.

        Note: SLURM_NNODES reflects the current job step, not the full allocation.
        We query the job directly using scontrol to get the actual node count.
        """
        if not self.inside_allocation:
            return 0

        job_id = self.existing_job_id

        # Query the actual job's node count using scontrol (most accurate)
        try:
            result = subprocess.run(
                ["scontrol", "show", "job", job_id],
                capture_output=True,
                text=True,
                timeout=10,
            )
            if result.returncode == 0:
                # Parse NumNodes=X from output
                for line in result.stdout.split("\n"):
                    if "NumNodes=" in line:
                        # Format: "NumNodes=3 NumCPUs=..."
                        for part in line.split():
                            if part.startswith("NumNodes="):
                                try:
                                    return int(part.split("=")[1])
                                except (ValueError, IndexError):
                                    pass
        except Exception:
            pass

        # Fallback: Try SLURM_JOB_NUM_NODES (full job node count, if set)
        job_num_nodes = os.environ.get("SLURM_JOB_NUM_NODES")
        if job_num_nodes:
            try:
                return int(job_num_nodes)
            except ValueError:
                pass

        # Fallback: SLURM_NNODES (may be step-specific, not full allocation)
        nnodes = os.environ.get("SLURM_NNODES")
        if nnodes:
            try:
                return int(nnodes)
            except ValueError:
                pass

        # Last resort: count nodes in SLURM_NODELIST (spur-safe expansion)
        nodelist = os.environ.get("SLURM_NODELIST")
        if nodelist:
            expanded = self._expand_nodelist(nodelist)
            if expanded:
                return len(expanded)

        return 0

    def _validate_allocation_nodes(self) -> tuple:
        """
        Validate that existing allocation has enough nodes for the job.

        Returns:
            Tuple of (is_valid, error_message)
        """
        if not self.inside_allocation:
            return True, ""

        requested_nodes = self.nodes
        available_nodes = self.allocation_nodes

        if available_nodes < requested_nodes:
            return False, (
                f"Insufficient nodes in current allocation. "
                f"Requested: {requested_nodes}, Available: {available_nodes}. "
                f"Either reduce nodes in config or use a larger allocation."
            )

        if available_nodes > requested_nodes:
            self.console.print(
                f"[yellow]⚠ Note: Using {requested_nodes} of {available_nodes} "
                f"available nodes in allocation[/yellow]"
            )

        return True, ""

    def validate(self) -> bool:
        """Validate SLURM commands are available locally."""
        # Check required SLURM CLI tools
        for tool in self.REQUIRED_TOOLS:
            result = subprocess.run(["which", tool], capture_output=True, timeout=5)
            if result.returncode != 0:
                self.console.print(
                    f"[red]✗ Required tool not found: {tool}[/red]\n"
                    f"[yellow]Make sure you are on a SLURM login node[/yellow]"
                )
                return False

        # Verify we can query SLURM cluster
        result = subprocess.run(["sinfo", "-h"], capture_output=True, timeout=10)
        if result.returncode != 0:
            self.console.print("[red]✗ Cannot query SLURM (sinfo failed)[/red]")
            return False

        # Validate configuration
        if self.nodes < 1:
            self.console.print(f"[red]✗ Invalid nodes: {self.nodes}[/red]")
            return False

        if self.gpus_per_node < 1:
            self.console.print(
                f"[red]✗ Invalid GPUs per node: {self.gpus_per_node}[/red]"
            )
            return False

        self.console.print("[green]✓ SLURM environment validated[/green]")
        return True

    @staticmethod
    def _submission_bin_dir() -> Optional[str]:
        """
        Directory the madengine console script was resolved from at submission time.

        A batch job is not guaranteed to inherit the submitter's PATH: a site can
        default sbatch to --export=NONE, and `module load` can rewrite PATH before
        the job body runs. Passing the directory into the job script lets it put
        the same madengine back on PATH instead of relying on inheritance.

        Returns:
            Optional[str]: absolute directory, or None if madengine is not on PATH
        """
        cli_path = shutil.which("madengine")
        return str(Path(cli_path).resolve().parent) if cli_path else None

    def _validate_cli_availability(self) -> bool:
        """
        Validate madengine is available before job submission.

        Compute nodes inherit the submission environment, so madengine
        must be available in PATH on the submission node.

        Returns:
            bool: True if madengine is available and functional
        """
        try:
            result = subprocess.run(
                ["madengine", "--version"],
                capture_output=True,
                text=True,
                # A cold import off shared/NFS storage can take far longer than a
                # local one, so this only guards against a hung interpreter.
                timeout=600,
                check=False,
            )
            if result.returncode == 0:
                version = result.stdout.strip() or "unknown"
                self.console.print(
                    f"[green]✓[/green] madengine available: [cyan]{version}[/cyan]"
                )

                # Show path for transparency
                which_result = subprocess.run(
                    ["which", "madengine"], capture_output=True, text=True, check=False
                )
                if which_result.returncode == 0:
                    cli_path = which_result.stdout.strip()
                    self.console.print(f"  Path: [dim]{cli_path}[/dim]")

                return True
            else:
                self.console.print("[red]✗ madengine found but returned error[/red]")
                if result.stderr:
                    self.console.print(f"  Error: {result.stderr.strip()}")
                return False

        except FileNotFoundError:
            self.console.print("\n[red]✗ ERROR: madengine not found[/red]\n")
            self.console.print(
                "[yellow]Compute nodes need madengine in PATH.[/yellow]\n"
                "\n[bold]To fix:[/bold]\n"
                "  1. Activate virtual environment: [cyan]source venv/bin/activate[/cyan]\n"
                "  2. Install madengine:\n"
                "     • Development: [cyan]pip install -e .[/cyan]\n"
                "     • Production:  [cyan]pip install madengine[/cyan]\n"
                "  3. Verify: [cyan]madengine --version[/cyan]\n"
            )
            return False
        except subprocess.TimeoutExpired:
            self.console.print("[red]✗ madengine command timed out[/red]")
            return False
        except Exception as e:
            self.console.print(f"[red]✗ Error checking madengine: {e}[/red]")
            return False

    @staticmethod
    def _safe_name(model_info: Dict) -> str:
        """A model name usable as one path segment.

        Discovery namespaces a card found in a nested models.json with its
        directory, so `name` is routinely `vllm_multinode/pyt_vllm_kimi-k3_...`.
        Interpolated straight into a filename that slash becomes a directory
        separator, and writing the script fails on a parent that was never
        created:

            [Errno 2] No such file or directory:
            'slurm_results/madengine_vllm_multinode/pyt_vllm_kimi-k3_....sh'

        Every other layer already guards this -- docker_builder, the container
        runner helpers and k8s_scripts all do name.replace("/", "_"). This
        deployment layer was the only one that did not, which is why a card ran
        under the RCCL team's CI (flat names) and could not be generated for MAD's
        own cards (namespaced ones).
        """
        return str(model_info.get("name", "model")).replace("/", "_")

    def prepare(self) -> bool:
        """Generate sbatch script from template."""
        # Escape-hatch early dispatch: slurm_multi is a self-managed launcher that runs the
        # model's own .slurm script on the head node (no madengine wrapper on compute nodes).
        # Peek at the launcher type; if it's a self-managed launcher, take the bypass path.
        # All other launchers (torchrun, vllm, sglang, deepspeed, megatron, torchtitan,
        # primus) fall through to the standard Jinja2 template flow unchanged.
        self_managed = False
        model_info_peek = None
        model_key_peek = None
        launcher_peek = None
        try:
            model_keys_peek = list((self.manifest or {}).get("built_models", {}).keys())
            if model_keys_peek:
                model_key_peek = model_keys_peek[0]
                model_info_peek = self.manifest["built_models"][model_key_peek]
                # Re-resolve now that the model card is in hand: a card may size its
                # topology with distributed.nnodes alone. The return stays outside
                # this try so a failure while writing the self-managed script is not
                # swallowed and replayed as the templated path.
                self._resolve_nodes(model_info_peek)
                launcher_type_peek = self._resolve_launcher(model_info_peek)
                launcher_peek = launcher_type_peek
                self_managed = is_self_managed_launcher(launcher_type_peek)
        except ConfigurationError:
            # Enforcement failures (e.g. --require-pinned-image with no recorded
            # digest) are deliberate aborts, not peek errors. Falling through to
            # the standard path here would silently generate an unpinned script.
            raise
        except Exception:
            # Fall through to develop's standard flow on any peek error
            pass

        # Generation runs OUTSIDE the peek's except, which was swallowing real
        # failures. In one run the self-managed generator raised while writing
        # its script; `except Exception: pass` caught it, execution fell through
        # to the templated flow, and that path then reported
        #     Warning: Unknown launcher type 'slurm_multi'
        # immediately above the real error. The warning is not even true --
        # slurm_multi reaching the launcher dispatch is correct, because madengine
        # does not build the command for a self-managed card -- so the log named
        # a non-problem as the cause and hid the actual one. Only the peek is
        # allowed to fail quietly; generating the script is not.
        if self_managed:
            self.output_dir.mkdir(parents=True, exist_ok=True)
            self.console.print(
                f"[cyan]Detected slurm_multi launcher: {launcher_peek}[/cyan]"
            )
            return self._prepare_slurm_multi_script(
                model_info_peek, docker_image_name=model_key_peek
            )

        # Validate environment BEFORE generating job scripts
        self.console.print("\n[bold]Validating submission environment...[/bold]")
        if not self._validate_cli_availability():
            self.console.print(
                "\n[yellow]⚠ Tip: Compute nodes inherit your submission environment[/yellow]"
            )
            return False

        try:
            self.output_dir.mkdir(parents=True, exist_ok=True)

            # Get model info from manifest
            model_keys = list(self.manifest["built_models"].keys())
            if not model_keys:
                raise ValueError("No models in manifest")

            model_key = model_keys[0]
            model_info = self.manifest["built_models"][model_key]

            # Prepare template context
            context = self._prepare_template_context(model_info)

            # Render template
            template = self.jinja_env.get_template("job.sh.j2")
            script_content = template.render(**context)

            # Save script
            self.script_path = (
                self.output_dir / f"madengine_{self._safe_name(model_info)}.sh"
            )
            self.script_path.write_text(script_content)
            self.script_path.chmod(0o755)

            self.console.print(
                f"[green]✓ Generated sbatch script: {self.script_path}[/green]"
            )
            return True

        except Exception as e:
            self.console.print(f"[red]✗ Failed to generate script: {e}[/red]")
            return False

    def _resolve_nodes(self, model_info: Optional[Dict] = None) -> int:
        """Size the allocation from slurm.nodes reconciled with distributed.nnodes.

        ``nnodes`` is read from the deployment config first (BuildOrchestrator copies
        the model card's value there at build time) and from the model card second, so
        a card is honoured even when the manifest was not produced by that merge — for
        example a hand-written manifest, or `madengine run` against a card whose
        topology changed after the build.

        Recomputes from ``self._configured_nodes`` rather than from ``self.nodes``, so
        repeated calls converge instead of ratcheting.
        """
        nnodes = self.distributed_config.get("nnodes")
        if nnodes is None and model_info:
            nnodes = (model_info.get("distributed") or {}).get("nnodes")

        resolved, note = resolve_node_count(
            configured_nodes=self._configured_nodes,
            nnodes=nnodes,
            nodes_explicitly_set="nodes" in self._explicit_slurm_keys,
        )
        if note and note != getattr(self, "_nodes_note_shown", None):
            self.console.print(f"[yellow]⚠ {note}[/yellow]")
            self._nodes_note_shown = note

        self.nodes = resolved
        self.slurm_config["nodes"] = resolved
        return resolved

    def _resolve_launcher(self, model_info: Dict) -> str:
        """Resolve the effective launcher for a model, deployment config first.

        Single source of truth for both dispatch sites: the self-managed peek in
        prepare() and the launcher-command generation in _prepare_template_context().
        """
        return resolve_launcher_from_sources(
            deployment_launcher=self.distributed_config.get("launcher"),
            model_launcher=(model_info.get("distributed") or {}).get("launcher"),
        )

    @staticmethod
    def _normalize_nodelist(nodelist: Optional[str]) -> Optional[str]:
        """Normalize nodelist to comma-separated without spaces for #SBATCH --nodelist."""
        if not nodelist or not nodelist.strip():
            return None
        return ",".join(n.strip() for n in nodelist.split(",") if n.strip())

    def _prepare_slurm_multi_script(
        self, model_info: Dict, docker_image_name: str = None
    ) -> bool:
        """
        Escape hatch for self-orchestrating multi-container SLURM topologies.

        slurm_multi bypasses the standard sbatch template entirely: the model's own
        .slurm script runs on the head node and manages its per-node Docker containers
        via srun internally (e.g. SGLang Disaggregated proxy + prefill + decode). No
        madengine wrapper is injected on compute nodes. This is NOT a peer of the
        templated launchers (torchrun, vllm, sglang, deepspeed, megatron, torchtitan,
        primus) — those continue to flow through the standard template path unchanged.

        Args:
            model_info: Model configuration from manifest
            docker_image_name: The built Docker image name from manifest key
        """
        self._is_slurm_multi = True
        # Get the model's script path
        model_script = model_info.get("scripts", "")
        if not model_script:
            self.console.print("[red]✗ No scripts defined in model_info[/red]")
            return False

        # Get manifest directory (where the model script is relative to)
        manifest_dir = Path(self.config.manifest_file).parent.absolute()
        model_script_path = manifest_dir / model_script

        if not model_script_path.exists():
            self.console.print(
                f"[red]✗ Model script not found: {model_script_path}[/red]"
            )
            return False

        # The submit layer (slurm_multi_env.submit_env), the same on every path that
        # runs a slurm_multi card, weakest first: the card's layered config
        # (mad-config.yaml), docker_env_vars, the card's env_vars, the run's
        # env_vars without preset-only keys (slurm_multi_env.user_env_vars), and xP / yD from
        # the card's sglang_disagg block when nothing above set them. Each name's
        # source goes to the launcher as MAD_ENV_SOURCES (below).
        try:
            submit, layered_warnings, dropped = submit_env(
                model_info, self.config.additional_context,
                model_script_path.parent, self.distributed_config,
                image_build=((self.manifest or {}).get("built_images") or {}).get(docker_image_name or ""),
            )
        except LayeredConfigError as exc:
            self.console.print(f"[red]✗ {exc}[/red]")
            return False
        if dropped:
            self.console.print(
                f"[dim]Not exporting SLURM preset env to the self-managed script "
                f"(set them in env_vars to keep them): {', '.join(dropped)}[/dim]"
            )
        for warning in layered_warnings:
            self.console.print(f"[yellow]⚠ {warning}[/yellow]")
        _n_layered = sum(1 for v in submit.sources.values() if v == "mad-config")
        if _n_layered:
            self.console.print(
                f"[green]✓ Layered config resolved {_n_layered} env var(s)[/green]"
            )
        env_vars = dict(submit.env)

        # What the topology's placement asks of the scheduler (a scale-up domain per role).
        try:
            self._placement_directives = placement_directives(env_vars, model_script_path)
        except ValueError as exc:
            self.console.print(f"[red]✗ {exc}[/red]")
            return False

        # MAD's recipe gate, before the job queues, when the target GPU is known here.
        refusal = recipe_precheck(env_vars, model_script_path, self.slurm_config.get("gpu_arch"))
        if refusal:
            self.console.print(f"[red]✗ {refusal}[/red]")
            self.console.print("[dim]  (set env_vars RECIPE_CHECK=0 to submit anyway)[/dim]")
            return False

        # Tools (profiling) on the self-managed path.
        #
        # prepare() early-dispatches slurm_multi here and returns, so the
        # templated path's profiling block never runs for these models and a
        # configured `tools` was silently ignored. madengine cannot wrap a script
        # it does not control -- that is what self-managed means -- but it can run
        # the SAME rocprofv3 detection and hand the decision to the script instead
        # of dropping it. A script that reads MAD_TOOLS profiles; one that does not
        # is no worse off than before, and either way the log says what happened.
        _tools = self.config.additional_context.get("tools", []) or []
        if _tools:

            class _ConsoleLogger:
                def __init__(self, console):
                    self.console = console

                def info(self, msg):
                    self.console.print(f"[cyan]{msg}[/cyan]")

                def warning(self, msg):
                    self.console.print(f"[yellow]{msg}[/yellow]")

                def debug(self, msg):
                    pass

            _profiling = configure_multi_node_profiling(
                nnodes=self.nodes,
                tools_config=_tools,
                logger=_ConsoleLogger(self.console),
            )
            _resolved = _profiling["tools"] if _profiling["enabled"] else []
            if _resolved:
                _names = ",".join(
                    t.get("name", str(t)) if isinstance(t, dict) else str(t)
                    for t in _resolved
                )
                env_vars.setdefault("MAD_TOOLS", _names)
                self.console.print(
                    f"[green]✓ Tools available to the model script via "
                    f"MAD_TOOLS={_names}[/green]"
                )
            else:
                self.console.print(
                    "[yellow]⚠ tools were configured but rocprofv3 is not "
                    "available; running without profiling[/yellow]"
                )

        # Resolve the image the COMPUTE NODES will pull.
        #
        # docker_builder already does the right thing: after a push it writes the
        # registry reference into built_models[...]["env_vars"]["DOCKER_IMAGE_NAME"],
        # with a comment saying it is there "for parallel pull in slurm_multi". By
        # the time this runs, env_vars therefore already holds the pushed name.
        #
        # This block used to overwrite it with the manifest KEY, which is the LOCAL
        # build name (ci-<model>_<dockerfile>) -- build_info["docker_image"] is set
        # before the push and never updated, while build_info["registry_image"] is
        # what the push records. So runs pushed
        #     rocm/mad-private:ci-vllm_multinode_..._kimi_k3_mi300x.ubuntu.amd
        # and then ran the ci- name, and the nodes got "pull access denied" for an
        # image that was already in the registry.
        #
        # Order: what the push recorded, then anything already resolved to a
        # registry reference, then the manifest key -- which is still correct when
        # nothing was pushed, e.g. a single-node run off a local build.
        _entry = (self.manifest.get("built_images") or {}).get(docker_image_name, {})
        _from_push = _entry.get("registry_image") or ""
        _already = str(env_vars.get("DOCKER_IMAGE_NAME") or "")
        _recorded = model_info.get("docker_image") or model_info.get("image") or ""

        def _usable(ref):
            return bool(ref) and not ref.startswith("ci-") and not ref.startswith("<")

        if _usable(_from_push):
            self.console.print(f"[cyan]Using pushed Docker image: {_from_push}[/cyan]")
            env_vars["DOCKER_IMAGE_NAME"] = _from_push
        elif _usable(_already):
            self.console.print(f"[cyan]Using Docker image: {_already}[/cyan]")
        elif _usable(_recorded):
            self.console.print(f"[cyan]Using Docker image: {_recorded}[/cyan]")
            env_vars["DOCKER_IMAGE_NAME"] = _recorded
        elif docker_image_name and docker_image_name.startswith("ci-"):
            # Local build, nothing pushed. Correct for a single-node run; the
            # multi-node guard below refuses it.
            self.console.print(
                f"[cyan]Using built Docker image: {docker_image_name}[/cyan]"
            )
            env_vars["DOCKER_IMAGE_NAME"] = docker_image_name

        # Under require_pinned_image, pin DOCKER_IMAGE_NAME to the digest recorded
        # at build time. slurm_multi runs the model's own script (no nested
        # `madengine run` on the compute nodes), so enforcement has to happen here.
        # Pinning the variable covers both the parallel `srun docker pull` below,
        # which interpolates it, and the `docker run` inside the model script.
        require_pinned = bool(
            self.config.additional_context.get("require_pinned_image")
        )
        if require_pinned and env_vars.get("DOCKER_IMAGE_NAME"):
            image_entry = (self.manifest.get("built_images") or {}).get(
                docker_image_name, {}
            )
            env_vars["DOCKER_IMAGE_NAME"] = resolve_pinned_image(
                env_vars["DOCKER_IMAGE_NAME"],
                image_entry.get("image_digest"),
                True,
                model_name=model_info.get("name", ""),
            )
            self.console.print(
                f"[cyan]Pinned Docker image: {env_vars['DOCKER_IMAGE_NAME']}[/cyan]"
            )

        # Get model args. The wrapper script below is executed by bash, so the
        # script name and free-form args string must be shell-quoted to prevent
        # embedded metacharacters ($(), backticks, ;, etc.) from being evaluated
        # by the host shell. Mirrors the hardening in container_runner._run_self_managed.
        model_args = model_info.get("args", "")
        _script_name_q = shlex.quote(model_script_path.name)
        _model_args_q = (
            " ".join(shlex.quote(a) for a in shlex.split(model_args))
            if model_args
            else ""
        )
        _bash_invocation = f"bash {_script_name_q} {_model_args_q}".rstrip()

        # Generate simple wrapper script
        # IMPORTANT: SBATCH directives MUST be at the top, right after #!/bin/bash
        # The same one-path-segment rule as the script filename. These spell it
        # madengine-<name> rather than madengine_<name>, which is why the earlier sweep
        # missed them: a namespaced card would point --output at
        # slurm_results/madengine-vllm_multinode/pyt_..._%j_%t.out, a directory nobody
        # creates, and sbatch cannot write there.
        _safe = self._safe_name(model_info)
        script_lines = [
            "#!/bin/bash",
            f"#SBATCH --job-name=madengine-{_safe}",
        ]
        if self.IS_SPUR:
            # spur: one single-node task per node via a job array (srun cannot fan out).
            # Log names MUST use %A (array job id, == the id sbatch returns) rather
            # than %j (each array task's own job id), so collect_results() and
            # _show_log_summary() can find them by deployment_id. %a is the node rank.
            script_lines.extend(
                [
                    f"#SBATCH --output={self.output_dir}/madengine-{_safe}_%A_%a.out",
                    f"#SBATCH --error={self.output_dir}/madengine-{_safe}_%A_%a.err",
                    f"#SBATCH --partition={self.partition}",
                    "#SBATCH --nodes=1",
                    "#SBATCH --ntasks=1",
                    f"#SBATCH --array=0-{self.nodes - 1}",
                ]
            )
        else:
            script_lines.extend(
                [
                    f"#SBATCH --output={self.output_dir}/madengine-{_safe}_%j_%t.out",
                    f"#SBATCH --error={self.output_dir}/madengine-{_safe}_%j_%t.err",
                    f"#SBATCH --partition={self.partition}",
                    f"#SBATCH --nodes={self.nodes}",
                    f"#SBATCH --ntasks={self.nodes}",
                ]
            )
        # Carry the submitting environment. A site can default sbatch to
        # --export=NONE, and registry credentials live only in that environment.
        script_lines.append("#SBATCH --export=ALL")
        if not self.skip_gpus_directive:
            script_lines.append(f"#SBATCH --gpus-per-node={self.gpus_per_node}")
        script_lines.extend(
            [
                f"#SBATCH --time={self.time_limit}",
            ]
        )
        # Honour user-configured exclusivity (defaults to True to match the standard SLURM template).
        if self.slurm_config.get("exclusive", True):
            script_lines.append("#SBATCH --exclusive")

        # Add reservation if specified
        if self.reservation:
            script_lines.append(f"#SBATCH --reservation={self.reservation}")

        # Add nodelist if specified (from model card or --additional-context)
        nodelist = self._normalize_nodelist(self.slurm_config.get("nodelist"))
        if nodelist:
            script_lines.append(f"#SBATCH --nodelist={nodelist}")
        for opt in getattr(self, "_placement_directives", None) or []:
            script_lines.append(f"#SBATCH {opt}")

        # Accounting directives, same as job.sh.j2. Sites that bill jobs reject a
        # submission without them, so a model card declaring qos/account has to be
        # honoured here too or the self-managed path silently drops it.
        qos = self.slurm_config.get("qos")
        if qos:
            script_lines.append(f"#SBATCH --qos={qos}")
        account = self.slurm_config.get("account")
        if account:
            script_lines.append(f"#SBATCH --account={account}")

        script_lines.extend(
            [
                "",
                f"# slurm_multi launcher script for {model_info['name']}",
                f"# Generated by madengine for slurm_multi",
                "",
                "set -e",
                "",
                "# sbatch --exclusive exports SLURM_EXCLUSIVE into the job, and every srun",
                "# inside then re-parses it as a STEP request and rejects the value:",
                "#     srun: error: Invalid --exclusive specification",
                "# The allocation is already exclusive -- that was granted at job level and",
                "# nothing here gives it up. The steps running inside it simply do not need",
                "# to ask for it again. A run failed every srun in the job this way,",
                "# including the image pull, and plain sbatch of the card does not hit it because",
                "# it carries the card's own directives, which do not set --exclusive.",
                "unset SLURM_EXCLUSIVE",
                "",
            ]
        )

        # `module load` before anything else runs, matching job.sh.j2: these bring
        # the site's docker/rocm/mpi into PATH for the model's own srun calls.
        modules = self.slurm_config.get("modules", []) or []
        if modules:
            script_lines.append("# Load required modules")
            for module in modules:
                script_lines.append(f"module load {shlex.quote(str(module))}")
            script_lines.append("")

        # Where each value came from: the submit layer's sources, and "madengine"
        # for what madengine decided after it (the image, MAD_TOOLS, a pin).
        for key, value in env_vars.items():
            if submit.env.get(key) != str(value):
                submit.set(key, value, "madengine")
        env_vars[SOURCES_VAR] = submit.encoded_sources()

        script_lines.append("# Environment variables")
        for key, value in env_vars.items():
            script_lines.append(f"export {key}={shlex.quote(str(value))}")

        script_lines.append("")
        if self.IS_SPUR:
            # spur job-array rank + shared-filesystem rendezvous. Each array task
            # is one node: SLURM_ARRAY_TASK_ID is the node rank. Pin SLURM_JOB_ID to
            # the shared SLURM_ARRAY_JOB_ID so the launcher's rendezvous port and
            # /run_logs/<id> dir match across nodes. rank 0 publishes its transport
            # IP; peers read it as MASTER_ADDR (see also job.sh.j2 spur branch).
            # Imported lazily: spur.SpurDeployment subclasses this module.
            from .spur import DEFAULT_RENDEZVOUS_TIMEOUT, render_rendezvous_block

            rendezvous_dir = getattr(
                self,
                "rendezvous_dir",
                str(self.output_dir.resolve() / "spur_rendezvous"),
            )
            rendezvous_timeout = getattr(
                self, "rendezvous_timeout", DEFAULT_RENDEZVOUS_TIMEOUT
            )
            script_lines.extend(
                [
                    "# --- spur job-array rank + rendezvous ---",
                    'export NODE_RANK="${SLURM_ARRAY_TASK_ID:-0}"',
                    'export SLURM_PROCID="${SLURM_ARRAY_TASK_ID:-0}"',
                    f"export NNODES={self.nodes}",
                    f"export SLURM_NNODES={self.nodes}",
                    f"export WORLD_SIZE={self.nodes}",
                    'export SLURM_JOB_ID="${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}"',
                    f'export SLURM_SUBMIT_DIR="${{SLURM_SUBMIT_DIR:-{manifest_dir}}}"',
                ]
            )
            script_lines.extend(
                render_rendezvous_block(rendezvous_dir, rendezvous_timeout)
            )
            script_lines.append("")
        else:
            # Rank-ordered node IPs, computed the same way the sglang-disagg launcher
            # computes them (_generate_sglang_disagg_command). A self-managed script
            # needs this to address its peers, and madengine was the only thing that
            # knew the allocation -- so every such workload has had to rediscover it.
            # scripts/sglang_disagg/ip_rendezvous.py exists precisely for this: it
            # rebuilds the list with a stdlib TCP rendezvous because "madengine
            # forwards MASTER_ADDR/NODE_RANK/NNODES into each container but NOT the
            # rank-ordered node IP list".
            #
            # Exported without overwriting: a script that already sets IPADDRS, or a
            # card that pins it, keeps its own value.
            script_lines.extend(
                [
                    "# Rank-ordered node IPs for the allocation (see MAD_NODE_IPS/IPADDRS).",
                    "# Reject loopback. On Debian and Ubuntu /etc/hosts maps the machine's own",
                    "# hostname to 127.0.1.1, so `getent hosts` run on the batch node answers",
                    "# with loopback FOR ITSELF -- one run published",
                    "#     Node IPs: 127.0.1.1,10.0.0.2",
                    "# and rank 0 was unreachable from its peer. Ask the node itself when that",
                    "# happens: hostname -I on the node cannot return anyone else's loopback.",
                    "# Expanded the scheduler-portable way: spur's SLURM_JOB_NODELIST is already a",
                    "# comma list and it has no `scontrol show hostname[s]`.",
                    'if [[ "$SLURM_JOB_NODELIST" != *"["* ]]; then',
                    "    _MAD_NODES=$(echo \"$SLURM_JOB_NODELIST\" | tr ',' '\\n')",
                    "else",
                    '    _MAD_NODES=$(scontrol show hostnames "$SLURM_JOB_NODELIST" 2>/dev/null)',
                    "fi",
                    'MAD_NODE_IPS=$(echo "$_MAD_NODES" | while read -r _n; do',
                    '    [ -n "$_n" ] || continue',
                    "    _ip=$(getent hosts \"$_n\" | awk '{print $1}' | grep -v '^127\\.' | head -1)",
                    '    if [ -z "$_ip" ]; then',
                    '        _ip=$(srun --nodes=1 --ntasks=1 --nodelist="$_n" hostname -I 2>/dev/null \\',
                    "              | awk '{print $1}')",
                    "    fi",
                    '    echo "$_ip"',
                    "done | tr '\\n' ',' | sed 's/,$//')",
                    "export MAD_NODE_IPS",
                    'export IPADDRS="${IPADDRS:-$MAD_NODE_IPS}"',
                    'export SGLANG_NODE_IPS="${SGLANG_NODE_IPS:-$MAD_NODE_IPS}"',
                    'export MAD_NODE_RANK="${MAD_NODE_RANK:-${SLURM_PROCID:-0}}"',
                    "",
                ]
            )
        script_lines.extend(
            [
                "echo '=========================================='",
                "echo 'slurm_multi Launcher'",
                "echo '=========================================='",
                f"echo 'Model: {model_info['name']}'",
                f"echo 'Script: {model_script_path}'",
                "echo 'SLURM_JOB_ID:' $SLURM_JOB_ID",
                "echo 'SLURM_NNODES:' $SLURM_NNODES",
                "echo 'SLURM_NODELIST:' $SLURM_NODELIST",
                "echo 'Node IPs:' $MAD_NODE_IPS",
                "echo ''",
            ]
        )

        # Check if image needs parallel pull on all nodes
        # Pull if: image is from registry (contains / or .) and not a local ci-* build
        docker_image = env_vars.get("DOCKER_IMAGE_NAME", "")

        # A local ci-* image exists only on the machine that built it. One node can
        # run it; the others have nothing to run. One run spent 35 minutes building
        # the image, failed to push it, carried on with the local name, and the job
        # then failed on nodes that had never seen it -- a multi-node run with a
        # local-only image cannot succeed, so say so here rather than after an
        # allocation.
        if self.nodes > 1 and docker_image.startswith("ci-"):
            raise ConfigurationError(
                f"Image '{docker_image}' is local to the build machine, and this is a "
                f"{self.nodes}-node run: the other nodes cannot pull it.\n"
                "  The push to the registry did not happen -- look for 'No credentials "
                "found for registry' earlier in this log.\n"
                "  Fix by one of:\n"
                "    - set the registry to a Docker Hub repository (e.g. rocm/mad-private) "
                "with MAD_DOCKERHUB_USER and MAD_DOCKERHUB_PASSWORD exported;\n"
                "    - pass an already-pushed image with --use-image;\n"
                "    - run single-node, where a local image is enough."
            )
        is_registry_image = (
            docker_image
            and not docker_image.startswith("ci-")
            and ("/" in docker_image or "." in docker_image)
        )

        if is_registry_image and self.IS_SPUR:
            # spur: each array task is its own node, so pull locally (no srun fan-out).
            script_lines.extend(
                [
                    "",
                    "# Pull Docker image on this node (one array task per node).",
                    # Same credential names as the stock srun fetch. Values arrive via
                    # --export=ALL; only the names are written into the script.
                    '_u="${MAD_DOCKERHUB_USER:-${MAD_DOCKER_USER:-}}"',
                    '_p="${MAD_DOCKERHUB_PASSWORD:-${MAD_DOCKER_TOKEN:-}}"',
                    'if [ -n "$_u" ] && [ -n "$_p" ]; then',
                    '    printf %s "$_p" | docker login -u "$_u" --password-stdin >/dev/null 2>&1 \\',
                    '        || echo "docker login FAILED on $(hostname); a private image will not pull" >&2',
                    "fi",
                    f"MAD_PULL_IMAGE={shlex.quote(docker_image)}",
                    "echo '=========================================='",
                    'echo "[$(hostname)] Pulling $MAD_PULL_IMAGE..."',
                    "echo '=========================================='",
                    'docker pull "$MAD_PULL_IMAGE"',
                    "PULL_EXIT=$?",
                    "if [ $PULL_EXIT -ne 0 ]; then",
                    '    echo "[$(hostname)] Docker pull failed for $MAD_PULL_IMAGE"',
                    "    exit $PULL_EXIT",
                    "fi",
                    "echo ''",
                ]
            )
        elif is_registry_image:
            # Authenticate before pulling. A private repository -- rocm/mad-private, say --
            # returns "not found" to an anonymous pull, so without this the parallel pull
            # below fails on every node for an image that is plainly there.
            #
            # madengine already knows these names: core/auth.py reads MAD_DOCKERHUB_USER
            # and MAD_DOCKERHUB_PASSWORD from the environment. MAD_DOCKER_USER /
            # MAD_DOCKER_TOKEN are accepted as well because that is what an sbatch
            # wrapper outside madengine binds, and a card should not need different credential
            # names depending on which path runs it.
            #
            # Only the NAMES are written here. The values arrive through --export=ALL from
            # the submitting shell, exactly as an sbatch wrapper outside madengine receives them, so this
            # script stays safe to archive as a build artifact.
            #
            # Absent credentials are not an error: a public image pulls fine without them,
            # and the pull itself reports the failure if the image really was private.
            script_lines.extend(
                [
                    "",
                    "# Image staging, in the shape plain sbatch of the card script already proves",
                    "# on this cluster: build the body in a",
                    "# SINGLE-QUOTED variable and hand it to bash -c by expansion. Nothing needs",
                    "# escaping, the $ signs expand on the compute node where the credentials",
                    "# actually live, and there are no apostrophes to close the string early.",
                    '# The previous form here nested escaped quotes inside bash -c "..." and had',
                    "# never once executed -- a run died at the login above it.",
                    "#",
                    "# --ntasks-per-node=1 is what the working path uses. Without it nothing",
                    "# guarantees one task per node, and a node that never ran this step has no",
                    "# image and no login.",
                    "MAD_FETCH='",
                    "set -e",
                    '_u="${MAD_DOCKERHUB_USER:-${MAD_DOCKER_USER:-}}"',
                    '_p="${MAD_DOCKERHUB_PASSWORD:-${MAD_DOCKER_TOKEN:-}}"',
                    'if [ -n "$_u" ] && [ -n "$_p" ]; then',
                    '  printf %s "$_p" | docker login -u "$_u" --password-stdin >/dev/null 2>&1 \\',
                    '    || echo "docker login FAILED on $(hostname); a private image will not pull" >&2',
                    "fi",
                    f"if docker image inspect {docker_image} >/dev/null 2>&1; then",
                    f'  echo "[$(hostname)] {docker_image} already present"',
                    "  exit 0",
                    "fi",
                    f'echo "[$(hostname)] pulling {docker_image}"',
                    f"docker pull {docker_image} \\",
                    f'  || {{ echo "docker pull {docker_image} FAILED on $(hostname)" >&2; exit 1; }}',
                    "'",
                    "# set +e around the call, because `PULL_EXIT=$?` is unreachable without",
                    "# it: the script runs under `set -e`, so a non-zero srun exits here and",
                    "# the diagnosis below never prints -- dead exactly when it is needed.",
                    "# A run stopped dead after the node IPs for this reason, with the real",
                    "# message going to stderr and the collected stdout showing nothing.",
                    "set +e",
                    'srun --ntasks="${SLURM_NNODES}" --ntasks-per-node=1 bash -c "$MAD_FETCH"',
                    "PULL_EXIT=$?",
                    "set -e",
                    "",
                    "if [ $PULL_EXIT -ne 0 ]; then",
                    "    echo 'Docker pull failed on one or more nodes'",
                    "    exit $PULL_EXIT",
                    "fi",
                    "",
                    "echo ''",
                    "echo 'Docker image pulled on all nodes'",
                    "echo ''",
                ]
            )

        # Create completion marker path for robust completion detection.
        # Namespace by SLURM_JOB_ID so concurrent / repeat runs of the same model
        # tag don't collide on each other's marker files. monitor() reconstructs
        # the same path using the deployment_id returned by sbatch.
        completion_marker_dir = self.output_dir.resolve()
        # On spur every array task pins SLURM_JOB_ID to the shared SLURM_ARRAY_JOB_ID,
        # so the job id alone is not unique per node - add the array rank.
        marker_rank_suffix = "_rank${SLURM_ARRAY_TASK_ID:-0}" if self.IS_SPUR else ""
        completion_marker_template = (
            completion_marker_dir
            / f"madengine_{self._safe_name(model_info)}_${{SLURM_JOB_ID:-local}}{marker_rank_suffix}.complete"
        )

        # Disable `set -e` around the model script bash invocation below so a
        # non-zero exit doesn't terminate the wrapper before SCRIPT_EXIT_CODE is
        # captured and the completion marker is written. monitor() relies on the
        # marker to distinguish 'failed' from 'still running'; without this,
        # a failed model run would look like a hang.
        script_lines.extend(
            [
                "",
                "# Change to script directory",
                f"cd {model_script_path.parent}",
            ]
        )

        # Drop a results file an earlier run left behind. This wrapper bypasses
        # ContainerRunner, so the cleanup in run_container/_run_self_managed
        # never reaches it: the model script appends when the file is already
        # there, and collect_results falls back to these copies when no
        # per-node CSV was collected. Best-effort -- `set -e` is still on here
        # and a file the caller cannot unlink must not abort the job.
        multiple_results = (model_info.get("multiple_results") or "").strip()
        if multiple_results and not is_cumulative_report(multiple_results):
            stale_paths = [shlex.quote(multiple_results)]
            manifest_copy = str(manifest_dir / multiple_results)
            if manifest_copy != multiple_results:
                stale_paths.append(shlex.quote(manifest_copy))
            script_lines.extend(
                [
                    "",
                    "# Drop a results file an earlier run left behind",
                    f"rm -f -- {' '.join(stale_paths)} 2>/dev/null || true",
                ]
            )

        script_lines.extend(
            [
                "",
                "# Run the model script directly on the host (with -e disabled so we",
                "# can capture the exit code and write the completion marker even on failure).",
                f"echo 'Executing: {_bash_invocation}'",
                "set +e",
                _bash_invocation,
                "SCRIPT_EXIT_CODE=$?",
                "set -e",
                "",
                "echo ''",
                "echo 'Script completed.'",
                "",
                "# Write completion marker for madengine to detect (job-id namespaced)",
                f'echo "exit_code=$SCRIPT_EXIT_CODE" > {completion_marker_template}',
                f'echo "timestamp=$(date -Iseconds)" >> {completion_marker_template}',
                f'echo "Completion marker written: {completion_marker_template}"',
            ]
        )
        if self.IS_SPUR:
            # Per-rank marker consumed by SpurDeployment.monitor() (spur `sacct -j`
            # is unreliable, so completion is detected from these files).
            script_lines.extend(
                [
                    'echo "$SCRIPT_EXIT_CODE" > "$_MAD_REND_DIR/done_rank${NODE_RANK}"',
                ]
            )
        script_lines.extend(
            [
                "",
                "exit $SCRIPT_EXIT_CODE",
            ]
        )

        # Store marker info for monitor() to reconstruct the path with deployment_id.
        self._completion_marker_dir = completion_marker_dir
        self._completion_marker_basename_template = (
            f"madengine_{self._safe_name(model_info)}_{{job_id}}.complete"
        )
        # Backward-compat: monitor() falls back to this single path when the
        # job-id-aware path is unavailable (e.g. inside_allocation flow).
        self._completion_marker = (
            completion_marker_dir
            / f"madengine_{self._safe_name(model_info)}_local.complete"
        )

        script_content = "\n".join(script_lines)

        # Save script
        self.script_path = (
            self.output_dir / f"madengine_{self._safe_name(model_info)}.sh"
        )
        self.script_path.write_text(script_content)
        self.script_path.chmod(0o755)

        self.console.print(
            f"[green]✓ Generated slurm_multi script: {self.script_path}[/green]"
        )
        self.console.print(f"  Model script: {model_script_path}")
        self.console.print(f"  Environment: {len(env_vars)} variables")

        return True

    def _prepare_template_context(self, model_info: Dict) -> Dict[str, Any]:
        """Prepare context for Jinja2 template rendering."""
        # Use hierarchical GPU resolution: runtime > deployment > model > default
        additional_context = self.config.additional_context.copy()
        additional_context["slurm"] = self.slurm_config
        resolved_gpus_per_node = resolve_runtime_gpus(model_info, additional_context)

        # Same resolver as the self-managed peek in prepare(), so the path taken
        # and the env block cannot disagree. Validation replaces the old silent
        # rewrite to "docker": an unknown name fails here instead of running as
        # a single process and still reporting success.
        launcher_type = validate_launcher(
            self._resolve_launcher(model_info),
            source="distributed.launcher",
        )
        if launcher_type is None:
            launcher_type = "torchrun"
        self.distributed_config["launcher"] = launcher_type

        nnodes = self.distributed_config.get("nnodes", self.nodes)
        nproc_per_node = self.distributed_config.get(
            "nproc_per_node", resolved_gpus_per_node
        )
        # ``port`` is the SLURM key. ``master_port`` is what Kubernetes and the
        # Hydra launcher groups write. Honor an explicit port, otherwise the
        # master_port alias, otherwise 29500.
        if self.distributed_config.get("port") is not None:
            master_port = self.distributed_config["port"]
        else:
            master_port = self.distributed_config.get("master_port", 29500)
            # Apply multi-node profiling logic if tools are configured
        tools = additional_context.get("tools", [])
        if nnodes > 1 and tools:
            # Configure multi-node profiling (handles rocprofv3 detection and tool upgrades)
            # Create a simple logger wrapper for configure_multi_node_profiling
            class ConsoleLogger:
                def __init__(self, console):
                    self.console = console

                def info(self, msg):
                    self.console.print(f"[cyan]{msg}[/cyan]")

                def warning(self, msg):
                    self.console.print(f"[yellow]{msg}[/yellow]")

                def debug(self, msg):
                    pass  # Skip debug messages in console

            profiling_config = configure_multi_node_profiling(
                nnodes=nnodes, tools_config=tools, logger=ConsoleLogger(self.console)
            )

            if profiling_config["enabled"]:
                tools = profiling_config["tools"]
            else:
                # rocprofv3 not available - skip profiling for multi-node
                tools = []

            # Update tools in additional_context
            additional_context["tools"] = tools

        # Generate launcher-specific command
        launcher_command = self._generate_launcher_command(
            launcher_type=launcher_type,
            nnodes=nnodes,
            nproc_per_node=nproc_per_node,
            master_port=master_port,
            model_name=model_info.get("name", "") or "",
        )

        return {
            # job.sh.j2 interpolates model_name into #SBATCH --output and --error,
            # so it has to be one path segment. Discovery namespaces a nested card
            # ("sglang/pyt_sglang_kimi-k3") and the raw name would point --output at
            # a directory nobody creates.
            "model_name": self._safe_name(model_info),
            "model_display_name": model_info["name"],
            "job_tag": self.job_tag,
            "in_place": self.runs_in_place,
            "manifest_file": os.path.abspath(self.config.manifest_file),
            "partition": self.partition,
            "nodes": self.nodes,
            "gpus_per_node": resolved_gpus_per_node,  # Use resolved GPU count
            "skip_gpus_directive": self.skip_gpus_directive,
            "time_limit": self.time_limit,
            "output_dir": str(self.output_dir),
            "master_port": master_port,
            "distributed_backend": self.distributed_config.get("backend", "nccl"),
            "network_interface": self.slurm_config.get("network_interface"),
            "exclusive": self.slurm_config.get("exclusive", True),
            "exclude": self.slurm_config.get("exclude"),
            "reservation": self.slurm_config.get("reservation"),
            "constraint": self.slurm_config.get("constraint"),
            "nodelist": self._normalize_nodelist(self.slurm_config.get("nodelist")),
            "qos": self.slurm_config.get("qos"),
            "account": self.slurm_config.get("account"),
            "modules": self.slurm_config.get("modules", []),
            "submission_bin_dir": self._submission_bin_dir(),
            "env_vars": self.config.additional_context.get("env_vars", {}),
            "shared_workspace": self.slurm_config.get("shared_workspace"),
            "shared_data": self.config.additional_context.get("shared_data"),
            "results_dir": self.slurm_config.get("results_dir"),
            # The sentinel, not config.timeout: the job script re-invokes
            # madengine, and that run applies model-card precedence itself.
            "timeout": self.config.cli_timeout,
            "live_output": self.config.additional_context.get("live_output", False),
            "tags": " ".join(model_info.get("tags", [])),
            "multiple_results": model_info.get("multiple_results"),
            "credential_file": (
                "credential.json" if Path("credential.json").exists() else None
            ),
            "data_file": "data.json" if Path("data.json").exists() else None,
            # Launcher configuration
            "launcher_type": launcher_type,
            "launcher_command": launcher_command,
            "nnodes": nnodes,
            "nproc_per_node": nproc_per_node,
            # Profiling tools (processed for multi-node compatibility)
            "tools": tools,
            # Scheduler flavor: "slurm" (default) or "spur" (job-array fan-out).
            # SpurDeployment overrides this and adds "rendezvous_dir".
            "scheduler": "slurm",
        }

    def _generate_launcher_command(
        self,
        launcher_type: str,
        nnodes: int,
        nproc_per_node: int,
        master_port: int,
        model_name: str = "",
    ) -> str:
        """
        Generate launcher-specific command based on launcher type.

        Follows k8s pattern: different launchers have different command generation.

        Args:
            launcher_type: Type of launcher (torchrun, vllm, sglang, deepspeed, etc.)
            nnodes: Number of nodes
            nproc_per_node: GPUs per node
            master_port: Master communication port

        Returns:
            Launcher-specific environment setup and command string
        """
        if launcher_type == "torchrun":
            return self._generate_torchrun_command(nnodes, nproc_per_node, master_port)
        elif launcher_type == "vllm":
            return self._generate_vllm_command(nnodes, nproc_per_node, master_port)
        elif launcher_type == "sglang":
            return self._generate_sglang_command(nnodes, nproc_per_node, master_port)
        elif launcher_type == "sglang-disagg":
            return self._generate_sglang_disagg_command(
                nnodes, nproc_per_node, master_port
            )
        elif launcher_type == "deepspeed":
            return self._generate_deepspeed_command(nnodes, nproc_per_node, master_port)
        elif launcher_type == "megatron-lm":
            return self._generate_megatron_command(nnodes, nproc_per_node, master_port)
        elif launcher_type == "torchtitan":
            return self._generate_torchtitan_command(
                nnodes, nproc_per_node, master_port
            )
        elif launcher_type == "primus":
            return self._generate_primus_command(
                nnodes, nproc_per_node, master_port, model_name=model_name
            )
        else:
            # For unknown launchers, provide basic environment variables
            # and let the model script handle launcher invocation
            self.console.print(
                f"[yellow]Warning: Unknown launcher type '{launcher_type}'. "
                f"Using basic environment setup.[/yellow]"
            )
            return self._generate_basic_env_command(nnodes, nproc_per_node, master_port)

    def _generate_torchrun_command(
        self, nnodes: int, nproc_per_node: int, master_port: int
    ) -> str:
        """
        Generate torchrun launcher command for SLURM.

        For single-node (nnodes=1): Uses standalone mode
        For multi-node (nnodes>1): Uses distributed mode with SLURM environment

        Args:
            nnodes: Number of nodes
            nproc_per_node: GPUs per node
            master_port: Master port

        Returns:
            MAD_MULTI_NODE_RUNNER environment variable setup
        """
        if nnodes == 1:
            return f'export MAD_MULTI_NODE_RUNNER="torchrun --standalone --nproc_per_node={nproc_per_node}"'
        else:
            # Multi-node: Build command with SLURM_PROCID for node_rank
            return f'''# Multi-node torchrun setup
export MAD_MULTI_NODE_RUNNER="torchrun --nnodes={nnodes} --nproc_per_node={nproc_per_node} --node_rank=${{NODE_RANK}} --master_addr=${{MASTER_ADDR}} --master_port={master_port}"'''

    def _generate_vllm_command(
        self, nnodes: int, nproc_per_node: int, master_port: int
    ) -> str:
        """
        Generate vLLM launcher environment variables.

        vLLM manages its own process spawning - no torchrun needed.
        Model script directly invokes vLLM with tensor/pipeline parallelism.

        Args:
            nnodes: Number of nodes
            nproc_per_node: GPUs per node
            master_port: Master port

        Returns:
            Environment variable setup for vLLM
        """
        if nnodes == 1:
            return f"""# vLLM single-node setup (Tensor Parallelism)
export VLLM_TENSOR_PARALLEL_SIZE={nproc_per_node}
export VLLM_PIPELINE_PARALLEL_SIZE=1
export VLLM_DISTRIBUTED_BACKEND="auto"
# vLLM handles its own process management - no MAD_MULTI_NODE_RUNNER needed"""
        else:
            # One vLLM serve per node (TP only on that node), no shared Ray = data parallelism
            return f"""# vLLM multi-node setup (data parallel: one serve per node, TP only)
export VLLM_TENSOR_PARALLEL_SIZE={nproc_per_node}
export VLLM_PIPELINE_PARALLEL_SIZE=1
export VLLM_DISTRIBUTED_BACKEND="none"
# vLLM handles its own process management - no MAD_MULTI_NODE_RUNNER needed"""

    def _generate_sglang_command(
        self, nnodes: int, nproc_per_node: int, master_port: int
    ) -> str:
        """
        Generate SGLang launcher environment variables.

        SGLang similar to vLLM - manages its own process spawning.

        Args:
            nnodes: Number of nodes
            nproc_per_node: GPUs per node
            master_port: Master port

        Returns:
            Environment variable setup for SGLang
        """
        if nnodes == 1:
            return f"""# SGLang single-node setup (Tensor Parallelism)
export SGLANG_TENSOR_PARALLEL_SIZE={nproc_per_node}
export SGLANG_PIPELINE_PARALLEL_SIZE=1
# SGLang handles its own process management - no MAD_MULTI_NODE_RUNNER needed"""
        else:
            # One SGLang serve per node (TP only on that node), no cross-node coordination = data parallel
            return f"""# SGLang multi-node setup (data parallel: one serve per node, TP only)
export SGLANG_TENSOR_PARALLEL_SIZE={nproc_per_node}
export SGLANG_PIPELINE_PARALLEL_SIZE=1
# SGLang handles its own process management - no MAD_MULTI_NODE_RUNNER needed"""

    def _sglang_node_ips_script(self, nnodes: int) -> str:
        """Bash that sets SLURM_NODE_IPS to the job's node IPs in rank order.

        Resolved from the launch nodelist; schedulers whose tasks do not see the
        whole allocation override this.
        """
        return f"""# Build node IP list from SLURM. Each node must resolve to a real (non-loopback)
# address: on Ubuntu /etc/hosts maps the local hostname to 127.0.1.1, so a plain
# `getent hosts "$node"` returns the loopback for whichever node runs this loop.
# Every node then publishes its own entry as 127.0.1.1, which poisons downstream
# rendezvous/barrier peer lists — an all-nodes barrier can never be satisfied.
# Skip 127.* and fall back to the primary non-loopback interface for the local node.
# Address this node advertises when its own hostname only maps to loopback.
# Prefer the configured cluster interface, else the source address the kernel
# would use for outbound traffic. Deliberately not `hostname -I`: it lists every
# interface in unspecified order and is not IPv4-only, so it can hand back a
# docker bridge or management address that peers cannot reach.
_MAD_LOCAL_IP=""
if [ -n "${{NCCL_SOCKET_IFNAME:-}}" ]; then
    _MAD_LOCAL_IP=$(ip -4 -o addr show dev "${{NCCL_SOCKET_IFNAME%%,*}}" 2>/dev/null \\
        | awk '{{print $4}}' | cut -d/ -f1 | grep -vE '^127\\.' | head -n1)
fi
if [ -z "$_MAD_LOCAL_IP" ]; then
    _MAD_LOCAL_IP=$(ip -4 route get 1.1.1.1 2>/dev/null \\
        | awk '{{for (i=1; i<=NF; i++) if ($i == "src") {{print $(i+1); exit}}}}')
fi

_MAD_NODELIST="${{{self._launch_nodelist_var}}}"
if command -v mad_expand_nodelist >/dev/null 2>&1; then
    _MAD_NODES=$(mad_expand_nodelist "$_MAD_NODELIST")
elif command -v scontrol >/dev/null 2>&1; then
    _MAD_NODES=$(scontrol show hostnames "$_MAD_NODELIST" 2>/dev/null || true)
else
    _MAD_NODES=$(echo "$_MAD_NODELIST" | tr ',' '\\n')
fi
SLURM_NODE_IPS=$(echo "$_MAD_NODES" | while read node; do
    [ -z "$node" ] && continue
    node_ip=$(getent ahostsv4 "$node" | awk '$1 !~ /^127\\./ {{print $1; exit}}')
    # Only the local node may fall back to its own address; doing this for a peer
    # would publish this node's IP in that peer's slot. The list holds NodeName
    # values, which may differ from the machine's hostname when the config sets
    # NodeHostname, so ask SLURM first and keep the hostnames for when it is unset.
    if [ -z "$node_ip" ] && {{ [ "$node" = "${{SLURMD_NODENAME:-}}" ] \\
        || [ "$node" = "$(hostname -s)" ] || [ "$node" = "$(hostname)" ]; }}; then
        node_ip="$_MAD_LOCAL_IP"
    fi
    if [ -z "$node_ip" ]; then
        echo "UNRESOLVED:$node"
    else
        echo "$node_ip"
    fi
done | tr '\\n' ',' | sed 's/,$//')

# A peer we cannot resolve must fail the job, not silently corrupt the peer list.
# Empty first: the list is built through a pipeline, so a failing `scontrol`
# yields "" rather than an UNRESOLVED marker, and an empty peer list would hang
# the barrier exactly like the loopback one did.
if [ -z "$SLURM_NODE_IPS" ]; then
    echo "ERROR: empty node list from '${{{self._launch_nodelist_var}}}'" >&2
    exit 1
fi
case "$SLURM_NODE_IPS" in
    *UNRESOLVED:*)
        echo "ERROR: no non-loopback address for node(s): $(echo "$SLURM_NODE_IPS" | tr ',' '\\n' | grep '^UNRESOLVED:' | cut -d: -f2 | tr '\\n' ' ')" >&2
        exit 1
        ;;
esac
"""

    def _generate_sglang_disagg_command(
        self, nnodes: int, nproc_per_node: int, master_port: int
    ) -> str:
        """
        Generate SGLang Disaggregated launcher environment for SLURM.

        SGLang Disaggregated Architecture:
        - Prefill nodes: xP
        - Decode nodes: yD
        - Proxy/router: a dedicated node (1 + xP + yD == nnodes) or co-located
          on the first prefill node (xP + yD == nnodes). The rank-to-role
          assignment is handled by the model run.sh, not by this launcher.

        Minimum cluster: 2 nodes (co-located proxy + 1 prefill + 1 decode)

        Args:
            nnodes: Total number of nodes (must be >= 2)
            nproc_per_node: GPUs per node (tensor parallel size)
            master_port: Master port for coordination

        Returns:
            Environment setup with node role assignment

        Raises:
            ValueError: If nnodes < 2 (minimum for disagg)
        """
        if nnodes < 2:
            raise ValueError(
                f"SGLang Disaggregated requires minimum 2 nodes "
                f"(co-located proxy + 1 prefill + 1 decode), got {nnodes}"
            )

        # Check if custom split is specified in additional_context
        sglang_disagg_config = self.config.additional_context.get(
            "distributed", {}
        ).get("sglang_disagg", {})
        prefill_nodes = sglang_disagg_config.get("prefill_nodes")
        decode_nodes = sglang_disagg_config.get("decode_nodes")

        if prefill_nodes is not None and decode_nodes is not None:
            # User specified custom split - validate
            if prefill_nodes < 1 or decode_nodes < 1:
                raise ValueError(
                    f"SGLang Disaggregated requires at least 1 prefill and 1 decode node, "
                    f"got prefill={prefill_nodes}, decode={decode_nodes}"
                )
            # Accept either a dedicated proxy node (1 + xP + yD == nnodes) or a
            # co-located proxy/router on the first prefill node (xP + yD == nnodes),
            # mirroring the vllm-disagg layout. The proxy is launched by the model
            # script (not by this launcher), so both topologies are valid here.
            if (
                prefill_nodes + decode_nodes != nnodes
                and prefill_nodes + decode_nodes + 1 != nnodes
            ):
                raise ValueError(
                    f"Custom split validation failed: prefill_nodes ({prefill_nodes}) + "
                    f"decode_nodes ({decode_nodes}) = {prefill_nodes + decode_nodes} must equal "
                    f"nnodes ({nnodes}) for a co-located proxy, or nnodes-1 ({nnodes - 1}) for a "
                    f"dedicated proxy node"
                )
            xP = prefill_nodes
            yD = decode_nodes
        elif nnodes == 2:
            # Co-located proxy on the first prefill node: 1 prefill + 1 decode.
            # The general default below assumes a dedicated proxy (nnodes-1 worker
            # nodes), which would yield yD=0 for nnodes==2 and an invalid topology.
            xP = 1
            yD = 1
        else:
            # Default split: dedicated proxy + golden-ratio prefill/decode split.
            # For N total nodes: 1 proxy + ~40% prefill + ~60% decode
            xP = max(1, (nnodes - 1) * 2 // 5)  # ~40% of worker nodes
            yD = nnodes - 1 - xP  # remaining nodes

        return f"""# SGLang Disaggregated multi-node setup
# ============================================
# Cluster Configuration:
#   Total Nodes: {nnodes}
#   Prefill: {xP} nodes
#   Decode: {yD} nodes
#   Proxy/router: dedicated node or co-located on the first prefill node
#                 (rank-to-role assignment handled by the model run.sh)
# ============================================

# Export cluster topology
export SGLANG_DISAGG_MODE="enabled"
export SGLANG_DISAGG_PREFILL_NODES={xP}
export SGLANG_DISAGG_DECODE_NODES={yD}
export SGLANG_DISAGG_TOTAL_NODES={nnodes}
export SGLANG_TP_SIZE={nproc_per_node}

# Master coordination
export MASTER_PORT={master_port}

{self._sglang_node_ips_script(nnodes)}
export SGLANG_NODE_IPS="$SLURM_NODE_IPS"
# Node rank: stock SLURM sets SLURM_PROCID per srun task. Spur leaves it empty
# and instead provides NODE_RANK / PMI_RANK / SLURM_NODEID. Fall back in order.
export SGLANG_NODE_RANK=${{SLURM_PROCID:-${{NODE_RANK:-${{PMI_RANK:-${{SLURM_NODEID:-0}}}}}}}}

echo "=========================================="
echo "SGLang Disaggregated Cluster Info"
echo "=========================================="
echo "Node Rank: $SGLANG_NODE_RANK"
echo "Node IPs: $SGLANG_NODE_IPS"
echo "Prefill Nodes: {xP}"
echo "Decode Nodes: {yD}"
echo "TP Size: {nproc_per_node}"
echo "=========================================="

# No MAD_MULTI_NODE_RUNNER - SGLang disagg handles process management
# Model script should detect SGLANG_DISAGG_MODE and launch appropriately"""

    def _generate_deepspeed_command(
        self, nnodes: int, nproc_per_node: int, master_port: int
    ) -> str:
        """
        Generate DeepSpeed launcher command.

        DeepSpeed has its own launcher similar to torchrun.

        Args:
            nnodes: Number of nodes
            nproc_per_node: GPUs per node
            master_port: Master port

        Returns:
            MAD_MULTI_NODE_RUNNER with deepspeed launcher
        """
        if nnodes == 1:
            return f'''# DeepSpeed single-node setup
export MAD_MULTI_NODE_RUNNER="deepspeed --num_gpus={nproc_per_node}"'''
        else:
            return f'''# DeepSpeed multi-node setup
# Generate hostfile dynamically from SLURM (scheduler-portable nodelist expansion).
if command -v mad_expand_nodelist >/dev/null 2>&1; then
    _MAD_DS_NODES=$(mad_expand_nodelist "${{{self._launch_nodelist_var}}}")
elif command -v scontrol >/dev/null 2>&1; then
    _MAD_DS_NODES=$(scontrol show hostnames "${{{self._launch_nodelist_var}}}" 2>/dev/null || true)
else
    _MAD_DS_NODES=$(echo "${{{self._launch_nodelist_var}}}" | tr ',' '\\n')
fi
cat > /tmp/deepspeed_hostfile_{self.job_tag}.txt << EOF
$(echo "$_MAD_DS_NODES" | awk -v slots={nproc_per_node} 'NF{{print $1" slots="slots}}')
EOF
export MAD_MULTI_NODE_RUNNER="deepspeed --hostfile=/tmp/deepspeed_hostfile_{self.job_tag}.txt --master_addr=${{MASTER_ADDR}} --master_port={master_port}"'''

    def _generate_megatron_command(
        self, nnodes: int, nproc_per_node: int, master_port: int
    ) -> str:
        """
        Generate Megatron-LM launcher command.

        Megatron-LM typically uses torchrun but with specific environment variables.

        Args:
            nnodes: Number of nodes
            nproc_per_node: GPUs per node
            master_port: Master port

        Returns:
            MAD_MULTI_NODE_RUNNER with megatron-specific setup
        """
        # Megatron uses torchrun with Megatron-Core standard environment variables
        if nnodes == 1:
            return f'''# Megatron-LM single-node setup
export TENSOR_MODEL_PARALLEL_SIZE={min(nproc_per_node, 8)}
export PIPELINE_MODEL_PARALLEL_SIZE=1
export CONTEXT_PARALLEL_SIZE=1
export MAD_MULTI_NODE_RUNNER="torchrun --standalone --nproc_per_node={nproc_per_node}"'''
        else:
            return f'''# Megatron-LM multi-node setup
export TENSOR_MODEL_PARALLEL_SIZE={nproc_per_node}
export PIPELINE_MODEL_PARALLEL_SIZE={nnodes}
export CONTEXT_PARALLEL_SIZE=1
export MAD_MULTI_NODE_RUNNER="torchrun --nnodes={nnodes} --nproc_per_node={nproc_per_node} --node_rank=${{NODE_RANK}} --master_addr=${{MASTER_ADDR}} --master_port={master_port}"'''

    def _generate_torchtitan_command(
        self, nnodes: int, nproc_per_node: int, master_port: int
    ) -> str:
        """
        Generate TorchTitan launcher command for SLURM.

        TorchTitan is a PyTorch native platform for LLM pre-training that uses
        torchrun as its underlying launcher but requires additional configuration
        for multi-dimensional parallelism (FSDP2, Tensor Parallel, Pipeline Parallel).

        Key TorchTitan features:
        - Uses TOML configuration files for training setup
        - Supports FSDP2, Tensor Parallel, Pipeline Parallel, Context Parallel
        - Built on top of torchrun for distributed coordination

        For single-node (nnodes=1): Uses standalone torchrun mode
        For multi-node (nnodes>1): Uses distributed torchrun with SLURM environment

        Args:
            nnodes: Number of nodes
            nproc_per_node: GPUs per node
            master_port: Master port

        Returns:
            MAD_MULTI_NODE_RUNNER with torchtitan-specific setup
        """
        if nnodes == 1:
            return f'''# TorchTitan single-node setup
# TorchTitan uses torchrun as underlying launcher
export TORCHTITAN_TENSOR_PARALLEL_SIZE={nproc_per_node}
export TORCHTITAN_PIPELINE_PARALLEL_SIZE=1
export MAD_MULTI_NODE_RUNNER="torchrun --standalone --nproc_per_node={nproc_per_node}"'''
        else:
            # Multi-node: Use torchrun with SLURM coordination
            # TorchTitan will detect multi-node and enable appropriate parallelism
            return f'''# TorchTitan multi-node setup
# Configure multi-dimensional parallelism for TorchTitan
export TORCHTITAN_TENSOR_PARALLEL_SIZE={nproc_per_node}
export TORCHTITAN_PIPELINE_PARALLEL_SIZE={nnodes}
export TORCHTITAN_FSDP_ENABLED=1
export TORCHTITAN_CONTEXT_PARALLEL_SIZE=1

# Use torchrun as launcher (TorchTitan built on top of it)
export MAD_MULTI_NODE_RUNNER="torchrun --nnodes={nnodes} --nproc_per_node={nproc_per_node} --node_rank=${{NODE_RANK}} --master_addr=${{MASTER_ADDR}} --master_port={master_port}"'''

    def _generate_primus_command(
        self,
        nnodes: int,
        nproc_per_node: int,
        master_port: int,
        model_name: str = "",
    ) -> str:
        """
        Generate Primus launcher environment for SLURM.

        Primus (Megatron-LM, TorchTitan, Jax/MaxText) runs via model script that calls
        run_pretrain.sh; NNODES, NODE_RANK, MASTER_ADDR, etc. are set by the job script.
        We only export PRIMUS_CONFIG_PATH and optional PRIMUS_CLI_EXTRA. No MAD_MULTI_NODE_RUNNER.
        """
        primus_cfg = merged_primus_config(
            (
                self.manifest
                if isinstance(getattr(self, "manifest", None), dict)
                else None
            ),
            self.config.additional_context,
        )
        config_path = primus_cfg.get("config_path", "exp_pretrain.yaml")
        cli_extra = primus_cfg.get("cli_extra", "")
        # Safe shell quoting for config_path and cli_extra
        config_path_quoted = config_path.replace('"', '\\"')
        lines = [
            f"# Primus launcher (model script runs run_pretrain.sh)",
            f'export PRIMUS_CONFIG_PATH="{config_path_quoted}"',
        ]
        if (cli_extra or "").strip():
            cli_extra_quoted = cli_extra.replace('"', '\\"')
            lines.append(f'export PRIMUS_CLI_EXTRA="{cli_extra_quoted}"')
        backend_override = (primus_cfg.get("backend") or "").strip()
        backend_effective = backend_override
        if not backend_effective and model_name:
            backend_effective = infer_primus_backend_from_model_name(model_name) or ""
        if backend_effective:
            backend_quoted = backend_effective.replace('"', '\\"')
            lines.append(f'export BACKEND="{backend_quoted}"')
        return "\n".join(lines)

    def _generate_basic_env_command(
        self, nnodes: int, nproc_per_node: int, master_port: int
    ) -> str:
        """
        Generate basic environment variables for unknown launchers.

        Provides standard distributed execution environment variables
        and lets the model script handle launcher invocation.

        Args:
            nnodes: Number of nodes
            nproc_per_node: GPUs per node
            master_port: Master port

        Returns:
            Basic environment variable setup
        """
        return f"""# Basic distributed environment (custom launcher)
export NNODES={nnodes}
export NPROC_PER_NODE={nproc_per_node}
export MASTER_PORT={master_port}
# Model script should handle launcher invocation"""

    def deploy(self) -> DeploymentResult:
        """Submit sbatch script to SLURM scheduler (locally)."""
        if not self.script_path or not self.script_path.exists():
            return DeploymentResult(
                status=DeploymentStatus.FAILED,
                deployment_id="",
                message="Script not generated. Run prepare() first.",
            )

        self._job_submitted_at = time.time()

        # Inside an existing salloc allocation, run the generated script directly
        # with bash instead of nesting another sbatch, which would queue for new
        # nodes and defeat the point of holding the allocation.
        #
        # Multi-node only, besides slurm_multi: the templated multi-node script
        # dispatches the workload with srun, so it lands on the allocated nodes,
        # while the single-node branch invokes madengine inline. Under sbatch that
        # is the compute node; under bash in an allocation it is wherever the
        # caller's shell is, typically a login node. Submitting a fresh sbatch is
        # the right answer there.
        if self.runs_in_place or (
            self.inside_allocation and getattr(self, "_is_slurm_multi", False)
        ):
            return self._run_inside_existing_allocation()

        # ==================== PREFLIGHT NODE SELECTION ====================
        # For single- and multi-node jobs, check for clean nodes and exclude bad ones.
        # Single-node: we still run the check so bad nodes (e.g. Docker broken) get excluded;
        # we never gate submission for nodes==1 so behavior stays backward compatible.
        # Health-check srun invocations create SLURM jobs; we cancel them after preflight.
        # Not applicable to spur: the check runs `srun -w <node>`, which spur
        # executes on the head node instead of the requested one, and it pins the
        # job to a multi-node `#SBATCH --nodelist`. Under the spur job array every
        # task requests `--nodes=1`, so a multi-node nodelist would make each task
        # demand every node (and, with --exclusive, deadlock the rendezvous).
        enable_preflight = (
            self.slurm_config.get("enable_node_check", True) and not self.IS_SPUR
        )
        auto_cleanup = self.slurm_config.get("auto_cleanup_nodes", False)
        allow_submit_without_clean = self.slurm_config.get(
            "allow_submit_without_clean_nodes", False
        )
        clean_nodes: List[str] = []
        health_check_job_name: Optional[str] = None
        if self.IS_SPUR and self.slurm_config.get("enable_node_check"):
            self.console.print(
                "[dim]Node health preflight is not supported on spur; skipping.[/dim]"
            )

        if (
            enable_preflight
            and self.nodes >= 1
            and not self.slurm_config.get("nodelist")
        ):
            try:
                # The probe srun has to WAIT for the scheduler, not just run. 30s is
                # fine on an idle cluster and far too short on a busy one: with a dozen
                # jobs queued, every node came back "Unreachable / Timeout" and the
                # check stood down having learned nothing -- the same blindness the
                # --exclusive leak caused, arrived at from a different direction.
                #
                # 120s by default, and configurable, because the right value is a
                # property of the cluster's queue and no single number fits both a
                # quiet cluster and a full one.
                pull_image, pull_size = self._largest_pull_image()
                selector = SlurmNodeSelector(
                    console=self.console,
                    auto_cleanup=auto_cleanup,
                    verbose=self.slurm_config.get("verbose_node_check", False),
                    reservation=self.reservation,
                    timeout=int(self.slurm_config.get("node_check_timeout", 120)),
                    image=pull_image,
                    image_size_bytes=pull_size,
                )
                clean_nodes, updated_exclude = selector.select_nodes(
                    partition=self.partition,
                    nodes_needed=self.nodes,
                    exclude=self.slurm_config.get("exclude"),
                    constraint=self.slurm_config.get("constraint"),
                )
                health_check_job_name = getattr(
                    selector, "_health_check_job_name", None
                )

                # Update exclude list if we found dirty/unreachable/unknown nodes
                if updated_exclude and updated_exclude != self.slurm_config.get(
                    "exclude", ""
                ):
                    self.console.print(
                        f"[dim]Updated exclude list for sbatch: {updated_exclude}[/dim]\n"
                    )
                    self.slurm_config["exclude"] = updated_exclude
                    self.prepare()

                # An inconclusive check gates nothing. When every node it examined came
                # back unreachable -- 46 of 46 on OCI amd-rccl, each one "srun failed" --
                # the clean count is zero because the probe could not see anything, not
                # because the cluster is full. Treat that exactly like enable_node_check
                # being off: no exclusion, no gate, no nodelist pin, and let SLURM
                # schedule.
                # `is True`, not a truthiness check: a test double that fabricates
                # attributes must not stand the gate down. Only an explicit True
                # from SlurmNodeSelector means the probe learned nothing.
                inconclusive = (
                    getattr(selector, "health_check_inconclusive", False) is True
                )

                # Gate: do not submit if not enough clean nodes (multi-node only; single-node always allowed)
                if (
                    self.nodes > 1
                    and not allow_submit_without_clean
                    and not inconclusive
                    and len(clean_nodes) < self.nodes
                ):
                    SlurmNodeSelector.cancel_health_check_jobs(
                        health_check_job_name, self.console
                    )
                    return DeploymentResult(
                        status=DeploymentStatus.FAILED,
                        deployment_id="",
                        message=(
                            f"Not enough clean nodes: need {self.nodes}, found {len(clean_nodes)}. "
                            "Set slurm.allow_submit_without_clean_nodes=true to submit anyway."
                        ),
                    )

                # When we have enough clean nodes, pin the job to them via nodelist
                if not inconclusive and len(clean_nodes) >= self.nodes:
                    nodelist_str = ",".join(clean_nodes[: self.nodes])
                    self.slurm_config["nodelist"] = nodelist_str
                    self.console.print(f"[dim]Using nodelist: {nodelist_str}[/dim]\n")
                    self.prepare()
            except Exception as e:
                self.console.print(f"[yellow]⚠ Node health check failed: {e}[/yellow]")
                self.console.print("[dim]Continuing with job submission[/dim]\n")
            finally:
                # Always cancel health-check jobs so they do not stay in the queue
                SlurmNodeSelector.cancel_health_check_jobs(
                    health_check_job_name, self.console
                )
        # ==================== END PREFLIGHT ====================

        try:
            # Submit job to SLURM (runs locally on login node).
            # Spur compatibility: spur's control plane is Raft-based and can
            # transiently reject submissions with "not the Raft leader" / "no
            # leader elected yet" during leader election. Retry a few times.
            _SUBMIT_RETRIES = 6
            _SUBMIT_RETRY_DELAY = 5  # seconds
            _TRANSIENT_MARKERS = (
                "not the raft leader",
                "no leader elected",
                "service is currently unavailable",
                "leader elected yet",
            )
            result = None
            for _attempt in range(1, _SUBMIT_RETRIES + 1):
                result = subprocess.run(
                    ["sbatch", str(self.script_path)],
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                if result.returncode == 0:
                    break
                _err = (result.stderr or "").lower()
                _is_transient = any(m in _err for m in _TRANSIENT_MARKERS)
                if _is_transient and _attempt < _SUBMIT_RETRIES:
                    self.console.print(
                        f"[dim yellow]sbatch transient scheduler error "
                        f"(attempt {_attempt}/{_SUBMIT_RETRIES}), retrying in "
                        f"{_SUBMIT_RETRY_DELAY}s...[/dim yellow]"
                    )
                    time.sleep(_SUBMIT_RETRY_DELAY)
                    continue
                break

            if result.returncode == 0:
                # Parse job ID: "Submitted batch job 12345"
                job_id = result.stdout.strip().split()[-1]

                self.console.print(f"[green]✓ Submitted SLURM job: {job_id}[/green]")
                self.console.print(f"  Nodes: {self.nodes} x {self.gpus_per_node} GPUs")
                self.console.print(f"  Partition: {self.partition}")

                return DeploymentResult(
                    status=DeploymentStatus.SUCCESS,
                    deployment_id=job_id,
                    message=f"SLURM job {job_id} submitted successfully",
                    logs_path=str(self.output_dir),
                )
            else:
                return DeploymentResult(
                    status=DeploymentStatus.FAILED,
                    deployment_id="",
                    message=f"sbatch failed: {result.stderr}",
                )

        except subprocess.TimeoutExpired:
            return DeploymentResult(
                status=DeploymentStatus.FAILED,
                deployment_id="",
                message="sbatch submission timed out",
            )
        except Exception as e:
            return DeploymentResult(
                status=DeploymentStatus.FAILED,
                deployment_id="",
                message=f"Deployment error: {str(e)}",
            )

    def _run_inside_existing_allocation(self) -> DeploymentResult:
        """
        Run script directly inside existing salloc allocation using bash.

        The script will use the nodes already allocated to the current job.
        SLURM environment variables (SLURM_NODELIST, etc.) are inherited.
        """
        # slurm_multi runs the model's own script, which builds its paths from the
        # raw SLURM_JOB_ID, so only the templated flow carries the per-run tag.
        run_id = (
            self.existing_job_id
            if getattr(self, "_is_slurm_multi", False)
            else self.run_id
        )

        # Validate node count before running
        is_valid, error_msg = self._validate_allocation_nodes()
        if not is_valid:
            return DeploymentResult(
                status=DeploymentStatus.FAILED,
                deployment_id=run_id,
                message=error_msg,
            )

        self.console.print(
            f"\n[bold cyan]Running inside existing SLURM allocation[/bold cyan]"
        )
        self.console.print(f"  Job ID: {self.existing_job_id}")
        if run_id != self.existing_job_id:
            self.console.print(f"  Run ID: {run_id}")
        self.console.print(
            f"  Using {self.nodes} of {self.allocation_nodes} allocated nodes"
        )
        self.console.print(f"  GPUs per node: {self.gpus_per_node}")
        self.console.print(f"  Script: {self.script_path}")
        self.console.print(f"\n[dim]Executing: bash {self.script_path}[/dim]\n")

        try:
            # Run script directly with bash (synchronous, blocks until done)
            # Don't capture output - let it stream directly to console.
            # Own process group, so a timeout or Ctrl-C can stop the srun step
            # under bash too: killing bash alone leaves the step's tasks
            # running in the caller's allocation, and cleanup() must not
            # cancel the allocation itself.
            timeout = self._in_place_timeout()
            proc = subprocess.Popen(
                ["bash", str(self.script_path)], start_new_session=True
            )
            # os._exit on SIGINT never raises into the wait() handler below.
            cancel_hook = lifecycle.register_cancel_hook(
                lambda: self._signal_process_group(proc)
            )
            try:
                try:
                    proc.wait(timeout=subprocess_timeout(timeout))
                except BaseException:
                    self._stop_process_group(proc)
                    raise
                result = subprocess.CompletedProcess(proc.args, proc.returncode)

                if result.returncode == 0:
                    self.console.print(
                        f"\n[green]✓ Script completed successfully in allocation {self.existing_job_id}[/green]"
                    )
                    return DeploymentResult(
                        status=DeploymentStatus.SUCCESS,
                        deployment_id=run_id,
                        message=f"Completed inside existing allocation {self.existing_job_id}",
                        logs_path=str(self.output_dir),
                        skip_monitoring=True,  # Already ran synchronously, no need to poll
                    )
                self.console.print(
                    f"\n[red]✗ Script failed with exit code {result.returncode}[/red]"
                )
                return DeploymentResult(
                    status=DeploymentStatus.FAILED,
                    deployment_id=run_id,
                    message=f"Script failed with exit code {result.returncode}",
                    logs_path=str(self.output_dir),
                    skip_monitoring=True,  # Already ran synchronously
                )
            finally:
                lifecycle.unregister_cancel_hook(cancel_hook)

        except subprocess.TimeoutExpired:
            self.console.print(f"\n[red]✗ Script timed out after {timeout}s[/red]")
            return DeploymentResult(
                status=DeploymentStatus.FAILED,
                deployment_id=run_id,
                message=f"Script timed out after {timeout}s",
            )
        except Exception as e:
            self.console.print(f"\n[red]✗ Execution error: {e}[/red]")
            return DeploymentResult(
                status=DeploymentStatus.FAILED,
                deployment_id=run_id,
                message=f"Execution error: {str(e)}",
            )

    def _in_place_timeout(self) -> int:
        """Timeout for the in-place wait, resolved as the job's madengine does.

        config.timeout was resolved without the model card, so it would cut a
        run the card allows longer -- or unbounded -- off at the default, which
        the same script under sbatch is not.
        """
        models = (self.manifest or {}).get("built_models") or {}
        model_info = next(iter(models.values()), {})
        return resolve_run_timeout(model_info, self.config.cli_timeout)

    @staticmethod
    def _signal_process_group(proc: subprocess.Popen) -> None:
        """Stop an in-place step immediately.

        The signal handler cannot wait out ``_stop_process_group``'s grace
        period. SIGTERM lets srun relay the cancel; SIGKILL follows at once
        for tasks that ignore it.
        """
        for sig in (signal.SIGTERM, signal.SIGKILL):
            try:
                os.killpg(proc.pid, sig)
            except (ProcessLookupError, OSError):
                return

    @staticmethod
    def _stop_process_group(proc: subprocess.Popen, grace: float = 30.0) -> None:
        """Stop *proc* and everything in its process group.

        srun relays SIGTERM to the step's tasks; SIGKILL follows for whatever
        outlives *grace* seconds.
        """
        for sig, wait in ((signal.SIGTERM, grace), (signal.SIGKILL, 5.0)):
            try:
                os.killpg(proc.pid, sig)
            except ProcessLookupError:
                return
            deadline = time.monotonic() + wait
            while time.monotonic() < deadline:
                proc.poll()  # reap bash, or its zombie keeps the group alive
                try:
                    os.killpg(proc.pid, 0)
                except ProcessLookupError:
                    return
                time.sleep(0.2)

    def monitor(self, deployment_id: str) -> DeploymentResult:
        """Check SLURM job status (locally)."""
        try:
            # Query job status using squeue (runs locally)
            result = subprocess.run(
                ["squeue", "-j", deployment_id, "-h", "-o", "%T"],
                capture_output=True,
                text=True,
                timeout=10,
            )

            if result.returncode != 0 or not result.stdout.strip():
                # Job not found in queue - likely completed or failed
                return self._check_job_completion(deployment_id)

            status = result.stdout.strip().upper()

            # Check if live output is enabled
            live_output = self.config.additional_context.get("live_output", False)

            # Stream work node output if live_output is enabled and job is running
            if status == "RUNNING" and live_output:
                self._stream_job_output(deployment_id)

            if status in ["RUNNING", "PENDING", "CONFIGURING", "COMPLETING"]:
                # COMPLETING is a transient state before COMPLETED - treat as running
                return DeploymentResult(
                    status=DeploymentStatus.RUNNING,
                    deployment_id=deployment_id,
                    message=f"Job {deployment_id} is {status.lower()}",
                )
            elif status in ["COMPLETED"]:
                # Show final output only if live_output is enabled
                if live_output:
                    self._stream_job_output(deployment_id, final=True)
                else:
                    self._show_log_summary(deployment_id, success=True)
                return DeploymentResult(
                    status=DeploymentStatus.SUCCESS,
                    deployment_id=deployment_id,
                    message=f"Job {deployment_id} completed successfully",
                )
            else:  # FAILED, CANCELLED, TIMEOUT, NODE_FAIL, etc.
                # Show output on failure or show summary
                if live_output:
                    self._stream_job_output(deployment_id, final=True)
                else:
                    self._show_log_summary(deployment_id, success=False)
                return DeploymentResult(
                    status=DeploymentStatus.FAILED,
                    deployment_id=deployment_id,
                    message=f"Job {deployment_id} {status.lower()}",
                )

        except Exception as e:
            self.console.print(
                f"[red]Monitor exception for job {deployment_id}: {e}[/red]"
            )
            import traceback

            self.console.print(f"[dim red]{traceback.format_exc()}[/dim red]")
            return DeploymentResult(
                status=DeploymentStatus.FAILED,
                deployment_id=deployment_id,
                message=f"Monitor error: {str(e)}",
            )

    def _stream_job_output(self, job_id: str, final: bool = False):
        """Stream output from SLURM job output file."""
        # Track last position read from output file
        if not hasattr(self, "_output_positions"):
            self._output_positions = {}

        # Stream BOTH streams. Only *.out was read here, so a job whose diagnosis
        # went to stderr showed nothing at all: a run stopped after the node IPs
        # with an empty-looking log, while the message naming the failure sat in the
        # .err file nobody opened. Errors are the reason anyone reads this.
        #
        # Positions are keyed per FILE rather than per job, since two files are now
        # tracked for the same job id.
        output_dir = str(self.output_dir)

        try:
            import glob

            streams = [
                (
                    sorted(glob.glob(f"{output_dir}/madengine-*_{job_id}_*.out")),
                    "│",
                    "dim cyan",
                ),
                (
                    sorted(glob.glob(f"{output_dir}/madengine-*_{job_id}_*.err")),
                    "┇",
                    "yellow",
                ),
            ]
            if not any(files for files, _, _ in streams):
                return  # Neither file created yet

            for files, marker, style in streams:
                for output_file in files:
                    try:
                        with open(output_file, "r") as f:
                            last_pos = self._output_positions.get(output_file, 0)
                            f.seek(last_pos)
                            new_content = f.read()
                            if new_content:
                                for line in new_content.splitlines():
                                    if line.strip():
                                        self.console.print(
                                            f"[{style}]{marker}[/{style}] {line}"
                                        )
                            self._output_positions[output_file] = f.tell()
                    except FileNotFoundError:
                        pass  # File not ready yet

        except Exception as e:
            # Silently ignore streaming errors to not disrupt monitoring
            if final:
                self.console.print(
                    f"[dim yellow]Note: Could not stream output: {e}[/dim yellow]"
                )

    def _show_log_summary(self, job_id: str, success: bool = True):
        """Show a summary with pointers to log files instead of streaming verbose output."""
        output_dir = str(self.output_dir)

        try:
            import glob

            # Find output and error files for this job
            output_files = glob.glob(f"{output_dir}/madengine-*_{job_id}_*.out")
            error_files = glob.glob(f"{output_dir}/madengine-*_{job_id}_*.err")

            if output_files or error_files:
                status_symbol = "✓" if success else "✗"
                status_color = "green" if success else "red"

                self.console.print(
                    f"[{status_color}]{status_symbol}[/{status_color}] SLURM job {job_id} logs saved to:"
                )

                for out_file in output_files:
                    self.console.print(f"  [cyan]→[/cyan] Output: {out_file}")

                for err_file in error_files:
                    # Check if error file has content
                    if os.path.exists(err_file) and os.path.getsize(err_file) > 0:
                        self.console.print(f"  [yellow]→[/yellow] Errors: {err_file}")

                if not success and error_files:
                    # Show last few lines of error file for failed jobs
                    for err_file in error_files:
                        if os.path.exists(err_file) and os.path.getsize(err_file) > 0:
                            self.console.print(
                                f"\n[yellow]Last 10 lines of error log:[/yellow]"
                            )
                            try:
                                with open(err_file, "r") as f:
                                    lines = f.readlines()
                                    for line in lines[-10:]:
                                        if line.strip():
                                            self.console.print(f"  {line.rstrip()}")
                            except Exception:
                                pass
                            break  # Only show first error file
            else:
                self.console.print(
                    f"[dim yellow]Note: Log files for job {job_id} not found in {output_dir}[/dim yellow]"
                )

        except Exception as e:
            self.console.print(
                f"[dim yellow]Note: Could not locate log files: {e}[/dim yellow]"
            )

    def _check_job_completion(self, job_id: str) -> DeploymentResult:
        """Check completed job status using sacct (locally).

        sacct can transiently return non-zero immediately after a job leaves
        the queue because SLURM's accounting database may not yet be updated.
        Retry up to _SACCT_RETRIES times with _SACCT_RETRY_DELAY seconds
        between attempts before declaring the status UNKNOWN. An empty answer
        is retried too: the job's row can lag the queue, and "" is not a state.

        Spur (a SLURM-compatible scheduler) rejects -X as an unknown argument.
        It records no step rows, so without -X its one row is the job's; on a
        scheduler that does list steps, the job's own row comes first.
        """
        _SACCT_RETRIES = 3
        _SACCT_RETRY_DELAY = 5  # seconds

        try:
            result = None
            sacct_cmd = ["sacct", "-j", job_id, "-n", "-X", "-o", "State"]
            for attempt in range(1, _SACCT_RETRIES + 1):
                result = subprocess.run(
                    sacct_cmd,
                    capture_output=True,
                    text=True,
                    timeout=10,
                )
                if (
                    result.returncode != 0
                    and "-X" in sacct_cmd
                    and "-X" in (result.stderr or "")
                    and "argument" in (result.stderr or "").lower()
                ):
                    sacct_cmd = [a for a in sacct_cmd if a != "-X"]
                    self.console.print(
                        "[dim]sacct does not accept -X here; reading the job's "
                        "own row without it[/dim]"
                    )
                    continue
                if result.returncode == 0 and result.stdout.strip():
                    break
                if attempt < _SACCT_RETRIES:
                    self.console.print(
                        f"[dim yellow]sacct returned non-zero for job {job_id} "
                        f"(attempt {attempt}/{_SACCT_RETRIES}), retrying in "
                        f"{_SACCT_RETRY_DELAY}s...[/dim yellow]"
                    )
                    time.sleep(_SACCT_RETRY_DELAY)

            if result.returncode == 0 and result.stdout.strip():
                status = result.stdout.strip().splitlines()[0].strip().upper()
                self.console.print(
                    f"[dim]SLURM job {job_id} final status: {status}[/dim]"
                )

                # Check if live output is enabled
                live_output = self.config.additional_context.get("live_output", False)

                if "COMPLETED" in status:
                    # Show final output or summary based on live_output flag
                    if live_output:
                        self._stream_job_output(job_id, final=True)
                    else:
                        self._show_log_summary(job_id, success=True)
                    return DeploymentResult(
                        status=DeploymentStatus.SUCCESS,
                        deployment_id=job_id,
                        message=f"Job {job_id} completed successfully",
                    )
                else:
                    # Show output on failure or summary
                    if live_output:
                        self._stream_job_output(job_id, final=True)
                    else:
                        self._show_log_summary(job_id, success=False)
                    return DeploymentResult(
                        status=DeploymentStatus.FAILED,
                        deployment_id=job_id,
                        message=f"Job {job_id} failed: {status}",
                    )

            # sacct returned non-zero, or no row for the job — status unknown,
            # do not assume success
            why = (
                f"sacct exited with code {result.returncode}"
                if result.returncode != 0
                else "sacct has no record of the job"
            )
            self.console.print(
                f"[yellow]Warning: {why} for job {job_id}. "
                f"Status cannot be verified.[/yellow]"
            )
            return DeploymentResult(
                status=DeploymentStatus.UNKNOWN,
                deployment_id=job_id,
                message=f"Job {job_id} status unknown: {why}",
            )

        except Exception as e:
            self.console.print(
                f"[yellow]Warning: Exception checking job {job_id} status: {e}. "
                f"Status cannot be verified.[/yellow]"
            )
            return DeploymentResult(
                status=DeploymentStatus.UNKNOWN,
                deployment_id=job_id,
                message=f"Job {job_id} status unknown: {e}",
            )

    def _build_perf_entry_from_aggregated(
        self,
        aggregated_record: Dict[str, Any],
        model_info: Dict[str, Any],
        build_info: Dict[str, Any],
        deployment_id: str,
    ) -> Dict[str, Any]:
        """
        Build a full run-details dict (same shape as container_runner create_run_details_dict)
        from an aggregated multi-node record or single-node parsed record, for use with
        update_perf_csv and update_perf_super_*.
        """
        from madengine.reporting.update_perf_csv import flatten_tags
        from madengine.utils.config_parser import ConfigParser

        launcher_type = self.distributed_config.get("launcher", "torchrun")
        launcher = launcher_for_reporting(launcher_type, "slurm")

        run_details = {
            "model": model_info.get("name", aggregated_record.get("model", "")),
            "n_gpus": str(
                aggregated_record.get("n_gpus", self.nodes * self.gpus_per_node)
            ),
            "nnodes": str(aggregated_record.get("nnodes", self.nodes)),
            "gpus_per_node": str(
                aggregated_record.get("gpus_per_node", self.gpus_per_node)
            ),
            "training_precision": model_info.get("training_precision", ""),
            "pipeline": get_pipeline(),
            "args": model_info.get("args", ""),
            "tags": model_info.get("tags", ""),
            "docker_file": build_info.get("dockerfile", ""),
            "base_docker": build_info.get("base_docker", ""),
            "docker_sha": build_info.get("docker_sha", ""),
            "docker_image": build_info.get("docker_image", ""),
            "git_commit": "",
            "machine_name": deployment_id,
            "deployment_type": self.DEPLOYMENT_TYPE,
            "launcher": launcher,
            "gpu_architecture": aggregated_record.get("gpu_architecture", ""),
            "performance": str(aggregated_record.get("performance", "")),
            "metric": aggregated_record.get("metric", ""),
            "relative_change": "",
            "status": aggregated_record.get("status", "SUCCESS"),
            "build_duration": build_info.get("build_duration", ""),
            "test_duration": aggregated_record.get("test_duration", ""),
            "dataname": aggregated_record.get("data_name", ""),
            "data_provider_type": aggregated_record.get("data_provider", ""),
            "data_size": "",
            "data_download_duration": "",
            "build_number": get_build_number(),
            "additional_docker_run_options": model_info.get(
                "additional_docker_run_options", ""
            ),
        }
        flatten_tags(run_details)

        # Configs for perf_super (optional)
        try:
            scripts_path = model_info.get("scripts", "")
            scripts_base_dir = scripts_base_dir_from(scripts_path)
            config_parser = ConfigParser(scripts_base_dir=scripts_base_dir)
            run_details["configs"] = config_parser.parse_and_load(
                model_info.get("args", ""), scripts_path
            )
        except Exception:
            run_details["configs"] = None

        return run_details

    def _build_common_info_dict(
        self,
        model_info: Dict[str, Any],
        build_info: Dict[str, Any],
        deployment_id: str,
        gpu_architecture: str = "",
    ) -> Dict[str, Any]:
        """Build common_info dict for update_perf_csv/update_perf_super (multiple_results path)."""
        from madengine.reporting.update_perf_csv import flatten_tags

        launcher_type = self.distributed_config.get("launcher", "torchrun")
        launcher = launcher_for_reporting(launcher_type, "slurm")
        total_gpus = self.nodes * self.gpus_per_node
        result = {
            "n_gpus": str(total_gpus),
            "nnodes": str(self.nodes),
            "gpus_per_node": str(self.gpus_per_node),
            "training_precision": model_info.get("training_precision", ""),
            "pipeline": get_pipeline(),
            "args": model_info.get("args", ""),
            "tags": model_info.get("tags", ""),
            "docker_file": build_info.get("dockerfile", ""),
            "base_docker": build_info.get("base_docker", ""),
            "docker_sha": build_info.get("docker_sha", ""),
            "docker_image": build_info.get("docker_image", ""),
            "git_commit": "",
            "machine_name": deployment_id,
            "deployment_type": self.DEPLOYMENT_TYPE,
            "launcher": launcher,
            "gpu_architecture": gpu_architecture,
            "relative_change": "",
            "build_duration": build_info.get("build_duration", ""),
            "test_duration": "",
            "dataname": model_info.get("data", ""),
            "data_provider_type": "",
            "data_size": "",
            "data_download_duration": "",
            "build_number": get_build_number(),
            "additional_docker_run_options": model_info.get(
                "additional_docker_run_options", ""
            ),
        }
        flatten_tags(result)
        return result

    def _select_best_multiple_results_csv(
        self, candidates: List[Path]
    ) -> Optional[Path]:
        """Pick the CSV with the most non-empty performance entries.

        In multi-node SLURM runs every node copies its local multi-results CSV
        into job_dir/node_<rank>/. Only some nodes observe the final throughput
        and populate the performance column; others have the file but with empty
        values (e.g. master perf empty while a worker has the real numbers).
        Ranking candidates by the count of non-empty performance rows lets
        downstream aggregation use the richest data instead of depending on
        node-0 winning the race or being non-empty. Header/row keys are stripped
        so a leading space in the CSV header (some Primus configs) still matches.
        Ties break on total row count; candidates[0] is the ultimate fallback.
        """
        if not candidates:
            return None
        if len(candidates) == 1:
            return candidates[0]
        import csv as _csv

        best_candidate: Optional[Path] = None
        best_score = -1
        best_rows = -1
        for candidate in candidates:
            non_empty_perf = 0
            total_rows = 0
            has_perf_column = False
            try:
                with open(candidate, "r", encoding="utf-8", errors="ignore") as f:
                    reader = _csv.DictReader(f)
                    fieldnames = reader.fieldnames or []
                    stripped_fields = [fn.strip() for fn in fieldnames]
                    has_perf_column = "performance" in stripped_fields
                    for row in reader:
                        total_rows += 1
                        if has_perf_column:
                            normalized_row = {
                                (k.strip() if isinstance(k, str) else k): v
                                for k, v in row.items()
                            }
                            value = (normalized_row.get("performance") or "").strip()
                            if value:
                                non_empty_perf += 1
            except Exception:
                continue
            score = non_empty_perf if has_perf_column else 0
            if score > best_score or (score == best_score and total_rows > best_rows):
                best_score = score
                best_rows = total_rows
                best_candidate = candidate
        if best_candidate is None:
            return candidates[0]
        if best_score > 0:
            self.console.print(
                f"[dim]  Selected multiple_results CSV with {best_score} non-empty performance rows: {best_candidate}[/dim]"
            )
        return best_candidate

    # Written by the task script's EXIT trap straight to the node's .err log on
    # the shared filesystem. The node_<rank>/stderr.err copy is taken before the
    # script exits, so it never holds this line.
    _NODE_EXIT_RE = re.compile(
        r"Node (\d+) \(([^)]*)\): task script exiting with code (\d+)"
    )
    # torchrun's elastic agent raises this once a local worker has failed for
    # good, after any restarts. The node can still exit 0: a model script that
    # ignores torchrun's status leaves this line as the only record, and a
    # performance metric outranks the in-job error-pattern match.
    _LAUNCHER_FAILED_MARKER = (
        "torch.distributed.elastic.multiprocessing.errors.ChildFailedError"
    )
    # ContainerRunner.run_container prints this to stdout before redirecting
    # the workload's output into that file.
    _RUN_LOG_RE = re.compile(r"^Run log will be written to: (\S+)\s*$", re.MULTILINE)

    @classmethod
    def _node_exit_record(cls, err_text: str, rank: int) -> tuple:
        """(host, exit code) from the last EXIT-trap line for *rank*, else ("", None)."""
        record = ("", None)
        for match in cls._NODE_EXIT_RE.finditer(err_text):
            if int(match.group(1)) == rank:
                record = (match.group(2), int(match.group(3)))
        return record

    def _node_outcomes(self, deployment_id: str, job_dir: Path) -> List[Dict[str, Any]]:
        """Check every node of a multi-node run, not only the one that reports metrics.

        A node fails when its log is missing or empty, when no exit code was
        recorded for it, when it exited non-zero, or when torchrun on it
        reported a failed worker.
        """
        outcomes = []
        for rank in range(self.nodes):
            stem = f"madengine-*_{deployment_id}_node_{rank}"
            logs = sorted(self.output_dir.glob(f"{stem}.out")) + [
                job_dir / f"node_{rank}" / "stdout.out"
            ]
            log = next((p for p in logs if p.is_file() and p.stat().st_size), None)
            err_text = "".join(
                p.read_text(encoding="utf-8", errors="ignore")
                for p in sorted(self.output_dir.glob(f"{stem}.err"))
            )
            host, exit_code = self._node_exit_record(err_text, rank)

            reasons = []
            if exit_code is None:
                reasons.append("no exit code recorded")
            elif exit_code != 0:
                reasons.append(f"exit code {exit_code}")
            log_text = log.read_text(encoding="utf-8", errors="ignore") if log else ""
            if log is None:
                reasons.append("log missing")
            # Without --live-output the workload writes only to its run log,
            # which the task script copies into node_<rank>/ when it exits 0.
            # Scan only the run logs this invocation named: the workspace is an
            # rsync of the project root, so node_<rank>/ can also hold *.log
            # files left by earlier runs.
            run_logs = [
                job_dir / f"node_{rank}" / Path(name).name
                for name in self._RUN_LOG_RE.findall(log_text)
            ]
            if any(
                self._LAUNCHER_FAILED_MARKER in text
                for text in [log_text, err_text]
                + [
                    p.read_text(encoding="utf-8", errors="ignore")
                    for p in run_logs
                    if p.is_file()
                ]
            ):
                reasons.append("torchrun reported a failed worker (ChildFailedError)")
            outcomes.append(
                {
                    "node": rank,
                    "host": host,
                    "exit_code": exit_code,
                    "log": str(log) if log else None,
                    "ok": not reasons,
                    "reasons": reasons,
                }
            )

        self.console.print(f"[bold]Per-node outcome (job {deployment_id}):[/bold]")
        for o in outcomes:
            exit_text = "?" if o["exit_code"] is None else o["exit_code"]
            verdict = (
                "[green]OK[/green]"
                if o["ok"]
                else f"[red]FAILED: {'; '.join(o['reasons'])}[/red]"
            )
            self.console.print(
                f"  node {o['node']}  {o['host'] or '?'}  exit {exit_text}  {verdict}"
            )
        return outcomes

    @staticmethod
    def _fail_runs_on_bad_nodes(
        results: Dict[str, Any], outcomes: List[Dict[str, Any]], model: str
    ) -> None:
        """Move every run to failed_runs, naming the bad nodes, if any node failed."""
        bad = [o for o in outcomes if not o["ok"]]
        if not bad:
            return
        error = "; ".join(f"node {o['node']}: {', '.join(o['reasons'])}" for o in bad)
        for run in results["successful_runs"]:
            results["failed_runs"].append(dict(run, status="FAILURE"))
        results["successful_runs"] = []
        if not results["failed_runs"]:
            results["failed_runs"].append({"model": model, "status": "FAILURE"})
        for run in results["failed_runs"]:
            run.setdefault("error", error)

    def collect_results(self, deployment_id: str) -> Dict[str, Any]:
        """Collect performance results from SLURM output files.

        Option (1): slurm_results holds only collected inputs; login node builds one run
        record and runs the same reporting pipeline as local (perf_entry -> update_perf_csv
        / update_perf_super_*) so project root has a single cumulative perf for both local
        and distributed runs.
        """
        from madengine.reporting.update_perf_csv import update_perf_csv
        from madengine.reporting.update_perf_super import (
            update_perf_super_csv,
            update_perf_super_json,
        )

        session_start_row = self.config.additional_context.get("session_start_row")
        results = {
            "job_id": deployment_id,
            "nodes": self.nodes,
            "gpus_per_node": self.gpus_per_node,
            "perf_files": [],
            "logs": [],
            "successful_runs": [],
            "failed_runs": [],
            "session_start_row": session_start_row,
        }

        model_keys = list(self.manifest.get("built_models") or {})
        model_key = model_keys[0] if model_keys else None
        # Use logical model name for job_dir so it matches the task script (which uses model_info["name"]).
        # built_models is keyed by image name; value has "name" = logical model name.
        built_models_dict = self.manifest.get("built_models") or {}
        model_info_for_path = built_models_dict.get(model_key, {}) if model_key else {}
        model_name_for_path = model_info_for_path.get("name", model_key or "unknown")
        model_name = (
            model_key or "unknown"
        )  # image key for build_info / model_info_for_entry lookups

        # slurm_multi early dispatch: model script emits its own perf.csv directly,
        # so collect via _collect_slurm_multi_results instead of the template-based path.
        if model_key:
            _mi = built_models_dict.get(model_key, {}) or {}
            if is_self_managed_launcher(self._resolve_launcher(_mi)):
                return self._collect_slurm_multi_results(
                    deployment_id, results, session_start_row, model_info=_mi
                )

        build_info = {}
        built_images = self.manifest.get("built_images") or {}
        if built_images:
            # First image or one keyed by model key (image name)
            if model_name in built_images:
                build_info = built_images[model_name]
            else:
                build_info = next(iter(built_images.values()), {})

        job_dir = self.output_dir / model_name_for_path / deployment_id
        job_dir.mkdir(parents=True, exist_ok=True)

        # A submit-only run (monitor off) collects right after sbatch, before
        # any node has a log or an exit record. In-place runs have finished.
        node_outcomes: List[Dict[str, Any]] = []
        if self.nodes > 1 and (self.config.monitor or self.runs_in_place):
            node_outcomes = self._node_outcomes(deployment_id, job_dir)
            results["node_outcomes"] = node_outcomes
            # Later result paths overwrite this with a fuller summary; the
            # multiple_results path and a run with no parsed metric never do.
            (job_dir / "results_summary.json").write_text(
                json.dumps(
                    {
                        "job_id": deployment_id,
                        "model": model_name,
                        "nodes": self.nodes,
                        "node_outcomes": node_outcomes,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
        nodes_ok = all(o["ok"] for o in node_outcomes)

        # Gather log content per node: from job_dir/node_N/ (new) or flat output_dir .out files
        per_node_log_contents: List[tuple] = []
        flat_out_files = sorted(
            self.output_dir.glob(f"madengine-*_{deployment_id}_*.out")
        )
        # Multi-node: only use explicit node logs (_node_N.out) to avoid also picking up
        # SBATCH %t output (madengine-*_<jobid>_0.out, _1.out), which would duplicate metrics.
        if self.nodes > 1:
            flat_out_files = [f for f in flat_out_files if "_node_" in f.name]
        results["logs"] = [str(f) for f in flat_out_files]

        for i, out_path in enumerate(flat_out_files):
            content = out_path.read_text(encoding="utf-8", errors="ignore")
            per_node_log_contents.append((i, content))

        # If we have node subdirs (multi-node job script wrote them), prefer stdout.out there
        for node_dir in sorted(job_dir.glob("node_*")):
            stdout_path = node_dir / "stdout.out"
            if stdout_path.exists():
                try:
                    idx = int(node_dir.name.replace("node_", ""))
                    if idx >= self.nodes:
                        continue  # ignore stale node_N dirs from previous runs
                    content = stdout_path.read_text(encoding="utf-8", errors="ignore")
                    # Replace or append for this index
                    per_node_log_contents = [
                        (n, c) for n, c in per_node_log_contents if n != idx
                    ]
                    per_node_log_contents.append((idx, content))
                    per_node_log_contents.sort(key=lambda x: x[0])
                except (ValueError, OSError):
                    pass

        # Multi-node: keep only log entries for actual node indices [0, nodes-1]
        if self.nodes > 1:
            per_node_log_contents = [
                (n, c) for n, c in per_node_log_contents if n < self.nodes
            ]

        # Copy flat logs into job_dir/node_<task>/ for consistency if not already there.
        # Only create dirs for indices in [0, nodes-1] so we never create extra node_2, etc.
        for idx, content in per_node_log_contents:
            if idx >= self.nodes:
                continue
            node_subdir = job_dir / f"node_{idx}"
            node_subdir.mkdir(parents=True, exist_ok=True)
            if not (node_subdir / "stdout.out").exists():
                (node_subdir / "stdout.out").write_text(content)

        # Parse performance from each node's log
        all_parsed: List[Dict[str, Any]] = []
        for idx, content in sorted(per_node_log_contents, key=lambda x: x[0]):
            perf_data = self._parse_performance_from_log(content, model_name)
            if perf_data:
                all_parsed.append(perf_data)

        # Deduplicate by node_id so each node is only counted once (avoids double-counting
        # when multiple log sources exist for the same node, e.g. SBATCH vs node_*.out).
        per_node_metrics: List[Dict[str, Any]] = []
        if self.nodes > 1 and all_parsed:
            seen_node_ids: set = set()
            for m in all_parsed:
                nid = m.get("node_id")
                if nid is not None and nid in seen_node_ids:
                    continue
                if nid is not None:
                    seen_node_ids.add(nid)
                per_node_metrics.append(m)
                self.console.print(
                    f"[dim]  Parsed node: {m.get('performance')} "
                    f"{m.get('metric', '')} (node_id={m.get('node_id')})[/dim]"
                )
        else:
            per_node_metrics = all_parsed
            for m in per_node_metrics:
                self.console.print(
                    f"[dim]  Parsed node: {m.get('performance')} "
                    f"{m.get('metric', '')} (node_id={m.get('node_id')})[/dim]"
                )

        run_details_dict: Optional[Dict[str, Any]] = None
        model_info_for_entry = (
            (self.manifest.get("built_models") or {}).get(model_key, {})
            if model_key
            else {}
        )

        # Multiple results path: resolve CSV from job_dir/node_*, then cwd/run_directory
        mult_res = model_info_for_entry.get("multiple_results")
        if mult_res:
            resolved_csv: Optional[Path] = None
            # Multi-node: gather all node CSVs and pick the one with the most
            # non-empty performance rows (master CSV may be empty while a worker
            # holds the real numbers) instead of taking the first node that has
            # the file.
            candidates: List[Path] = []
            if (job_dir / mult_res).is_file():
                candidates.append(job_dir / mult_res)
            for i in range(self.nodes):
                per_node_candidate = job_dir / f"node_{i}" / mult_res
                if per_node_candidate.is_file():
                    candidates.append(per_node_candidate)
            if candidates:
                resolved_csv = self._select_best_multiple_results_csv(candidates)
            if not resolved_csv and Path(mult_res).is_file():
                resolved_csv = Path(mult_res)
            if not resolved_csv and Path("run_directory", mult_res).is_file():
                resolved_csv = Path("run_directory", mult_res)
            if resolved_csv:
                self._ensure_perf_csv_exists()
                gpu_arch = ""
                if per_node_metrics:
                    gpu_arch = per_node_metrics[0].get("gpu_architecture", "") or ""
                common_info = self._build_common_info_dict(
                    model_info_for_entry, build_info, deployment_id, gpu_arch
                )
                common_info_path = Path("common_info.json")
                with open(common_info_path, "w", encoding="utf-8") as f:
                    json.dump(common_info, f, indent=2)
                update_perf_csv(
                    perf_csv="perf.csv",
                    multiple_results=str(resolved_csv),
                    common_info=str(common_info_path),
                    model_name=model_info_for_entry.get("name", model_name),
                )
                scripts_path = model_info_for_entry.get("scripts", "")
                scripts_base_dir = scripts_base_dir_from(scripts_path)
                num_entries = update_perf_super_json(
                    perf_super_json="perf_super.json",
                    multiple_results=str(resolved_csv),
                    common_info=str(common_info_path),
                    model_name=model_info_for_entry.get("name", model_name),
                    scripts_base_dir=scripts_base_dir,
                )
                update_perf_super_csv(
                    perf_super_json="perf_super.json",
                    perf_super_csv="perf_super.csv",
                    num_entries=num_entries,
                )
                results["perf_files"] = [str(Path("perf.csv").resolve())]
                import csv as _csv

                try:
                    with open(
                        resolved_csv, "r", encoding="utf-8", errors="ignore"
                    ) as f:
                        reader = _csv.DictReader(f)
                        for row in reader:
                            row = {k.strip(): v for k, v in row.items() if k}
                            if row.get("performance") and row.get("metric"):
                                results["successful_runs"].append(
                                    {
                                        "model": model_info_for_entry.get("name", "")
                                        + "_"
                                        + row.get("model", ""),
                                        "status": "SUCCESS",
                                        "performance": str(row.get("performance", "")),
                                        "metric": row.get("metric", ""),
                                        "duration": row.get("test_duration", ""),
                                        "gpu_arch": gpu_arch,
                                        "deployment": "slurm",
                                        "machine": deployment_id,
                                    }
                                )
                except Exception:
                    pass
                self.console.print(
                    f"[green]✓ Updated perf.csv, perf_super.* from multiple_results (Docker-compatible)[/green]"
                )
                self._fail_runs_on_bad_nodes(
                    results,
                    node_outcomes,
                    model_info_for_entry.get("name", model_name),
                )
                return results
            # multiple_results set but CSV not found: fall through to single-result path (may write FAILURE)

        if self.nodes > 1 and per_node_metrics:
            launcher_type = self.distributed_config.get("launcher", "torchrun")
            aggregated = self._aggregate_node_metrics(
                per_node_metrics, self.nodes, launcher_type
            )
            if aggregated and model_info_for_entry:
                run_details_dict = self._build_perf_entry_from_aggregated(
                    aggregated, model_info_for_entry, build_info, deployment_id
                )
                self.console.print(
                    f"[green]✓ Aggregated from {len(per_node_metrics)} nodes "
                    f"({aggregated.get('aggregation_method', '')}): "
                    f"{aggregated.get('performance')} {aggregated.get('metric', '')}[/green]"
                )
        elif self.nodes == 1 and per_node_metrics and model_info_for_entry:
            single = per_node_metrics[0]
            single_record = {
                "model": single.get("model", model_name),
                "n_gpus": self.gpus_per_node,
                "nnodes": 1,
                "gpus_per_node": self.gpus_per_node,
                "performance": single.get("performance"),
                "metric": single.get("metric", ""),
                "status": "SUCCESS",
                "test_duration": single.get("test_duration", ""),
                "gpu_architecture": single.get("gpu_architecture", ""),
                "data_name": single.get("data_name", ""),
                "data_provider": single.get("data_provider", ""),
            }
            run_details_dict = self._build_perf_entry_from_aggregated(
                single_record, model_info_for_entry, build_info, deployment_id
            )
        elif self.nodes == 1:
            # Single-node but no parsed metric (log parse failed or run failed before metrics).
            # In-job run skips perf write (skip_perf_collection); write a FAILURE row so run appears in perf.
            if model_info_for_entry:
                single_record = {
                    "model": model_info_for_entry.get("name", model_name),
                    "n_gpus": self.gpus_per_node,
                    "nnodes": 1,
                    "gpus_per_node": self.gpus_per_node,
                    "performance": "",
                    "metric": "",
                    "status": "FAILURE",
                    "test_duration": "",
                    "gpu_architecture": "",
                    "data_name": "",
                    "data_provider": "",
                }
                run_details_dict = self._build_perf_entry_from_aggregated(
                    single_record, model_info_for_entry, build_info, deployment_id
                )
            else:
                workspace_perf = Path("perf.csv")
                if workspace_perf.exists():
                    results["perf_files"] = [str(workspace_perf)]
                self.console.print(
                    f"[green]✓ Collected results: {len(results['perf_files'])} perf files, "
                    f"{len(results['logs'])} log files[/green]"
                )
                self._collect_results_parse_perf_csv(results, session_start_row)
                return results
        else:
            # Multi-node but no metrics parsed - optional failure record
            if per_node_metrics and model_info_for_entry:
                launcher_type = self.distributed_config.get("launcher", "torchrun")
                aggregated = self._aggregate_node_metrics(
                    per_node_metrics, self.nodes, launcher_type
                )
                if aggregated:
                    aggregated["status"] = "FAILURE"
                    run_details_dict = self._build_perf_entry_from_aggregated(
                        aggregated, model_info_for_entry, build_info, deployment_id
                    )

        if run_details_dict is not None:
            if not nodes_ok:
                run_details_dict["status"] = "FAILURE"
            perf_entry_path = Path("perf_entry.json")
            with open(perf_entry_path, "w") as f:
                json.dump(run_details_dict, f, indent=2)
            perf_csv_path = "perf.csv"
            self._ensure_perf_csv_exists()
            if run_details_dict.get("status") == "SUCCESS":
                update_perf_csv(
                    perf_csv=perf_csv_path, single_result=str(perf_entry_path)
                )
            else:
                update_perf_csv(
                    perf_csv=perf_csv_path, exception_result=str(perf_entry_path)
                )
            try:
                scripts_path = model_info_for_entry.get("scripts", "")
                scripts_base_dir = scripts_base_dir_from(scripts_path)
                if run_details_dict.get("status") == "SUCCESS":
                    num_entries = update_perf_super_json(
                        single_result=str(perf_entry_path),
                        perf_super_json="perf_super.json",
                        scripts_base_dir=scripts_base_dir,
                    )
                else:
                    num_entries = update_perf_super_json(
                        exception_result=str(perf_entry_path),
                        perf_super_json="perf_super.json",
                        scripts_base_dir=scripts_base_dir,
                    )
                update_perf_super_csv(
                    perf_super_json="perf_super.json",
                    perf_super_csv="perf_super.csv",
                    num_entries=num_entries,
                )
            except Exception as e:
                self.console.print(
                    f"[yellow]⚠ Could not update perf_super: {e}[/yellow]"
                )
            results["perf_files"] = [str(Path(perf_csv_path).resolve())]
            run_data = {
                "model": run_details_dict.get("model", ""),
                "status": run_details_dict.get("status", ""),
                "performance": str(run_details_dict.get("performance", "")),
                "metric": run_details_dict.get("metric", ""),
                "duration": run_details_dict.get("test_duration", ""),
                "gpu_arch": run_details_dict.get("gpu_architecture", ""),
                "deployment": run_details_dict.get("deployment_type", ""),
                "machine": run_details_dict.get("machine_name", ""),
            }
            if run_details_dict.get("status") == "SUCCESS":
                results["successful_runs"].append(run_data)
            else:
                results["failed_runs"].append(run_data)
            summary = {
                "job_id": deployment_id,
                "model": model_name,
                "nodes": self.nodes,
                "per_node_metrics": per_node_metrics,
                "node_outcomes": node_outcomes,
                "final_metric": run_details_dict.get("metric", ""),
                "final_performance": str(run_details_dict.get("performance", "")),
                "perf_entry_path": str(perf_entry_path),
            }
            (job_dir / "results_summary.json").write_text(
                json.dumps(summary, indent=2), encoding="utf-8"
            )

        if not results["perf_files"]:
            workspace_perf = Path("perf.csv")
            if workspace_perf.exists():
                results["perf_files"] = [str(workspace_perf)]
        # When we already appended the current run from run_details_dict, skip re-parsing
        # the whole perf.csv so Execution Results shows only the current run.
        if run_details_dict is None:
            self._collect_results_parse_perf_csv(results, session_start_row)
        self._fail_runs_on_bad_nodes(
            results, node_outcomes, model_info_for_entry.get("name", model_name)
        )
        self.console.print(
            f"[green]✓ Collected results: {len(results['perf_files'])} perf files, "
            f"{len(results['logs'])} log files[/green]"
        )
        return results

    def _slurm_multi_declared_result_csv(
        self, model_info: Optional[Dict[str, Any]], deployment_id: str
    ) -> Optional[Path]:
        """Resolve a slurm_multi model's declared ``multiple_results`` CSV.

        On the templated path ``multiple_results`` names a narrow per-run CSV that is
        merged with common_info by update_perf_csv. A self-managed script has no
        common_info to merge against, so it writes the full perf schema itself and the
        file is read directly — but the model card should still be able to *name* it
        rather than every workload having to land on one of the hardcoded paths below.

        Note the difference is deliberate: routing an already-full-schema CSV through
        handle_multiple_results() would recompute ``status`` from ``performance`` and
        turn a legitimate zero-score FAILURE row into a SUCCESS.
        """
        declared = (model_info or {}).get("multiple_results")
        if not declared:
            return None

        search_dirs: List[Path] = []
        # Where the launcher runs: the wrapper cd's to the model script's directory,
        # so a script writing to $(pwd) lands here.
        scripts_rel = (model_info or {}).get("scripts", "")
        if scripts_rel and self.config.manifest_file:
            script_path = (
                Path(self.config.manifest_file).parent.absolute() / scripts_rel
            )
            search_dirs.append(script_path.parent)
        search_dirs.extend(
            [
                self.output_dir / deployment_id,
                self.output_dir,
                Path.cwd(),
            ]
        )

        for directory in search_dirs:
            candidate = directory / declared
            try:
                if candidate.is_file() and candidate.stat().st_size > 0:
                    # Script directories (and cwd, for a declared "perf.csv") are
                    # preserved between runs, so a CSV from an earlier job would
                    # otherwise be reported as this job's result when it fails
                    # before writing. Not deleted up front: the declared file may
                    # be the cumulative cwd perf.csv.
                    if (
                        self._job_submitted_at is not None
                        and candidate.stat().st_mtime
                        < self._job_submitted_at - self._DECLARED_CSV_MTIME_SLACK_S
                    ):
                        self.console.print(
                            f"[yellow]  Ignoring stale declared multiple_results CSV "
                            f"(older than this job): {candidate}[/yellow]"
                        )
                        continue
                    self.console.print(
                        f"[dim]  Using declared multiple_results CSV: {candidate}[/dim]"
                    )
                    return candidate
            except OSError:
                continue
        self.console.print(
            f"[dim]  Declared multiple_results '{declared}' not found in "
            f"{', '.join(str(d) for d in search_dirs)}; falling back to conventional paths.[/dim]"
        )
        return None

    def _collect_slurm_multi_results(
        self,
        deployment_id: str,
        results: Dict[str, Any],
        session_start_row: Optional[int],
        model_info: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Collect results for slurm_multi launchers.

        slurm_multi model scripts generate their own perf.csv via their
        benchmark scripts (e.g. generate_perf_csv.py). We collect SLURM
        logs for diagnostics and read the model-generated perf.csv for metrics.
        """
        # Collect SLURM output logs for diagnostics
        flat_out_files = sorted(
            self.output_dir.glob(f"madengine-*_{deployment_id}_*.out")
        )
        results["logs"] = [str(f) for f in flat_out_files]

        # A model card that names its own results CSV wins over the conventional
        # locations below, so a workload is not forced to write to a path madengine
        # happens to know about.
        perf_csv_path = self._slurm_multi_declared_result_csv(model_info, deployment_id)

        # Look for model-generated perf.csv. Inner scripts in MAD-private write
        # to one of these locations depending on the workload:
        #   * SGLang / vLLM disagg: /shared_inference/<user>/<jobid>/perf.csv
        #   * Large EP / KV cache:  <workspace>/slurm_output/perf_csv/*<jobid>*.csv
        # Plus the legacy <cwd>/perf.csv path some flows still use.
        # Priority: declared multiple_results > results_dir config > shared_inference
        # NFS > slurm_output/perf_csv > <cwd>/perf.csv (with NFS-propagation retry).
        if not perf_csv_path and self.slurm_config.get("results_dir"):
            results_dir = Path(self.slurm_config["results_dir"])
            candidates = list(results_dir.glob("perf*.csv"))
            if candidates:
                perf_csv_path = candidates[0]

        if not perf_csv_path:
            user = os.environ.get("USER", "")
            shared_candidates = []
            if user:
                shared_candidates.extend(
                    [
                        Path(f"/shared_inference/{user}/{deployment_id}/perf.csv"),
                        Path(
                            f"/shared_inference/{user}/model_blog_logs/{deployment_id}/perf.csv"
                        ),
                    ]
                )
            workspace_perf_dir = Path("slurm_output/perf_csv")
            workspace_candidates = list(
                workspace_perf_dir.glob(f"*{deployment_id}*.csv")
            )
            workspace_perf = Path("perf.csv")

            # Retry briefly for NFS propagation after SLURM job completion
            import time

            for _attempt in range(6):
                for cand in shared_candidates:
                    if cand.exists() and cand.stat().st_size > 0:
                        perf_csv_path = cand
                        break
                if perf_csv_path:
                    break
                if workspace_candidates:
                    perf_csv_path = workspace_candidates[0]
                    break
                if workspace_perf.exists() and workspace_perf.stat().st_size > 0:
                    perf_csv_path = workspace_perf
                    break
                time.sleep(5)
                # Re-glob in case the file appeared during the wait.
                workspace_candidates = list(
                    workspace_perf_dir.glob(f"*{deployment_id}*.csv")
                )

        if perf_csv_path:
            results["perf_files"] = [str(perf_csv_path)]
            self._collect_results_parse_perf_csv(results, session_start_row)
            # Aggregate per-job perf rows into cwd perf.csv so the dashboard
            # reporter (display_performance_table, report to-html, etc.)
            # finds them under the conventional path. Local + classic-SLURM
            # flows already leave a cumulative perf.csv in cwd via
            # update_perf_csv(); slurm_multi flows did not, so this mirrors
            # that convention without modifying the original per-job file.
            import shutil

            cwd_perf = Path("perf.csv")
            try:
                # The source can legitimately resolve to the cwd perf.csv itself —
                # via the <cwd>/perf.csv fallback below, or a model card declaring
                # multiple_results: "perf.csv". Appending a file to itself would
                # duplicate every row, so there is nothing to aggregate.
                if cwd_perf.exists() and perf_csv_path.resolve() == cwd_perf.resolve():
                    self.console.print(
                        "[dim]Per-job perf is already the cwd perf.csv; nothing to aggregate[/dim]"
                    )
                else:
                    if cwd_perf.exists():
                        with open(perf_csv_path, "r") as src, open(
                            cwd_perf, "a"
                        ) as dst:
                            next(
                                src, None
                            )  # skip per-job header so cwd CSV stays single-headed
                            for line in src:
                                dst.write(line)
                    else:
                        shutil.copy(str(perf_csv_path), str(cwd_perf))
                    self.console.print(
                        f"[green]✓ Aggregated per-job perf into {cwd_perf}[/green]"
                    )
            except Exception as e:
                self.console.print(
                    f"[yellow]⚠ Could not aggregate per-job perf into cwd perf.csv: {e}[/yellow]"
                )
        else:
            self.console.print(
                "[yellow]No perf.csv found from slurm_multi model script[/yellow]"
            )

        self.console.print(
            f"[green]Collected slurm_multi results: {len(results['perf_files'])} perf files, "
            f"{len(results['logs'])} log files, "
            f"{len(results['successful_runs'])} successful, "
            f"{len(results['failed_runs'])} failed[/green]"
        )
        return results

    def _collect_results_parse_perf_csv(
        self, results: Dict[str, Any], session_start_row: Optional[int]
    ) -> None:
        """Parse perf.csv to populate results['successful_runs'] and results['failed_runs']."""
        if not results.get("perf_files"):
            return
        import csv

        perf_file = Path(results["perf_files"][0])
        try:
            with open(perf_file, "r") as f:
                reader = csv.DictReader(f)
                reader.fieldnames = [f.strip() for f in (reader.fieldnames or [])]
                rows = [{k.strip(): v for k, v in row.items() if k} for row in reader]
            # session_start_row counts rows already in the cwd perf.csv. A
            # per-job or multiple_results CSV is a different file and starts at
            # record 0; applying the cwd offset to it drops the job's own rows.
            offset = session_start_row
            try:
                same_file = perf_file.resolve() == Path("perf.csv").resolve()
            except OSError:
                same_file = False
            if not same_file:
                offset = 0
            if offset is not None and offset < len(rows):
                rows = rows[offset:]
            elif offset is not None and offset >= len(rows):
                rows = []
            for row in rows:
                run_data = {
                    "model": row.get("model", ""),
                    "status": row.get("status", ""),
                    "performance": row.get("performance", ""),
                    "metric": row.get("metric", ""),
                    "duration": row.get("test_duration", ""),
                    "gpu_arch": row.get("gpu_architecture", ""),
                    "deployment": row.get("deployment_type", ""),
                    "machine": row.get("machine_name", ""),
                }
                if row.get("status") == "SUCCESS":
                    results["successful_runs"].append(run_data)
                else:
                    results["failed_runs"].append(run_data)
        except Exception as e:
            self.console.print(f"[yellow]⚠ Could not parse perf.csv: {e}[/yellow]")

    def _largest_pull_image(self):
        """(name, size in bytes) of the largest image this deployment's nodes will pull.

        The name is the one a node pulls (the registry reference when the image was
        pushed); the size is what madengine build measured. (None, None) when the
        manifest does not record a size, in which case the disk check is skipped.
        """
        best_name, best_size = None, None
        for key, info in (self.manifest.get("built_images") or {}).items():
            size = info.get("image_size_bytes")
            if (
                isinstance(size, int)
                and size > 0
                and (best_size is None or size > best_size)
            ):
                best_name = (
                    info.get("registry_image") or info.get("docker_image") or key
                )
                best_size = size
        return best_name, best_size

    def cleanup(self, deployment_id: str) -> bool:
        """Cancel SLURM job if still running (locally)."""
        # An in-place run has no job of its own: its id is the caller's
        # allocation or a tag derived from it, and cancelling the allocation
        # would end every later run that shares it.
        if self.inside_allocation and deployment_id in (
            self.existing_job_id,
            self.run_id,
        ):
            self.console.print(
                f"[yellow]Not cancelling allocation {self.existing_job_id}: "
                "it belongs to the caller[/yellow]"
            )
            return True
        try:
            subprocess.run(["scancel", deployment_id], capture_output=True, timeout=10)
            self.console.print(f"[yellow]Cancelled SLURM job: {deployment_id}[/yellow]")
            return True

        except Exception as e:
            self.console.print(f"[yellow]⚠ Cleanup warning: {e}[/yellow]")
            return False
