#!/usr/bin/env python3
"""
Run command for madengine CLI

Copyright (c) Advanced Micro Devices, Inc. All rights reserved.
"""

import json
import os
from typing import List, Optional

import typer
from rich.markup import escape
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn

try:
    from typing import Annotated  # Python 3.9+
except ImportError:
    from typing_extensions import Annotated  # Python 3.8

from madengine.core.errors import BuildError, ConfigurationError, ExecutionError
from madengine.core.timeout import DEFAULT_RUN_TIMEOUT
from madengine.orchestration.run_orchestrator import RunOrchestrator
from madengine.utils.gpu_memory_gate import DEFAULT_THRESHOLD_MB

from ..constants import (
    DEFAULT_DATA_CONFIG,
    DEFAULT_MANIFEST_FILE,
    DEFAULT_PERF_OUTPUT,
    DEFAULT_TIMEOUT,
    DEFAULT_TOOLS_CONFIG,
    ExitCode,
)
from ..utils import (
    console,
    create_args_namespace,
    display_performance_table,
    display_results_table,
    save_summary_with_feedback,
    setup_logging,
    split_comma_separated_tags,
)
from ..validators import (
    additional_context_needs_cli_validation,
    finalize_additional_context_dict,
    merge_additional_context_from_sources,
)


def _report_dry_run(summary: dict) -> None:
    """Print what a dry-run planned and where it was recorded."""
    planned = summary.get("planned_runs", [])
    manifest_path = summary.get("manifest_file", "")
    for item in planned:
        console.print(f"[bold cyan]{escape(item['model'])}[/bold cyan]")
        console.print(
            escape(item["docker_run_cmd"] or "(no container command)"),
            highlight=False,
            soft_wrap=True,
        )
    console.print(
        f"🧪 [bold green]Dry run: planned {len(planned)} run(s), nothing was "
        f"started. Commands are in {escape(manifest_path)}[/bold green]"
    )


def run(
    tags: Annotated[
        List[str],
        typer.Option("--tags", "-t", help="Model tags to run (can specify multiple)"),
    ] = [],
    manifest_file: Annotated[
        str, typer.Option("--manifest-file", "-m", help="Build manifest file path")
    ] = "",
    registry: Annotated[
        Optional[str], typer.Option("--registry", "-r", help="Docker registry URL")
    ] = None,
    timeout: Annotated[
        int,
        typer.Option(
            "--timeout",
            help="Timeout for model run in seconds (-1 for default, 0 for no timeout)",
        ),
    ] = DEFAULT_TIMEOUT,
    additional_context: Annotated[
        str,
        typer.Option(
            "--additional-context", "-c", help="Additional context as JSON string"
        ),
    ] = "{}",
    additional_context_file: Annotated[
        Optional[str],
        typer.Option(
            "--additional-context-file",
            "-f",
            help="File containing additional context JSON; --additional-context is deep-merged over it",
        ),
    ] = None,
    config: Annotated[
        Optional[List[str]],
        typer.Option(
            "--config",
            help=(
                "YAML config file and/or Hydra overrides "
                "(e.g., --config my_job.yaml, --config scheduler=slurm --config launcher=torchrun). "
                "Cannot be combined with --additional-context or --additional-context-file."
            ),
        ),
    ] = None,
    keep_alive: Annotated[
        bool,
        typer.Option("--keep-alive", help="Keep Docker containers alive after run"),
    ] = False,
    keep_model_dir: Annotated[
        bool, typer.Option("--keep-model-dir", help="Keep model directory after run")
    ] = False,
    clean_docker_cache: Annotated[
        bool,
        typer.Option(
            "--clean-docker-cache",
            help="Rebuild images without using cache (for full workflow)",
        ),
    ] = False,
    skip_model_run: Annotated[
        bool,
        typer.Option(
            "--skip-model-run",
            help=(
                "Skip running the model script inside the container. "
                "The container is still started and pre_scripts still run. "
                "Use with --keep-alive to get a live container set up and ready for manual exec."
            ),
        ),
    ] = False,
    require_pinned_image: Annotated[
        bool,
        typer.Option(
            "--require-pinned-image",
            help=(
                "Pull registry images by the digest recorded in the build manifest "
                "instead of by tag. Fails immediately if the manifest has no digest "
                "for an image. Equivalent to the 'require_pinned_image' "
                "additional-context key."
            ),
        ),
    ] = False,
    dry_run: Annotated[
        bool,
        typer.Option(
            "--dry-run",
            help=(
                "Do not build or run anything. Write the docker build and docker run "
                "commands into the build manifest. Hardware comes from the GPUs on "
                "this host, or from --additional-context on a host without them."
            ),
        ),
    ] = False,
    manifest_output: Annotated[
        str,
        typer.Option(
            "--manifest-output", help="Output file for build manifest (full workflow)"
        ),
    ] = DEFAULT_MANIFEST_FILE,
    summary_output: Annotated[
        Optional[str],
        typer.Option("--summary-output", "-s", help="Output file for summary JSON"),
    ] = None,
    live_output: Annotated[
        bool, typer.Option("--live-output", "-l", help="Print output in real-time")
    ] = False,
    output: Annotated[
        str, typer.Option("--output", "-o", help="Performance output file")
    ] = DEFAULT_PERF_OUTPUT,
    ignore_deprecated_flag: Annotated[
        bool, typer.Option("--ignore-deprecated", help="Force run deprecated models")
    ] = False,
    data_config_file_name: Annotated[
        str, typer.Option("--data-config", help="Custom data configuration file")
    ] = DEFAULT_DATA_CONFIG,
    tools_json_file_name: Annotated[
        str, typer.Option("--tools-config", help="Custom tools JSON configuration")
    ] = DEFAULT_TOOLS_CONFIG,
    generate_sys_env_details: Annotated[
        bool,
        typer.Option("--sys-env-details", help="Generate system config env details"),
    ] = True,
    force_mirror_local: Annotated[
        Optional[str],
        typer.Option("--force-mirror-local", help="Path to force local data mirroring"),
    ] = None,
    disable_skip_gpu_arch: Annotated[
        bool,
        typer.Option(
            "--disable-skip-gpu-arch",
            help="Disable skipping models based on GPU architecture",
        ),
    ] = False,
    verbose: Annotated[
        bool, typer.Option("--verbose", "-v", help="Enable verbose logging")
    ] = False,
    cleanup_perf: Annotated[
        bool,
        typer.Option(
            "--cleanup-perf",
            help="Remove intermediate perf_entry files after run (keeps perf.csv and perf_super files)",
        ),
    ] = False,
    wait_for_gpu_memory: Annotated[
        Optional[int],
        typer.Option(
            "--wait-for-gpu-memory",
            min=0,
            help=(
                "Before a local run, require every GPU to report at most "
                f"{DEFAULT_THRESHOLD_MB} MB of memory in use. "
                "Pass 0 to check once and fail if any GPU is over that "
                "threshold, or a number of seconds to poll until memory "
                "drops or the timeout elapses. Ignored on SLURM and Kubernetes."
            ),
        ),
    ] = None,
) -> None:
    """
    🚀 Run model containers in distributed scenarios.

    If manifest-file is provided and exists, runs execution phase only.
    Otherwise runs the complete workflow (build + run).
    """
    setup_logging(verbose)

    # Process tags to handle comma-separated values
    processed_tags = split_comma_separated_tags(tags)

    # --config is mutually exclusive with --additional-context and --additional-context-file
    if config:
        if additional_context and additional_context.strip() not in ("", "{}"):
            console.print(
                "[red]Error:[/red] --config cannot be used together with --additional-context. "
                "Use one or the other.",
                style="bold",
            )
            raise typer.Exit(code=ExitCode.INVALID_ARGS.value)
        if additional_context_file:
            console.print(
                "[red]Error:[/red] --config cannot be used together with --additional-context-file. "
                "Use one or the other.",
                style="bold",
            )
            raise typer.Exit(code=ExitCode.INVALID_ARGS.value)

        from madengine.config import load_config

        config_ctx, config_meta = load_config(config)

        model_meta = config_meta.get("model") or {}
        build_meta = config_meta.get("build") or {}
        if not processed_tags and model_meta.get("tags"):
            processed_tags = model_meta["tags"]
        model_timeout = model_meta.get("timeout")
        if timeout == DEFAULT_TIMEOUT and model_timeout is not None:
            timeout = model_timeout
        if not manifest_file and model_meta.get("manifest_file"):
            manifest_file = model_meta["manifest_file"]
        if not registry and build_meta.get("registry"):
            registry = build_meta["registry"]
        if not live_output and config_meta.get("live_output"):
            live_output = True
        if output == DEFAULT_PERF_OUTPUT and config_meta.get("output"):
            output = config_meta["output"]
        if summary_output is None and config_meta.get("summary_output"):
            summary_output = config_meta["summary_output"]
        if data_config_file_name == DEFAULT_DATA_CONFIG and config_meta.get(
            "data_config"
        ):
            data_config_file_name = config_meta["data_config"]
        if not skip_model_run and model_meta.get("skip_run"):
            skip_model_run = True
        if not require_pinned_image and config_ctx.get("require_pinned_image"):
            require_pinned_image = True
        if not keep_alive and config_ctx.get("docker_keep_alive"):
            keep_alive = True
        if not clean_docker_cache and config_ctx.get("docker_clean_cache"):
            clean_docker_cache = True

        additional_context = repr(config_ctx)
        additional_context_file = None

    # Input validation
    if timeout < -1:
        console.print(
            "❌ [red]Timeout must be -1 (default), 0 (no timeout), or a positive integer[/red]"
        )
        raise typer.Exit(ExitCode.INVALID_ARGS)

    # Merge file + CLI (CLI wins), then validate (same rules as `build`) when non-empty.
    effective_additional_context = additional_context
    effective_additional_context_file = additional_context_file
    if additional_context_needs_cli_validation(
        additional_context, additional_context_file
    ):
        merged, _ = merge_additional_context_from_sources(
            additional_context, additional_context_file
        )
        finalize_additional_context_dict(merged)
        effective_additional_context = repr(merged)
        effective_additional_context_file = None

    # The sentinel is passed through untouched (-1 unspecified, 0 no timeout);
    # resolve_run_timeout applies precedence against the model card downstream.
    if timeout == 0:
        timeout_display = "disabled"
    elif timeout == -1:
        timeout_display = f"{DEFAULT_RUN_TIMEOUT}s (default)"
    else:
        timeout_display = f"{timeout}s"

    try:
        # Check if we're doing execution-only or full workflow
        manifest_exists = manifest_file and os.path.exists(manifest_file)

        if manifest_exists:
            console.print(
                Panel(
                    f"🚀 [bold cyan]Running Models (Execution Only)[/bold cyan]\n"
                    f"Manifest: [yellow]{manifest_file}[/yellow]\n"
                    f"Registry: [yellow]{registry or 'Auto-detected'}[/yellow]\n"
                    f"Timeout: [yellow]{timeout_display}[/yellow]",
                    title="Execution Configuration",
                    border_style="green",
                )
            )

            # Create arguments object for execution only
            args = create_args_namespace(
                tags=processed_tags,
                manifest_file=manifest_file,
                registry=registry,
                timeout=timeout,
                additional_context=effective_additional_context,
                additional_context_file=effective_additional_context_file,
                keep_alive=keep_alive,
                keep_model_dir=keep_model_dir,
                live_output=live_output,
                output=output,
                ignore_deprecated_flag=ignore_deprecated_flag,
                data_config_file_name=data_config_file_name,
                tools_json_file_name=tools_json_file_name,
                generate_sys_env_details=generate_sys_env_details,
                force_mirror_local=force_mirror_local,
                disable_skip_gpu_arch=disable_skip_gpu_arch,
                verbose=verbose,
                cleanup_perf=cleanup_perf,
                skip_model_run=skip_model_run,
                require_pinned_image=require_pinned_image,
                wait_for_gpu_memory=wait_for_gpu_memory,
                dry_run=dry_run,
                _separate_phases=True,
            )

            with Progress(
                SpinnerColumn(),
                TextColumn("[progress.description]{task.description}"),
                console=console,
            ) as progress:
                task = progress.add_task(
                    "Initializing execution orchestrator...", total=None
                )

                # Use new RunOrchestrator
                orchestrator = RunOrchestrator(args)
                progress.update(task, description="Running models...")

                execution_summary = orchestrator.execute(
                    manifest_file=manifest_file,
                    tags=None,  # manifest-only mode
                    registry=registry,
                    timeout=timeout,
                )
                progress.update(task, description="Execution completed!")

            if dry_run:
                _report_dry_run(execution_summary)
                raise typer.Exit(ExitCode.SUCCESS)

            # Display results summary
            display_results_table(execution_summary, "Execution Results")

            # Display detailed performance metrics from CSV (show all historical runs, mark current ones)
            perf_csv_path = getattr(args, "output", DEFAULT_PERF_OUTPUT)
            session_start_row = execution_summary.get("session_start_row")
            display_performance_table(perf_csv_path, session_start_row)

            # Cleanup session marker AFTER display (so display functions can use it)
            from madengine.utils.session_tracker import SessionTracker

            tracker = SessionTracker(perf_csv_path)
            tracker.cleanup_marker()

            # Cleanup intermediate perf files if requested
            if cleanup_perf:
                from madengine.utils.perf_cleanup import (
                    cleanup_perf_intermediates as do_cleanup,
                )

                console.print(
                    "\n🧹 [cyan]Cleaning up intermediate performance files...[/cyan]"
                )
                do_cleanup()

            save_summary_with_feedback(execution_summary, summary_output, "Execution")

            failed_runs = len(execution_summary.get("failed_runs", []))
            if failed_runs == 0:
                console.print(
                    "🎉 [bold green]All model executions completed successfully![/bold green]"
                )
                raise typer.Exit(ExitCode.SUCCESS)
            else:
                console.print(
                    f"💥 [bold red]Execution failed for {failed_runs} models[/bold red]"
                )
                raise typer.Exit(ExitCode.RUN_FAILURE)

        else:
            # MAD_CONTAINER_IMAGE handling is done in RunOrchestrator
            # Full workflow (may include MAD_CONTAINER_IMAGE mode)
            if manifest_file:
                console.print(
                    f"⚠️  Manifest file [yellow]{manifest_file}[/yellow] not found, running complete workflow"
                )

            skip_note = (
                "\nSkip run: [yellow]yes (--skip-model-run)[/yellow]"
                if skip_model_run
                else ""
            )
            console.print(
                Panel(
                    f"🔨🚀 [bold cyan]Complete Workflow (Build + Run)[/bold cyan]\n"
                    f"Tags: [yellow]{', '.join(processed_tags) if processed_tags else 'All models'}[/yellow]\n"
                    f"Registry: [yellow]{registry or 'Local only'}[/yellow]\n"
                    f"Timeout: [yellow]{timeout_display}[/yellow]"
                    f"{skip_note}",
                    title="Workflow Configuration",
                    border_style="magenta",
                )
            )

            # Create arguments object for full workflow
            args = create_args_namespace(
                tags=processed_tags,
                registry=registry,
                timeout=timeout,
                additional_context=effective_additional_context,
                additional_context_file=effective_additional_context_file,
                keep_alive=keep_alive,
                keep_model_dir=keep_model_dir,
                clean_docker_cache=clean_docker_cache,
                manifest_output=manifest_output,
                live_output=live_output,
                output=output,
                ignore_deprecated_flag=ignore_deprecated_flag,
                data_config_file_name=data_config_file_name,
                tools_json_file_name=tools_json_file_name,
                generate_sys_env_details=generate_sys_env_details,
                force_mirror_local=force_mirror_local,
                disable_skip_gpu_arch=disable_skip_gpu_arch,
                verbose=verbose,
                cleanup_perf=cleanup_perf,
                skip_model_run=skip_model_run,
                require_pinned_image=require_pinned_image,
                wait_for_gpu_memory=wait_for_gpu_memory,
                dry_run=dry_run,
                _separate_phases=False,  # Full workflow uses .live.log (not .run.live.log)
            )

            with Progress(
                SpinnerColumn(),
                TextColumn("[progress.description]{task.description}"),
                console=console,
            ) as progress:
                task = progress.add_task(
                    "Initializing workflow orchestrator...", total=None
                )

                # Use new RunOrchestrator (handles build+run automatically when tags provided)
                orchestrator = RunOrchestrator(args)

                progress.update(task, description="Building and running models...")
                execution_summary = orchestrator.execute(
                    manifest_file=None,  # Triggers build phase
                    tags=processed_tags,
                    registry=registry,
                    timeout=timeout,
                )
                progress.update(task, description="Workflow completed!")

            if dry_run:
                _report_dry_run(execution_summary)
                raise typer.Exit(ExitCode.SUCCESS)

            # Load build summary from generated manifest
            with open(manifest_output, "r") as f:
                manifest = json.load(f)
                build_summary = manifest.get("summary", {})

            # Combine summaries
            workflow_summary = {
                "build_phase": build_summary,
                "run_phase": execution_summary,
                "overall_success": (
                    len(build_summary.get("failed_builds", [])) == 0
                    and len(execution_summary.get("failed_runs", [])) == 0
                ),
            }

            # Display results
            display_results_table(build_summary, "Build Results")
            display_results_table(execution_summary, "Execution Results")

            # Display detailed performance metrics from CSV (show all historical runs, mark current ones)
            perf_csv_path = getattr(args, "output", DEFAULT_PERF_OUTPUT)
            session_start_row = execution_summary.get("session_start_row")
            display_performance_table(perf_csv_path, session_start_row)

            # Cleanup session marker AFTER display (so display functions can use it)
            from madengine.utils.session_tracker import SessionTracker

            tracker = SessionTracker(perf_csv_path)
            tracker.cleanup_marker()

            # Cleanup intermediate perf files if requested
            if cleanup_perf:
                from madengine.utils.perf_cleanup import (
                    cleanup_perf_intermediates as do_cleanup,
                )

                console.print(
                    "\n🧹 [cyan]Cleaning up intermediate performance files...[/cyan]"
                )
                do_cleanup()

            save_summary_with_feedback(workflow_summary, summary_output, "Workflow")

            if workflow_summary["overall_success"]:
                console.print(
                    "🎉 [bold green]Complete workflow finished successfully![/bold green]"
                )
                raise typer.Exit(ExitCode.SUCCESS)
            else:
                failed_runs = len(execution_summary.get("failed_runs", []))
                if failed_runs > 0:
                    console.print(
                        f"💥 [bold red]Workflow completed but {failed_runs} model executions failed[/bold red]"
                    )
                    raise typer.Exit(ExitCode.RUN_FAILURE)
                else:
                    console.print(
                        "💥 [bold red]Workflow failed for unknown reasons[/bold red]"
                    )
                    raise typer.Exit(ExitCode.FAILURE)

    except typer.Exit:
        raise
    except BuildError as e:
        console.print(f"🔨 [bold red]Build error: {e}[/bold red]")
        if hasattr(e, "suggestions") and e.suggestions:
            console.print("\n💡 [cyan]Suggestions:[/cyan]")
            for suggestion in e.suggestions:
                console.print(f"  • {suggestion}")
        raise typer.Exit(ExitCode.BUILD_FAILURE)
    except ExecutionError as e:
        # Runtime execution errors
        console.print(f"💥 [bold red]Runtime error: {e}[/bold red]")
        if hasattr(e, "suggestions") and e.suggestions:
            console.print("\n💡 [cyan]Suggestions:[/cyan]")
            for suggestion in e.suggestions:
                console.print(f"  • {suggestion}")
        raise typer.Exit(ExitCode.RUN_FAILURE)

    except ConfigurationError as e:
        # Configuration errors
        console.print(f"⚙️  [bold red]Configuration error: {e}[/bold red]")
        if hasattr(e, "suggestions") and e.suggestions:
            console.print("\n💡 [cyan]Suggestions:[/cyan]")
            for suggestion in e.suggestions:
                console.print(f"  • {suggestion}")
        raise typer.Exit(ExitCode.INVALID_ARGS)

    except KeyboardInterrupt:
        console.print("\n🛑 [yellow]Run cancelled by user[/yellow]")
        raise typer.Exit(ExitCode.FAILURE)

    except FileNotFoundError as e:
        console.print(f"📁 [bold red]File not found: {e}[/bold red]")
        console.print("💡 Check manifest file path and required files")
        raise typer.Exit(ExitCode.FAILURE)

    except Exception as e:
        console.print(f"💥 [bold red]Run process failed: {e}[/bold red]")
        if verbose:
            console.print_exception()

        from madengine.core.errors import create_error_context, handle_error

        context = create_error_context(
            operation="run", phase="run", component="run_command"
        )
        handle_error(e, context=context)
        raise typer.Exit(ExitCode.FAILURE)
