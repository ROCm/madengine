"""
Per-node outcome check in SlurmDeployment.collect_results (multi-node).

A worker node's workload could fail while the run still reported success: in
a 2-node Primus run every rank on both nodes crashed with SIGSEGV at exit, yet
node 1's in-job madengine exited 0 -- the model script ignored torchrun's exit
status, and node 1 held the throughput CSV, so its performance metric outranked
the error-pattern match. collect_results then took that CSV and reported every
row as SUCCESS. These tests pin the replacement: each node's log, its recorded
exit code, and torchrun's final ChildFailedError are checked, and any bad node
fails the run with a per-node summary.

No test here reaches a cluster.
"""

import io
import json
import re
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
from rich.console import Console as RichConsole

from madengine.deployment.slurm import SlurmDeployment

JOB = "180383_20261211213544_fa7d30"
MODEL = "primus_scout"
CSV_NAME = "perf_scout.csv"
CHILD_FAILED = (
    "torch.distributed.elastic.multiprocessing.errors.ChildFailedError: \n"
    "  exitcode  : -11 (pid: 770)  (SIGSEGV)\n"
)
PERF_CSV = "model,performance,metric\nscout-bf16,4325.3,tokens_per_second_per_gpu\n"
RUN_LOG = "primus_scout_img.run.live.log"
RUN_LOG_LINE = f"Run log will be written to: {RUN_LOG}\nStatus: SUCCESS\n"


def _deployment(tmp_path, nodes=2, multiple_results=CSV_NAME):
    dep = SlurmDeployment.__new__(SlurmDeployment)
    dep.console = RichConsole(file=io.StringIO(), width=200)
    dep.output_dir = tmp_path / "slurm_output"
    dep.output_dir.mkdir()
    dep.nodes = nodes
    dep.gpus_per_node = 8
    dep.distributed_config = {"launcher": "torchrun"}
    dep.config = SimpleNamespace(additional_context={}, monitor=True)
    dep.inside_allocation = False
    model = {"name": MODEL, "scripts": "scripts/primus/run.sh"}
    if multiple_results:
        model["multiple_results"] = multiple_results
    dep.manifest = {
        "built_models": {"img": model},
        "built_images": {"img": {"docker_image": "img"}},
    }
    return dep


def _node(dep, rank, exit_code=0, stdout="training done\n", csv=None, host=None):
    """Lay out what the task script leaves for one node."""
    host = host or f"host{rank}"
    stem = dep.output_dir / f"madengine-{MODEL}_{JOB}_node_{rank}"
    err = [f"[DEBUG] t Node {rank} ({host}): task script started"]
    if exit_code is not None:
        err.append(
            f"[DEBUG] t Node {rank} ({host}): task script exiting with code {exit_code}"
        )
    stem.with_suffix(".err").write_text("\n".join(err) + "\n")
    if stdout is not None:
        stem.with_suffix(".out").write_text(stdout)
        node_dir = dep.output_dir / MODEL / JOB / f"node_{rank}"
        node_dir.mkdir(parents=True, exist_ok=True)
        (node_dir / "stdout.out").write_text(stdout)
        if csv is not None:
            (node_dir / CSV_NAME).write_text(csv)


def _summary(dep):
    return dep.console.file.getvalue()


@pytest.fixture(autouse=True)
def _cwd(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)


class TestNodeOutcomes:
    def test_clean_nodes_keep_the_runs_successful(self, tmp_path):
        dep = _deployment(tmp_path)
        _node(dep, 0)
        _node(dep, 1, csv=PERF_CSV)
        results = dep.collect_results(JOB)
        assert [r["status"] for r in results["successful_runs"]] == ["SUCCESS"]
        assert results["failed_runs"] == []
        assert [o["ok"] for o in results["node_outcomes"]] == [True, True]

    def test_crash_on_every_node_fails_the_run_even_with_a_metric(self, tmp_path):
        """Job 180383: node 0 exit 3; node 1 exit 0 with ChildFailedError and the CSV."""
        dep = _deployment(tmp_path)
        _node(dep, 0, exit_code=3, stdout="..." + CHILD_FAILED)
        _node(dep, 1, exit_code=0, stdout="..." + CHILD_FAILED, csv=PERF_CSV)
        results = dep.collect_results(JOB)
        assert results["successful_runs"] == []
        (run,) = results["failed_runs"]
        assert run["status"] == "FAILURE"
        assert run["performance"] == "4325.3"
        assert run["error"] == (
            "node 0: exit code 3, torchrun reported a failed worker (ChildFailedError); "
            "node 1: torchrun reported a failed worker (ChildFailedError)"
        )
        assert [o["ok"] for o in results["node_outcomes"]] == [False, False]

    def test_worker_exit_code_fails_a_run_the_master_passed(self, tmp_path):
        dep = _deployment(tmp_path)
        _node(dep, 0, csv=PERF_CSV)
        _node(dep, 1, exit_code=1)
        results = dep.collect_results(JOB)
        assert results["successful_runs"] == []
        (run,) = results["failed_runs"]
        assert run["error"] == "node 1: exit code 1"

    def test_missing_worker_log_fails_the_run(self, tmp_path):
        dep = _deployment(tmp_path)
        _node(dep, 0, csv=PERF_CSV)
        _node(dep, 1, stdout=None)
        results = dep.collect_results(JOB)
        (run,) = results["failed_runs"]
        assert run["error"] == "node 1: log missing"

    def test_missing_exit_record_fails_the_run(self, tmp_path):
        """No EXIT-trap line: the task was killed before it could record a code."""
        dep = _deployment(tmp_path)
        _node(dep, 0, csv=PERF_CSV)
        _node(dep, 1, exit_code=None)
        results = dep.collect_results(JOB)
        (run,) = results["failed_runs"]
        assert run["error"] == "node 1: no exit code recorded"

    def test_another_ranks_exit_line_does_not_count(self, tmp_path):
        dep = _deployment(tmp_path)
        _node(dep, 0, csv=PERF_CSV)
        _node(dep, 1, exit_code=None)
        err = dep.output_dir / f"madengine-{MODEL}_{JOB}_node_1.err"
        err.write_text(
            err.read_text()
            + "[DEBUG] t Node 0 (host0): task script exiting with code 0\n"
        )
        results = dep.collect_results(JOB)
        assert results["failed_runs"][0]["error"] == "node 1: no exit code recorded"

    def test_no_metric_anywhere_still_names_the_bad_node(self, tmp_path):
        dep = _deployment(tmp_path, multiple_results=None)
        _node(dep, 0)
        _node(dep, 1, exit_code=2)
        results = dep.collect_results(JOB)
        assert results["successful_runs"] == []
        assert any(
            r.get("error") == "node 1: exit code 2" for r in results["failed_runs"]
        )

    def test_summary_lists_every_node(self, tmp_path):
        dep = _deployment(tmp_path)
        _node(dep, 0, host="c16-18")
        _node(dep, 1, exit_code=0, stdout=CHILD_FAILED, csv=PERF_CSV, host="c15-08")
        dep.collect_results(JOB)
        out = _summary(dep)
        assert re.search(r"node 0\s+c16-18\s+exit 0\s+OK", out)
        assert re.search(r"node 1\s+c15-08\s+exit 0\s+FAILED: torchrun reported", out)

    def test_quiet_mode_failure_in_the_run_log_fails_the_run(self, tmp_path):
        """Without --live-output the workload output reaches only the run log."""
        dep = _deployment(tmp_path)
        _node(dep, 0)
        _node(dep, 1, exit_code=0, csv=PERF_CSV, stdout=RUN_LOG_LINE)
        run_log = dep.output_dir / MODEL / JOB / "node_1" / RUN_LOG
        run_log.write_text("iteration 15\n" + CHILD_FAILED)
        results = dep.collect_results(JOB)
        assert results["successful_runs"] == []
        assert results["failed_runs"][0]["error"] == (
            "node 1: torchrun reported a failed worker (ChildFailedError)"
        )

    def test_stale_log_from_an_earlier_run_is_not_scanned(self, tmp_path):
        """The task script rsyncs the project root, so old *.log files ride along."""
        dep = _deployment(tmp_path)
        _node(dep, 0)
        _node(dep, 1, exit_code=0, csv=PERF_CSV, stdout=RUN_LOG_LINE)
        node_dir = dep.output_dir / MODEL / JOB / "node_1"
        (node_dir / RUN_LOG).write_text("iteration 15\ntraining done\n")
        (node_dir / "m_old-image.run.live.log").write_text(CHILD_FAILED)
        results = dep.collect_results(JOB)
        assert results["failed_runs"] == []
        assert [o["ok"] for o in results["node_outcomes"]] == [True, True]

    def test_multiple_results_path_persists_node_outcomes(self, tmp_path):
        dep = _deployment(tmp_path)
        _node(dep, 0)
        _node(dep, 1, exit_code=1, csv=PERF_CSV)
        dep.collect_results(JOB)
        summary = json.loads(
            (dep.output_dir / MODEL / JOB / "results_summary.json").read_text()
        )
        assert [o["ok"] for o in summary["node_outcomes"]] == [True, False]

    def test_submit_only_run_is_not_checked_before_it_completes(self, tmp_path):
        """monitor off: collect_results runs right after sbatch, with no node logs yet."""
        dep = _deployment(tmp_path)
        dep.config.monitor = False
        results = dep.collect_results(JOB)
        assert results["failed_runs"] == []
        assert "node_outcomes" not in results

    def test_in_place_run_is_checked_even_with_monitor_off(self, tmp_path):
        dep = _deployment(tmp_path)
        dep.config.monitor = False
        dep.inside_allocation = True
        _node(dep, 0, csv=PERF_CSV)
        _node(dep, 1, exit_code=1)
        results = dep.collect_results(JOB)
        assert results["failed_runs"][0]["error"] == "node 1: exit code 1"

    def test_single_node_is_not_checked(self, tmp_path):
        dep = _deployment(tmp_path, nodes=1)
        (dep.output_dir / MODEL / JOB / "node_0").mkdir(parents=True)
        (dep.output_dir / MODEL / JOB / "node_0" / CSV_NAME).write_text(PERF_CSV)
        results = dep.collect_results(JOB)
        assert results["failed_runs"] == []
        assert "node_outcomes" not in results


class TestExitTrapContract:
    """The parser reads the line the task script's EXIT trap writes; pin the two together."""

    def test_trap_line_parses_back_to_the_exit_code(self, tmp_path):
        template = (
            Path(__file__).resolve().parents[2]
            / "src/madengine/deployment/templates/slurm/job.sh.j2"
        ).read_text()
        (trap,) = [
            l for l in template.splitlines() if l.startswith("trap ") and "EXIT" in l
        ]
        err = tmp_path / "node_1.err"
        subprocess.run(
            ["bash", "-c", f"{trap}\nexit 7"],
            env={
                "PATH": "/usr/bin:/bin",
                "SLURM_PROCID": "1",
                "NODE_LOG_ERR": str(err),
            },
            check=False,
        )
        assert SlurmDeployment._node_exit_record(err.read_text(), 1)[1] == 7

    def test_run_log_line_matches_what_the_container_runner_prints(self):
        source = (
            Path(__file__).resolve().parents[2]
            / "src/madengine/execution/container_runner.py"
        ).read_text()
        assert 'print(f"Run log will be written to: {log_file_path}")' in source
        assert SlurmDeployment._RUN_LOG_RE.findall(RUN_LOG_LINE) == [RUN_LOG]
