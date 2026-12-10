# Configuration Guide

Complete guide to configuring madengine for various use cases and environments.

## Configuration Methods

> Configuring a **distributed inference** workload? See
> [Distributed Config](distributed-config.md) for how the formats divide by scope and
> how they layer.

### 1. Inline JSON String

```bash
madengine run --tags model \
  --additional-context '{"gpu_vendor": "AMD", "guest_os": "UBUNTU"}'
```

### 2. JSON Configuration File

```bash
madengine run --tags model --additional-context-file config.json
```

**config.json:**
```json
{
  "gpu_vendor": "AMD",
  "guest_os": "UBUNTU"
}
```

### 3. YAML Configuration (`--config`)

```bash
madengine run --tags model --config scheduler=slurm --config launcher=torchrun
madengine run --config my_job.yaml
```

> **Mutual exclusion**: `--config` cannot be combined with `--additional-context` or `--additional-context-file`. Using both produces an error.

See [YAML Configuration](#yaml-configuration-config) below for full details.

## YAML Configuration (`--config`)

The `--config` flag is another way to fill the same `additional_context` dict that `--additional-context` already uses. Hydra only composes YAML fragments; after translation, `run` / `build` take the existing JSON path (`Context`, SLURM/K8s/Docker). It is available on both commands.

User job files use the **same top-level keys as JSON** (`slurm`, `k8s`, `distributed`, `env_vars`, `docker` → `docker_build_arg`, …). They are not Hydra `defaults:` lists — a `defaults:` block in `my_job.yaml` is ignored as composition.

### How It Works

1. madengine loads a base `config.yaml` with sensible defaults (AMD hardware, Docker platform, local scheduler)
2. **User YAML files** (e.g., `my_job.yaml`) merge over those defaults
3. **Config group overrides** (e.g., `scheduler=slurm`) swap in pre-built YAML fragments
4. **Inline overrides** (e.g., `distributed.nnodes=4`) set individual values last and win over the YAML file

All four can be combined in a single command:

```bash
madengine run --config my_job.yaml \
  --config scheduler=slurm \
  --config launcher=torchrun \
  --config distributed.nnodes=4
```

### Config Groups

madengine ships with pre-built config groups under `src/madengine/configs/`:

#### Default Groups (swapped via `group=option`)

| Group | Default | Options | Description |
|-------|---------|---------|-------------|
| `platform` | `docker` | `docker` only. `bare_metal`, `singularity`, and `podman` files exist, and validation still rejects them. Bare metal is selected with `"platform": "bare_metal"` on `--additional-context`, not with this group. See [Bare metal](bare-metal.md) | Execution platform |
| `scheduler` | `local` | `local`, `slurm`, `k8s` | Job scheduler — `slurm` and `k8s` add root `slurm:` / `k8s:` sections (same keys as JSON) |
| `hardware` | `amd` | `amd`, `nvidia`, `cpu` | Sets `gpu_vendor` and `guest_os` (same keys as JSON). Docker device flags still come from `gpu_vendor` in the engine, not from a `runtime` context key. |
| `launcher` | `none` | `none`, `torchrun`, `deepspeed`, `megatron` (Hydra alias of `megatron-lm`), `torchtitan`, `vllm`, `sglang`, `sglang_disagg`, `primus`, `native` (omits `distributed.launcher`; single-process), `slurm_multi` | Distributed launcher — sets `distributed.enabled`, `distributed.launcher`, and launcher-specific defaults |

#### Append-Only Groups (added via `+group=option`)

These are not loaded by default. Use the `+` prefix to add them:

| Group | Options | Description |
|-------|---------|-------------|
| `+profile` | `mi300x_8gpu`, `mi300x_single`, `mi250x_4gpu`, `h100_8gpu`, `a100_8gpu` | Hardware profiles — sets GPU type, environment variables, distributed settings |
| `+env` | `nccl_debug`, `nccl_tuned`, `infiniband`, `miopen_defaults` | Environment variable presets |
| `+tools` | `rocprofv3_lightweight`, `rocprofv3_comprehensive`, `power_profiler`, `vram_profiler`, `rocm_trace_lite` | Profiling tool presets |
| `+data` | `local`, `s3`, `minio`, `nas` | Data source configuration |
| `+build` | `default`, `ci`, `multi_arch` | `ci` → Docker `--no-cache` (`docker_clean_cache`, same as `--clean-docker-cache`); `multi_arch` → `build.target_archs` `[gfx90a, gfx942]` (same as `--target-archs`) |

### User YAML Files

Create a job-specific YAML file and pass it via `--config`:

```yaml
# my_slurm_job.yaml
model:
  tags: [my_model]
  timeout: 3600

debug: true

env_vars:
  MY_VAR: test_value
  NCCL_DEBUG: INFO

distributed:
  enabled: true
  launcher: torchrun
  nnodes: 2
  nproc_per_node: 4

slurm:
  partition: gpu
  time: "02:00:00"
```

```bash
madengine run --config my_slurm_job.yaml
```

Write `slurm:` / `distributed:` the same way you would in `--additional-context` JSON. Do not use a Hydra `defaults:` list in this file.

User YAML values merge on top of the base config and any config group selections. You can also combine a user file with overrides (inline `key=value` wins):

```bash
madengine run --config my_slurm_job.yaml --config distributed.nnodes=8
```

### Priority Order

1. **Inline overrides** (`key=value`) — highest
2. **User YAML file** — merged on top of composed config
3. **Config group selections** (`scheduler=slurm`)
4. **Base config defaults** — lowest

### Examples

```bash
# Local run with defaults (AMD, Docker, no distribution)
madengine run --tags dummy --config

# SLURM multi-node training
madengine run --tags model \
  --config scheduler=slurm \
  --config launcher=torchrun \
  --config distributed.nnodes=4

# MI300x 8-GPU profile with NCCL debug
madengine run --tags model \
  --config +profile=mi300x_8gpu \
  --config +env=nccl_debug

# NVIDIA hardware
madengine run --tags model --config hardware=nvidia

# Kubernetes with vLLM inference
madengine run --tags model \
  --config scheduler=k8s \
  --config launcher=vllm \
  --config distributed.nnodes=2

# Build with CI preset and multi-arch
madengine build --tags model \
  --config +build=ci \
  --registry docker.io/myorg

# User YAML with profiling
madengine run --config my_job.yaml \
  --config +tools=rocprofv3_lightweight
```

### Metadata from Config

When using `--config`, certain YAML keys are extracted as metadata rather than passed to the internal context:

- `model.tags` — used as `--tags` if not specified on the CLI
- `model.timeout` — used as `--timeout` if not specified
- `model.container_image` — promoted to `MAD_CONTAINER_IMAGE` in context
- `build.registry` — used as `--registry` if not specified
- `build.target_archs` — used as `--target-archs` if not specified
- `platform`, `output`, `summary_output`, `data_config`, `live_output` — extracted to metadata (`live_output: true` is also copied into context, matching the JSON `live_output` key)
- `hardware` `runtime` device lists stay in metadata only — they are not an `additional_context` key

### Validation

madengine validates the composed config and reports errors for:

- Conflicting scheduler selections (e.g., both `slurm` and `k8s` sections present)
- `distributed.enabled: true` without a `distributed.launcher`
- Invalid `distributed.nnodes` (must be a positive integer)
- An unknown `distributed.launcher`. Accepted names are `torchrun`, `deepspeed`, `megatron-lm`, `torchtitan`, `primus`, `vllm`, `sglang`, `sglang-disagg` (`sglang_disagg` is an alias), and `slurm_multi` (`slurm-multi` is an alias). `docker` and `native` are reporting values, not launchers. `slurm_multi` is rejected when the target is llm-d. The Hydra group `launcher=megatron` is an alias of `launcher=megatron-lm`; the string `megatron` is not a launcher name.
- Unsupported `platform.type` in a Hydra config (currently only `docker` is supported). `"platform": "bare_metal"` on `--additional-context` is supported and is a different path. See [Bare metal](bare-metal.md)
- Unknown top-level config keys (catches typos)

## Default Configuration Values

madengine provides sensible defaults for common AMD/Ubuntu workflows:

| Field | Default Value | Customization |
|-------|---------------|---------------|
| `gpu_vendor` | `AMD` | Set to `NVIDIA` for NVIDIA GPUs |
| `guest_os` | `UBUNTU` | Set to `CENTOS` for CentOS containers |

### When Defaults Apply

Defaults are applied during the **build** command when fields are not explicitly provided:

```bash
# Uses defaults: {"gpu_vendor": "AMD", "guest_os": "UBUNTU"}
madengine build --tags model

# Explicit override
madengine build --tags model \
  --additional-context '{"gpu_vendor": "NVIDIA", "guest_os": "CENTOS"}'
```

When defaults are applied, you'll see an informative message:

```
ℹ️  Using default values for build configuration:
   • gpu_vendor: AMD (default)
   • guest_os: UBUNTU (default)

💡 To customize, use --additional-context '{"gpu_vendor": "NVIDIA", "guest_os": "CENTOS"}'
```

### Partial Configuration

You can provide one field and let the other default:

```bash
# Override only gpu_vendor (guest_os defaults to UBUNTU)
madengine build --tags model \
  --additional-context '{"gpu_vendor": "NVIDIA"}'

# Override only guest_os (gpu_vendor defaults to AMD)
madengine build --tags model \
  --additional-context '{"guest_os": "CENTOS"}'
```

### Production Recommendations

For production deployments:
- ✅ **DO** explicitly specify all configuration values
- ✅ **DO** use configuration files for reproducibility
- ⚠️ **AVOID** relying on defaults in automated workflows

### Run Command Behavior

The **run** command does NOT require these values because it can detect GPU vendor at runtime.
Defaults only apply to the **build** command where Dockerfile selection requires them.

## Run phase: log error pattern scan

After a successful container run, madengine may scan the **run log file** for fixed substrings (for example `RuntimeError:`, `OutOfMemoryError`, `Traceback (most recent call last)`)—intended as a safety net when logs show obvious Python or OOM errors. If a match is found **and no valid performance metrics were extracted**, the run is marked `FAILURE`.

If valid performance metrics *were* extracted, a pattern match no longer fails the run: the log scan cannot distinguish madengine/framework diagnostics from a model's own generated stdout, so a generative model whose output happens to contain a banned substring (e.g. an LLM writing `"ValueError:"` in a code sample) no longer produces a false `FAILURE` (see ROCM-27774). The match is still printed (in yellow) for triage visibility.

Some suites (for example layer unit tests) intentionally print benign `RuntimeError:` text while pytest still passes, with no performance metrics to fall back on. In those cases you can **disable** the scan or **narrow** what counts as an error.

Keys can be set in `--additional-context` / `--additional-context-file`, or on the **model** entry in `models.json` (same keys). **Runtime context overrides the model** when both are set.

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `log_error_pattern_scan` | bool or string/number (coerced) | `true` | If `false`, skip substring-based log failure detection entirely (rely on exit codes and other signals). |
| `log_error_benign_patterns` | array of strings | `[]` | Extra lines to **exclude** before matching (appended to built-in exclusions such as ROCProf/metrics noise). Model list is merged first, then context list. |
| `log_error_patterns` | array of strings (non-empty) | (built-in list) | If set, **replaces** the default pattern list. Use only when you need a custom allowlist of failure substrings. |

**Example — disable scan for a tag (pytest is authoritative):**

```bash
madengine run --tags my_unit_test_suite \
  --additional-context '{"gpu_vendor": "AMD", "guest_os": "UBUNTU", "log_error_pattern_scan": false}'
```

**Example — extra benign substrings (prefer stable strings from real logs):**

```json
{
  "gpu_vendor": "AMD",
  "guest_os": "UBUNTU",
  "log_error_benign_patterns": [
    "expected benign fragment from workload log"
  ]
}
```

Disabling the scan does **not** change performance metric extraction from the log; it only affects the post-hoc grep used to set `has_errors` for status.

## Pinned image digests

Every build records the digest of the image it pushes as `image_digest` on each
`built_images` entry in `build_manifest.json`. This capture is always on and
costs nothing: by default the digest is carried along and never used.

Pass `--require-pinned-image` (or set `"require_pinned_image": true` in
`--additional-context`) to make the run phase pull `repo@sha256:...` instead of
the tag:

```bash
madengine run --manifest-file build_manifest.json --require-pinned-image

# Equivalent, for pipelines that drive madengine through additional context
madengine run --manifest-file build_manifest.json \
  --additional-context "{'require_pinned_image': True}"
```

| Behaviour | Flag absent (default) | Flag set |
|---|---|---|
| Registry pull | By tag | By digest (`repo@sha256:...`) |
| Manifest has no `image_digest` | Pull by tag | **Fails immediately**, no tag fallback |
| Image reference is already `repo@sha256:...` | Used as-is | Used as-is (already pinned) |
| Tag moved since the build | Silently runs the newer image | Registry rejects the pull (`manifest unknown`) |
| Registry pull fails | Falls back to the local tag | **Fails that model**, no local-tag fallback |

Applies to all three execution paths: local Docker, Kubernetes (the pod spec
`image` field), and SLURM. On SLURM the setting is written into the manifest's
`context` block so the nested `madengine run` on each compute node inherits it.

**Limitations**

- This does not prevent two concurrent builds from racing to push the same
  mutable tag. It converts the resulting silent wrong-image run into a fast,
  clear failure. Eliminating the race requires unique tags per build in the
  calling CI pipeline.
- Manifests produced by the build-on-compute-node path (SLURM batch builds,
  which push from inside a generated sbatch script) carry no `image_digest`.
  Runs against those manifests fail fast when the flag is set.

## System environment collection (rocEnvTool)

Before each container run, madengine appends `scripts/common/pre_scripts/run_rocenv_tool.sh` to the model's pre-scripts. It captures a CSV snapshot of the container's environment (OS, CPU, GPU, ROCm/CUDA, packages, env vars, NUMA). The output ends up at `<model_name>_env.csv` in the workspace root.

Two collection modes, selected via `rocenv_mode` in `--additional-context`:

| `rocenv_mode` | Sections collected | In-container tool requirements |
|---|---|---|
| `"lite"` (default) | OS, CPU, GPU, memory, ROCm/CUDA info, packages, env vars, NUMA balancing | Already present in standard ROCm/CUDA base images |
| `"full"` | Lite **plus** `hardware_information` (lshw), `bios_settings` (dmidecode), `dmsg_gpu_drm_atom_logs` (dmesg), `amdgpu_modinfo` (modinfo) | Auto-installed best-effort if missing |

**Full-mode auto-install** uses the `guest_os`-native package manager:

- `UBUNTU` → `apt-get install -y -qq lshw dmidecode kmod util-linux`
- `CENTOS` → `microdnf` / `dnf` / `yum install -y …` (first one found)

The install is **best-effort**: if the package manager is missing, the network is unreachable, or the container lacks permissions, the pre-script logs a warning and continues — the affected sections are simply omitted from the CSV. Empty tool output (for example, `dmesg` in a container without `CAP_SYSLOG`, or `dmidecode` without `/dev/mem` access) is also handled gracefully — the section is skipped and the rest of the CSV still parses.

**Examples:**

```bash
# Default (lite): low overhead, works in any ROCm/CUDA base image
madengine run --tags model

# Full: include hardware/BIOS/dmesg/amdgpu modinfo
madengine run --tags model \
  --additional-context '{"rocenv_mode": "full"}'

# CentOS guest with full mode (auto-install uses microdnf/dnf/yum)
madengine run --tags model \
  --additional-context '{"guest_os": "CENTOS", "rocenv_mode": "full"}'

# Skip system-env collection entirely (e.g. GPU-binding smoke tests)
madengine run --tags model \
  --additional-context '{"generate_sys_env_details": false}'
```

`guest_os` from `--additional-context` (default `UBUNTU`) controls which package manager is used. The same value is also exported into the container as `MAD_GUEST_OS`, so the pre-script picks the correct package manager without re-detecting from `/etc/os-release`.

Unknown `rocenv_mode` values fall back to `lite` with a warning.

## Basic Configuration

**gpu_vendor** (case-insensitive):
- `"AMD"` - AMD ROCm GPUs
- `"NVIDIA"` - NVIDIA CUDA GPUs

**guest_os** (case-insensitive):
- `"UBUNTU"` - Ubuntu Linux
- `"CENTOS"` - CentOS Linux

### ROCm path (run only)

**Host** (where `madengine` runs validation): by default, the ROCm root is **auto-detected** (traditional `/opt/rocm`, [TheRock](https://github.com/ROCm/TheRock) `rocm-sdk` / manifest layout, or `ROCM_PATH`-like env hints). Set `MAD_AUTO_ROCM_PATH=0` to skip auto and use only legacy resolution (`ROCM_PATH` then `/opt/rocm`).

**Overrides** (recommended for CI):

- **Additional context (host):** top-level `"MAD_ROCM_PATH": "/path/to/host/rocm"` — controls where madengine looks for host GPU tools (`rocminfo`, `amd-smi`, etc.).
- **Additional context (container):** `"docker_env_vars": { "ROCM_PATH": "/path/inside/image" }` — sets the in-container `ROCM_PATH` for Docker runs. If omitted, at `run` time madengine uses the image OCI `Env` (`ROCM_PATH` / `ROCM_HOME`) if present, then an in-container probe, then defaults to `/opt/rocm`. The host-resolved path is **not** mirrored into the container.

These two keys are independent, allowing host and container to use different ROCm installations without confusion.

Precedence (host): top-level `MAD_ROCM_PATH` → auto-detect (unless disabled) → `ROCM_PATH` → `/opt/rocm`.

Precedence (container, **local Docker `run`**, **AMD**): explicit `ROCM_PATH` in `docker_env_vars` → image OCI `Env` (`ROCM_PATH` / `ROCM_HOME`) → in-image probe → default `/opt/rocm` with a warning. Implemented in `ContainerRunner.run_container` after the run image is resolved.

This applies to the run phase; build uses build-only context (no GPU detection) but still honors `MAD_ROCM_PATH` in context when set.

At the start of each container run, a **Run Phase Environment** table is printed showing host vs container installation type (`apt install` or `therock`), ROCm/CUDA root, and version side-by-side. See [Run phase environment table](usage.md#run-phase-environment-table).

## Build Configuration

### Batch Manifest

Use batch manifest files for selective builds with per-model configuration:

```bash
madengine build --batch-manifest batch.json \
  --registry my-registry.com \
  --additional-context-file config.json
```

**Batch manifest structure** (`batch.json`):

```json
[
  {
    "model_name": "model1",
    "build_new": true,
    "registry": "registry1.io",
    "registry_image": "namespace/model1"
  },
  {
    "model_name": "model2",
    "build_new": false,
    "registry": "registry2.io",
    "registry_image": "namespace/model2"
  }
]
```

**Fields:**
- `model_name` (string, required): Model tag to include
- `build_new` (boolean, optional, default: `false`): Whether to build this model
  - `true`: Build the model from source
  - `false`: Reference existing image without rebuilding
- `registry` (string, optional): Per-model registry override
- `registry_image` (string, optional): Custom registry image name/namespace

**Key Behaviors:**
- Only models with `"build_new": true` are built
- Models with `"build_new": false` are included in output manifest without building
- Per-model `registry` overrides the global `--registry` flag
- Cannot use `--batch-manifest` and `--tags` together (mutually exclusive)

**Use Case - CI/CD Incremental Builds:**

```json
[
  {"model_name": "changed_model", "build_new": true},
  {"model_name": "stable_model1", "build_new": false},
  {"model_name": "stable_model2", "build_new": false}
]
```

This allows you to rebuild only changed models while maintaining references to existing stable images in a single manifest.

## Docker Configuration

### Environment Variables

Pass environment variables to containers:

```json
{
  "docker_env_vars": {
    "HSA_ENABLE_SDMA": "0",
    "PYTORCH_TUNABLEOP_ENABLED": "1",
    "NCCL_DEBUG": "INFO"
  }
}
```

### Pre-Built Container Images

`MAD_CONTAINER_IMAGE` runs the model in an image you already have, **skipping the
build phase entirely**. madengine validates the image exists locally (pulling it
if not) and writes a synthetic `build_manifest.json` for it:

```bash
madengine run --tags my_model \
  --additional-context "{'MAD_CONTAINER_IMAGE': 'rocm/pytorch:custom-tag'}"
```

`--tags` is required in this mode — without it madengine has no models to map
onto the image and fails with a configuration error. The build summary marks
those models skipped and prints `Build skipped: using pre-built image …`.
Note this is an `--additional-context` key, not an environment variable.

On Kubernetes the same reference is what the cluster pulls (`registry_image`
is set to that name). A tag that exists only in the local Docker daemon is
not visible to the cluster.

### Custom Base Image

To keep the normal build but change the image the Dockerfile's `FROM` line
resolves to, override `BASE_DOCKER` as a build argument:

```json
{
  "docker_build_arg": {
    "BASE_DOCKER": "rocm/pytorch:rocm6.1_ubuntu22.04_py3.10"
  }
}
```

### Build Arguments

Pass build-time variables:

```json
{
  "docker_build_arg": {
    "ROCM_VERSION": "6.1",
    "PYTHON_VERSION": "3.10",
    "CUSTOM_ARG": "value"
  }
}
```

A model can also declare its own `docker_build_arg` in its `models.json` entry, so
build-time pins live with the model instead of on every command line:

```json
{
  "name": "my_model",
  "dockerfile": "docker/my_model",
  "tags": ["my_model"],
  "docker_build_arg": {
    "VLLM_REPO": "https://github.com/myorg/vllm.git",
    "VLLM_REF": "d723eb305eb78d1bda0ed357b2b54cc29487221f"
  }
}
```

Each model's args apply only to its own build, so models built in the same
invocation can pin different values. `--additional-context` overrides the model
entry for the same key, so an operator can still redirect a build without editing
`models.json`.

### Declarative Image Spec (`image_spec`)

Instead of pointing at a hand-written Dockerfile, a workload can describe its
image. Two files in the MAD checkout carry it:

- `compat/rocm.yaml`, the **compatibility matrix**: the ROCm releases, wheel
  indexes and component builds MAD authorizes. A component build is keyed
  `<version>@<origin>`, because the same version exists as different builds,
  one per framework stack. Each entry installs as an exact wheel (`url`), a pip
  `requirement` against a named index, or a pinned `source` build (repo, commit,
  cherry-picks, steps), and lists what it `requires`, any dependencies it
  deliberately leaves out (`exclude`, with a reason), `env`, `system_packages`,
  and the `python`/`gpu_arch` it is built for.
- `scripts/<dir>/image_spec.yaml`, next to the folder's `models.json`: the
  **workload's spec**. What it selects is what that workload is locked to.

```yaml
# scripts/vllm/image_spec.yaml
rocm: "10.1"
python: "3.14"
components:
  vllm: "0.29.1.dev0+rocm10.1.0.g98dff2a81.d20261002@frameworks-vllm"
```

A card opts in by referencing the folder's spec with OmegaConf and may override
any part of it; `${compat...}` reaches the matrix. Cards with a `dockerfile`
are unchanged:

```json
"image_spec": "${image_spec}"
"image_spec": {"extends": "${image_spec}", "gpu_arch": "gfx942"}
```

**Installation order.** madengine adds every authorized build that the
selection requires (here torch, amd-aiter and flash-attn, which vllm requires,
and ROCm, which torch requires), checks each requirement against the selected
builds, and orders all of them so every component installs after what it
requires; independent components keep the spec's order. The generated
Dockerfile (under `.madengine/build/`) has one layer per component in that
order, so changing one selection rebuilds only from that layer. Resolution
fails before any build when a selection is not authorized, a requirement has
no authorized build, a selected build does not satisfy a requirement, the
python or gpu_arch does not match, or requirements form a cycle. To force a
relative order, list components in `order` (for example
`order: [amd-aiter, flash-attn]`); it is added to the dependency order, so an
`order` that contradicts a requirement fails as a cycle.

| Spec key | Meaning |
|-----|---------|
| `rocm` | ROCm release from the matrix (installed as TheRock wheels), or omit when the base image provides ROCm |
| `python` | Python for a venv at `/opt/mad/venv`; omit to use the base image's python. Required when the spec has no `base` (the bare OS image has no python or pip): resolution fails with a message saying so |
| `components` | Mapping of component name to authorized build key; a full entry instead of a key is allowed and marked not authorized (its wheel metadata is checked before building) |
| `order` | Component names that must install in this relative order, on top of the dependency order |
| `base` | Base image (default: the matrix's `bare_os_base`, which needs `python` set) |
| `gpu_arch` | Target, default `MAD_SYSTEM_GPU_ARCHITECTURE`; selects TheRock `device-<gfx>` extras (`device-all` when unset) |
| `env`, `setup`, `system_packages` | Workload environment, shell run before apt, extra apt packages |
| `copy` | Files from the build context (`docker/`) put into the image before the components: `[{from: di/check.py, to: /opt/mad/check.py}]` |
| `finish` | Shell run after every component (checks, cleanup), before the stack is recorded |

`base` may also be a map, one image per GPU architecture (for example a digest
each): `base: {gfx942: rocm/x@sha256:..., gfx950: rocm/y@sha256:...}`. Anything
else that differs per GPU goes under `variants.<gfx>`, laid over the spec for that
architecture (mappings merged, `null` removing a key), e.g. a component only one
GPU needs: `variants: {gfx942: {components: {mori: "158c7e83@sglang"}}}`.

A card with an `image_spec` is built with the `./docker` context (what the
generated Dockerfile copies from: `patches/`, `copy` files), whatever its
`dockercontext` says for its hand-written Dockerfile.

**Pinned source stacks.** A `source` build may carry `patches`: changes that
are not upstream yet, as files under `docker/patches/` with their digest,
applied after the checkout (and cherry-picks and submodules):

```yaml
components:
  vllm:
    "0.11+kimi-k3@di":
      source:
        repo: https://github.com/vllm-project/vllm.git
        commit: 9a7ae4b80866a322678ece31ca2854d9a174ab8d
        patches:
          - {file: vllm/kimi-k3.patch, sha256: 182bb436..., upstream: not yet proposed}
        steps: ["pip install --no-deps --no-build-isolation -v ."]
      capabilities:          # what this build runs per GPU (read by MAD's recipe check)
        gfx942: {weights: [bf16, fp8_e4m3fnuz, int4_g32], convert: {mxfp4: int4_g32}}
```

The digest is checked in the image before the patch is applied. A source may
check out only part of a large repository (`sparse: [projects/rocshmem]`, which
also skips submodules unless `submodules: true`). A build that is neither a wheel
nor a repository (a vendor wheel with its own checks, a tarball) is a `run` entry:
a list of shell steps, run in order like a source build's steps. A build entry
may also carry `capabilities` (formats it runs or converts per GPU) and a
`fork_commit` (the fork commit the patches reproduce); madengine does not read
them, MAD's recipe check does.

**Named specs.** `compat/images/<name>.yaml` holds specs shared by several
workloads; a named spec may itself `extends: ${images.<other>}` (what several
stacks share, once); a card reaches one with `${images.<name>}`, for example
`"image_spec": {"extends": "${images.vllm-kimi-k3}", "gpu_arch": "gfx950"}`.

**Build on compute.** `madengine build --build-on-compute` builds a spec card from the same generated Dockerfile and records its `build_plan` in the manifest. madengine writes the Dockerfile under `.madengine/build/` of the directory it runs in, so the compute node must share that directory (as it does for the build script).

**Offline and the compat matrix.** A plan with an `exclude` reads the wheels' METADATA over HTTP to list their dependencies; the result is reused for the rest of the process, and an unreachable index fails resolution with an `ImageSpecError` naming the cause. A `compat/rocm.yaml` that cannot be parsed or has the wrong shape (a release without a known `index`, a build naming an unknown index, `exclude`, `requires` or `source` of the wrong type) fails the same way, naming the file and the entry.

**Precedence.** Generated or backend build args are the lowest layer: the
card's `docker_build_arg`, then `--additional-context` `docker_build_arg`,
still win. A context `image_spec` is deep-merged over the card's for one run.

**What gets recorded.** Each spec-built image in `build_manifest.json` carries
`build_plan` (spec, resolved components and order, what was pulled in and why,
excludes, digest, `overridden_args`) and `image_info` (installed versions, read
from `/opt/mad/build_info.json`). Set `"image_probe": true` to record
`image_info` for images from hand-written Dockerfiles too, and `base_info` for
their base image; it runs `python3` once in each and is off by default.
`image_info` holds the Python packages and, for a package installed from a VCS
URL, the commit it was built from (`sources`).

**From builds to the matrix.** The build manifest is the specific instance: every image's stack
(`image_info`; `"image_probe": true` for hand-written Dockerfiles, with their base's `base_info`)
and its base. `madengine build --emit-config DIR` writes each card's configuration in its
generalized form, and generalizing the image is part of it. The card's file carries `image.spec`:
the image placed under the named stack (`compat/images/`) it is closest to, as
`extends: ${images.<stack>}` and only what differs -- so it inherits what that stack holds and a
probe cannot read (native libraries); an image that is a stack is just its reference. What the
image added to its base is matched to the matrix's builds by version, or for a source build by its
commit (recorded, or in a `+g<sha>` version). `image.unresolved` lists what needs a person: a
source build at a commit the matrix lacks (with a draft entry, from the matrix's build of that
repository), a version no index serves, a requirement a working stack contradicts. The general
facts the matrix lacks -- a build for each new version an authorized index serves, with its
requirements on components the matrix knows less those the working run contradicts -- are merged
into `DIR/compat/rocm.yaml`, a copy of the matrix with its comments, for the PR of whoever made the
run. A stack the matrix already covers adds nothing.

**From an existing image to a spec.** `madengine stack infer IMAGE --base
BASE -o scripts/<dir>/image_spec.yaml` reads what the image added on top of its
base, selects the authorized builds that match, and lists what compat has no
build for yet (custom builds such as `+rocm`/`+g<sha>` versions, or components
at a version compat does not authorize). Saved `image_info` JSON can replace
the live images (`--image-info`, `--base-info`). Building the draft and reading
its `image_info` back closes the loop.

**Preview without building.** `madengine build --tags my_model --explain`
prints the Dockerfile and resolved plan for each selected model.
`madengine stack show|check|diff|harvest` inspects specs and indexes (see the
CLI reference).

### Mount Host Directories

Mount host directories inside containers:

```json
{
  "docker_mounts": {
    "/data-inside-container": "/data-on-host",
    "/models": "/home/user/models"
  }
}
```

### Select GPUs and CPUs

Specify GPU and CPU subsets:

```json
{
  "docker_gpus": "0,2-4,7",
  "docker_cpus": "0-15,32-47"
}
```

Format: Comma-separated list with hyphen ranges.

## Performance Configuration

### Timeout Settings

Set a per-model timeout (seconds) in `models.json`. Omit the field to get the
7200s (2 hour) default. Use `0` (or any non-positive value) to run the model
without a timeout:

```json
{
  "timeout": 7200
}
```

Or use the command-line option, which overrides the model's timeout:

```bash
madengine run --tags model --timeout 7200
```

Full precedence rules, including the `-1` sentinel and how the timeout is
applied on SLURM and Kubernetes, are in
[Usage — Custom Timeouts](usage.md#custom-timeouts).

### Local Data Mirroring

Force local data caching:

```json
{
  "mirrorlocal": "/tmp/local_mirror"
}
```

Or use command-line option:

```bash
madengine run --tags model --force-mirror-local /tmp/mirror
```

## Kubernetes Deployment

### Minimal Configuration

```json
{
  "k8s": {
    "gpu_count": 1
  }
}
```

Automatically applies (see presets under `src/madengine/deployment/presets/k8s/`):
- Namespace: `default`
- Resource limits based on GPU count
- Image pull policy: `Always` (base default)
- Service account: `default`
- GPU vendor detection from context
- `k8s.secrets` defaults (see below)

### Full Configuration

```json
{
  "k8s": {
    "gpu_count": 2,
    "namespace": "ml-team",
    "gpu_vendor": "AMD",
    "memory": "32Gi",
    "memory_limit": "64Gi",
    "cpu": "16",
    "cpu_limit": "32",
    "image_pull_policy": "Always",
    "ttl_seconds_after_finished": null,
    "allow_privileged_profiling": null,
    "secrets": {
      "strategy": "from_local_credentials",
      "image_pull_secret_names": ["my-registry-secret"],
      "runtime_secret_name": null
    }
  }
}
```

**K8s Options:**
- `gpu_count` - Number of GPUs (required)
- `namespace` - Kubernetes namespace (default: `default`)
- `gpu_vendor` - GPU vendor override (auto-detected from context)
- `memory` - Memory request (default: auto-scaled by GPU count)
- `memory_limit` - Memory limit (default: 2× memory request)
- `cpu` - CPU cores request (default: auto-scaled by GPU count)
- `cpu_limit` - CPU cores limit (default: 2× CPU request)
- `image_pull_policy` - `Always`, `IfNotPresent`, or `Never`
- `ttl_seconds_after_finished` - Optional Job TTL in seconds (auto-delete finished Job); `null` to omit
- `allow_privileged_profiling` - `null` means enable elevated `securityContext` when tools/profiling are configured; `true`/`false` to force
- `secrets.strategy` - `from_local_credentials` (default): create `Secret` objects from local `credential.json` at deploy time; `existing`: only reference pre-created Secrets; `omit`: no runtime Secret from client
- `secrets.image_pull_secret_names` - Pull secret names referenced on the pod (`imagePullSecrets`). Default is `["dockerhub-rocm"]` (the Docker Hub secret in the `default` namespace). Merged with any secret created from `credential.json` when using `from_local_credentials`. Replace the list to use different secrets.
- `secrets.runtime_secret_name` - Required for `existing` (pre-created opaque Secret with key `credential.json`); optional for `omit` if you still mount a runtime Secret

**Cluster and scheduling keys:**
- `kubeconfig` - Path to kubeconfig (default: `$KUBECONFIG`, else `~/.kube/config`; in-cluster when neither exists)
- `context` - kubeconfig context to deploy to (default: the file's current context). Must exist in the file; madengine refuses rather than fall back to another. The Python client and every `kubectl` call madengine makes use this same file and context.
- `gpu_count`, `volumes`, `extra_resources`, `security_context`, `shm_size`, `include_script_dirs` - for `slurm_multi` cards; see [deployment.md](deployment.md#slurm_multi-cards-on-kubernetes)
- `gpu_resource_name` - GPU resource name (default: `amd.com/gpu`; use `nvidia.com/gpu` for NVIDIA)
- `node_selector` - Label selectors for pod placement (default: `{}`)
- `tolerations` - Tolerations for tainted nodes (default: `[]`)
- `backoff_limit` - Job retry attempts before marking failed (default: `3`)
- `output_dir` - Directory for generated manifests (default: `./k8s_manifests`)

**Storage keys:**
- `data_pvc` - Name of an existing PVC to use for data, skipping auto-creation
- `storage_class` - Broad fallback StorageClass for both the shared-data PVC and the single-node results PVC
- `nfs_storage_class` / `data_storage_class` - RWX class for shared data and multi-node results
- `single_node_results_storage_class` / `multi_node_results_storage_class` - Fine-grained results-PVC overrides (`local_path_storage_class` is the ReadWriteOnce class for a single-node claim and for a per-pod volume)
- `results_layout` / `data_layout` - `auto` (default), `shared`, or `per_pod`. `auto` uses one ReadWriteMany claim when that StorageClass can serve it, and a ReadWriteOnce volume on each pod when it cannot. An existing `madengine-shared-data` claim that is not ReadWriteMany is left in the cluster and not mounted.
- `results_storage_size` / `data_storage_size` - PVC sizes (defaults: `10Gi` / `100Gi`)
- `recreate_shared_data_pvc` - Delete and recreate `madengine-shared-data` before use. **Destroys existing data** — back up first; intended for migrating an RWO PVC to RWX

With `results_layout: auto`, a multi-node job does not require ReadWriteMany storage. When the shared class cannot serve the job, each pod uses a local disk and performance rows are copied from pod logs. A shared-volume copy is preferred when it is present. The full key reference, PVC access-mode matrix, and preset defaults are in [examples/k8s-configs/README.md](../examples/k8s-configs/README.md).

### Multi-Node Kubernetes

```json
{
  "k8s": {
    "gpu_count": 8
  },
  "distributed": {
    "launcher": "torchrun",
    "nnodes": 2,
    "nproc_per_node": 4
  }
}
```

See [`examples/configs/templates/k8s.yaml`](../examples/configs/templates/k8s.yaml) for the complete annotated YAML template, or [`examples/configs/demo/k8s/`](../examples/configs/demo/k8s/) for ready-to-run examples.

## SLURM Deployment

### Basic Configuration

```json
{
  "slurm": {
    "partition": "gpu",
    "gpus_per_node": 4,
    "time": "02:00:00"
  }
}
```

### Full Configuration

```json
{
  "slurm": {
    "partition": "gpu",
    "account": "research_group",
    "qos": "normal",
    "gpus_per_node": 8,
    "nodes": 2,
    "nodelist": "node01,node02",
    "time": "24:00:00",
    "exclusive": true,
    "constraint": "mi300x",
    "exclude": "node07,node09",
    "modules": ["rocm/6.2"],
    "network_interface": "ib0",
    "output_dir": "./slurm_results"
  }
}
```

**Note:** `nodelist` is optional; omit it to let SLURM choose nodes. When set, the job runs only on the listed nodes and node health preflight is skipped.

**SLURM Options:**
- `partition` - SLURM partition name (required)
- `account` - Billing account
- `qos` - Quality of Service
- `gpus_per_node` - GPUs per node (default: 8)
- `nodes` - Number of nodes (default: 1)
- `nodelist` - Comma-separated node names to run on (e.g. `"node01,node02"`); when set, job is restricted to these nodes and automatic node health preflight is skipped
- `reservation` - SLURM reservation name; forwarded to srun health/cleanup commands and SBATCH directives
- `exclusive` - Exclusive node access (default: `true`)
- `time` - Wall time limit HH:MM:SS (default: `24:00:00`)
- `constraint` - SBATCH `--constraint` feature expression
- `exclude` - Comma-separated nodes to exclude; node health preflight appends to this list
- `modules` - Array of environment modules to `module load` in the job (default: `[]`)
- `network_interface` - Interface exported as `NCCL_SOCKET_IFNAME` / `GLOO_SOCKET_IFNAME` (e.g. `ib0`)
- `output_dir` - Directory for SLURM `.out`/`.err` files (default: `./slurm_results`)
- `gpu_arch` - GPU architecture of the compute nodes (e.g. `"gfx942"`), used to enforce a model card's `skip_gpu_arch` before submission. madengine runs on the login node, which has no GPUs, so when this is unset it probes one node of `partition` with `srun ... rocminfo` (waiting up to `node_check_timeout`). If the probe cannot run, the model is submitted anyway with a warning that `skip_gpu_arch` was not enforced. `--disable-skip-gpu-arch` bypasses the check and the probe.
- `skip_gpus_directive` - Omit the `#SBATCH --gpus-per-node` directive (default: `false`). Set `true` on clusters that expose no GPU GRES and reject any job script carrying it; allocation then relies on `exclusive` / `nproc_per_node`.

Node health preflight, shared-storage, and results-collection keys (`enable_node_check`,
`auto_cleanup_nodes`, `allow_submit_without_clean_nodes`, `verbose_node_check`,
`shared_workspace`, `results_dir`) are documented in
[examples/slurm-configs/README.md](../examples/slurm-configs/README.md).

Job-local workspaces are separate from `output_dir`. A single-node job uses
`$SLURM_TMPDIR/madengine_job_<job id>` (or `/tmp/madengine_job_<job id>`). A
multi-node task uses `madengine_job_<job tag>_node_<rank>` under the same root;
inside an existing allocation the tag also carries a per-run suffix. A
multi-node task deletes its workspace after a successful artifact copy and
keeps it when the task fails or the copy is incomplete. A later job on that
node deletes this user's `madengine_job_*` directories older than 7 days when
`squeue -u` succeeds and the job id is no longer listed. See
[Running inside salloc](deployment.md#running-inside-salloc).

### Multi-Node SLURM

```json
{
  "slurm": {
    "partition": "gpu",
    "nodes": 4,
    "gpus_per_node": 8,
    "time": "48:00:00"
  },
  "distributed": {
    "launcher": "torchrun",
    "nnodes": 4,
    "nproc_per_node": 8
  }
}
```

See [`examples/configs/templates/slurm.yaml`](../examples/configs/templates/slurm.yaml) for the complete annotated YAML template, or [`examples/configs/demo/slurm/`](../examples/configs/demo/slurm/) for ready-to-run examples.

## Bare-Metal Execution

`"platform": "bare_metal"` runs the model on this machine inside a conda, mamba, or micromamba prefix. Omitted `platform` stays Docker. Conda settings live in a `conda` object. A top-level `bare_metal` key is rejected.

```json
{
  "platform": "bare_metal",
  "conda": {
    "conda_bin": "/path/to/micromamba",
    "reuse_env": true
  }
}
```

The card supplies `conda_env`, `python_version`, `environment_file`, `requirements_file`, `setup_script`, and an optional `rocm` wheel install. A matching key in `conda` overrides the card for that invocation. Prefixes are created under `~/.cache/madengine/envs` unless `conda.env_root` is set. `n_gpus: "-1"` is exported as a positive `MAD_RUNTIME_NGPUS`. The result row records `platform=bare_metal`, `deployment_type=local`, and the card's `distributed.launcher`.

Bare metal cannot be combined with `slurm`, `k8s`, `kubernetes`, or `llm_d`. The full field list, GPU masking, dependency stamp, and result columns are in [bare-metal.md](bare-metal.md).

## llm-d Deployment

Adding an `llm_d` key benchmarks a [llm-d](https://github.com/llm-d/llm-d) inference
stack. The config also carries a `k8s` block, which configures the benchmark-client Job;
`llm_d` is checked first during target inference, so it wins.

**Attach mode** — benchmark a stack that already exists:

```json
{
  "k8s": {"namespace": "llm-d-bench", "gpu_count": 0},
  "llm_d": {
    "endpoint_url": "http://llm-d-inference-gateway.llm-d-bench.svc.cluster.local:80",
    "model": {"name": "Qwen/Qwen3-32B"}
  }
}
```

**Managed mode** — madengine installs the stack with `helm` and removes it afterwards:

```json
{
  "k8s": {"namespace": "llm-d-bench", "gpu_count": 0},
  "llm_d": {
    "model": {"uri": "hf://Qwen/Qwen3-32B", "name": "Qwen/Qwen3-32B", "size": "80Gi", "hf_token_secret": "hf-token"},
    "prefill": {"replicas": 2, "tensor_parallel": 8, "gpu_count": 8},
    "decode": {"replicas": 1, "tensor_parallel": 8, "gpu_count": 8},
    "charts": {
      "infra": {"version": "<pin>"},
      "gaie": {"version": "<pin>"},
      "modelservice": {"version": "<pin>"}
    }
  }
}
```

When the MAD card has `--model_repo`, you can omit `model.name` / `model.hf_repo` and
madengine fills them from the card; if you set them, they must match that id exactly.
`perf.csv` records `deployment_type=llm-d`, `launcher=vllm`, and
`serving_mode=disaggregated|aggregated` (also the CLI Mode column). A card's
`multiple_results` CSV is preferred over log `performance:` lines.

Managed mode requires `helm` on `PATH`, Gateway API + Inference Extension CRDs, and
**pinned chart versions** — it refuses to run on a floating version. Set
`llm_d.dry_run: true` to render the values and `helm template` output without installing
anything.

The full key reference, reliability behaviour and troubleshooting are in
[llm-d.md](llm-d.md); ready-made configs are in
[examples/llm-d-configs/](../examples/llm-d-configs/).

## Distributed Training

### Launcher Configuration

```json
{
  "distributed": {
    "launcher": "torchrun",
    "nnodes": 2,
    "nproc_per_node": 4,
    "master_port": 29500
  }
}
```

> **YAML config note**: When using `--config`, you must also set `distributed.enabled: true` explicitly. The default config loads `launcher: none` which sets `enabled: false`; setting a launcher alone does not override it.

**Launcher Options:**
- `launcher` - Framework name (required)
- `nnodes` - Number of nodes
- `nproc_per_node` - Processes/GPUs per node
- `master_port` - Master communication port (default: 29500). SLURM also reads `port`; when both are set, `port` wins. Kubernetes reads `launcher.master_port`, then `distributed.master_port`, then `distributed.port`.

**Supported Launchers:**
- `torchrun` - PyTorch DDP/FSDP
- `deepspeed` - ZeRO optimization
- `megatron-lm` - Large transformers (K8s + SLURM)
- `torchtitan` - LLM pre-training
- `primus` - Primus unified pretrain
- `vllm` - LLM inference
- `sglang` - Structured generation
- `sglang-disagg` - Disaggregated SGLang
- `slurm_multi` / `slurm-multi` - Self-managed multi-container topologies (SLURM, or Kubernetes: see [deployment.md](deployment.md#slurm_multi-cards-on-kubernetes))

See [Launchers Guide](launchers.md) for details.

### TorchTitan Configuration

```json
{
  "distributed": {
    "launcher": "torchtitan",
    "nnodes": 4,
    "nproc_per_node": 8
  },
  "env_vars": {
    "TORCHTITAN_TENSOR_PARALLEL_SIZE": "8",
    "TORCHTITAN_PIPELINE_PARALLEL_SIZE": "4",
    "TORCHTITAN_FSDP_ENABLED": "1"
  }
}
```

### vLLM Configuration

```json
{
  "distributed": {
    "launcher": "vllm",
    "nnodes": 2,
    "nproc_per_node": 4
  }
}
```

`nproc_per_node` is exported into the container as `VLLM_TENSOR_PARALLEL_SIZE`; there is no separate `vllm.*` config block for tensor/pipeline parallel sizing.

## Profiling Configuration

### Basic Profiling

```json
{
  "tools": [
    {"name": "rocprof"}
  ]
}
```

### Custom Tool Configuration

```json
{
  "tools": [
    {
      "name": "rocprof",
      "cmd": "rocprof --timestamp on",
      "env_vars": {
        "NCCL_DEBUG": "INFO"
      }
    }
  ]
}
```

### Multiple Tools (Stackable)

```json
{
  "tools": [
    {"name": "rocprof"},
    {"name": "miopen_trace"},
    {"name": "rocblas_trace"}
  ]
}
```

**Available Tools:**
- `rocprof` - GPU profiling
- `rpd` - ROCm Profiler Data
- `rocblas_trace` - rocBLAS library tracing
- `miopen_trace` - MIOpen library tracing
- `tensile_trace` - Tensile library tracing
- `rccl_trace` - RCCL communication tracing
- `gpu_info_power_profiler` - Power consumption profiling
- `gpu_info_vram_profiler` - VRAM usage profiling

See [Profiling Guide](profiling.md) for details.

## Pre/Post Execution Scripts

Run scripts before and after model execution:

```json
{
  "pre_scripts": [
    {
      "path": "scripts/common/pre_scripts/setup.sh",
      "args": "-v"
    }
  ],
  "encapsulate_script": "scripts/common/wrapper.sh",
  "post_scripts": [
    {
      "path": "scripts/common/post_scripts/cleanup.sh",
      "args": "-r"
    }
  ]
}
```

## Model Arguments

Pass arguments to model execution script:

```json
{
  "model_args": "--model_name_or_path bigscience/bloom --batch_size 32"
}
```

## Data Provider Configuration

Configure in `data.json` (MAD package root):

```json
{
  "model_data": {
    "nas": {"path": "/home/datum", "mirrorlocal": "/tmp/local_mirror"},
    "minio": {"path": "s3://datasets/datum"},
    "aws": {"path": "s3://datasets/datum"}
  }
}
```

## Credential Configuration

Configure in `credential.json` (MAD package root):

```json
{
  "dockerhub": {
    "username": "your_username",
    "password": "your_token",
    "repository": "myorg"
  },
  "PUBLIC_GITHUB_ROCM_KEY": {
    "username": "github_username",
    "token": "github_token"
  },
  "MAD_AWS_S3": {
    "USERNAME": "aws_access_key",
    "PASSWORD": "aws_secret_key"
  }
}
```

### Environment Variable Override

```bash
export MAD_DOCKERHUB_USER=myusername
export MAD_DOCKERHUB_PASSWORD=mytoken
export MAD_DOCKERHUB_REPO=myorg
```

### Registry Authentication

madengine reuses an existing `docker login` — including an organization access
token (OAT) — rather than requiring credentials to be duplicated into
`credential.json`. Ambient credentials are read from
`${DOCKER_CONFIG:-~/.docker}/config.json` exactly as the Docker CLI reads them,
covering `auths` entries, `credHelpers`, and `credsStore`.

Blank values are treated as **not configured**, not as credentials. A placeholder
entry such as `{"username": "", "password": ""}` will never override or break a
working `docker login`.

| Existing `docker login` | Credentials in `credential.json` / env | Behavior |
|---|---|---|
| no  | yes (non-blank) | `docker login` with the configured credentials |
| yes | yes (non-blank) | `docker login` with the configured credentials (explicit wins) |
| yes | absent or blank | Reuse the existing login; no `docker login` is run |
| no  | absent or blank | Push fails with an actionable error; pull warns and continues |

Before `docker build`, madengine logs in to the base image's registry only when
that registry has no existing login and usable credentials are configured, so a
node authenticated with an OAT is never re-authenticated.

Relevant environment variables:

- `DOCKER_CONFIG` — directory holding `config.json` (default `~/.docker`)
- `MAD_SKIP_DOCKER_LOGIN=1` — never run `docker login`; always defer to the
  credentials the machine already has

If a base image pull is denied, madengine distinguishes the two causes:
credentials were rejected (authentication — supply credentials or run
`docker login`), versus credentials were accepted but the registry granted no
pull scope for that repository (`insufficient_scope` — an authorization problem,
where the access token needs to be scoped to the repository and re-running
`docker login` will not help).

## Configuration Priority

For Kubernetes/SLURM deployments:
1. CLI overrides (`--additional-context`) - Highest
2. User config file (`--additional-context-file`)
3. Profile presets (single-gpu/multi-gpu/multi-node)
4. GPU vendor presets (AMD/NVIDIA optimizations)
5. Base defaults (k8s/defaults.json; llm-d layers `llm-d/defaults.json` beneath these)
6. Environment variables
7. Built-in fallbacks - Lowest

Layers merge key by key: a nested object in a higher layer overrides only the keys it names.
So a file that describes a cluster and a command-line string that describes one run combine
into both:

```bash
# cluster.json: {"slurm": {"partition": "amd-rccl", "gpus_per_node": 8, "exclusive": true}}
madengine run --tags model --additional-context-file cluster.json \
    --additional-context '{"slurm": {"nodes": 4, "time": "06:00:00"}}'
# -> slurm: partition amd-rccl, gpus_per_node 8, exclusive, nodes 4, time 06:00:00
```

`madengine build` and `madengine run` accept the two options together and combine them the
same way.

## Complete Examples

### Local GPU Development

```json
{
  "gpu_vendor": "AMD",
  "guest_os": "UBUNTU",
  "docker_gpus": "0",
  "docker_env_vars": {
    "PYTORCH_TUNABLEOP_ENABLED": "1"
  }
}
```

### Bare metal (conda, no Docker)

```json
{
  "platform": "bare_metal",
  "conda": {
    "conda_bin": "/path/to/micromamba",
    "reuse_env": true
  }
}
```

See [bare-metal.md](bare-metal.md) for the card fields, `MAD_RUNTIME_NGPUS`, and the result columns.

### Kubernetes Single-GPU

```json
{
  "k8s": {
    "gpu_count": 1,
    "namespace": "dev"
  }
}
```

### Kubernetes Multi-GPU Training

```json
{
  "k8s": {
    "gpu_count": 4,
    "memory": "64Gi",
    "cpu": "32"
  },
  "distributed": {
    "launcher": "torchrun",
    "nnodes": 1,
    "nproc_per_node": 4
  }
}
```

### SLURM Multi-Node

```json
{
  "slurm": {
    "partition": "gpu",
    "nodes": 8,
    "gpus_per_node": 8,
    "time": "72:00:00",
    "account": "research_proj"
  },
  "distributed": {
    "launcher": "deepspeed",
    "nnodes": 8,
    "nproc_per_node": 8
  }
}
```

### Production with Profiling

```json
{
  "k8s": {
    "gpu_count": 2,
    "namespace": "production",
    "memory": "32Gi"
  },
  "tools": [
    {"name": "rocprof"},
    {"name": "gpu_info_power_profiler"}
  ],
  "docker_env_vars": {
    "NCCL_DEBUG": "INFO",
    "PYTORCH_TUNABLEOP_ENABLED": "1"
  }
}
```

## Troubleshooting

### Configuration Not Applied

```bash
# Verify configuration is valid JSON
python -m json.tool config.json

# Use verbose logging
madengine run --tags model \
  --additional-context-file config.json \
  --verbose
```

### Environment Variables Not Set

```bash
# Check environment variables
env | grep MAD

# Verify Docker receives env vars
docker inspect container_name | grep -A 10 Env
```

### GPU Vendor Auto-Detection

madengine auto-detects GPU vendor if not specified:
- Looks for ROCm drivers → AMD
- Looks for CUDA drivers → NVIDIA
- Falls back to configuration or fails

Override with explicit configuration:

```json
{
  "gpu_vendor": "AMD"
}
```

## Best Practices

1. **Use configuration files** for complex settings
2. **Start with minimal configs** and add as needed
3. **Validate JSON syntax** before running
4. **Use environment variables** for sensitive data
5. **Test locally first** before deploying
6. **Enable verbose logging** when debugging
7. **Document custom configurations** for team use

## Next Steps

- [Usage Guide](usage.md) - Using madengine commands
- [Deployment Guide](deployment.md) - Deploy to clusters
- [Profiling Guide](profiling.md) - Performance analysis
- [Launchers Guide](launchers.md) - Distributed training frameworks

