"""Compose a workload's image from its image_spec and the authorized matrix.

The compatibility matrix (``compat/rocm.yaml`` in the MAD checkout) lists what
MAD supports: ROCm releases, wheel indexes, and every component build the team
has authorized, keyed by name and build. A build key is ``<version>@<origin>``
when the same version exists as different builds (one per framework stack)::

    components:
      amd-aiter:
        "0.1.22.post2.dev0+gb4d9154d1.d20261002@frameworks-vllm":
          url: https://.../amd_aiter-...whl
          requires: ["torch==2.13.0+rocm10.1.0"]
      nixl:
        "778edd1d@kvcache":
          source: {repo: ..., commit: ..., cherry_pick: [...], steps: [...]}
          requires: ["ucx"]

A workload's image_spec (``scripts/<dir>/image_spec.yaml``) selects builds by
key. Whatever a spec selects is what that workload is locked to::

    rocm: "10.1"
    python: "3.14"
    components:
      vllm: "0.29.1.dev0+rocm10.1.0.g98dff2a81.d20261002@frameworks-vllm"

``compose`` adds every authorized build that the selection requires, checks
each requirement against what is selected, and orders the result so that every
component installs after what it requires. A requirement that more than one
authorized build satisfies is ambiguous: it resolves only when exactly one of
them comes from the requester's own ``built_by``, otherwise the spec has to
select the build. A spec can also force a relative
install order with ``order: [a, b, c]`` (a before b before c); that adds to the
requirement order and cannot contradict it. A requirement that no authorized
build satisfies, or a cycle, fails before any build. A spec may also give a
full entry instead of a key; that build is not authorized and is marked so.
"""

import os
import typing

from packaging.requirements import InvalidRequirement, Requirement
from packaging.specifiers import SpecifierSet
from packaging.version import InvalidVersion, Version

from madengine.stack import wheels

ROCM = "rocm"
_ENTRY_KEYS = {"url", "requirement", "index", "source", "run", "requires", "exclude",
               "env", "system_packages", "gpu_arch", "python", "built_by",
               "sha256", "note", "version", "capabilities", "fork_commit"}
_SOURCE_KEYS = {"repo", "commit", "cherry_pick", "steps", "path", "patches", "sparse", "submodules"}
_PATCH_KEYS = {"file", "sha256", "upstream"}


class ComposeError(ValueError):
    """A spec that the authorized matrix cannot satisfy."""


def build_version(key: str, entry: dict) -> str:
    return str(entry.get("version") or key.split("@", 1)[0])


def _version(text: str) -> typing.Optional[Version]:
    try:
        return Version(text)
    except InvalidVersion:
        return None


def _satisfies(req: Requirement, version: str) -> bool:
    if not req.specifier:
        return True
    v = _version(version)
    return v is not None and req.specifier.contains(v, prereleases=True)


def _python_list(value, where: str) -> typing.List[str]:
    """``python`` of an entry as a list; a string is one version, like gpu_arch."""
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    if isinstance(value, list) and all(isinstance(p, str) for p in value):
        return value
    raise ComposeError(
        f"{where}: python must be a string or a list of strings such as "
        f"[\"3.14\"] (quote versions in YAML), got {value!r}"
    )


def _is_str_list(value) -> bool:
    return isinstance(value, list) and all(isinstance(v, str) for v in value)


def _check_entry(name: str, key: str, entry: dict) -> None:
    where = f"{name} {key}"
    if not isinstance(entry, dict):
        raise ComposeError(f"{where}: a build is a mapping, got {type(entry).__name__}")
    unknown = set(entry) - _ENTRY_KEYS
    if unknown:
        raise ComposeError(f"{where}: unknown key(s) {', '.join(sorted(unknown))}")
    kinds = [k for k in ("url", "requirement", "source", "run") if entry.get(k)]
    if len(kinds) != 1:
        raise ComposeError(f"{where}: needs exactly one of url, requirement, source, run")
    if entry.get("run") is not None and not (isinstance(entry["run"], list)
                                             and all(isinstance(s, str) for s in entry["run"])):
        raise ComposeError(f"{where}: run is a list of shell steps")
    for list_key in ("requires", "system_packages"):
        if entry.get(list_key) is not None and not _is_str_list(entry[list_key]):
            raise ComposeError(f"{where}: {list_key} is a list of strings, "
                               f"got {entry[list_key]!r}")
    if entry.get("env") is not None and not isinstance(entry["env"], dict):
        raise ComposeError(f"{where}: env is a mapping of variables")
    gpu_arch = entry.get("gpu_arch")
    if gpu_arch is not None and not (isinstance(gpu_arch, str) or _is_str_list(gpu_arch)):
        raise ComposeError(f"{where}: gpu_arch is a string or a list of strings")
    if entry.get("index") is not None and not isinstance(entry["index"], str):
        raise ComposeError(f"{where}: index names one of the matrix's indexes")
    if entry.get("source"):
        source = entry["source"]
        if not isinstance(source, dict):
            raise ComposeError(f"{where}: source is a mapping with repo and commit")
        if not (source.get("repo") and source.get("commit")):
            raise ComposeError(f"{where}: source needs repo and commit")
        unknown = set(source) - _SOURCE_KEYS
        if unknown:
            raise ComposeError(f"{where}: unknown source key(s) {', '.join(sorted(unknown))}")
        for list_key in ("cherry_pick", "steps", "sparse"):
            if source.get(list_key) is not None and not _is_str_list(source[list_key]):
                raise ComposeError(f"{where}: source {list_key} is a list of strings")
        if not isinstance(source.get("patches") or [], list):
            raise ComposeError(f"{where}: source patches is a list")
        for patch in source.get("patches") or []:
            if not isinstance(patch, dict) or not (patch.get("file") and patch.get("sha256")):
                raise ComposeError(f"{where}: each patch needs a file (under docker/patches/) and its sha256")
            unknown = set(patch) - _PATCH_KEYS
            if unknown:
                raise ComposeError(f"{where}: unknown patch key(s) {', '.join(sorted(unknown))}")
            if os.path.isabs(patch["file"]) or ".." in patch["file"].split("/"):
                raise ComposeError(f"{where}: patch file {patch['file']!r} must be a path under docker/patches/")
    exclude = entry.get("exclude") or []
    if not isinstance(exclude, list):
        raise ComposeError(f"{where}: exclude is a list of {{name, reason}}")
    for item in exclude:
        if not (isinstance(item, dict) and item.get("name") and item.get("reason")):
            raise ComposeError(f"{where}: exclude needs a name and the reason")


def validate_matrix(matrix) -> None:
    """Check the shape of a compatibility matrix once, before anything uses it.

    Raises ComposeError naming the offending release or build, instead of the
    KeyError/AttributeError a malformed entry would give deep inside compose.
    """
    if not isinstance(matrix, dict):
        raise ComposeError(f"the matrix is a mapping, got {type(matrix).__name__}")
    for section in ("releases", "indexes", "components"):
        if not isinstance(matrix.get(section) or {}, dict):
            raise ComposeError(f"{section} is a mapping, got "
                               f"{type(matrix[section]).__name__}")
    indexes = matrix.get("indexes") or {}
    for name, url in indexes.items():
        if not isinstance(url, str):
            raise ComposeError(f"index {name}: is a URL, got {url!r}")
    for key in ("bare_os_base", "default_release"):
        if matrix.get(key) is not None and not isinstance(matrix[key], (str, int, float)):
            raise ComposeError(f"{key} is a string, got {matrix[key]!r}")

    def known_index(where: str, index) -> None:
        if index not in indexes:
            raise ComposeError(
                f"{where}: index {index!r} is not one of the matrix's indexes "
                f"({', '.join(map(str, indexes)) or 'none'})"
            )

    for key, release in (matrix.get("releases") or {}).items():
        where = f"ROCm release {key}"
        if not isinstance(release, dict):
            raise ComposeError(f"{where}: is a mapping, got {type(release).__name__}")
        if release.get("default_install") == "therock":
            if not release.get("index"):
                raise ComposeError(f"{where}: installs TheRock wheels and needs an index")
        if release.get("index") is not None:
            known_index(where, release["index"])
        if release.get("pip_spec") is not None and not isinstance(release["pip_spec"], str):
            raise ComposeError(f"{where}: pip_spec is a string such as \"==10.1.0\"")
    for name, builds in (matrix.get("components") or {}).items():
        if not isinstance(builds, dict):
            raise ComposeError(
                f"component {name}: builds are a mapping of build key to entry, "
                f"got {type(builds).__name__}"
            )
        for key, entry in builds.items():
            _check_entry(str(name), str(key), entry)
            if entry.get("index") is not None:
                known_index(f"{name} {key}", entry["index"])


def _rocm_entry(matrix: dict, spec_rocm, gpu_arch: str) -> typing.Tuple[str, dict]:
    """The implicit 'rocm' component for the spec's ROCm release."""
    rocm = spec_rocm if isinstance(spec_rocm, dict) else {"version": spec_rocm}
    release_key = str(rocm.get("version") or matrix.get("default_release") or "")
    releases = matrix.get("releases") or {}
    if release_key not in releases:
        raise ComposeError(
            f"ROCm {release_key or '(unset)'} is not authorized in compat; "
            f"known: {', '.join(releases) or 'none'}"
        )
    release = releases[release_key]
    if (rocm.get("install") or release.get("default_install")) != "therock":
        raise ComposeError(
            f"ROCm {release_key}: composed images install TheRock wheels; "
            f"use a base image for legacy ROCm"
        )
    if not release.get("index"):
        raise ComposeError(f"ROCm {release_key}: the release has no wheel index in compat")
    pin = release.get("pip_spec", "")
    return release_key, {
        "requirement": f"rocm[libraries,devel,device-{gpu_arch}]{pin}",
        "index": release["index"],
        "version": release_key,
    }


def compose(
    spec: dict, matrix: dict, gpu_arch: typing.Optional[str] = None
) -> dict:
    """Ordered install plan for *spec*: base, python, components, env, excludes.

    Returns a dict with ``items`` in install order; each item has ``name``,
    ``key``, ``version``, ``entry``, ``authorized`` and ``why`` (``selected``,
    ``rocm`` or ``required by <name>``).
    """
    arch = spec.get("gpu_arch") or gpu_arch or "all"
    spec = _for_arch(spec, arch)
    catalog = matrix.get("components") or {}
    python = spec.get("python")
    if python is not None and not isinstance(python, str):
        raise ComposeError(
            f"spec python must be a string such as \"3.14\" (quote it in YAML), "
            f"got {type(python).__name__} {python!r}"
        )
    chosen: typing.Dict[str, dict] = {}
    order_hint: typing.List[str] = []

    def add(name: str, key: str, entry: dict, authorized: bool, why: str) -> None:
        name = wheels.normalize(name)
        _check_entry(name, key, entry)
        chosen[name] = {"name": name, "key": key, "version": build_version(key, entry),
                        "entry": entry, "authorized": authorized, "why": why}
        order_hint.append(name)

    if spec.get("rocm"):
        key, entry = _rocm_entry(matrix, spec["rocm"], arch)
        add(ROCM, key, entry, True, "rocm")

    for name, selection in (spec.get("components") or {}).items():
        norm = wheels.normalize(name)
        if isinstance(selection, dict):
            add(norm, selection.get("version") or "custom", dict(selection), False,
                "selected")
            continue
        builds = catalog.get(norm) or catalog.get(name) or {}
        if str(selection) not in builds:
            raise ComposeError(
                f"{name} {selection} is not authorized in compat; authorized builds: "
                f"{', '.join(builds) or 'none'}"
            )
        add(norm, str(selection), dict(builds[str(selection)]), True, "selected")

    # Close over requirements: check selected builds, pull in authorized ones.
    pending = list(chosen)
    while pending:
        item = chosen[pending.pop(0)]
        for line in item["entry"].get("requires") or []:
            try:
                req = Requirement(line)
            except InvalidRequirement:
                raise ComposeError(f"{item['name']}: bad requirement '{line}'") from None
            dep = wheels.normalize(req.name)
            if dep in chosen:
                if not _satisfies(req, chosen[dep]["version"]):
                    raise ComposeError(
                        f"{item['name']} {item['key']} requires {line}, "
                        f"but the spec has {dep} {chosen[dep]['key']}"
                    )
                continue
            candidates = [
                (k, e) for k, e in (catalog.get(dep) or {}).items()
                if _satisfies(req, build_version(k, e))
            ]
            if not candidates:
                raise ComposeError(
                    f"{item['name']} {item['key']} requires {line}; no authorized "
                    f"build in compat satisfies it"
                )
            if len(candidates) > 1:
                # Prefer the requester's own stack; never pick across origins.
                origin = item["entry"].get("built_by")
                own = [c for c in candidates
                       if origin and c[1].get("built_by") == origin]
                if len(own) != 1:
                    raise ComposeError(
                        f"{item['name']} {item['key']} requires {line}; several "
                        f"authorized builds satisfy it "
                        f"({', '.join(k for k, _ in candidates)}); select one in "
                        f"the spec's components or pin the requirement"
                    )
                candidates = own
            k, e = candidates[0]
            add(dep, k, dict(e), True, f"required by {item['name']}")
            pending.append(dep)

    for item in chosen.values():
        allowed = _python_list(item["entry"].get("python"),
                               f"{item['name']} {item['key']}")
        if python and allowed and python not in allowed:
            raise ComposeError(
                f"{item['name']} {item['key']} is built for python "
                f"{', '.join(allowed)}, spec uses {python}"
            )
        limit = item["entry"].get("gpu_arch")
        if limit and arch != "all":
            limit = [limit] if isinstance(limit, str) else limit
            if arch not in limit:
                raise ComposeError(
                    f"{item['name']} {item['key']} is built for {', '.join(limit)}, not {arch}"
                )

    order = [wheels.normalize(n) for n in spec.get("order") or []]
    unknown = [n for n in order if n not in chosen]
    if unknown:
        raise ComposeError(
            f"order names {', '.join(unknown)}, not in the plan "
            f"({', '.join(chosen)})"
        )
    items = _topological(chosen, order_hint, order)
    exclude = [x for i in items for x in i["entry"].get("exclude") or []]
    env: typing.Dict[str, str] = {}
    for i in items:
        env.update(i["entry"].get("env") or {})
    env.update(spec.get("env") or {})
    return {
        "base": _base(spec, matrix, arch),
        # The matrix's bare OS base has no python or pip of its own.
        "bare_os": not spec.get("base"),
        "copy": _copies(spec),
        "finish": list(spec.get("finish") or []),
        "python": python,
        "gpu_arch": arch,
        "indexes": dict(matrix.get("indexes") or {}),
        "setup": list(spec.get("setup") or []),
        "system_packages": list(spec.get("system_packages") or []),
        "env": env,
        "exclude": exclude,
        "items": items,
    }


def _for_arch(spec: dict, arch: str) -> dict:
    """The spec with its ``variants.<arch>`` laid over it (mappings merged, a null removing a key)."""
    variants = spec.get("variants") or {}
    out = {k: v for k, v in spec.items() if k != "variants"}

    def merge(base, over):
        res = dict(base)
        for k, v in over.items():
            if v is None:
                res.pop(k, None)
            elif isinstance(v, dict) and isinstance(res.get(k), dict):
                res[k] = merge(res[k], v)
            else:
                res[k] = v
        return res

    return merge(out, variants.get(arch) or {})


def _base(spec: dict, matrix: dict, arch: str) -> str:
    """The spec's base image; a map gives one per GPU architecture (e.g. a digest each)."""
    base = spec.get("base")
    if isinstance(base, dict):
        if arch not in base:
            raise ComposeError(
                f"the spec's base is given for {', '.join(base) or 'no'} architecture(s), "
                f"not {arch}"
            )
        return str(base[arch])
    return base or matrix.get("bare_os_base", "ubuntu:24.04")


def _copies(spec: dict) -> typing.List[dict]:
    """Files from the build context (./docker) put into the image before the components."""
    out = []
    for c in spec.get("copy") or []:
        if not (isinstance(c, dict) and c.get("from") and c.get("to")):
            raise ComposeError(f"copy entries need from (under docker/) and to, got {c!r}")
        if os.path.isabs(c["from"]) or ".." in str(c["from"]).split("/"):
            raise ComposeError(f"copy from {c['from']!r} must be a path under docker/")
        out.append({"from": str(c["from"]), "to": str(c["to"])})
    return out


def _topological(
    chosen: dict, hint: typing.List[str], order: typing.Sequence[str] = ()
) -> typing.List[dict]:
    """Dependencies first, then the spec's ``order``; otherwise the spec's order.

    ``order`` adds an edge between each consecutive pair, so it can move
    components relative to each other but not ahead of what they require: a
    contradiction shows up as a cycle.
    """
    deps = {}
    for name, item in chosen.items():
        deps[name] = {
            wheels.normalize(Requirement(r).name)
            for r in item["entry"].get("requires") or []
        } & set(chosen)
    for before, after in zip(order, order[1:]):
        deps[after].add(before)
    rank = {n: i for i, n in enumerate(dict.fromkeys(hint))}
    done: typing.List[str] = []
    ready = sorted((n for n in chosen if not deps[n]), key=rank.get)
    while ready:
        n = ready.pop(0)
        done.append(n)
        for m in chosen:
            if m not in done and m not in ready and deps[m] <= set(done):
                ready.append(m)
        ready.sort(key=rank.get)
    if len(done) != len(chosen):
        stuck = sorted(set(chosen) - set(done))
        raise ComposeError(
            f"requirement cycle among: {', '.join(stuck)}"
            + (" (check the spec's order against what these components require)"
               if order else "")
        )
    return [chosen[n] for n in done]


def fill(text: str, gpu_arch: str) -> str:
    """``{gpu_arch}`` in requirements and build steps; TheRock calls 'all' device-all."""
    return text.replace("{gpu_arch}", gpu_arch or "all")


def components(plan: dict) -> typing.Dict[str, str]:
    """name -> build key, for display and diff."""
    return {i["name"]: i["key"] for i in plan["items"]}


def diff(a: dict, b: dict) -> typing.List[typing.Tuple[str, str, str]]:
    """Rows (component, build in a, build in b) where two plans differ."""
    ca, cb = components(a), components(b)
    rows = [(n, ca.get(n, "-"), cb.get(n, "-"))
            for n in sorted(set(ca) | set(cb)) if ca.get(n) != cb.get(n)]
    for key in ("python", "base"):
        if a.get(key) != b.get(key):
            rows.insert(0, (f"[{key}]", str(a.get(key) or "-"), str(b.get(key) or "-")))
    return rows


def check(plan: dict, fetch=None) -> typing.List[str]:
    """Problems in the wheels' own declared dependencies against the plan.

    The matrix's ``requires`` is what the team states; a wheel's METADATA is
    what its builder declared. This reads the latter for every wheel in the
    plan and reports pins on other plan components that do not match, and
    python ranges that exclude the plan's python.
    """
    fetch = fetch or wheels.fetch_metadata
    have = {i["name"]: i["version"] for i in plan["items"]}
    py = plan.get("python")
    problems = []
    for item in plan["items"]:
        url = item["entry"].get("url")
        if not url:
            continue
        wheel = wheels.parse_wheel_filename(url)
        if wheel is None:
            problems.append(f"{item['name']}: url is not a wheel")
            continue
        try:
            fetch(wheel)
        except Exception as e:  # network or archive errors are reported, not fatal
            problems.append(f"{item['name']}: could not read metadata ({e})")
            continue
        if py and wheel.requires_python and not SpecifierSet(
            wheel.requires_python
        ).contains(f"{py}.0"):
            problems.append(
                f"{item['name']}: requires python {wheel.requires_python}, spec uses {py}"
            )
        for line in wheel.requires or []:
            try:
                req = Requirement(line)
            except InvalidRequirement:
                continue
            if req.marker and not req.marker.evaluate({"extra": ""}):
                continue
            dep = wheels.normalize(req.name)
            if dep in have and not _satisfies(req, have[dep]):
                problems.append(
                    f"{item['name']} {wheel.version} declares {line}, plan has {have[dep]}"
                )
    return problems


def completion_requirements(plan: dict, fetch=None) -> typing.List[str]:
    """Declared dependencies of the plan's wheels, minus plan members and excludes.

    Used when the plan excludes something: pip cannot skip one dependency of a
    package it resolves, so the dependencies are listed explicitly and the
    wheels themselves stay out of that resolution. Markers are evaluated for
    the plan's python on Linux x86_64.
    """
    fetch = fetch or wheels.fetch_metadata
    py = str(plan.get("python") or "3")
    env = {"python_version": py, "python_full_version": f"{py}.0", "extra": "",
           "sys_platform": "linux", "platform_system": "Linux",
           "platform_machine": "x86_64", "os_name": "posix"}
    skip = {i["name"] for i in plan["items"]}
    skip |= {wheels.normalize(e["name"]) for e in plan.get("exclude") or []}
    out: typing.Dict[str, str] = {}
    for item in plan["items"]:
        url = item["entry"].get("url")
        if not url:
            continue
        wheel = wheels.parse_wheel_filename(url)
        if wheel is None:
            raise ComposeError(
                f"{item['name']} {item['key']}: url is not a wheel filename ({url}); "
                f"its dependencies cannot be read"
            )
        try:
            wheel = fetch(wheel)
        except Exception as e:  # network (URLError is an OSError) or archive errors
            raise ComposeError(
                f"{item['name']} {item['key']}: could not read the wheel's "
                f"dependencies from {url} ({type(e).__name__}: {e}); the plan "
                f"excludes a dependency, so they are listed from the wheels' "
                f"METADATA, which needs network access to the wheel index"
            ) from None
        for line in wheel.requires or []:
            try:
                req = Requirement(line)
            except InvalidRequirement:
                continue
            if req.marker and not req.marker.evaluate(env):
                continue
            if wheels.normalize(req.name) in skip:
                continue
            req.marker = None
            out.setdefault(str(req), str(req))
    return sorted(out)
