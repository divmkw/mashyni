"""Bounded, project-local Meshyni operations. Engine discovery is host-controlled."""
from __future__ import annotations

import inspect as _inspect
import json
import math
import mmap
import re
import os
from pathlib import Path
import selectors
import subprocess
import sys
import tempfile
import stat
import time
from typing import Any, Callable

JSON = dict[str, Any]
_SCENE = (".json",)
_RIG = (".gltf", ".glb")
_ASSET = _SCENE + _RIG + (".obj",)
_IMAGE = (".png", ".ppm", ".pfm")
_OPS = frozenset(("inspect", "validate", "rig_inspect", "convert", "scene_inspect",
                  "scene_edit", "prepare_gltf", "render", "raster", "trace_quality", "trace_opt",
                  "pose", "sim_drop", "sequence",
                  "capabilities", "workflow_plan", "workflow_execute", "workflow_inspect", "workflow_operation", "shot_sequence"))
_SOURCE = Path(__file__).resolve().parent
_MAX_INPUT = 256 * 1024 * 1024
_MAX_SPEC = 256 * 1024
_MAX_REPORT = 4 * 1024 * 1024
_TEXREF = re.compile(rb'[,\{]"(?:base_color_texture|normal_texture)":"(?!")')


class MeshyniError(Exception):
    """Actionable service error; inspect code rather than matching prose."""
    def __init__(self, code: str, message: str, details: JSON | None = None):
        self.code, self.message, self.details = code, message, details
        super().__init__(message)

    def to_dict(self) -> JSON:
        payload: JSON = {"ok": False, "error": {"code": self.code, "message": self.message}}
        if self.details:
            payload["details"] = self.details
        return payload


def _require(condition: bool, message: str, code: str = "invalid_argument") -> None:
    if not condition:
        raise MeshyniError(code, message)


def _int(name: str, value: int, lo: int, hi: int) -> int:
    _require(type(value) is int and lo <= value <= hi, f"{name} must be an integer in [{lo}, {hi}].")
    return value


def _scalar(name: str, value: float, lo: float, hi: float) -> float:
    _require(type(value) in (int, float) and lo <= value <= hi and math.isfinite(value),
             f"{name} must be a finite number in [{lo}, {hi}].")
    return value


def _enum(name: str, value: str, valid: tuple[str, ...]) -> str:
    _require(isinstance(value, str) and value in valid, f"{name}: choose one of {', '.join(valid)}.")
    return value


def _res(w: int, h: int) -> None:
    _int("width", w, 1, 2048)
    _int("height", h, 1, 2048)
    _require(w * h <= 2_097_152, "Resolution exceeds the 2,097,152 pixel budget.")


def _success(op: str, data: JSON, *outputs: str) -> JSON:
    return {"ok": True, "operation": op, "data": data, "outputs": list(outputs)}


class Meshyni:
    """Linux SDK. The host chooses the workspace, native binary and timeout once.

    Paths passed to methods are always relative to project_root. Creating an
    instance never starts rendering, invokes a shell, downloads or installs anything.
    """
    operations = tuple(sorted(_OPS))

    def __init__(self, project_root: str | os.PathLike, executable: str | os.PathLike | None = None,
                 *, timeout_s: float = 60):
        self.timeout_s = _scalar("timeout_s", timeout_s, .05, 300)
        try:
            self.root = Path(project_root).expanduser().resolve(strict=True)
            _require(self.root.is_dir() and self.root.parent != self.root,
                     "Select a project directory, not the filesystem root.", "invalid_workspace")
            # Never select an executable from an untrusted data workspace or PATH.
            if executable is not None:
                chosen = Path(executable).expanduser()
            else:
                install = _SOURCE.parents[1]
                for candidate in ("build-p38", "build-p5", "build-p37", "build"):
                    p = install / candidate / "meshyni"
                    if p.is_file():
                        chosen = p
                        break
                else:
                    chosen = install / "build-p5" / "meshyni"
            _require(chosen.is_absolute(), "Executable override must be a trusted absolute path.", "engine_unavailable")
            self.executable = chosen.resolve(strict=True)
            _require(self.executable.is_file() and os.access(self.executable, os.X_OK),
                     "Native Meshyni binary is not executable.", "engine_unavailable")
        except (OSError, ValueError, TypeError, RuntimeError) as e:
            raise MeshyniError("configuration", "Project directory or trusted Meshyni executable is unavailable.") from e

    def call(self, command: str | None = None, /, **arguments: Any) -> JSON:
        """Closed dispatcher for agent transports. Never dispatch arbitrary methods."""
        # Positional command keeps the "operation" argument available to capabilities().
        # Continue accepting pre-P3.8 callers that specified the dispatcher by keyword.
        operation = arguments.pop("operation", None) if command is None else command
        _require(isinstance(operation, str) and operation in _OPS, "Unknown SDK operation.", "unknown_operation")
        method = getattr(self, operation)
        try:
            _inspect.signature(method).bind(**arguments)
        except TypeError as e:
            raise MeshyniError("invalid_argument", str(e)) from e
        try:
            return method(**arguments)
        except OSError as e:
            raise MeshyniError("io_error", e.strerror or "Project filesystem operation failed.") from e

    def _path(self, name: str, *, out: bool = False, suffix: tuple[str, ...] = ()) -> Path:
        _require(isinstance(name, str) and 0 < len(name) <= 1024
                 and not any(ord(c) < 32 or ord(c) == 127 or c in ":\\" for c in name)
                 and not name.startswith("-"), "Expected a plain project-relative path.", "invalid_path")
        parts = name.split("/")
        _require(all(p not in ("", ".", "..") for p in parts), "Absolute/traversal paths are not allowed.", "invalid_path")
        p = self.root
        try:
            for part in parts:
                p /= part
                _require(not p.is_symlink(), "Symbolic links are not allowed in request paths.", "invalid_path")
            _require(not suffix or p.suffix.lower() in suffix,
                     f"Expected filename ending in {' or '.join(suffix)}.", "invalid_path")
            _require(p.parent.is_dir(), "Parent directory must already exist.", "invalid_path")
            if out:
                _require(not p.exists(), "Destination exists. Choose a new output name.", "already_exists")
            else:
                _require(p.is_file(), "Input must be an existing regular file.", "not_found")
                _require(p.stat().st_size <= _MAX_INPUT, "Input exceeds 256 MiB.", "resource_limit")
        except OSError as e:
            raise MeshyniError("io_error", "Cannot access this project path.") from e
        return p

    def _dir_existing(self, name: str) -> Path:
        _require(isinstance(name, str) and 0 < len(name) <= 1024
                 and not any(ord(c) < 32 or ord(c) == 127 or c in ":\\" for c in name)
                 and not name.startswith("-"), "Expected a plain project-relative directory path.", "invalid_path")
        parts = name.split("/")
        _require(all(p not in ("", ".", "..") for p in parts), "Absolute/traversal paths are not allowed.", "invalid_path")
        p = self.root
        try:
            for part in parts:
                p /= part
                _require(not p.is_symlink(), "Symbolic links are not allowed in request paths.", "invalid_path")
            _require(p.is_dir(), "Target directory does not exist.", "not_found")
        except OSError as e:
            raise MeshyniError("io_error", "Cannot access this project directory.") from e
        return p

    def _run(self, args: list, *, text_ok: bool = False, worker: bool = False,
             stdin_data: bytes | None = None) -> JSON:
        # Only closed methods construct args. Host data paths are never executable.
        env = {"PATH": os.defpath, "LANG": "C", "LC_ALL": "C", "OMP_NUM_THREADS": "2",
               "OPENBLAS_NUM_THREADS": "1", "CUDA_CACHE_DISABLE": "1"}
        if "CUDA_VISIBLE_DEVICES" in os.environ:
            env["CUDA_VISIBLE_DEVICES"] = os.environ["CUDA_VISIBLE_DEVICES"]
        if stdin_data is not None:
            _require(len(stdin_data) <= _MAX_SPEC, "Inline workflow JSON exceeds 256 KiB.", "resource_limit")
        exe = sys.executable if worker else self.executable
        try:
            proc = subprocess.Popen([str(exe), *map(str, args)], cwd=self.root, env=env,
                                    stdin=subprocess.PIPE if stdin_data is not None else subprocess.DEVNULL,
                                    stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                    shell=False, close_fds=True)
        except OSError as e:
            raise MeshyniError("engine_unavailable", "Could not launch the configured engine or worker.") from e
        buf = [bytearray(), bytearray()]
        end = time.monotonic() + self.timeout_s
        def remaining() -> float:
            value = end - time.monotonic()
            if value <= 0:
                raise MeshyniError("timeout", f"Operation exceeded {self.timeout_s:g} seconds.")
            return value
        try:
            with selectors.DefaultSelector() as sel:
                for i, fp in enumerate((proc.stdout, proc.stderr)):
                    sel.register(fp, selectors.EVENT_READ, i)
                stdin_view = memoryview(stdin_data) if stdin_data is not None else None
                stdin_off = 0
                if stdin_view is not None and proc.stdin is not None:
                    if len(stdin_view) == 0:
                        proc.stdin.close()
                    else:
                        os.set_blocking(proc.stdin.fileno(), False)
                        sel.register(proc.stdin, selectors.EVENT_WRITE, 2)
                while sel.get_map():
                    for key, _ in sel.select(remaining()):
                        if key.data == 2:
                            try:
                                wrote = os.write(key.fd, stdin_view[stdin_off:stdin_off + 65536])
                                stdin_off += wrote
                                if stdin_off >= len(stdin_view):
                                    sel.unregister(key.fileobj)
                                    key.fileobj.close()
                            except BlockingIOError:
                                continue
                            except OSError:
                                sel.unregister(key.fileobj)
                                try:
                                    key.fileobj.close()
                                except OSError:
                                    pass
                            continue
                        chunk = os.read(key.fd, 65536)
                        if not chunk:
                            sel.unregister(key.fileobj)
                            continue
                        dest = buf[key.data]
                        if len(dest) + len(chunk) > _MAX_REPORT:
                            raise MeshyniError("resource_limit", "Native diagnostic output exceeded 4 MiB.")
                        dest.extend(chunk)
            rc = proc.wait(timeout=remaining())
        except subprocess.TimeoutExpired as e:
            raise MeshyniError("timeout", f"Operation exceeded {self.timeout_s:g} seconds.") from e
        finally:
            if proc.poll() is None:
                proc.kill()
            proc.wait()
            if proc.stdin and not proc.stdin.closed:
                proc.stdin.close()
            proc.stdout.close()
            proc.stderr.close()
        stdout, stderr = (bytes(s).decode("utf-8", "replace").strip() for s in buf)
        if rc != 0:
            if args and args[0] in ("agent-scene", "workflow", "capabilities"):
                try:
                    parsed = json.loads(stdout)
                    if isinstance(parsed, dict) and "error" in parsed:
                        err = parsed["error"]
                        code, msg = err["code"], err["message"]
                        if isinstance(code, str) and isinstance(msg, str):
                            if "op_index" in err:
                                msg = f"Operation {err['op_index']}: {msg}"
                            elif "stage_id" in err and err["stage_id"]:
                                msg = f"Stage '{err['stage_id']}': {msg}"
                            extra = {k: v for k, v in parsed.items() if k not in ("ok", "schema")}
                            raise MeshyniError(code[:100], msg[:1400].replace(str(self.root)+"/", ""), extra or None)
                    if args[0] == "workflow" and isinstance(parsed, dict) and parsed.get("status") == "cancelled":
                        raise MeshyniError("cancelled", "Workflow execution was cancelled at stage boundary.", parsed)
                except (ValueError, KeyError, TypeError, RecursionError):
                    pass
            msg = (stderr or stdout or f"Engine returned {rc}")[:1400]
            raise MeshyniError("native_error", msg.replace(str(self.root) + "/", ""))
        if text_ok:
            return {"completed": True}
        try:
            payload = json.loads(stdout)
        except (ValueError, RecursionError) as e:
            raise MeshyniError("invalid_report", "Native operation returned malformed JSON.") from e
        _require(isinstance(payload, dict), "Expected a native JSON object.", "invalid_report")
        return payload

    def _file(self, op: str, output: str, suffix: tuple[str, ...], fn: Callable[[Path], JSON],
              *, source: Path | None = None) -> JSON:
        dest = self._path(output, out=True, suffix=suffix)
        try:
            # Same filesystem as destination; publish only a completely successful output.
            with tempfile.TemporaryDirectory(prefix=".meshyni-sdk-", dir=dest.parent) as tmp:
                staged = Path(tmp) / dest.name
                data = fn(staged)
                _require(not staged.is_symlink() and staged.is_file() and staged.stat().st_size > 0,
                         "Engine reported success without producing the requested file.", "invalid_output")
                if source is not None and source.parent != dest.parent:
                    # The native scene stores texture URIs relative to the asset's folder.
                    # This checks only compact JSON emitted by the native scene writer.
                    with staged.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as image:
                        _require(_TEXREF.search(image) is None,
                                 "This scene has texture references. Save it beside its input to retain them.",
                                 "asset_dependency")
                os.link(staged, dest, follow_symlinks=False)  # atomic exclusive publish
        except FileExistsError as e:
            raise MeshyniError("already_exists", "Destination already exists.") from e
        except OSError as e:
            raise MeshyniError("io_error", "Could not stage or publish an output on this filesystem.") from e
        return _success(op, data, output)

    def inspect(self, asset: str) -> JSON:
        return _success("inspect", self._run(["inspect", self._path(asset, suffix=_ASSET)]))

    def validate(self, asset: str) -> JSON:
        return _success("validate", {"valid": True, "inspection": self.inspect(asset)["data"]})

    def rig_inspect(self, asset: str) -> JSON:
        return _success("rig_inspect", self._run(["rig-inspect", self._path(asset, suffix=_RIG)]))

    def scene_inspect(self, asset: str) -> JSON:
        self._path(asset, suffix=_SCENE)
        return _success("scene_inspect", self._run(["agent-scene", "inspect", self.root, asset]))

    def scene_edit(self, asset: str, batch: str, output: str) -> JSON:
        if asset != "@new":
            self._path(asset, suffix=_SCENE)
        b = self._path(batch, suffix=_SCENE)
        _require(b.stat().st_size <= 65536, "Batch JSON exceeds 64 KiB.", "resource_limit")
        self._path(output, out=True, suffix=_SCENE)
        # agent-scene has its own dir-fd-relative atomic exclusive publisher.
        # Keep the real destination here so texture-root preservation is correct.
        data = self._run(["agent-scene", "edit", self.root, asset, batch, output])
        self._path(output, suffix=_SCENE)
        return _success("scene_edit", data, output)

    def prepare_gltf(self, asset: str, output: str) -> JSON:
        self._path(asset, suffix=_RIG)
        self._path(output, out=True)
        # Isolate module execution for a bounded timeout. All source and import paths
        # below are chosen by the host install, never supplied as operation arguments.
        script = ("import sys,json;sys.path.insert(0,sys.argv[1])\n"
                  "try:\n from meshyni.gltf_prepare import prepare_gltf\n"
                  " print(json.dumps(prepare_gltf(sys.argv[2],sys.argv[3],sys.argv[4])))\n"
                  "except (ValueError,ImportError,OSError) as error: sys.exit(str(error))")
        data = self._run(["-I", "-B", "-c", script, _SOURCE.parent, self.root, asset, output], worker=True)
        for key in ("asset", "report"):
            name = data.get(key)
            p = self._path(name)
            _require(p.is_relative_to(self.root / output), "Preparation output outside requested destination.", "invalid_output")
        return _success("prepare_gltf", data, data["asset"], data["report"])

    def convert(self, asset: str, output: str) -> JSON:
        src = self._path(asset, suffix=_ASSET)
        return self._file("convert", output, _SCENE,
                          lambda p: self._run(["convert", src, p], text_ok=True), source=src)

    def render(self, asset: str, output: str, width: int = 320, height: int = 240) -> JSON:
        _res(width, height)
        src = self._path(asset, suffix=_ASSET)
        return self._file("render", output, (".ppm",), lambda p: {
            **self._run(["render", src, p, width, height], text_ok=True),
            "backend": "cpu-preview", "width": width, "height": height})

    def raster(self, asset: str, output: str, width: int = 320, height: int = 240,
               samples: int = 1, shadows: bool = True) -> JSON:
        _res(width, height)
        _require(type(samples) is int and samples in (1, 4), "samples must be 1 or 4.")
        _require(type(shadows) is bool, "shadows must be boolean.")
        src = self._path(asset, suffix=_ASSET)
        return self._file("raster", output, _IMAGE, lambda p: self._run(
            ["raster", src, p, width, height, samples, "shadows" if shadows else "no-shadows"]))

    def trace_quality(self, asset: str, output: str, width: int = 160, height: int = 120,
                      spp: int = 2, bounces: int = 2, backend: str = "cpu", denoise: str = "off") -> JSON:
        _res(width, height)
        _int("spp", spp, 1, 64)
        _int("bounces", bounces, 1, 8)
        _require(width*height*spp*bounces <= 32_000_000, "Trace work budget exceeded.", "resource_limit")
        _enum("backend", backend, ("cpu", "cuda"))
        _enum("denoise", denoise, ("off","cpu-detail","cpu-balanced","cuda-detail","cuda-balanced"))
        src = self._path(asset, suffix=_ASSET)
        return self._file("trace_quality", output, _IMAGE, lambda p: self._run(
            ["trace-quality", src, p, width, height, spp, bounces, backend, denoise]))

    def trace_opt(self, asset: str, output: str, width: int = 160, height: int = 120,
                  spp: int = 2, bounces: int = 2, backend: str = "cpu", bvh: str = "median",
                  batch: str = "interactive", traversal: str = "cached", sampling: str = "random",
                  kernel: str = "general") -> JSON:
        _res(width, height)
        _int("spp", spp, 1, 64)
        _int("bounces", bounces, 1, 8)
        _require(width*height*spp*bounces <= 32_000_000, "Trace work budget exceeded.", "resource_limit")
        _enum("backend", backend, ("cpu", "cuda"))
        _enum("bvh", bvh, ("median", "sah12", "canonical-median", "canonical-sah12"))
        _enum("batch", batch, ("interactive", "offline"))
        _enum("traversal", traversal, ("legacy", "cached"))
        _enum("sampling", sampling, ("random", "stratified"))
        _enum("kernel", kernel, ("general", "opaque-auto"))
        _require(backend == "cuda" or kernel == "general", "Opaque kernel requires CUDA.")
        _require(backend == "cuda" or batch == "interactive", "Offline batch requires CUDA.")
        src = self._path(asset, suffix=_ASSET)
        return self._file("trace_opt", output, _IMAGE, lambda p: self._run(
            ["trace-opt", src, p, width, height, spp, bounces, backend, bvh, batch, traversal, sampling, kernel]))

    def pose(self, asset: str, clip: str, seconds: float, output: str) -> JSON:
        _require(isinstance(clip, str) and 1 <= len(clip) <= 128 and clip.isprintable()
                 and not clip.startswith("-"), "Choose a clip name/index or @rest.")
        _scalar("seconds", seconds, 0, 86400)
        src = self._path(asset, suffix=_RIG)
        return self._file("pose", output, _SCENE, lambda p: self._run(["pose", src, clip, seconds, p]), source=src)

    def sim_drop(self, output: str, y0: float = 2.0, steps: int = 30, dt: float = 1/60,
                 substeps: int = 2, restitution: float = .3) -> JSON:
        _scalar("y0", y0, .5, 100)
        _int("steps", steps, 1, 600)
        _scalar("dt", dt, .00001, .1)
        _int("substeps", substeps, 1, 16)
        _scalar("restitution", restitution, 0, 1)
        return self._file("sim_drop", output, _SCENE, lambda p: self._run(
            ["sim-drop", p, y0, steps, dt, substeps, restitution]))

    def sequence(self, frames: list[str], output: str, width: int = 160, height: int = 120,
                 fps: int = 12, backend: str = "cpu", spp: int = 1, denoise: str = "off") -> JSON:
        _res(width, height)
        _int("fps", fps, 1, 60)
        _int("spp", spp, 1, 32)
        _require(type(frames) is list and 1 <= len(frames) <= 96, "Provide 1–96 scene files.")
        backend = _enum("backend", backend, ("cpu","cuda","cpu-raster","cuda-raster","cpu-path","cuda-path","cuda-path-opt"))
        backend = {"cpu":"cpu-raster","cuda":"cuda-path"}.get(backend, backend)
        denoise = _enum("denoise", denoise, ("off","none","cpu-bilateral","cuda-detail","cuda-balanced"))
        denoise = "none" if denoise == "off" else denoise
        _require(width*height*len(frames)*spp <= 16_000_000, "Sequence work budget exceeded.", "resource_limit")
        if backend == "cpu-raster":
            _require(spp == 1 and denoise == "none", "CPU raster sequence requires spp=1 and denoise=off.")
        if backend == "cuda-raster":
            _require(spp in (1,4), "CUDA raster sequence requires spp=1 or 4.")
        for frame in frames:
            self._path(frame, suffix=_SCENE)
        out = self._path(output, out=True)
        try:
            out.mkdir(mode=0o700)  # never resume or overwrite user-owned directories
        except FileExistsError as e:
            raise MeshyniError("already_exists","Sequence destination already exists.") from e
        try:
            data = self._run(["sequence", self.root, out, width, height, fps, backend, spp, denoise, *frames])
            _require(data.get("complete") is True, "Engine did not finish the sequence.", "invalid_output")
        except MeshyniError as e:
            raise MeshyniError(e.code, f"{e.message} Inspect '{output}' for partial native checkpoints.") from e
        return _success("sequence",data,output)

    def shot_sequence(self, manifest: str, output: str, *, max_new: int = 96, resume: bool = False,
                      allow_write: bool = False, allow_render: bool = False,
                      allow_cuda: bool = False) -> JSON:
        """Render at most 96 new frames of a native shot manifest, or resume its verified directory.
        Native sequence manifest and receipts cap the complete timeline independently.
        One explicit permission-gated call per chunk; never start an unbounded render loop.
        """
        for name, val in (("resume",resume),("allow_write",allow_write),("allow_render",allow_render),("allow_cuda",allow_cuda)):
            _require(type(val) is bool,f"{name} must be boolean.")
        _require(allow_write and allow_render, "Shot sequence requires explicit write and render permissions.","permission_denied")
        _int("max_new",max_new,1,96)
        source=self._path(manifest,suffix=_SCENE)
        # Bound and pin the approved manifest's content before deciding backend.
        # Native validates all source, timeline, texture paths and committed receipts.
        fd=os.open(source,os.O_RDONLY|os.O_NONBLOCK|os.O_NOFOLLOW|os.O_CLOEXEC)
        try:
            st=os.fstat(fd)
            _require(stat.S_ISREG(st.st_mode) and 0<st.st_size<=65536,
                     "Shot manifest must be a regular file of at most 64 KiB.","resource_limit")
            with os.fdopen(fd,"rb",closefd=False) as f:
                raw=f.read(65537)
            _require(len(raw)==st.st_size and len(raw)<=65536,
                     "Shot manifest changed during bounded read.","invalid_input")
        finally:
            os.close(fd)
        try:
            def unique(pairs):
                result={}
                for key,value in pairs:
                    if key in result:
                        raise ValueError("duplicate manifest key")
                    result[key]=value
                return result
            cfg=json.loads(raw,object_pairs_hook=unique)
        except (ValueError,UnicodeError) as exc:
            raise MeshyniError("invalid_argument","Invalid shot manifest JSON.") from exc
        _require(type(cfg) is dict and cfg.get("schema")=="meshyni.shot.v1",
                 "Expected meshyni.shot.v1.")
        profile=cfg.get("profile","cpu-draft")
        _require(profile in ("cpu-draft","cpu-quality","cuda-draft","cuda-quality"),
                 "Unknown render profile.")
        _require(not profile.startswith("cuda-") or allow_cuda,
                 "CUDA shot profile needs explicit permission.","permission_denied")
        if resume:
            dest=self._dir_existing(output)
            self._path(str(Path(output)/"shot.json"),suffix=_SCENE)
        else:
            dest=self._path(output,out=True)
        # Copy only the verified manifest bytes to a private temporary file,
        # so the native parse cannot silently switch profile after SDK gating.
        with tempfile.NamedTemporaryFile(prefix=".meshyni-shot-spec-",suffix=".json",
                                         dir=self.root,mode="wb",delete=True) as saved:
            saved.write(raw);saved.flush()
            try:
                data=self._run(["shot-sequence",self.root,output,Path(saved.name).name,f"--max-new={max_new}"])
            except MeshyniError as exc:
                raise MeshyniError(exc.code,f"{exc.message} Inspect the native shot receipts before resuming '{output}'.") from exc
        _require(type(data.get("complete")) is bool and type(data.get("next_frame")) is int and
                 0<=data.get("rendered",-1)<=max_new, "Invalid native shot sequence result.","invalid_output")
        return _success("shot_sequence",data,output)

    def capabilities(self, operation: str | None = None) -> JSON:
        args = ["capabilities", "--compact"]
        if operation is not None:
            _require(isinstance(operation, str) and 1 <= len(operation) <= 64 and operation.isprintable()
                     and not operation.startswith("-"), "operation must be a bounded capability identifier.")
            args.append(f"--op={operation}")
        return _success("capabilities", self._run(args))

    def _spec_arg(self, spec: JSON | str, *, allow_resume_token: bool = False) -> tuple[str, bytes | None]:
        if isinstance(spec, dict):
            try:
                raw = json.dumps(spec, allow_nan=False, separators=(",", ":")).encode("utf-8")
            except (TypeError, ValueError) as e:
                raise MeshyniError("invalid_argument", f"Workflow spec is not serializable JSON: {e}") from e
            _require(len(raw) <= _MAX_SPEC, "Workflow spec exceeds 256 KiB.", "resource_limit")
            return "@stdin", raw
        if isinstance(spec, str):
            if allow_resume_token and spec == "@resume":
                return "@resume", None
            p = self._path(spec, suffix=_SCENE)
            _require(p.stat().st_size <= _MAX_SPEC, "Workflow spec exceeds 256 KiB.", "resource_limit")
            return spec, None
        raise MeshyniError("invalid_argument", "spec must be a dict or project-relative .json path.")

    def workflow_plan(self, spec: JSON | str, output: str | None = None, *,
                      allow_write: bool = False, allow_render: bool = False,
                      allow_cuda: bool = False, probe_gpu: bool = False) -> JSON:
        for flag_name, flag_val in (("allow_write", allow_write), ("allow_render", allow_render),
                                    ("allow_cuda", allow_cuda), ("probe_gpu", probe_gpu)):
            _require(type(flag_val) is bool, f"{flag_name} must be boolean.")
        spec_arg, stdin_data = self._spec_arg(spec)
        if output is not None:
            self._path(output, out=True, suffix=_SCENE)
            out_arg = output
        else:
            out_arg = "@stdout"
        flags: list[str] = []
        if allow_write: flags.append("--allow-write")
        if allow_render: flags.append("--allow-render")
        if allow_cuda: flags.append("--allow-cuda")
        if probe_gpu: flags.append("--probe-gpu")
        data = self._run(["workflow", "plan", self.root, spec_arg, out_arg, *flags], stdin_data=stdin_data)
        if output is not None:
            self._path(output, suffix=_SCENE)
            return _success("workflow_plan", data, output)
        return _success("workflow_plan", data)

    def workflow_execute(self, spec: JSON | str, run_dir: str, *,
                         allow_write: bool = False, allow_render: bool = False,
                         allow_cuda: bool = False, max_stages: int | None = None,
                         resume: bool = False, atomic: bool = False) -> JSON:
        for flag_name, flag_val in (("allow_write", allow_write), ("allow_render", allow_render),
                                    ("allow_cuda", allow_cuda), ("resume", resume), ("atomic", atomic)):
            _require(type(flag_val) is bool, f"{flag_name} must be boolean.")
        if max_stages is not None:
            _int("max_stages", max_stages, 0, 64)
        if resume:
            self._dir_existing(run_dir)
        else:
            self._path(run_dir, out=True)
        spec_arg, stdin_data = self._spec_arg(spec, allow_resume_token=resume)
        flags: list[str] = []
        if allow_write: flags.append("--allow-write")
        if allow_render: flags.append("--allow-render")
        if allow_cuda: flags.append("--allow-cuda")
        if resume: flags.append("--resume")
        if atomic: flags.append("--atomic")
        if max_stages is not None: flags.append(f"--max-stages={max_stages}")
        data = self._run(["workflow", "execute", self.root, spec_arg, run_dir, *flags], stdin_data=stdin_data)
        outputs = [run_dir]
        for item in data.get("outputs", []):
            if isinstance(item, str) and item not in outputs:
                outputs.append(item)
        return _success("workflow_execute", data, *outputs)

    def workflow_operation(self, operation: str, params: JSON, run_dir: str, *,
                           allow_write: bool = False, allow_render: bool = False,
                           allow_cuda: bool = False, budgets: JSON | None = None) -> JSON:
        """One native registered operation, with the same plan/receipt and permission gates.
        Discover exact typed params via capabilities(operation). No shell or callbacks.
        For a multi-stage job use workflow_execute with typed @stage dependencies.
        """
        _require(isinstance(operation, str) and 1 <= len(operation) <= 64 and
                 all(c.isascii() and (c.isalnum() or c in "._-") for c in operation),
                 "operation must be a bounded registered capability identifier.")
        _require(type(params) is dict, "params must be a native argument object.")
        _require(budgets is None or type(budgets) is dict, "budgets must be an object.")
        spec = {"schema":"meshyni.workflow.v1", "workflow_id":"single_operation",
                "stages":[{"id":"operation", "op":operation,"params":params}]}
        if budgets is not None:
            spec["budgets"]=budgets
        result=self.workflow_execute(spec,run_dir,allow_write=allow_write,
                                     allow_render=allow_render,allow_cuda=allow_cuda)
        return _success("workflow_operation",result["data"],*result["outputs"])

    def workflow_inspect(self, run_dir: str) -> JSON:
        self._dir_existing(run_dir)
        return _success("workflow_inspect", self._run(["workflow", "inspect", self.root, run_dir]))
