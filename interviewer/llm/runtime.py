"""LLM runtime: llama.cpp wrapper with GBNF grammar-constrained greedy decoding and stderr-only logging."""

from __future__ import annotations
from contextlib import contextmanager
import ctypes
import hashlib
import inspect
import json
import os
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional


@dataclass
class LLMConfig:
    model_path: str
    n_ctx: int = 2048
    n_threads: int = min(8, max(2, os.cpu_count() or 4))
    n_batch: int = 512
    n_gpu_layers: int = -1
    seed: int = 42
    temperature: float = 0.0
    top_k: int = 1
    top_p: float = 1.0
    repeat_penalty: float = 1.05
    verbose: bool = False
    require_fast_gpu: bool = False


def _log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


@contextmanager
def _redirect_stdout_fd_to_stderr():
    """Temporarily redirect OS fd 1 -> fd 2 so C/C++ stdout printf never corrupts JSON stdio."""
    try:
        sys.stdout.flush()
        saved_fd = os.dup(1)
    except OSError:
        yield
        return
    try:
        os.dup2(2, 1)
        yield
    finally:
        try:
            sys.stdout.flush()
        except Exception:
            pass
        try:
            os.dup2(saved_fd, 1)
        finally:
            os.close(saved_fd)


def _suppress_llama_cpp_logs() -> None:
    """Redirect llama.cpp C-level logs away from stdout so stdio protocol stays clean."""
    try:
        import llama_cpp
        log_cb_type = getattr(llama_cpp, "llama_log_callback", None)
        log_set = getattr(llama_cpp, "llama_log_set", None)
        if log_cb_type and log_set:
            @log_cb_type
            def _noop_log(_level, _text, _user_data):
                return
            _suppress_llama_cpp_logs._cb = _noop_log  # keep reference alive
            log_set(_noop_log, ctypes.c_void_p())
    except Exception:
        pass


class LLMRunTime:
    """llama.cpp wrapper with compiled LlamaGrammar constrained decoding."""

    def __init__(self, config: LLMConfig):
        self.config = config
        self.model = None
        self.grammars: Dict[str, str] = {}
        self._compiled_grammars: Dict[str, object] = {}
        self.cache: Dict[str, str] = {}
        self._lock = threading.Lock()
        self.load_seconds: float = 0.0
        self._load_grammars()
        self._load_model()
        self._self_test()

    def _load_model(self) -> None:
        if os.environ.get("INTERVIEWER_DISABLE_LLM", "0") == "1":
            return
        if not self.config.model_path or not os.path.isfile(self.config.model_path):
            return
        t0 = time.perf_counter()
        try:
            import llama_cpp
            from llama_cpp import Llama
            # Note: in llama-cpp-python 0.4+, libggml-cuda.so is loaded inside Llama(...),
            # so llama_supports_gpu_offload() may return False until Llama(...) is constructed.
            # If no CUDA backend library is bundled and GPU offload is already False, skip load
            # when require_fast_gpu is set; otherwise construct Llama and verify probe latency.
            lib_dir = Path(llama_cpp.__file__).resolve().parent / "lib"
            has_cuda_plugin = (lib_dir / "libggml-cuda.so").is_file() or (lib_dir / "ggml-cuda.dll").is_file()
            gpu_offload = bool(getattr(llama_cpp, "llama_supports_gpu_offload", lambda: True)())
            if self.config.require_fast_gpu and not gpu_offload and not has_cuda_plugin:
                _log("WARNING: llama_cpp GPU offload unavailable; skipping LLM to stay under 20s turn budget.")
                return
            llama_kwargs = {
                "model_path": self.config.model_path,
                "n_ctx": self.config.n_ctx,
                "n_threads": self.config.n_threads,
                "n_batch": self.config.n_batch,
                "n_gpu_layers": self.config.n_gpu_layers,
                "seed": self.config.seed,
                "verbose": self.config.verbose,
            }
            init_params = inspect.signature(Llama.__init__).parameters
            if "use_mmap" in init_params:
                llama_kwargs["use_mmap"] = True
            if "use_mlock" in init_params:
                llama_kwargs["use_mlock"] = False
            with _redirect_stdout_fd_to_stderr():
                _suppress_llama_cpp_logs()
                self.model = Llama(**llama_kwargs)
            self.load_seconds = time.perf_counter() - t0
        except Exception as e:
            _log(f"WARNING: Failed to load model ({self.config.model_path}): {e}")
            self.model = None

    def _load_grammars(self) -> None:
        grammar_dir = Path(__file__).parent / "grammars"
        if not grammar_dir.exists():
            return
        for gf in grammar_dir.glob("*.gbnf"):
            self.grammars[gf.stem] = gf.read_text(encoding="utf-8")

    def _get_compiled_grammar(self, grammar_name: str):
        if grammar_name in self._compiled_grammars:
            return self._compiled_grammars[grammar_name]
        raw = self.grammars.get(grammar_name)
        if not raw:
            return None
        try:
            from llama_cpp import LlamaGrammar
            with _redirect_stdout_fd_to_stderr():
                compiled = LlamaGrammar.from_string(raw)
            self._compiled_grammars[grammar_name] = compiled
            return compiled
        except Exception as e:
            _log(f"WARNING: Failed to compile grammar {grammar_name}: {e}")
            return None

    def _self_test(self) -> None:
        if not self.model:
            return
        try:
            compiled = self._get_compiled_grammar("phrase_grammar")
            if compiled is None:
                raise RuntimeError("phrase_grammar failed to compile")
            t_gen0 = time.perf_counter()
            with _redirect_stdout_fd_to_stderr():
                result = self.model.create_completion(
                    prompt='Rephrase: "What does it do?"\nJSON: ',
                    grammar=compiled,
                    max_tokens=48,
                    temperature=0.0,
                    top_k=1,
                )
            self_test_sec = time.perf_counter() - t_gen0
            text = result["choices"][0]["text"].strip()
            parsed = json.loads(text)
            if "question" not in parsed:
                raise ValueError("Missing question key in self-test")
            if self.config.require_fast_gpu and self_test_sec > 3.0:
                _log(f"WARNING: LLM self-test too slow ({self_test_sec:.2f}s > 3.0s) for 20s budget; disabling LLM.")
                self.model = None
                return
            _log(f"LLM self-test passed in {self.load_seconds:.2f}s load, {self_test_sec:.2f}s probe ({Path(self.config.model_path).name})")
        except Exception as e:
            _log(f"WARNING: LLM grammar self-test failed: {e}")
            self.model = None

    def is_ready(self) -> bool:
        return self.model is not None

    def generate_constrained(self, prompt: str, grammar_name: str, max_tokens: int = 256) -> Optional[str]:
        if not self.model:
            return None
        cache_key = hashlib.sha256(f"{prompt}|{grammar_name}|{self.config.model_path}".encode()).hexdigest()
        with self._lock:
            if cache_key in self.cache:
                return self.cache[cache_key]

        grammar = self._get_compiled_grammar(grammar_name)
        if grammar is None:
            _log(f"WARNING: Grammar {grammar_name} unavailable")
            return None

        try:
            with self._lock:
                with _redirect_stdout_fd_to_stderr():
                    result = self.model.create_completion(
                        prompt=prompt,
                        grammar=grammar,
                        max_tokens=max_tokens,
                        temperature=self.config.temperature,
                        top_k=self.config.top_k,
                        top_p=self.config.top_p,
                        repeat_penalty=self.config.repeat_penalty,
                    )
            text = result["choices"][0]["text"].strip()
            with self._lock:
                self.cache[cache_key] = text
            return text
        except Exception as e:
            _log(f"ERROR: LLM constrained generation failed: {e}")
            return None

    def generate(self, prompt: str, max_tokens: int = 256) -> Optional[str]:
        if not self.model:
            return None
        try:
            with self._lock:
                with _redirect_stdout_fd_to_stderr():
                    result = self.model.create_completion(
                        prompt=prompt,
                        max_tokens=max_tokens,
                        temperature=self.config.temperature,
                        top_k=self.config.top_k,
                        top_p=self.config.top_p,
                        repeat_penalty=self.config.repeat_penalty,
                    )
            return result["choices"][0]["text"].strip()
        except Exception as e:
            _log(f"ERROR: LLM generation failed: {e}")
            return None


def _resolve_default_model_path() -> str:
    env_path = os.environ.get("INTERVIEWER_MODEL_PATH", "").strip()
    if env_path and os.path.isfile(env_path) and os.path.getsize(env_path) > 1_000_000:
        return env_path
    candidates = [
        "/opt/models/model.gguf",
        str(Path(__file__).resolve().parents[2] / "models" / "model.gguf"),
        str(Path(__file__).resolve().parents[2] / "models" / "weights" / "qwen2.5-coder-1.5b-instruct-q4_k_m.gguf"),
        str(Path(__file__).resolve().parents[3] / "models_cache" / "qwen2.5-coder-1.5b-instruct-q4_k_m.gguf"),
        str(Path(__file__).resolve().parents[3] / "models_cache" / "Qwen3-4B-Instruct-2507-Q4_K_M.gguf"),
    ]
    for path in candidates:
        if os.path.isfile(path) and os.path.getsize(path) > 1_000_000:
            return path
    return env_path or "/opt/models/model.gguf"


_runtime: Optional[LLMRunTime] = None
_runtime_lock = threading.Lock()


def get_llm_runtime() -> Optional[LLMRunTime]:
    global _runtime
    with _runtime_lock:
        if _runtime is None:
            model_path = _resolve_default_model_path()
            n_gpu = int(os.environ.get("INTERVIEWER_N_GPU_LAYERS", "-1"))
            allow_slow = os.environ.get("INTERVIEWER_ALLOW_SLOW_LLM", "0") == "1"
            config = LLMConfig(model_path=model_path, n_gpu_layers=n_gpu, require_fast_gpu=not allow_slow)
            _runtime = LLMRunTime(config)
        return _runtime


def init_llm_runtime(model_path: str = None, n_gpu_layers: int = -1) -> LLMRunTime:
    global _runtime
    with _runtime_lock:
        resolved = model_path or _resolve_default_model_path()
        config = LLMConfig(model_path=resolved, n_gpu_layers=n_gpu_layers)
        _runtime = LLMRunTime(config)
        return _runtime
