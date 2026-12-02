"""KenLM training and saved-bundle loading.

``KenLMModel`` wraps ``kenlm.Model`` with ``train`` / ``save`` / ``score`` and
the scoring methods ``logprob``, ``perplexity``, and ``select_best``. Those
take an optional ``order`` that truncates the history to ``order - 1`` words.
Order 1 is kept as the ``lmplz`` ARPA file and scored by ``UnigramModel``,
because KenLM's query code needs at least a bigram.
A local joblib is preferred for ``load_model``; otherwise the DVC remote in
``.dvc/config`` is read with ``dvc.api.open`` and cached by md5. An ``s3://``
remote needs ``AWS_ACCESS_KEY_ID`` and ``AWS_SECRET_ACCESS_KEY``.
"""

from __future__ import annotations

import math
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import joblib
from dotenv import load_dotenv

from speech_recognition_model.config import ROOT

_MODEL_REPO = "https://github.com/Sidel-Meril/nlp-speech-recognition-xyzh.git"
_MODEL_REMOTE = "demo"
_MODEL_RELATIVE = "models/speech_kenlm.joblib"
_PREPROCESSOR_RELATIVE = "models/speech_preprocessor.joblib"
_session: tuple[str, str | None, Path] | None = None


class KenLMModel:
    """Wrapper around ``kenlm.Model`` with train and save.

    Training runs KenLM ``lmplz`` then ``build_binary``. Orders >= 2 score with
    ``kenlm.Model``. Order 1 skips ``build_binary``, keeps the ARPA file, and
    scores with ``UnigramModel``.
    """

    trainer = "kenlm"

    @staticmethod
    def suffix(order: int) -> str:
        """File suffix ``save`` should use for this order."""
        return ".arpa" if order == 1 else ".klm"

    def __init__(self, model: object, path: str | None = None) -> None:
        self.model = model
        self.path = path

    @classmethod
    def train(cls, sentences: list[list[str]], order: int) -> KenLMModel:
        """Estimate with ``lmplz``, compile with ``build_binary``, return a loaded model."""
        if order < 1:
            raise ValueError("n-gram order must be at least 1")
        if not sentences:
            raise ValueError("language model training needs at least one sentence")
        trained = _train_arpa(sentences) if order == 1 else _train_binary(sentences, order)
        instance = cls(_open(trained))
        instance._temp = str(trained)
        return instance

    @classmethod
    def load(cls, path: Path | str) -> KenLMModel:
        """Load a KenLM binary, or an order-1 ARPA file, into a wrapper."""
        resolved = _resolve_model(str(path))
        if not resolved.is_file():
            raise FileNotFoundError(f"KenLM model not found: {resolved}")
        return cls(_open(resolved), stored_path(resolved))

    def save(self, path: Path) -> None:
        """Write the model file to ``path`` and point scoring at that file."""
        source = self._source_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        if source.resolve() != path.resolve():
            shutil.copy2(source, path)
        self.path = stored_path(path)
        self.model = _open(path.resolve())
        self._clear_temp()

    @property
    def order(self) -> int | None:
        """N-gram order of the loaded model."""
        order = getattr(self.model, "order", None)
        return None if order is None else int(order)

    def score(self, sent: str, bos: bool = True, eos: bool = True) -> float:
        return float(self.model.score(sent, bos=bos, eos=eos))

    def logprob(self, sent: str, order: int | None = None) -> float:
        """Log10 probability of ``sent``, including sentence boundaries.

        ``order`` below the model order scores every word with only ``order - 1``
        words of history. ``None`` or the model order is the full model.
        """
        own = self.order
        if order is None or own is None or order == own:
            return self.score(sent, bos=True, eos=True)
        if not 1 <= order < own:
            raise ValueError(f"order must be between 1 and {own}, got {order}")
        return _truncated_logprob(self.model, sent.split(), order)

    def perplexity(self, sent: str, order: int | None = None) -> float:
        """``10 ** (-log10 P / N)`` with ``N`` the number of words."""
        words = sent.split()
        if not words:
            return math.inf
        return 10 ** (-self.logprob(sent, order) / len(words))

    def select_best(
        self, candidates: list[str], order: int | None = None
    ) -> tuple[int, list[float]]:
        """Index of the lowest perplexity. Ties keep the earlier candidate."""
        scores = [self.perplexity(candidate, order) for candidate in candidates]
        best = min(range(len(scores)), key=lambda index: (scores[index], index))
        return best, scores

    def discard(self) -> None:
        """Delete the temp file of a model that was trained but never saved."""
        self._clear_temp()

    def _source_path(self) -> Path:
        temp = getattr(self, "_temp", None)
        if temp is not None:
            return Path(temp)
        if self.path is None:
            raise RuntimeError("KenLM model has no binary path; call save first")
        return _resolve_model(self.path)

    def _clear_temp(self) -> None:
        temp = getattr(self, "_temp", None)
        if temp is None:
            return
        Path(temp).unlink(missing_ok=True)
        del self._temp

    def __getstate__(self) -> dict[str, str]:
        if not self.path:
            raise RuntimeError("KenLM model must be saved before pickling")
        return {"path": self.path}

    def __setstate__(self, state: dict[str, str]) -> None:
        loaded = type(self).load(state["path"])
        self.model = loaded.model
        self.path = loaded.path


class UnigramModel:
    """Order-1 ARPA scored the way ``kenlm.Model.score`` scores it.

    A unigram ignores context, so ``bos`` changes nothing. Unknown words take
    the ``<unk>`` log probability, and ``eos`` adds ``</s>``.
    """

    order = 1

    def __init__(self, logprob: dict[str, float]) -> None:
        if "<unk>" not in logprob or "</s>" not in logprob:
            raise ValueError("unigram ARPA needs <unk> and </s> entries")
        self.logprob = logprob

    @classmethod
    def read(cls, path: Path) -> UnigramModel:
        logprob: dict[str, float] = {}
        in_unigrams = False
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.startswith("\\"):
                in_unigrams = line.strip() == "\\1-grams:"
                continue
            if in_unigrams and line.strip():
                fields = line.split("\t")
                logprob[fields[1]] = float(fields[0])
        return cls(logprob)

    def score(self, sent: str, bos: bool = True, eos: bool = True) -> float:
        del bos
        unknown = self.logprob["<unk>"]
        total = sum(self.logprob.get(word, unknown) for word in sent.split())
        if eos:
            total += self.logprob["</s>"]
        return float(total)


def _truncated_logprob(model: object, words: list[str], order: int) -> float:
    """Log10 P of ``words`` and ``</s>`` with at most ``order - 1`` words of history.

    A history that still reaches the sentence start begins from ``<s>``.
    Otherwise it starts from the null context, so order 1 is unigram scoring.
    """
    import kenlm

    history = ["<s>", *words]
    total = 0.0
    for index, word in enumerate([*words, "</s>"]):
        context = history[max(0, index + 2 - order) : index + 1]
        state = kenlm.State()
        if context and context[0] == "<s>":
            model.BeginSentenceWrite(state)
            context = context[1:]
        else:
            model.NullContextWrite(state)
        for token in context:
            following = kenlm.State()
            model.BaseScore(state, token, following)
            state = following
        total += model.BaseScore(state, word, kenlm.State())
    return float(total)


def _arpa_order(path: Path) -> int:
    """Highest ``ngram N=`` count in an ARPA header."""
    order = 0
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.startswith("ngram "):
                order = max(order, int(line.split()[1].split("=")[0]))
            elif line.startswith("\\") and order:
                break
    return order


def _open(path: Path) -> object:
    """``UnigramModel`` for an order-1 ARPA file, ``kenlm.Model`` otherwise."""
    if path.suffix == ".arpa" and _arpa_order(path) == 1:
        return UnigramModel.read(path)
    import kenlm

    return kenlm.Model(str(path))


def _linux_style(path: str) -> bool:
    return path.startswith("/") and not path.startswith("//")


def _wsl_tool(linux_path: str) -> list[str] | None:
    """If ``linux_path`` is executable inside WSL, return an argv prefix for it."""
    if os.name != "nt" or shutil.which("wsl.exe") is None:
        return None
    probe = subprocess.run(
        ["wsl.exe", "-e", "test", "-x", linux_path],
        check=False,
        capture_output=True,
    )
    if probe.returncode != 0:
        return None
    return ["wsl.exe", "-e", linux_path]


def _kenlm_tool(name: str) -> tuple[list[str], dict[str, str]]:
    """Resolve a KenLM binary from ``KENLM_BIN`` / ``KENLM_ROOT`` in ``.env``, else PATH."""
    load_dotenv(ROOT / ".env")
    env = os.environ.copy()
    candidates: list[str] = []
    bin_dir = env.get("KENLM_BIN", "").strip()
    if bin_dir:
        candidates.append(f"{bin_dir.rstrip('/')}/{name}")
        if not _linux_style(bin_dir):
            env["PATH"] = str(Path(bin_dir)) + os.pathsep + env.get("PATH", "")
    root = env.get("KENLM_ROOT", "").strip()
    if root:
        candidates.append(f"{root.rstrip('/')}/build/bin/{name}")
    for candidate in candidates:
        if Path(candidate).is_file():
            return [candidate], env
        wsl_cmd = _wsl_tool(candidate) if _linux_style(candidate) else None
        if wsl_cmd is not None:
            return wsl_cmd, env
    found = shutil.which(name, path=env.get("PATH"))
    if found:
        return [found], env
    raise RuntimeError(
        f"{name} not found. Set KENLM_BIN (or KENLM_ROOT) in .env to the KenLM "
        "build bin directory, or put KenLM tools on PATH "
        "(https://github.com/kpu/kenlm)."
    )


def _tool_arg_path(cmd: list[str], path: Path) -> str:
    """Translate a host path when the KenLM tool runs under WSL."""
    if not cmd or Path(cmd[0]).name.lower() not in {"wsl", "wsl.exe"}:
        return str(path)
    translated = subprocess.run(
        ["wsl.exe", "-e", "wslpath", "-u", str(path.resolve())],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="strict",
        check=False,
    )
    if translated.returncode != 0 or not translated.stdout.strip():
        detail = (translated.stderr or translated.stdout or "").strip()
        raise RuntimeError(f"wslpath failed for {path}: {detail}")
    return translated.stdout.strip()


def _lmplz(sentences: list[list[str]], order: int) -> str:
    """ARPA text from ``lmplz -o order``."""
    lmplz_cmd, env = _kenlm_tool("lmplz")
    corpus = "\n".join(" ".join(tokens) for tokens in sentences) + "\n"
    completed = subprocess.run(
        [*lmplz_cmd, "-o", str(order), "--discount_fallback"],
        input=corpus,
        text=True,
        encoding="utf-8",
        errors="strict",
        capture_output=True,
        check=False,
        env=env,
    )
    if completed.returncode != 0 or "\\data\\" not in completed.stdout:
        detail = (completed.stderr or completed.stdout or "").strip()
        raise RuntimeError(f"lmplz failed (exit {completed.returncode}): {detail}")
    return completed.stdout


def _train_arpa(sentences: list[list[str]]) -> Path:
    """Run ``lmplz -o 1``; return a temp ``.arpa`` path."""
    text = _lmplz(sentences, 1)
    handle = tempfile.NamedTemporaryFile(suffix=".arpa", delete=False)
    handle.close()
    arpa = Path(handle.name)
    arpa.write_text(text, encoding="utf-8")
    return arpa


def _train_binary(sentences: list[list[str]], order: int) -> Path:
    """Run ``lmplz`` then ``build_binary``; return a temp ``.klm`` path."""
    build_cmd, env = _kenlm_tool("build_binary")
    text = _lmplz(sentences, order)
    with tempfile.TemporaryDirectory() as tmp:
        arpa_path = Path(tmp) / "model.arpa"
        arpa_path.write_text(text, encoding="utf-8")
        handle = tempfile.NamedTemporaryFile(suffix=".klm", delete=False)
        handle.close()
        binary = Path(handle.name)
        try:
            built = subprocess.run(
                [
                    *build_cmd,
                    _tool_arg_path(build_cmd, arpa_path),
                    _tool_arg_path(build_cmd, binary),
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="strict",
                check=False,
                env=env,
            )
            if built.returncode != 0 or not binary.is_file() or binary.stat().st_size == 0:
                detail = (built.stderr or built.stdout or "").strip()
                binary.unlink(missing_ok=True)
                raise RuntimeError(
                    f"build_binary failed (exit {built.returncode}): {detail}"
                )
        except Exception:
            binary.unlink(missing_ok=True)
            raise
        return binary


def _resolve_model(stored: str) -> Path:
    path = Path(stored)
    if path.is_file():
        return path
    candidate = ROOT / stored
    if candidate.is_file():
        return candidate
    return path


def stored_path(path: Path) -> str:
    resolved = path.resolve()
    try:
        relative = resolved.relative_to(ROOT.resolve())
    except ValueError:
        return str(resolved)
    return relative.as_posix()


def _env(name: str) -> str:
    return os.getenv(f"SPEECH_LM_{name}", "").strip()


def _cache_dir() -> Path:
    override = _env("CACHE")
    if override:
        return Path(override)
    local = os.getenv("LOCALAPPDATA", "").strip()
    if local:
        return Path(local) / "speech-lm"
    xdg = os.getenv("XDG_CACHE_HOME", "").strip()
    base = Path(xdg) if xdg else Path.home() / ".cache"
    return base / "speech-lm"


def _repo_and_rev() -> tuple[str, str | None]:
    repo = _env("REPO") or _MODEL_REPO
    rev = _env("REV") or None
    return repo, rev


def _checksum(info: dict[str, object]) -> str:
    sources: list[dict[str, object]] = [info]
    nested = info.get("dvc_info")
    if isinstance(nested, dict):
        sources.append(nested)
    for source in sources:
        raw = source.get("md5")
        if not isinstance(raw, str) or not raw.strip():
            raw = source.get("checksum")
        if isinstance(raw, str) and raw.strip():
            text = raw.strip()
            if text.startswith("md5:"):
                text = text[4:]
            return text.split(".", 1)[0]
    raise RuntimeError("DVC model info has no md5 checksum")


def _clone_error(repo: str) -> RuntimeError:
    return RuntimeError(
        f"could not clone {repo}. Authenticate to GitHub so this process can read it "
        "(gh auth login, or a credential helper for https://github.com)."
    )


def _remote_url(name: str) -> str:
    """URL of one remote in ``.dvc/config``. A local demo path is not ``s3://``."""
    config = (ROOT / ".dvc" / "config").read_text(encoding="utf-8")
    headers = {f"['remote \"{name}\"']", f'[remote "{name}"]'}
    in_section = False
    for line in config.splitlines():
        stripped = line.strip()
        if stripped.startswith("[") and stripped.endswith("]"):
            in_section = stripped in headers
            continue
        if not in_section:
            continue
        key, sep, raw = stripped.partition("=")
        if sep and key.strip() == "url":
            value = raw.strip().strip('"').strip("'")
            if value:
                return value
    raise RuntimeError(f"DVC remote {name} has no url in .dvc/config")


def _remote_md5(repo: str, rev: str | None) -> str:
    from dvc.api import DVCFileSystem
    from dvc.scm import CloneError

    os.environ.setdefault("GIT_TERMINAL_PROMPT", "0")
    filesystem = DVCFileSystem(repo, rev=rev) if rev else DVCFileSystem(repo)
    try:
        info = filesystem.info(_MODEL_RELATIVE)
    except CloneError as exc:
        raise _clone_error(repo) from exc
    return _checksum(info)


def _read_remote_model(repo: str, rev: str | None) -> bytes:
    import dvc.api
    from dvc.scm import CloneError

    os.environ.setdefault("GIT_TERMINAL_PROMPT", "0")
    kwargs: dict[str, object] = {"repo": repo, "remote": _MODEL_REMOTE, "mode": "rb"}
    if rev:
        kwargs["rev"] = rev
    try:
        with dvc.api.open(_MODEL_RELATIVE, **kwargs) as source:
            data = source.read()
    except CloneError as exc:
        raise _clone_error(repo) from exc
    if not data:
        raise RuntimeError(f"DVC remote returned an empty {_MODEL_RELATIVE}")
    return data


def _require_object_storage_credentials() -> None:
    url = _remote_url(_MODEL_REMOTE)
    if not url.startswith("s3://"):
        return
    load_dotenv(ROOT / ".env")
    key = os.getenv("AWS_ACCESS_KEY_ID", "").strip()
    secret = os.getenv("AWS_SECRET_ACCESS_KEY", "").strip()
    if key and secret:
        return
    raise RuntimeError(
        "AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY are required to download "
        f"the model from the {_MODEL_REMOTE} DVC remote."
    )


def fetch_cached_model() -> Path:
    """Md5-cached joblib. Download with ``dvc.api.open`` when the hash is new."""
    global _session
    repo, rev = _repo_and_rev()
    cached = _session
    if cached is not None and cached[0] == repo and cached[1] == rev and cached[2].is_file():
        return cached[2]
    digest = _remote_md5(repo, rev)
    dest = _cache_dir() / f"{digest}.joblib"
    if not dest.is_file():
        _require_object_storage_credentials()
        dest.parent.mkdir(parents=True, exist_ok=True)
        partial = dest.with_suffix(".joblib.partial")
        try:
            partial.write_bytes(_read_remote_model(repo, rev))
        except RuntimeError:
            raise
        except Exception as exc:
            raise RuntimeError(
                f"could not download {_MODEL_RELATIVE} from the {_MODEL_REMOTE} DVC remote"
            ) from exc
        partial.replace(dest)
    _session = (repo, rev, dest)
    return dest


def ensure_model_file(path: Path | str | None = None) -> Path:
    """Named file, env file, local artifact, then the DVC md5 cache."""
    if path is not None and str(path).strip():
        chosen: Path | None = Path(path)
    else:
        override = _env("MODEL")
        chosen = Path(override) if override else None
    if chosen is not None:
        if not chosen.is_file():
            raise FileNotFoundError(f"speech lm model not found: {chosen}")
        return chosen
    local = ROOT / _MODEL_RELATIVE
    if local.is_file():
        return local
    return fetch_cached_model()


def load_model(path: Path | str | None = None) -> dict[str, object]:
    """Load the saved joblib. Keys include ``model`` and ``columns``."""
    bundle = joblib.load(ensure_model_file(path))
    if not isinstance(bundle, dict) or "model" not in bundle or "columns" not in bundle:
        raise TypeError(
            "speech lm model must be a joblib dict with model and columns, "
            f"got {type(bundle).__name__}"
        )
    return bundle


def load_preprocessor(path: Path | str | None = None) -> object:
    """Load the sklearn preprocessing pipeline dumped by stage 02."""
    if path is not None and str(path).strip():
        chosen = Path(path)
    else:
        chosen = ROOT / _PREPROCESSOR_RELATIVE
    if not chosen.is_file():
        raise FileNotFoundError(f"speech preprocessor not found: {chosen}")
    pipeline = joblib.load(chosen)
    if not hasattr(pipeline, "transform"):
        raise TypeError(
            "speech preprocessor must be a sklearn pipeline with transform, "
            f"got {type(pipeline).__name__}"
        )
    return pipeline
