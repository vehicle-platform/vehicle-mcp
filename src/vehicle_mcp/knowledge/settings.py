"""Paths and the pinned embedding model for the knowledge layer."""

from __future__ import annotations

import math
import os
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path

DB_ENV = "VEHICLE_MCP_KNOWLEDGE_DB"
MODEL_DIR_ENV = "VEHICLE_MCP_MODEL_DIR"
RRF_K_ENV = "VEHICLE_MCP_RAG_RRF_K"
FTS_WEIGHT_ENV = "VEHICLE_MCP_RAG_FTS_WEIGHT"
VECTOR_WEIGHT_ENV = "VEHICLE_MCP_RAG_VECTOR_WEIGHT"
FTS_POOL_ENV = "VEHICLE_MCP_RAG_FTS_POOL"
VECTOR_POOL_MIN_ENV = "VEHICLE_MCP_RAG_VECTOR_POOL_MIN"
LEXICAL_TOP_N_ENV = "VEHICLE_MCP_RAG_LEXICAL_TOP_N"
MIN_SIMILARITY_ENV = "VEHICLE_MCP_RAG_MIN_SIMILARITY"
USE_PREFIXES_ENV = "VEHICLE_MCP_RAG_USE_PREFIXES"
DATA_ONLY_WEIGHT_ENV = "VEHICLE_MCP_RAG_DATA_ONLY_WEIGHT"
TRANSLATE_QUERY_ENV = "VEHICLE_MCP_RAG_TRANSLATE_QUERY"
LOCALE_OVERRIDES_ENV = "VEHICLE_MCP_RAG_LOCALE_OVERRIDES"
TR_MIN_SIMILARITY_ENV = "VEHICLE_MCP_RAG_TR_MIN_SIMILARITY"
TR_FTS_WEIGHT_ENV = "VEHICLE_MCP_RAG_TR_FTS_WEIGHT"
TR_LEXICAL_TOP_N_ENV = "VEHICLE_MCP_RAG_TR_LEXICAL_TOP_N"

DEFAULT_RRF_K = 60
DEFAULT_FTS_WEIGHT = 1.0
DEFAULT_VECTOR_WEIGHT = 1.0
DEFAULT_FTS_POOL = 50
DEFAULT_VECTOR_POOL_MIN = 30
DEFAULT_LEXICAL_TOP_N = 2
DEFAULT_USE_PREFIXES = True
DEFAULT_DATA_ONLY_WEIGHT = 0.25  # chosen on the tune split (G8-3c)
DEFAULT_TRANSLATE_QUERY = True  # dictionary query translation for non-English locales

# Turkish retrieval (T84), chosen on the `tune` split only (tests/retrieval_eval/README.md):
# a stricter cosine floor (fewer weak passages for out-of-domain Turkish queries), a heavier
# BM25 arm (the dictionary translation gives it more to match) and a wider lexical gate.
# OFF by default: it helped `tune` and `holdout` but not the frozen `test` split, so it is an
# opt-in (`VEHICLE_MCP_RAG_LOCALE_OVERRIDES=1`, or any `VEHICLE_MCP_RAG_TR_*` variable).
DEFAULT_TR_MIN_SIMILARITY = 0.86
DEFAULT_TR_FTS_WEIGHT = 2.0
DEFAULT_TR_LEXICAL_TOP_N = 5

MODEL_NAME = "intfloat/multilingual-e5-small"  # MIT
# Exact revision of the model owner's own repository (the ONNX export lives there).
MODEL_REVISION = "614241f622f53c4eeff9890bdc4f31cfecc418b3"
MODEL_ID = f"{MODEL_NAME}@{MODEL_REVISION[:12]}"
MODEL_DIM = 384
MODEL_URL = "https://huggingface.co/{name}/resolve/{revision}/{path}"


@dataclass(frozen=True)
class ModelFile:
    remote: str
    local: str
    size: int
    sha256: str


MODEL_FILES = (
    ModelFile(
        "onnx/model.onnx",
        "model.onnx",
        470_268_510,
        "ca456c06b3a9505ddfd9131408916dd79290368331e7d76bb621f1cba6bc8665",
    ),
    ModelFile(
        "onnx/tokenizer.json",
        "tokenizer.json",
        17_082_730,
        "0b44a9d7b51c3c62626640cda0e2c2f70fdacdc25bbbd68038369d14ebdf4c39",
    ),
)


def _home_dir(env: Mapping[str, str], var: str, fallback: str) -> Path:
    base = env.get(var, "").strip()
    return Path(base) if base else Path.home() / fallback


def default_db_path(env: Mapping[str, str] | None = None) -> Path:
    """The index file: `$VEHICLE_MCP_KNOWLEDGE_DB`, else under the user's data directory."""
    source = os.environ if env is None else env
    explicit = source.get(DB_ENV, "").strip()
    if explicit:
        return Path(explicit).expanduser()
    return _home_dir(source, "XDG_DATA_HOME", ".local/share") / "vehicle-mcp" / "knowledge.sqlite"


@dataclass(frozen=True)
class LocaleOverride:
    """Per-locale replacements of the base retrieval settings (`None` keeps the base value)."""

    min_similarity: float | None = None
    fts_weight: float | None = None
    lexical_top_n: int | None = None

    def __post_init__(self) -> None:
        sim = self.min_similarity
        if sim is not None and (isinstance(sim, bool) or not math.isfinite(sim) or abs(sim) > 1.0):
            raise ValueError(f"min_similarity must be a finite number in [-1, 1], got {sim!r}")
        weight = self.fts_weight
        if weight is not None and (
            isinstance(weight, bool) or not math.isfinite(weight) or weight < 0.0
        ):
            raise ValueError(f"fts_weight must be a finite number >= 0, got {weight!r}")
        top_n = self.lexical_top_n
        if top_n is not None and (isinstance(top_n, bool) or top_n < 0):
            raise ValueError(f"lexical_top_n must be an integer >= 0, got {top_n!r}")


def tuned_locale_overrides() -> dict[str, LocaleOverride]:
    """The tune-selected per-locale settings (opt-in, see above)."""
    return {
        "tr": LocaleOverride(
            min_similarity=DEFAULT_TR_MIN_SIMILARITY,
            fts_weight=DEFAULT_TR_FTS_WEIGHT,
            lexical_top_n=DEFAULT_TR_LEXICAL_TOP_N,
        )
    }


@dataclass(frozen=True)
class RetrievalSettings:
    """Tuneable parameters of existing hybrid retrieval (defaults reproduce baseline exactly)."""

    rrf_k: int = DEFAULT_RRF_K
    fts_weight: float = DEFAULT_FTS_WEIGHT
    vector_weight: float = DEFAULT_VECTOR_WEIGHT
    fts_pool: int = DEFAULT_FTS_POOL
    vector_pool_min: int = DEFAULT_VECTOR_POOL_MIN
    lexical_top_n: int = DEFAULT_LEXICAL_TOP_N
    min_similarity: float | None = None
    use_prefixes: bool = DEFAULT_USE_PREFIXES
    data_only_weight: float = DEFAULT_DATA_ONLY_WEIGHT
    translate_query: bool = DEFAULT_TRANSLATE_QUERY
    locale_overrides: dict[str, LocaleOverride] = field(default_factory=dict)

    def for_locale(self, locale: str) -> RetrievalSettings:
        """The settings for one query locale: the base values with its override applied."""
        override = self.locale_overrides.get(locale.strip().lower())
        if override is None:
            return self
        return replace(
            self,
            min_similarity=(
                self.min_similarity if override.min_similarity is None else override.min_similarity
            ),
            fts_weight=self.fts_weight if override.fts_weight is None else override.fts_weight,
            lexical_top_n=(
                self.lexical_top_n if override.lexical_top_n is None else override.lexical_top_n
            ),
            locale_overrides={},
        )

    def __post_init__(self) -> None:
        if isinstance(self.rrf_k, bool) or self.rrf_k <= 0:
            raise ValueError(f"rrf_k must be a positive integer, got {self.rrf_k!r}")
        for name, val in (
            ("fts_weight", self.fts_weight),
            ("vector_weight", self.vector_weight),
            ("data_only_weight", self.data_only_weight),
        ):
            if isinstance(val, bool) or not math.isfinite(val) or val < 0.0:
                raise ValueError(f"{name} must be a finite number >= 0, got {val!r}")
        for name, count in (
            ("fts_pool", self.fts_pool),
            ("vector_pool_min", self.vector_pool_min),
            ("lexical_top_n", self.lexical_top_n),
        ):
            if isinstance(count, bool) or count < 0:
                raise ValueError(f"{name} must be an integer >= 0, got {count!r}")
        if self.min_similarity is not None:
            sim = self.min_similarity
            if isinstance(sim, bool) or not math.isfinite(sim) or not (-1.0 <= sim <= 1.0):
                raise ValueError(f"min_similarity must be a finite number in [-1, 1], got {sim!r}")


def _parse_int_env(source: Mapping[str, str], var: str, default: int) -> int:
    raw = source.get(var, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        raise ValueError(f"{var} must be an integer, got {raw!r}") from None


def _parse_float_env(source: Mapping[str, str], var: str, default: float) -> float:
    raw = source.get(var, "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        raise ValueError(f"{var} must be a number, got {raw!r}") from None


def _parse_bool_env(source: Mapping[str, str], var: str, default: bool) -> bool:
    raw = source.get(var, "").strip().lower()
    if not raw:
        return default
    if raw in {"1", "true", "yes", "on"}:
        return True
    if raw in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"{var} must be a boolean (0/1/true/false), got {raw!r}")


def load_retrieval_settings(env: Mapping[str, str] | None = None) -> RetrievalSettings:
    """Read `RetrievalSettings` from `env` (or `os.environ`), validating every override."""
    source = os.environ if env is None else env
    raw_min_sim = source.get(MIN_SIMILARITY_ENV, "").strip()
    min_sim: float | None = None
    if raw_min_sim:
        min_sim = _parse_float_env(source, MIN_SIMILARITY_ENV, 0.0)
    overrides: dict[str, LocaleOverride] = {}
    tr_vars = (TR_MIN_SIMILARITY_ENV, TR_FTS_WEIGHT_ENV, TR_LEXICAL_TOP_N_ENV)
    explicit = any(source.get(v, "").strip() for v in tr_vars)
    if _parse_bool_env(source, LOCALE_OVERRIDES_ENV, explicit):
        tr_sim = DEFAULT_TR_MIN_SIMILARITY
        if source.get(TR_MIN_SIMILARITY_ENV, "").strip():
            tr_sim = _parse_float_env(source, TR_MIN_SIMILARITY_ENV, DEFAULT_TR_MIN_SIMILARITY)
        overrides["tr"] = LocaleOverride(
            min_similarity=tr_sim,
            fts_weight=_parse_float_env(source, TR_FTS_WEIGHT_ENV, DEFAULT_TR_FTS_WEIGHT),
            lexical_top_n=_parse_int_env(source, TR_LEXICAL_TOP_N_ENV, DEFAULT_TR_LEXICAL_TOP_N),
        )
    return RetrievalSettings(
        rrf_k=_parse_int_env(source, RRF_K_ENV, DEFAULT_RRF_K),
        fts_weight=_parse_float_env(source, FTS_WEIGHT_ENV, DEFAULT_FTS_WEIGHT),
        vector_weight=_parse_float_env(source, VECTOR_WEIGHT_ENV, DEFAULT_VECTOR_WEIGHT),
        fts_pool=_parse_int_env(source, FTS_POOL_ENV, DEFAULT_FTS_POOL),
        vector_pool_min=_parse_int_env(source, VECTOR_POOL_MIN_ENV, DEFAULT_VECTOR_POOL_MIN),
        lexical_top_n=_parse_int_env(source, LEXICAL_TOP_N_ENV, DEFAULT_LEXICAL_TOP_N),
        min_similarity=min_sim,
        use_prefixes=_parse_bool_env(source, USE_PREFIXES_ENV, DEFAULT_USE_PREFIXES),
        data_only_weight=_parse_float_env(source, DATA_ONLY_WEIGHT_ENV, DEFAULT_DATA_ONLY_WEIGHT),
        translate_query=_parse_bool_env(source, TRANSLATE_QUERY_ENV, DEFAULT_TRANSLATE_QUERY),
        locale_overrides=overrides,
    )


def default_model_dir(env: Mapping[str, str] | None = None) -> Path:
    """The model cache (outside every repo), one folder per pinned revision."""
    source = os.environ if env is None else env
    explicit = source.get(MODEL_DIR_ENV, "").strip()
    root = (
        Path(explicit).expanduser()
        if explicit
        else _home_dir(source, "XDG_CACHE_HOME", ".cache") / "vehicle-mcp" / "models"
    )
    return root / MODEL_NAME.split("/")[-1] / MODEL_REVISION
