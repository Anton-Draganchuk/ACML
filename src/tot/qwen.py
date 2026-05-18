from dataclasses import dataclass
import re


@dataclass(frozen=True)
class QwenModel:
    alias: str
    model_id: str
    family: str
    size: str
    purpose: str


DEFAULT_MODEL_ALIAS = "qwen2.5-7b"

QWEN_MODELS = (
    QwenModel("qwen2.5-0.5b", "Qwen/Qwen2.5-0.5B-Instruct", "Qwen2.5", "0.5B", "very small smoke tests"),
    QwenModel("qwen2.5-1.5b", "Qwen/Qwen2.5-1.5B-Instruct", "Qwen2.5", "1.5B", "small tests"),
    QwenModel("qwen2.5-3b", "Qwen/Qwen2.5-3B-Instruct", "Qwen2.5", "3B", "lightweight experiments"),
    QwenModel("qwen2.5-7b", "Qwen/Qwen2.5-7B-Instruct", "Qwen2.5", "7B", "default ToT baseline"),
    QwenModel("qwen2.5-14b", "Qwen/Qwen2.5-14B-Instruct", "Qwen2.5", "14B", "better reasoning"),
    QwenModel("qwen2.5-32b", "Qwen/Qwen2.5-32B-Instruct", "Qwen2.5", "32B", "stronger GPU runs"),
    QwenModel("qwen2.5-72b", "Qwen/Qwen2.5-72B-Instruct", "Qwen2.5", "72B", "large quality baseline"),
    QwenModel("qwen2.5-1m-7b", "Qwen/Qwen2.5-7B-Instruct-1M", "Qwen2.5-1M", "7B", "long context"),
    QwenModel("qwen2.5-1m-14b", "Qwen/Qwen2.5-14B-Instruct-1M", "Qwen2.5-1M", "14B", "long context"),
    QwenModel("qwen2.5-math-1.5b", "Qwen/Qwen2.5-Math-1.5B-Instruct", "Qwen2.5-Math", "1.5B", "math-focused"),
    QwenModel("qwen2.5-math-7b", "Qwen/Qwen2.5-Math-7B-Instruct", "Qwen2.5-Math", "7B", "math-focused"),
    QwenModel("qwen2.5-math-72b", "Qwen/Qwen2.5-Math-72B-Instruct", "Qwen2.5-Math", "72B", "large math-focused"),
    QwenModel("qwen2.5-coder-0.5b", "Qwen/Qwen2.5-Coder-0.5B-Instruct", "Qwen2.5-Coder", "0.5B", "tiny code-focused"),
    QwenModel("qwen2.5-coder-1.5b", "Qwen/Qwen2.5-Coder-1.5B-Instruct", "Qwen2.5-Coder", "1.5B", "code-focused"),
    QwenModel("qwen2.5-coder-3b", "Qwen/Qwen2.5-Coder-3B-Instruct", "Qwen2.5-Coder", "3B", "code-focused"),
    QwenModel("qwen2.5-coder-7b", "Qwen/Qwen2.5-Coder-7B-Instruct", "Qwen2.5-Coder", "7B", "code-focused"),
    QwenModel("qwen2.5-coder-14b", "Qwen/Qwen2.5-Coder-14B-Instruct", "Qwen2.5-Coder", "14B", "code-focused"),
    QwenModel("qwen2.5-coder-32b", "Qwen/Qwen2.5-Coder-32B-Instruct", "Qwen2.5-Coder", "32B", "strong code-focused"),
    QwenModel("qwen3-0.6b", "Qwen/Qwen3-0.6B", "Qwen3", "0.6B", "tiny reasoning model"),
    QwenModel("qwen3-1.7b", "Qwen/Qwen3-1.7B", "Qwen3", "1.7B", "small reasoning model"),
    QwenModel("qwen3-4b", "Qwen/Qwen3-4B", "Qwen3", "4B", "reasoning model"),
    QwenModel("qwen3-8b", "Qwen/Qwen3-8B", "Qwen3", "8B", "reasoning model"),
    QwenModel("qwen3-14b", "Qwen/Qwen3-14B", "Qwen3", "14B", "reasoning model"),
    QwenModel("qwen3-32b", "Qwen/Qwen3-32B", "Qwen3", "32B", "strong reasoning model"),
    QwenModel("qwen3-30b-a3b", "Qwen/Qwen3-30B-A3B", "Qwen3-MoE", "30B/A3B", "efficient MoE reasoning"),
    QwenModel("qwen3-235b-a22b", "Qwen/Qwen3-235B-A22B", "Qwen3-MoE", "235B/A22B", "large MoE reasoning"),
    QwenModel("qwen3-instruct-4b-2507", "Qwen/Qwen3-4B-Instruct-2507", "Qwen3-Instruct", "4B", "non-thinking instruct"),
    QwenModel("qwen3-instruct-30b-a3b-2507", "Qwen/Qwen3-30B-A3B-Instruct-2507", "Qwen3-Instruct", "30B/A3B", "non-thinking instruct MoE"),
    QwenModel("qwen3-instruct-235b-a22b-2507", "Qwen/Qwen3-235B-A22B-Instruct-2507", "Qwen3-Instruct", "235B/A22B", "large non-thinking instruct MoE"),
)

_MODELS_BY_ALIAS = {model.alias: model for model in QWEN_MODELS}


def resolve_model(name: str | None) -> QwenModel:
    if not name:
        name = DEFAULT_MODEL_ALIAS
    if name in _MODELS_BY_ALIAS:
        return _MODELS_BY_ALIAS[name]
    return QwenModel(name, name, "custom", "unknown", "custom Hugging Face or served model id")


def model_id(name: str | None) -> str:
    return resolve_model(name).model_id


def slugify_model(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name).strip("_")


def format_model_table() -> str:
    headers = ("alias", "model id", "family", "size", "purpose")
    rows = [(m.alias, m.model_id, m.family, m.size, m.purpose) for m in QWEN_MODELS]
    widths = [max(len(str(row[i])) for row in (headers, *rows)) for i in range(len(headers))]

    def fmt(row):
        return "  ".join(str(cell).ljust(widths[i]) for i, cell in enumerate(row))

    return "\n".join([fmt(headers), fmt(tuple("-" * width for width in widths)), *(fmt(row) for row in rows)])
