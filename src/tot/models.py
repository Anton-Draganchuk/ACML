import os
import re
from functools import lru_cache
from typing import Any

from tot.qwen import DEFAULT_MODEL_ALIAS, model_id


completion_tokens = 0
prompt_tokens = 0


class QwenLoadError(RuntimeError):
    pass


def _missing_dependency_message() -> str:
    return (
        "Qwen direct inference requires torch, transformers and accelerate. "
        "Install them in the active notebook kernel with: "
        "%pip install -r requirements.txt"
    )


def _env_flag(name: str, default: str = "0") -> bool:
    return os.getenv(name, default).lower() not in {"0", "false", "no", "off"}


def _dtype():
    value = os.getenv("QWEN_DTYPE", "auto").lower()
    if value == "auto":
        return "auto"

    import torch

    aliases = {
        "fp16": "float16",
        "float16": "float16",
        "bf16": "bfloat16",
        "bfloat16": "bfloat16",
        "fp32": "float32",
        "float32": "float32",
    }
    if value not in aliases:
        raise QwenLoadError(f"Unsupported QWEN_DTYPE={value!r}")
    return getattr(torch, aliases[value])


def _device_map() -> str:
    return os.getenv("QWEN_DEVICE_MAP", "")


def _device_hint() -> str:
    return os.getenv("QWEN_DEVICE", "cuda:0")


def _cache_dir() -> str | None:
    return os.getenv("QWEN_CACHE_DIR") or None


def _max_new_tokens(default: int) -> int:
    return int(os.getenv("QWEN_MAX_NEW_TOKENS", str(default)))


def _top_p() -> float:
    return float(os.getenv("QWEN_TOP_P", "0.8"))


def _top_k() -> int:
    return int(os.getenv("QWEN_TOP_K", "20"))


def _disable_thinking(model: str) -> bool:
    return "qwen3" in model.lower() and _env_flag("QWEN_DISABLE_THINKING", "1")


def _strip_thinking(text: str) -> str:
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE).strip()


def _apply_stop(text: str, stop: str | list[str] | None) -> str:
    if stop is None:
        return text
    stops = [stop] if isinstance(stop, str) else stop
    cut = len(text)
    for token in stops:
        idx = text.find(token)
        if idx != -1:
            cut = min(cut, idx)
    return text[:cut]


@lru_cache(maxsize=2)
def _load_model(
    resolved_model: str,
    dtype_name: str,
    device_map: str,
    device_hint: str,
    cache_dir: str | None,
    local_only: bool,
):
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise QwenLoadError(_missing_dependency_message()) from exc

    kwargs: dict[str, Any] = {
        "torch_dtype": _dtype(),
        "cache_dir": cache_dir,
        "local_files_only": local_only,
    }

    if device_hint and device_map:
        raise QwenLoadError("Use either QWEN_DEVICE or QWEN_DEVICE_MAP, not both.")
    if device_hint:
        kwargs["device_map"] = None
    elif device_map:
        kwargs["device_map"] = device_map

    tokenizer = AutoTokenizer.from_pretrained(
        resolved_model,
        cache_dir=cache_dir,
        local_files_only=local_only,
    )
    model = AutoModelForCausalLM.from_pretrained(
        resolved_model,
        **kwargs,
    )
    if device_hint:
        model = model.to(device_hint)
    model.eval()
    return tokenizer, model


def _model_bundle(model: str):
    return _load_model(
        model,
        os.getenv("QWEN_DTYPE", "auto"),
        _device_map(),
        _device_hint(),
        _cache_dir(),
        _env_flag("QWEN_LOCAL_FILES_ONLY", "0"),
    )


def qwen_runtime_info(model: str | None = None) -> dict[str, Any]:
    import torch

    resolved_model = model_id(model or os.getenv("QWEN_MODEL", DEFAULT_MODEL_ALIAS))
    requested_device = _device_hint() or f"device_map={_device_map()}"
    cuda_available = torch.cuda.is_available()
    mps_available = hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
    cuda_devices = []
    if cuda_available:
        cuda_devices = [
            {
                "index": i,
                "name": torch.cuda.get_device_name(i),
                "total_memory_gb": round(torch.cuda.get_device_properties(i).total_memory / 1024**3, 2),
            }
            for i in range(torch.cuda.device_count())
        ]
    return {
        "model": resolved_model,
        "requested_device": requested_device,
        "dtype": os.getenv("QWEN_DTYPE", "auto"),
        "cuda_available": cuda_available,
        "cuda_device_count": torch.cuda.device_count() if cuda_available else 0,
        "cuda_devices": cuda_devices,
        "mps_available": mps_available,
    }


def _chat_text(tokenizer: Any, messages: list[dict[str, str]], model: str) -> str:
    kwargs: dict[str, Any] = {
        "tokenize": False,
        "add_generation_prompt": True,
    }
    if _disable_thinking(model):
        kwargs["enable_thinking"] = False

    try:
        return tokenizer.apply_chat_template(messages, **kwargs)
    except TypeError:
        kwargs.pop("enable_thinking", None)
        return tokenizer.apply_chat_template(messages, **kwargs)


def qwen(
    prompt: str,
    model: str | None = None,
    temperature: float = 0.7,
    max_tokens: int = 1000,
    n: int = 1,
    stop: str | list[str] | None = None,
) -> list[str]:
    messages = [{"role": "user", "content": prompt}]
    return chatqwen(messages, model=model, temperature=temperature, max_tokens=max_tokens, n=n, stop=stop)


def chatqwen(
    messages: list[dict[str, str]],
    model: str | None = None,
    temperature: float = 0.7,
    max_tokens: int = 1000,
    n: int = 1,
    stop: str | list[str] | None = None,
) -> list[str]:
    global completion_tokens, prompt_tokens

    try:
        import torch
    except ImportError as exc:
        raise QwenLoadError(_missing_dependency_message()) from exc

    resolved_model = model_id(model or os.getenv("QWEN_MODEL", DEFAULT_MODEL_ALIAS))
    tokenizer, hf_model = _model_bundle(resolved_model)
    text = _chat_text(tokenizer, messages, resolved_model)
    inputs = tokenizer([text], return_tensors="pt")
    inputs = inputs.to(hf_model.device)

    prompt_len = int(inputs["input_ids"].shape[-1])
    prompt_tokens += prompt_len * n

    generation_kwargs: dict[str, Any] = {
        **inputs,
        "max_new_tokens": _max_new_tokens(max_tokens),
        "pad_token_id": tokenizer.eos_token_id,
    }
    if temperature and temperature > 0:
        generation_kwargs.update(
            {
                "do_sample": True,
                "temperature": temperature,
                "top_p": _top_p(),
                "top_k": _top_k(),
            }
        )
    else:
        generation_kwargs["do_sample"] = False

    outputs: list[str] = []
    with torch.inference_mode():
        for _ in range(n):
            generated = hf_model.generate(**generation_kwargs)
            output_ids = generated[0][prompt_len:]
            completion_tokens += int(output_ids.shape[-1])
            text = tokenizer.decode(output_ids, skip_special_tokens=True)
            text = _apply_stop(_strip_thinking(text), stop).strip()
            outputs.append(text)

    return outputs


def qwen_usage(*_args, **_kwargs):
    return {"completion_tokens": completion_tokens, "prompt_tokens": prompt_tokens, "cost": 0}
