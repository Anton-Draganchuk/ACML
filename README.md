# Tree of Thoughts на локальном Qwen

Компактная реализация Tree of Thoughts для прямого запуска Qwen через `transformers`. Без API, без vLLM, без HTTP-сервера: веса модели загружаются в текущий Python-процесс.

Целевой режим: сервер с несколькими GPU, но один запуск использует ровно одну выбранную карту, например одну A100 из 8.

## Что внутри

- `src/tot/methods/bfs.py` - ToT + BFS и naive sampling.
- `src/tot/models.py` - прямой запуск Qwen через `AutoTokenizer` и `AutoModelForCausalLM`.
- `src/tot/qwen.py` - список Qwen-моделей и короткие алиасы.
- `src/tot/tasks/` - задачи `game24`, `text`, `crosswords`.
- `run.py` - CLI для экспериментов.
- `test.ipynb` - основной ноутбук для выбора GPU, загрузки модели и тестов.

## Установка

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

Проверь GPU:

```bash
nvidia-smi
```

## Выбор одной GPU из 8

В ноутбуке или перед запуском CLI выбери физическую карту:

```python
import os

GPU_INDEX = 0
os.environ["CUDA_VISIBLE_DEVICES"] = str(GPU_INDEX)
os.environ["QWEN_DEVICE"] = "cuda:0"
os.environ.pop("QWEN_DEVICE_MAP", None)
```

Почему `cuda:0`, если выбрана физическая карта 3? Потому что `CUDA_VISIBLE_DEVICES=3` скрывает остальные GPU, и внутри процесса выбранная карта становится `cuda:0`.

Для одной A100 не нужен `device_map="auto"`. Он полезен для раскладки модели по нескольким GPU, а здесь мы специально используем одну карту.

## Базовая конфигурация

```python
import os

os.environ["QWEN_DEVICE"] = "cuda:0"
os.environ["QWEN_DTYPE"] = "float16"
os.environ["QWEN_MAX_NEW_TOKENS"] = "512"
os.environ["QWEN_DISABLE_THINKING"] = "1"
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"
```

Проверить, что PyTorch видит нужную GPU:

```python
from tot.models import qwen_runtime_info

qwen_runtime_info("qwen2.5-7b")
```

Ожидаемо:

```python
{
  "requested_device": "cuda:0",
  "cuda_available": True,
  "cuda_device_count": 1,
  ...
}
```

## Предзагрузка модели

```python
from huggingface_hub import snapshot_download
from tot.qwen import model_id

snapshot_download(
    repo_id=model_id("qwen2.5-7b"),
    local_files_only=False,
    max_workers=1,
)
```

Если сеть рвётся, повтори эту ячейку. Уже скачанные файлы будут взяты из кеша.

## Запуск теста Game24

В ноутбуке `test.ipynb` есть готовые ячейки:

1. установка зависимостей;
2. `nvidia-smi`;
3. выбор `GPU_INDEX`;
4. диагностика `qwen_runtime_info`;
5. предзагрузка модели;
6. smoke-test генерации;
7. запуск ToT на Game24.

CLI-эквивалент:

```bash
CUDA_VISIBLE_DEVICES=0 \
QWEN_DEVICE=cuda:0 \
QWEN_DTYPE=float16 \
QWEN_MAX_NEW_TOKENS=512 \
python run.py \
  --model qwen2.5-7b \
  --task game24 \
  --task_start_index 900 \
  --task_end_index 901 \
  --method_generate propose \
  --method_evaluate value \
  --method_select greedy \
  --n_evaluate_sample 3 \
  --n_select_sample 5
```

## Выбор модели

Показать список:

```bash
python run.py --list_models
```

Рекомендации для A100:

- `qwen2.5-7b` - быстрый базовый вариант.
- `qwen2.5-math-7b` - хороший кандидат для Game24.
- `qwen2.5-14b` - сильнее, всё ещё комфортно для A100.
- `qwen2.5-32b` - можно пробовать на A100 80 GB.
- `qwen3-8b` / `qwen3-14b` - использовать с `QWEN_DISABLE_THINKING=1`, чтобы ToT-парсинг не ломался от reasoning-блоков.

## Переменные окружения

- `CUDA_VISIBLE_DEVICES` - физическая GPU, которую видит процесс.
- `QWEN_DEVICE` - устройство внутри процесса: обычно `cuda:0`.
- `QWEN_DEVICE_MAP` - альтернативный режим `accelerate`; для одной GPU оставь пустым.
- `QWEN_DTYPE` - `float16`, `bfloat16`, `float32`, `auto`; для A100 можно `float16` или `bfloat16`.
- `QWEN_MAX_NEW_TOKENS` - лимит новых токенов.
- `QWEN_CACHE_DIR` - директория кеша Hugging Face.
- `QWEN_LOCAL_FILES_ONLY=1` - использовать только уже скачанные веса.
- `QWEN_TOP_P` - по умолчанию `0.8`.
- `QWEN_TOP_K` - по умолчанию `20`.
- `QWEN_DISABLE_THINKING` - для Qwen3 отключает thinking mode, по умолчанию включено.

## Частые ошибки

`ModuleNotFoundError: No module named 'torch'`

Установи зависимости в активный kernel:

```python
%pip install -r requirements.txt
%pip install -e .
```

`cuda_available=False`

Проверь `nvidia-smi`, CUDA-версию PyTorch и что `CUDA_VISIBLE_DEVICES` выставлен до первого `import torch`.

`Broken pipe ... huggingface.co`

Это сетевой сбой при скачивании весов. Повтори ячейку `snapshot_download(..., max_workers=1)`.

## Источники

- Qwen3 model card с `transformers`-примером: https://huggingface.co/Qwen/Qwen3-8B
- Qwen2.5 release: https://qwenlm.github.io/blog/qwen2.5/
