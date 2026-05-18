# Tree of Thoughts на Qwen без серверов

Это компактная версия Tree of Thoughts, переписанная под локальный запуск Qwen через `transformers`. Алгоритм ToT/BFS остался прежним: модель генерирует промежуточные варианты, оценивает состояния, выбирает лучшие ветки и продолжает поиск.

Никаких сетевых прослоек и внешних платных SDK не требуется. Модель и веса загружаются прямо в Python-процесс через Hugging Face.

## Что внутри

- `src/tot/methods/bfs.py` - ToT + BFS и naive sampling.
- `src/tot/models.py` - прямой запуск Qwen через `AutoTokenizer` и `AutoModelForCausalLM`.
- `src/tot/qwen.py` - список Qwen-моделей и короткие алиасы.
- `src/tot/tasks/` - задачи `game24`, `text`, `crosswords`.
- `run.py` - CLI для экспериментов.

## Локальная установка

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

На машине без GPU это будет работать очень медленно. Нормальный сценарий для этого проекта - Google Colab с GPU.

## Запуск в Google Colab

1. Включи GPU: `Runtime -> Change runtime type -> GPU`.

2. Проверь видеокарту:

```python
!nvidia-smi
```

Если дали T4 16 GB, начни с `qwen2.5-3b`. Если L4/A100, можно пробовать `qwen2.5-7b` и крупнее.

3. Установи проект:

```python
%cd /content/tree-of-thought-llm
!pip install -q -r requirements.txt
!pip install -q -e .
```

4. Для первого запуска лучше ограничить генерацию:

```python
import os

os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"
os.environ["QWEN_MAX_NEW_TOKENS"] = "512"
os.environ["QWEN_DTYPE"] = "float16"
os.environ["QWEN_DEVICE_MAP"] = "auto"
os.environ["QWEN_DISABLE_THINKING"] = "1"
```

5. Предзагрузи модель. Это отделяет проблемы скачивания от запуска ToT:

```python
from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="Qwen/Qwen2.5-3B-Instruct",
    local_files_only=False,
    max_workers=1,
)
```

6. Запусти Game24:

```python
!python run.py \
  --model qwen2.5-3b \
  --task game24 \
  --task_start_index 900 \
  --task_end_index 901 \
  --method_generate propose \
  --method_evaluate value \
  --method_select greedy \
  --n_evaluate_sample 3 \
  --n_select_sample 5
```

Когда убедишься, что всё работает, можно заменить модель:

```python
!python run.py --model qwen2.5-7b --task game24 ...
```

## Выбор модели

Показать встроенный список:

```bash
python run.py --list_models
```

Можно передавать алиас:

```bash
python run.py --model qwen2.5-7b --task game24 ...
```

Или полный Hugging Face id:

```bash
python run.py --model Qwen/Qwen2.5-14B-Instruct --task game24 ...
```

## Рекомендуемые модели

- `qwen2.5-3b` - стартовый вариант для Colab T4.
- `qwen2.5-7b` - базовый вариант для L4/A100 или если хватает памяти.
- `qwen2.5-math-7b` - хороший кандидат для Game24.
- `qwen2.5-14b` / `qwen2.5-32b` - лучше качество, но нужен более сильный GPU.
- `qwen3-8b` / `qwen3-14b` - можно использовать, но thinking mode лучше держать выключенным.
- `qwen3-instruct-*-2507` - instruct-варианты Qwen3 без reasoning-блока, удобнее для парсинга.

## Переменные окружения

- `QWEN_MODEL` - модель по умолчанию для прямых вызовов `qwen(...)`.
- `QWEN_CACHE_DIR` - директория кеша Hugging Face с весами.
- `QWEN_LOCAL_FILES_ONLY=1` - использовать только уже скачанные веса.
- `QWEN_DTYPE` - `auto`, `float16`, `bfloat16`, `float32`; для Colab T4 обычно ставь `float16`.
- `QWEN_DEVICE_MAP` - по умолчанию `auto`.
- `QWEN_MAX_NEW_TOKENS` - лимит новых токенов, по умолчанию берётся из вызова.
- `QWEN_TOP_P` - по умолчанию `0.8`.
- `QWEN_TOP_K` - по умолчанию `20`.
- `QWEN_DISABLE_THINKING` - для Qwen3 отключает thinking mode, по умолчанию включено.

## Ноутбук

`test.ipynb` уже настроен на прямой запуск через `transformers`. В первой ячейке можно выбрать модель:

```python
args.model = "qwen2.5-3b"
```

Первый запуск скачает веса модели в кеш Hugging Face. Последующие запуски будут брать их из кеша.

## Частая ошибка

Если видишь:

```text
ModuleNotFoundError: No module named 'torch'
```

значит зависимости установлены не в тот Python/kernel или ещё не установлены после обновления проекта. В ноутбуке выполни:

```python
%pip install -r requirements.txt
%pip install -e .
```

После установки перезапусти kernel и запускай ячейки заново.

Если видишь:

```text
Broken pipe thrown while requesting HEAD https://huggingface.co/...
```

это сбой сетевого соединения при скачивании весов с Hugging Face. Код тут ни при чём: повтори ячейку предзагрузки модели, проверь интернет/VPN, либо запускай в Colab. Если загрузка часто рвётся, оставь `max_workers=1`, как в README, чтобы Hugging Face Hub не делал параллельные запросы.

Предупреждение:

```text
TqdmWarning: IProgress not found
```

не ломает запуск. Оно убирается установкой `ipywidgets` из `requirements.txt` и перезапуском kernel.

## Источники

- Qwen3 model card с прямым `transformers`-примером: https://huggingface.co/Qwen/Qwen3-8B
- Qwen2.5 release: https://qwenlm.github.io/blog/qwen2.5/
