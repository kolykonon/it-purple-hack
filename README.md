# Сервис для генерации черновиков объявлений

 Этот репозиторий — минимальный сервис для генерации черновиков объявлений по микрокатегориям (специализация — ремонт и отделка). Код сочетает эвристику для поиска кандидатов и LLM для формирования черновиков.

## Зачем нужен проект

Проект помогает автоматически выделять из текста объявления дополнительные услуги (микрокатегории) и генерировать черновики текстов для этих самостоятельных услуг. Это экономит время при подготовке объявлений и служит базовой моделью для автоматизации модерации/категоризации.

## Что делает программа

- Загружает словари микрокатегорий и датасет в `src/services/loading_service.py`
- Находит кандидатов по ключевым фразам в `src/services/candidate_finder.py`
- Анализирует текст с помощью LLM в `src/services/llm_service.py` (использует OpenRouter/LLM API, есть fallback)
- Эксперименты и метрики в `scripts/` (evaluate.py, full_metrics_detailed.py)

## Быстрый старт (локально)

Требования: Python 3.13+, Poetry.

1. Клонируйте репозиторий

```bash
git clone <repo-url>
cd avito
```

2. Установите зависимости

```bash
poetry lock
poetry install
```

Если добавляли/меняли зависимости вручную: `poetry lock --no-update` может помочь сохранить существующий lock.

3. Настройте переменные окружения — создайте `.env` на основе `.env.example`:

```bash
cp .env.example .env
# отредактируйте .env
```

Обязательные переменные в `.env`:

- OPENROUTER_API_KEY — ключ OpenRouter (можно оставить пустым: код использует локальный fallback для разработки)
- MODEL — модель LLM (по умолчанию в `src/core/config.py` задана `google/gemini-2.0-flash-001`)
- OPENROUTER_BASE_URL — базовый URL OpenRouter API (по умолчанию)

4. Запуск API локально

```bash
poetry run uvicorn src.main:app --host 0.0.0.0 --port 8000
```

API:
- POST /drafts — генерирует черновики. Схемы запроса/ответа в `src/schemas.py`.

## Запуск тестов и бенчмарков

- unit-тесты

```bash
poetry run pytest -q
```

- baseline замер эвристики

```bash
poetry run python scripts/evaluate.py --mode baseline --limit 3000
```

## Docker

Сборка образа и запуск (через docker-compose):

```bash
docker-compose build --no-cache
docker-compose up
```

## Важные замечания по архитектуре

- Предобработка CSV нормализует заголовки и значения; код устойчив к «грязным» датасетам, но лучше привести CSV к ожидаемому формату.
- Лемматизация через `pymorphy3` ускоряется за счёт кэша. Под нагрузкой рекомендуется предварительно лемматизировать `keyPhrases` при загрузке.
- LLM-запросы имеют fallback: если `OPENROUTER_API_KEY` пустой, используется локальная функция `llm_fallback` для отладки.

## .env — какие ключи и зачем

- OPENROUTER_API_KEY — ключ для вызова LLM через OpenRouter. Без него LLMService будет использовать локальный fallback.
- MODEL — имя модели, передаётся в клиент LLM.
- OPENROUTER_BASE_URL — endpoint OpenRouter API.

## Метрики

### Результаты baseline (эвристика). Только получение detectedMcIds
```
Detected precision:      0.6265
Detected recall:         0.7191
Detected F1:             0.6696
TP/FP/FN (detected):     4996/2978/1952
Total items:             2477
```

### Результаты full на 50 примерах
```
=== full ===
Precision (split):       0.4667
Recall (split):          0.35
F1 (split):              0.4
ShouldSplit accuracy:    0.6
Detected precision:      0.6529
Detected recall:         0.7708
Detected F1:             0.707
TP/FP/FN (split):        28/32/52
TP/FP/FN (detected):     111/59/33
Total items:             50
```

## Тестовые данные

Заполненый тестовый датасет находится в : [artifacts/rnc_test_filled.csv](artifacts/rnc_test_filled.csv)
