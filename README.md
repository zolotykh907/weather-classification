# Классификация погоды

Многоклассовая классификация погодных условий по изображениям с использованием
нейросетей.

## Содержание

- [Описание проекта](#описание-проекта)
- [Установка](#установка)
- [Использование CLI](#использование-cli)
- [Обучение](#обучение)
- [Экспорт моделей](#экспорт-моделей)
- [Инференс](#инференс)
- [Структура проекта](#структура-проекта)
- [Разработка](#разработка)

## Описание проекта

### Обзор

Этот проект реализует решение на основе глубокого обучения для классификации
погодных условий по изображениям. Модель может определять различные типы погоды,
такие как облачность, дождь, солнечная погода и рассвет. Это может быть полезно
для автоматизированных систем мониторинга погоды, приложений для организации
фотографий и экологических исследований.

### Набор данных

В проекте используется
[Multiclass Weather Dataset](https://www.kaggle.com/datasets/pratik2901/multiclass-weather-dataset)
с Kaggle. Этот набор данных содержит изображения различных погодных условий,
организованных в несколько классов:

- **Cloudy (Облачно)**
- **Rain (Дождь)**
- **Shine (Солнечно)**
- **Sunrise (Рассвет)**

Набор данных содержит 1125 изображений, примерно по 300 изображений на каждый
класс. Изображения в формате JPG с различными разрешениями.

### Архитектура модели

В проекте используется сверточная нейронная сеть на основе архитектуры ResNet:

- **Базовая модель**: ResNet-18, предварительно обученная на ImageNet
- **Модификации**: Пользовательская классификационная голова для 4-классовой
  классификации погоды
- **Фреймворк обучения**: PyTorch для обучения
- **Оптимизация**: Оптимизатор Adam

### Метрики

Модель оценивается с использованием:

- **Accuracy (Точность)**: Общая точность классификации по всем классам
- **Loss (Потери)**: Кросс-энтропия для многоклассовой классификации
- **Метрики по классам**: Precision, recall и F1-score для каждого погодного
  условия

### Ожидаемые результаты

На основе характеристик набора данных и архитектуры модели:

- Точность: >85% на тестовом наборе
- Сбалансированная производительность по всем классам погоды
- Быстрое время инференса, подходящее для приложений реального времени

## Установка

### Требования

- Python 3.10 или выше
- Менеджер пакетов [uv](https://github.com/astral-sh/uv)

### Установка с uv (рекомендуется)

```bash
# Установите uv, если еще не установлен
curl -LsSf https://astral.sh/uv/install.sh | sh

# Клонируйте репозиторий
git clone <your-repo-url>
cd weather-classification

# Создайте виртуальное окружение
uv venv

# Активируйте окружение
source .venv/bin/activate

# Синхронизируйте все зависимости из lock-файла
uv sync --extra dev

# Настройте pre-commit
pre-commit install
```

### Настройка данных

Проект использует DVC (Data Version Control) для управления наборами данных.

#### Вариант 1: Через DVC (если настроен remote)

```bash
# Инициализируйте DVC (если еще не сделано)
dvc init

# Загрузите данные из удаленного хранилища
dvc pull
```

#### Вариант 2: Автоматическая загрузка с Kaggle

Проект поддерживает автоматическую загрузку данных через Kaggle API при первом
запуске обучения.

**Настройка Kaggle API:**

1. Установите Kaggle API (опционально):

   ```bash
   uv pip install kaggle
   ```

2. Получите API credentials:
   - Зайдите на [Kaggle Account Settings](https://www.kaggle.com/settings)
   - Нажмите "Create New API Token"
   - Скачается файл `kaggle.json`

3. Настройте credentials:

   ```bash
   # Создайте директорию для Kaggle credentials
   mkdir -p ~/.kaggle

   # Переместите файл kaggle.json
   mv ~/Downloads/kaggle.json ~/.kaggle/

   # Установите правильные права доступа
   chmod 600 ~/.kaggle/kaggle.json
   ```

После настройки данные будут автоматически загружены при первом запуске
`weather-train`.

#### Вариант 3: Ручная загрузка с Kaggle

1. Скачайте датасет с
   [Kaggle](https://www.kaggle.com/datasets/pratik2901/multiclass-weather-dataset)
2. Распакуйте в директорию `data/`

```bash
# После скачивания и распаковки структура должна быть:
data/
├── Cloudy/
├── Rain/
├── Shine/
└── Sunrise/
```

**Примечание:** Проект автоматически поддерживает как оригинальные названия
папок Kaggle с заглавной буквы (`Cloudy`, `Rain`, `Shine`, `Sunrise`), так и
названия в нижнем регистре (`cloudy`, `rain`, `shine`, `sunrise`).
Переименовывать папки не нужно.

**Приоритет загрузки данных:**

1. Сначала проверяется наличие данных в `data/`
2. Если данных нет - выполняется `dvc pull`
3. Если DVC не настроен - автоматическая загрузка через Kaggle API

## Использование CLI

Проект поддерживает два синтаксиса для переопределения параметров конфигурации:

### Рекомендуемый синтаксис (полный путь)

Переопределение существующих параметров через их полный путь в конфигурации:

```bash
weather-train data.batch_size=64 model.optimizer.learning_rate=0.0001
weather-infer inference.input.image=path/to/image.jpg inference.model.onnx_model=model.onnx
```

### Альтернативный синтаксис (с префиксом +)

Добавление новых параметров или более короткая запись с префиксом `+`:

```bash
weather-train +experiment_name="my_experiment"
weather-infer +image=path/to/image.jpg +onnx_model=model.onnx
```

## Обучение

### Базовое обучение

**ВАЖНО:** Перед запуском обучения необходимо запустить MLflow сервер:

```bash
# Запустите MLflow server (в отдельном терминале)
mlflow server --host 127.0.0.1 --port 8080
```

Откройте браузер по адресу http://127.0.0.1:8080

После запуска обучения вы сможете просматривать метрики в реальном времени.

Метрики обучения включают:

- Потери на обучении и валидации
- Точность на обучении и валидации
- Метрики по классам (Precision, Recall, F1-score)

Для обучения модели с конфигурацией по умолчанию:

```bash
weather-train
```

### Обучение с пользовательской конфигурацией

Вы можете переопределить гиперпараметры по умолчанию, используя синтаксис Hydra:

```bash
# Изменить размер батча и скорость обучения (рекомендуемый синтаксис)
weather-train data.batch_size=64 model.optimizer.learning_rate=0.0001

# Изменить количество эпох
weather-train training.max_epochs=50

# Изменить архитектуру модели
weather-train model.backbone=resnet34

# Комбинация нескольких параметров
weather-train data.batch_size=64 training.max_epochs=50 model.optimizer.learning_rate=0.0001

# Альтернативный синтаксис с префиксом + (для новых параметров)
weather-train +custom_param=value
weather-train +experiment_name="my_experiment"
```

### Файлы конфигурации

Все конфигурации хранятся в директории `configs/`:

- `configs/config.yaml`: Основной конфигурационный файл, объединяющий все
  компоненты
- `configs/data/default.yaml`: Настройки загрузки и предобработки данных
- `configs/model/default.yaml`: Архитектура модели и гиперпараметры
- `configs/training/default.yaml`: Настройки цикла обучения
- `configs/inference/default.yaml`: Настройки инференса
- `configs/export/default.yaml`: Настройки экспорта в ONNX

### Мониторинг обучения

Процесс обучения логирует метрики в MLflow.

### Графики обучения

После завершения обучения автоматически сохраняются графики в директорию
`plots/`:

- `loss.png` - График потерь (train/val)
- `accuracy.png` - График точности (train/val)
- `learning_rate.png` - График изменения learning rate
- `overview.png` - Сводный график всех метрик

**Примечание:** Процесс обучения должен автоматически завершиться после
окончания. Если процесс зависает, проверьте, что MLflow server запущен и
доступен.

## Экспорт моделей

### Конвертация в ONNX

Для экспорта обученной модели в формат ONNX для развертывания:

```bash
# Автоматически использует последний checkpoint
weather-prepare

# Укажите конкретный checkpoint (рекомендуемый синтаксис)
weather-prepare export.checkpoint=models/checkpoints/best.ckpt

# Укажите выходную директорию (опционально)
weather-prepare export.checkpoint=models/checkpoints/best.ckpt export.output_dir=custom/path

# Альтернативный короткий синтаксис с префиксом +
weather-prepare +checkpoint=models/checkpoints/best.ckpt
```

Это создаст файл модели ONNX `weather_classifier.onnx` в директории `models/` с
оптимизациями для инференса.

### Настройка параметров экспорта

Все параметры экспорта настраиваются через Hydra конфиг
(`configs/export/default.yaml`):

```bash
# Изменить ONNX opset версию (рекомендуемый синтаксис)
weather-prepare export.checkpoint=models/checkpoints/best.ckpt export.onnx.opset_version=15

# Изменить размер входного тензора
weather-prepare export.checkpoint=models/checkpoints/best.ckpt export.onnx.input_shape=[1,3,256,256]

# Отключить верификацию модели
weather-prepare export.checkpoint=models/checkpoints/best.ckpt export.verify_onnx=false

# Изменить имя выходного файла
weather-prepare export.checkpoint=models/checkpoints/best.ckpt export.model_name=custom_model.onnx

# Альтернативный синтаксис с префиксом +
weather-prepare +checkpoint=models/checkpoints/best.ckpt +model_name=custom_model.onnx
```

### Артефакты модели

После обучения и экспорта будут доступны следующие артефакты:

- **PyTorch Checkpoint** (`.ckpt`): Полная модель с состоянием оптимизатора
- **ONNX Model** (`.onnx`): Оптимизированная модель для продакшен-инференса
- **Config Files**: Конфигурации Hydra, использованные для обучения
- **MLflow Artifacts**: Метрики, параметры и версии модели

## Инференс

### Запуск инференса

Для запуска инференса на новых изображениях:

```bash
# Предсказание для одного изображения (рекомендуемый синтаксис)
weather-infer inference.input.image=path/to/image.jpg inference.model.checkpoint=path/to/model.ckpt

# Предсказание для директории изображений
weather-infer inference.input.image_dir=path/to/images/ inference.model.checkpoint=path/to/model.ckpt

# Использование ONNX модели для более быстрого инференса
weather-infer inference.input.image=path/to/image.jpg inference.model.onnx_model=path/to/model.onnx

# Сохранение результатов в JSON
weather-infer inference.input.image=path/to/image.jpg inference.model.checkpoint=path/to/model.ckpt inference.output.json_path=predictions.json

# Альтернативный синтаксис с префиксом + (добавляет новые параметры в конфиг)
weather-infer +image=path/to/image.jpg +checkpoint=path/to/model.ckpt
weather-infer +image_dir=path/to/images/ +onnx_model=path/to/model.onnx
```

**Примечание:** Рекомендуется использовать полный путь через конфигурацию
(`inference.input.image` и т.д.). Альтернативно можно использовать короткий
синтаксис с префиксом `+` перед параметром.

### Формат входных данных

Скрипт инференса принимает:

- **Одно изображение**: форматы JPG, PNG
- **Пакет изображений**: Директория, содержащая несколько изображений
- **Размер изображения**: Любой размер (будет изменен до 224x224)

### Формат выходных данных

Результаты инференса включают:

```json
{
  "image": "path/to/image.jpg",
  "predicted_class": "rain",
  "confidence": 0.92,
  "all_probabilities": {
    "cloudy": 0.03,
    "rain": 0.92,
    "shine": 0.02,
    "sunrise": 0.03
  }
}
```

### Примеры использования

#### Пример 1: Быстрый инференс с ONNX (короткий синтаксис)

```bash
# Предсказание для одного изображения
weather-infer +image=models/weather_effects_composition.jpg +onnx_model=models/weather_classifier.onnx

# Предсказание для директории
weather-infer +image_dir=data/test_images/ +onnx_model=models/weather_classifier.onnx
```

#### Пример 2: Инференс с сохранением результатов (полный путь)

```bash
# С PyTorch checkpoint
weather-infer \
  inference.input.image=data/test_images/sample.jpg \
  inference.model.checkpoint=models/checkpoints/best.ckpt \
  inference.output.json_path=results/predictions.json

# С ONNX моделью
weather-infer \
  inference.input.image_dir=data/test_images/ \
  inference.model.onnx_model=models/weather_classifier.onnx \
  inference.output.json_path=results/batch_predictions.json
```

#### Пример 3: Batch инференс без вывода в консоль

```bash
# Отключить вывод результатов в консоль
weather-infer \
  inference.input.image_dir=data/test_images/ \
  inference.model.onnx_model=models/weather_classifier.onnx \
  inference.output.print_results=false \
  inference.output.json_path=results/silent_predictions.json
```

## Структура проекта

```
weather-classification/
├── configs/                      # Конфигурационные файлы Hydra
│   ├── config.yaml              # Основная конфигурация
│   ├── data/
│   │   └── default.yaml         # Настройки данных
│   ├── model/
│   │   └── default.yaml         # Архитектура модели
│   ├── training/
│   │   └── default.yaml         # Параметры обучения
│   ├── inference/
│   │   └── default.yaml         # Настройки инференса
│   └── export/
│       └── default.yaml         # Настройки экспорта в ONNX
├── weather_classification/      # Основной пакет
│   ├── data/                    # Загрузка данных и DataModule
│   ├── models/                  # Определения моделей
│   ├── preprocessing/           # Предобработка данных и аугментации
│   ├── training/                # Цикл обучения
│   ├── inference/               # Утилиты для инференса
│   └── commands.py              # Точки входа CLI
├── data/                        # Набор данных (управляется DVC)
├── models/                      # Сохраненные модели и чекпоинты
├── plots/                       # Визуализации обучения
├── .pre-commit-config.yaml      # Конфигурация pre-commit
├── pyproject.toml               # Зависимости и метаданные проекта
└── README.md
```

## Разработка

Проект использует несколько инструментов для поддержания качества кода:

- **ruff**: Быстрый линтер и форматтер Python
- **pyright**: Статический анализатор типов
- **pre-commit**: Git хуки для автоматических проверок

Запустить все проверки вручную:

```bash
pre-commit run --all-files
```
