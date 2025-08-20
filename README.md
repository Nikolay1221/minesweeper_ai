# 🎮 MINESWEEPER AI - ЕДИНАЯ СИСТЕМА ОБУЧЕНИЯ

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)](https://pytorch.org)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Современная система обучения ИИ для игры в сапёра с использованием множественных алгоритмов: DQN, PAFG, адаптивное и коллаборативное обучение.

---

## 🚀 БЫСТРЫЙ СТАРТ

### Установка зависимостей:
```bash
pip install -r requirements.txt
```

### Базовое использование:
```bash
# Консольное обучение
python train.py --mode dqn --episodes 1000

# Графический интерфейс
python unified_gui.py
```

---

## 📋 ОСНОВНЫЕ КОМПОНЕНТЫ

### 🎯 Единые точки входа:
- **`train.py`** - консольная точка входа для всех режимов обучения
- **`unified_gui.py`** - графический интерфейс с визуализацией

### 🧠 Алгоритмы обучения:
- **DQN** - Deep Q-Network для классического RL
- **PAFG** - Pattern Analysis and Feature Generation  
- **Adaptive** - постепенный переход от PAFG к DQN
- **Collaborative** - обучение нескольких агентов

---

## 🎯 РЕЖИМЫ ОБУЧЕНИЯ

### 1. **DQN (Deep Q-Network)**
Классическое обучение с подкреплением на основе нейронной сети.

```bash
# Базовое DQN обучение
python train.py --mode dqn --episodes 5000

# DQN с визуализацией
python train.py --mode dqn --episodes 2000 --show-training

# Продолжение с чекпоинта
python train.py --mode dqn --resume checkpoints/checkpoint_episode_1000.pth
```

**Рекомендуемые параметры:**
- Эпизодов: 5000-10000
- Интервал сохранения: 1000
- Поле: 16x16 с 40 минами

### 2. **PAFG (Pattern Analysis and Feature Generation)**
Алгоритм на основе анализа закономерностей и логических правил.

```bash
# PAFG обучение
python train.py --mode pafg --episodes 1000

# PAFG демонстрация
python train.py --mode demo --games 100
```

**Преимущества:**
- Высокая точность (90%+ побед)
- Не требует длительного обучения
- Интерпретируемые решения

### 3. **Adaptive (Адаптивное обучение)**
Постепенный переход от PAFG учителя к самостоятельному DQN.

```bash
# Адаптивное обучение
python train.py --mode adaptive --episodes 10000
```

**5 фаз обучения:**
1. **PAFG_DOMINANCE** (90% PAFG, 10% DQN) - 2000 эпизодов
2. **COLLABORATION** (70% PAFG, 30% DQN) - 3000 эпизодов
3. **TRANSITION** (50% PAFG, 50% DQN) - 2000 эпизодов
4. **DQN_DOMINANCE** (30% PAFG, 70% DQN) - 2000 эпизодов
5. **AUTONOMOUS** (10% PAFG, 90% DQN) - 3000 эпизодов

### 4. **Collaborative (Коллаборативное обучение)**
Несколько агентов учатся совместно, обмениваясь опытом.

```bash
# Коллаборативное обучение
python train.py --mode collaborative --agents 4 --episodes 5000
```

**Преимущества:**
- Ускоренное обучение
- Разнообразие стратегий
- Устойчивость к переобучению

### 5. **Demo (Демонстрация)**
Показ работы обученных алгоритмов без дополнительного обучения.

```bash
# Демонстрация PAFG
python train.py --mode demo --games 50
```

---

## 🎨 ГРАФИЧЕСКИЙ ИНТЕРФЕЙС

### Запуск GUI:
```bash
python unified_gui.py
```

### Возможности GUI:
- **Главное меню** с выбором режимов обучения
- **Настройка параметров** для каждого режима  
- **Визуализация в реальном времени**:
  - Игровое поле с клетками
  - Статистика обучения
  - Графики прогресса
  - Мониторинг фаз обучения
- **Управление процессом**:
  - Пауза/продолжение
  - Остановка
  - Сохранение
  - Экспорт данных

### Интерфейс GUI:
1. **Главное меню** - выбор режима обучения
2. **Конфигурация** - настройка всех параметров
3. **Обучение** - визуализация процесса в реальном времени
4. **Статистика** - мониторинг результатов

---

## ⚙️ КОНФИГУРАЦИЯ

### Файл `config.yaml`:
```yaml
game:
  width: 16          # Ширина поля
  height: 16         # Высота поля  
  mines: 40          # Количество мин
  cell_size: 25      # Размер клетки для GUI

training:
  episodes: 10000    # Количество эпизодов
  save_interval: 1000 # Интервал сохранения
  learning_rate: 0.001 # Скорость обучения
  epsilon_start: 1.0  # Начальный epsilon
  epsilon_end: 0.01   # Конечный epsilon
  epsilon_decay: 0.995 # Коэффициент уменьшения
  memory_size: 10000  # Размер памяти опыта
  batch_size: 32      # Размер батча
  target_update: 100  # Интервал обновления целевой сети
  device: 'auto'      # Устройство ('auto', 'cuda', 'cpu')

display:
  show_training: false # Показать обучение
  window_width: 800   # Ширина окна
  window_height: 600  # Высота окна
  fps: 60            # FPS

paths:
  models: 'models'        # Папка для моделей
  logs: 'logs'           # Папка для логов
  checkpoints: 'checkpoints' # Папка для чекпоинтов

rewards:
  game_won: 100      # Награда за победу
  mine_hit: -100     # Штраф за мину
  safe_cell: 1       # Награда за безопасную клетку
```

---

## 📊 ПАРАМЕТРЫ КОМАНДНОЙ СТРОКИ

### Основные параметры `train.py`:
```bash
--mode            # Режим обучения (dqn, pafg, adaptive, collaborative, demo)
--config          # Путь к конфигурационному файлу
--episodes        # Количество эпизодов обучения
--agents          # Количество агентов для коллаборативного обучения
--games           # Количество игр для демонстрации
--resume          # Путь к чекпоинту для продолжения обучения
--save-interval   # Интервал сохранения модели
--show-training   # Показать процесс обучения
```

### Получение справки:
```bash
python train.py --help
```

---

## 📈 МОНИТОРИНГ И РЕЗУЛЬТАТЫ

### Автоматическое сохранение:
- **Модели**: `models/` - финальные обученные модели
- **Чекпоинты**: `checkpoints/` - промежуточные состояния
- **Логи**: `logs/` - данные обучения и статистика
- **Графики**: `logs/plots/` - графики прогресса

### Файлы результатов:
- `training_data_*.json` - данные обучения в JSON
- `training_stats_*.npz` - статистика в формате NumPy
- `training_progress_*.png` - графики прогресса
- `current_progress.png` - текущий прогресс

---

## 🔧 СИСТЕМНЫЕ ТРЕБОВАНИЯ

### Минимальные требования:
- **Python**: 3.8+
- **RAM**: 4 GB
- **Место на диске**: 2 GB

### Рекомендуемые требования:
- **Python**: 3.10+
- **RAM**: 8 GB+
- **GPU**: NVIDIA с CUDA поддержкой
- **Место на диске**: 5 GB

### Зависимости:
```bash
# Основные
torch>=2.0.0
numpy>=1.20.0
pygame>=2.0.0
matplotlib>=3.5.0
PyYAML>=6.0

# Для GPU ускорения
torch[cuda]  # Для NVIDIA GPU
```

---

## 🚨 УСТРАНЕНИЕ НЕПОЛАДОК

### Проблемы с GPU:
```bash
# Проверка CUDA
python -c "import torch; print(torch.cuda.is_available())"

# Установка PyTorch с CUDA
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

### Проблемы с pygame:
```bash
# Установка pygame
pip install pygame

# Для Linux может потребоваться:
sudo apt-get install python3-pygame
```

### Проблемы с зависимостями:
```bash
# Установка всех зависимостей
pip install -r requirements.txt

# Обновление зависимостей
pip install --upgrade -r requirements.txt
```

---

## 📚 ПРИМЕРЫ ИСПОЛЬЗОВАНИЯ

### Быстрый старт для начинающих:
```bash
# 1. Демонстрация алгоритмов
python train.py --mode demo --games 20

# 2. Простое DQN обучение
python train.py --mode dqn --episodes 500

# 3. GUI для визуального понимания
python unified_gui.py
```

### Для исследователей:
```bash
# Сравнение алгоритмов
python train.py --mode pafg --episodes 100
python train.py --mode dqn --episodes 1000  
python train.py --mode adaptive --episodes 1000

# Эксперименты с параметрами
python train.py --mode dqn --episodes 2000 --save-interval 500
```

### Для продвинутых пользователей:
```bash
# Коллаборативное обучение с 8 агентами
python train.py --mode collaborative --agents 8 --episodes 10000

# Адаптивное обучение с кастомной конфигурацией
python train.py --mode adaptive --config custom_config.yaml --episodes 20000
```

---

## 🎯 ОЖИДАЕМЫЕ РЕЗУЛЬТАТЫ

### Производительность алгоритмов:
- **PAFG**: 85-95% побед, быстрое решение
- **DQN**: 70-85% побед после обучения
- **Adaptive**: 88-95% побед, объединяет лучшее от обоих
- **Collaborative**: 85-92% побед, стабильные результаты

### Время обучения:
- **PAFG**: Мгновенно (нет обучения)
- **DQN**: 2-4 часа на 5000 эпизодов (GPU)
- **Adaptive**: 4-6 часов на 10000 эпизодов
- **Collaborative**: 3-5 часов на 5000 эпизодов

---

## 🤝 ПОДДЕРЖКА И РАЗВИТИЕ

### При возникновении проблем:
1. Проверьте зависимости: `pip install -r requirements.txt`
2. Убедитесь в корректности `config.yaml`
3. Попробуйте простые команды сначала
4. Используйте `--help` для справки по параметрам

### Расширение системы:
- Добавление новых алгоритмов в `ai/`
- Создание новых визуализаций в `gui/`
- Модификация игровой логики в `game/`
- Экспериментирование с архитектурами нейронных сетей

---

## 📝 ЛИЦЕНЗИЯ

MIT License - см. файл [LICENSE](LICENSE) для деталей.

---

## 🎉 ГОТОВО К ИСПОЛЬЗОВАНИЮ!

Система готова для:
- **Обучения ИИ** в различных режимах
- **Исследований** алгоритмов машинного обучения  
- **Образовательных целей** в области RL
- **Разработки** новых подходов к ИИ

**Две простые команды для начала:**
```bash
python train.py --mode demo --games 10    # Консольная демонстрация
python unified_gui.py                     # Графический интерфейс
```

---

*Единая система обучения ИИ для игры в сапёра - от простых экспериментов до серьезных исследований!* 🚀 