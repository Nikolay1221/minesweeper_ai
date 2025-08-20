# 🧠 PAFG Integration - Интеграция алгоритма PAFG

## Обзор

Этот проект теперь включает реализацию алгоритма **PAFG** (Primary, Advanced, First Action, Guessing) из научной статьи ["A solver of single-agent stochastic puzzle: A case study with Minesweeper"](https://www.sciencedirect.com/science/article/pii/S0950705122002653).

PAFG представляет собой гибридный подход, объединяющий:
- **Классические алгоритмы решения** (математические стратегии)
- **Современные методы машинного обучения** (DQN)
- **Коллаборативное обучение** между агентами

## 🔧 Архитектура PAFG

### Основные компоненты

1. **Primary Reasoning Strategy (P)**
   - Простые правила логического вывода
   - Если `|скрытые_клетки| = число_на_клетке - |флаги|`, то все скрытые клетки = мины
   - Если `число_на_клетке = |флаги|`, то все скрытые клетки = безопасные

2. **Advanced Reasoning Strategy (A)**
   - Frontier division (разделение на независимые группы)
   - Boolean modeling (каждая скрытая клетка = переменная `xi ∈ {0,1}`)
   - Система линейных уравнений: `a₁x₁ + ... + aₖxₖ = b`
   - Gauss-Jordan elimination для поиска invariables

3. **First Action Strategy (F)**
   - Оптимизация первого хода
   - Safe first action rule (угловые клетки)
   - Safe neighborhood rule (центральные клетки)

4. **Guessing Strategy (G)**
   - Constrained search с binary tree
   - Tree pruning по математическим ограничениям
   - Выбор клетки с максимальной вероятностью безопасности

## 🚀 Новые возможности

### Гибридные агенты

- **PAFG_ONLY**: Только классические алгоритмы
- **DQN_ONLY**: Только нейронные сети
- **HYBRID_PAFG_FIRST**: Сначала PAFG, затем DQN
- **HYBRID_DQN_FIRST**: Сначала DQN, затем PAFG
- **ADAPTIVE**: Адаптивное переключение на основе эффективности

### Коллаборативное обучение

- **Общая база знаний**: Агенты обмениваются успешными стратегиями
- **Teacher-Student**: PAFG выступает учителем для DQN
- **Адаптивное обучение**: Агенты учатся выбирать оптимальную стратегию

## 📊 Результаты из научной статьи

Алгоритм PAFG показал следующие результаты:

| Конфигурация | Процент побед |
|-------------|---------------|
| 9×9 \| 10 мин | 96.4% |
| 16×16 \| 40 мин | 86.3% |
| 16×30 \| 99 мин | 45.6% |

## 🛠️ Установка и запуск

### Требования

```bash
pip install numpy torch yaml scipy
```

### Базовое использование

```python
from ai.pafg_solver import PAFGSolver
from ai.enhanced_dqn_agent import EnhancedDQNAgent

# Создать PAFG solver
pafg_solver = PAFGSolver(board_width=16, board_height=16, mines_count=40)

# Создать гибридного агента
agent = EnhancedDQNAgent(
    board_width=16,
    board_height=16,
    use_pafg_teacher=True,
    teacher_confidence_threshold=0.8
)
```

### Коллаборативное обучение

```bash
# Запуск коллаборативного обучения
python run_collaborative_pafg_training.py --episodes 10000 --agents 4

# Различные стратегии
python run_collaborative_pafg_training.py --strategy-mix balanced
python run_collaborative_pafg_training.py --strategy-mix pafg-heavy
python run_collaborative_pafg_training.py --strategy-mix adaptive
```

## 🔬 Подробности реализации

### PAFGSolver

```python
class PAFGSolver:
    def solve_step(self, board: np.ndarray) -> Dict:
        """
        Выполнить один шаг алгоритма PAFG
        
        Returns:
            {
                'safe_cells': set,      # Безопасные клетки
                'mine_cells': set,      # Клетки с минами
                'guess_cell': tuple,    # Клетка для угадывания
                'strategy_used': str    # Использованная стратегия
            }
        """
```

### Enhanced DQN Agent

```python
class EnhancedDQNAgent:
    def __init__(self, use_pafg_teacher=True, teacher_confidence_threshold=0.8):
        # PAFG учитель предоставляет рекомендации
        # DQN обучается на основе рекомендаций
        # Адаптивное переключение между стратегиями
```

### Коллаборативные агенты

```python
class HybridPAFGAgent:
    def get_action(self, game, training=True):
        # 1. Выбрать стратегию (PAFG/DQN/Hybrid)
        # 2. Получить рекомендации от базы знаний
        # 3. Принять решение
        # 4. Обновить базу знаний
```

## 📈 Мониторинг производительности

### Статистика PAFG

```python
pafg_stats = solver.get_statistics()
print(f"Использование Primary Reasoning: {pafg_stats['primary_reasoning_usage']}")
print(f"Использование Advanced Reasoning: {pafg_stats['advanced_reasoning_usage']}")
print(f"Использование Guessing: {pafg_stats['guessing_usage']}")
```

### Статистика обучения

```python
training_stats = agent.get_learning_statistics()
print(f"Процент использования учителя: {training_stats['teacher_usage_rate']}")
print(f"Точность учителя: {training_stats['teacher_accuracy']}")
print(f"Гибридные решения: {training_stats['hybrid_usage_rate']}")
```

## 🧪 Эксперименты

### Сравнение стратегий

```python
# Чисто PAFG
pafg_agent = HybridPAFGAgent(strategy=AgentStrategy.PAFG_ONLY)

# Чисто DQN
dqn_agent = HybridPAFGAgent(strategy=AgentStrategy.DQN_ONLY)

# Гибридный
hybrid_agent = HybridPAFGAgent(strategy=AgentStrategy.HYBRID_PAFG_FIRST)

# Адаптивный
adaptive_agent = HybridPAFGAgent(strategy=AgentStrategy.ADAPTIVE)
```

### Коллаборативное обучение

```python
# Создать команду агентов с разными стратегиями
trainer = CollaborativePAFGTraining(num_agents=4)

# Обучить совместно
trainer.train(episodes=10000)

# Получить результаты
results = trainer.get_final_statistics()
```

## 📊 Особенности реализации

### Математические компоненты

1. **Gauss-Jordan Elimination**
   - Приведение системы к ступенчатому виду
   - Поиск invariables (переменных с фиксированными значениями)
   - Определение свободных переменных

2. **Constrained Search**
   - Binary tree search для свободных переменных
   - Pruning на основе математических ограничений
   - Оптимизация поиска решений

3. **Frontier Analysis**
   - Разделение поля на независимые области
   - Локальный анализ каждой области
   - Объединение результатов

### DQN Enhancements

1. **PAFG Features**
   - Дополнительные каналы с PAFG признаками
   - Интеграция в нейронную сеть
   - Улучшенная архитектура

2. **Teacher-Student Learning**
   - PAFG предоставляет рекомендации
   - DQN обучается на основе рекомендаций
   - Адаптивное доверие к учителю

## 🎯 Применение

### Когда использовать PAFG

✅ **Хорошо подходит для:**
- Ситуаций с четкими логическими правилами
- Начальных и средних стадий игры
- Когда нужна высокая точность
- Обучения других агентов

❌ **Менее эффективно для:**
- Сложных паттернов без четких правил
- Ситуаций с высокой неопределенностью
- Когда требуется адаптация к новым условиям

### Когда использовать DQN

✅ **Хорошо подходит для:**
- Сложных паттернов и стратегий
- Адаптации к новым условиям
- Долгосрочного планирования
- Ситуаций с высокой неопределенностью

❌ **Менее эффективно для:**
- Простых логических правил
- Ситуаций с четкими математическими решениями
- Когда требуется объяснимость решений

## 🔧 Настройка

### Конфигурация PAFG

```yaml
pafg:
  use_safe_neighborhood: true
  confidence_threshold: 0.8
  max_tree_depth: 20
  pruning_enabled: true
```

### Конфигурация коллаборативного обучения

```yaml
collaborative:
  num_agents: 4
  knowledge_base_size: 50000
  adaptation_threshold: 0.1
  exploration_rate: 0.2
```

## 🚀 Дальнейшее развитие

### Планируемые улучшения

1. **Расширенный PAFG**
   - Поддержка различных размеров полей
   - Улучшенные эвристики
   - Параллельные вычисления

2. **Улучшенное коллаборативное обучение**
   - Мета-обучение стратегий
   - Динамическое формирование команд
   - Передача знаний между играми

3. **Интеграция с другими алгоритмами**
   - Monte Carlo Tree Search
   - Genetic Algorithms
   - Reinforcement Learning варианты

## 📚 Дополнительные ресурсы

- [Оригинальная статья](https://www.sciencedirect.com/science/article/pii/S0950705122002653)
- [Исходный код PAFG](ai/pafg_solver.py)
- [Коллаборативное обучение](ai/collaborative_pafg_training.py)
- [Enhanced DQN Agent](ai/enhanced_dqn_agent.py)

## 🤝 Вклад в проект

Если у вас есть идеи по улучшению алгоритма PAFG или его интеграции с DQN, пожалуйста:

1. Создайте issue с описанием предложения
2. Сделайте fork проекта
3. Реализуйте изменения
4. Создайте pull request

## 🏆 Благодарности

Выражаем благодарность авторам оригинальной статьи:
- Chang Liu
- Shunqi Huang  
- Gao Naying
- Mohd Nor Akmal Khalid
- Hiroyuki Iida

За разработку алгоритма PAFG и предоставление научной основы для данной реализации. 