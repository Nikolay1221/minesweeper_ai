import numpy as np
import random
import psutil
import gc
import time
from collections import deque, namedtuple
from typing import Tuple, List, Optional

Experience = namedtuple('Experience', ['state', 'action', 'reward', 'next_state', 'done', 'priority', 'episode', 'timestamp', 'win'])

class DynamicReplayBuffer:
    """Динамический адаптивный буфер опыта с автоматическим управлением размером"""
    
    def __init__(self, 
                 initial_capacity: int = 10000,
                 min_capacity: int = 5000,
                 max_capacity: int = 1000000,
                 memory_threshold: float = 0.8,
                 priority_alpha: float = 0.6,
                 win_experience_keep_ratio: float = 0.2):
        """
        Инициализация динамического буфера
        
        Args:
            initial_capacity: Начальный размер буфера
            min_capacity: Минимальный размер буфера
            max_capacity: Максимальный размер буфера (ограничен памятью)
            memory_threshold: Порог использования памяти для увеличения буфера
            priority_alpha: Параметр приоритизации (0 = равномерно, 1 = только приоритетные)
            win_experience_keep_ratio: Доля выигрышных опытов, которые нельзя удалять
        """
        self.min_capacity = min_capacity
        self.max_capacity = max_capacity
        self.current_capacity = initial_capacity
        self.memory_threshold = memory_threshold
        self.priority_alpha = priority_alpha
        self.win_experience_keep_ratio = win_experience_keep_ratio
        
        # Основной буфер
        self.buffer = deque(maxlen=self.current_capacity)
        
        # Специальные буферы для важных опытов
        self.win_experiences = deque(maxlen=int(initial_capacity * win_experience_keep_ratio))
        self.rare_experiences = deque(maxlen=1000)  # Редкие события
        self.high_reward_experiences = deque(maxlen=2000)  # Высокие награды
        
        # Статистика и мониторинг
        self.total_added = 0
        self.episode_count = 0
        self.last_memory_check = 0
        self.dynamic_adjustments = 0
        self.priority_decay = 0.99
        
        # Счетчики для адаптации
        self.performance_history = deque(maxlen=100)
        self.memory_usage_history = deque(maxlen=50)
        
        print(f"🧠 Динамический буфер опыта инициализирован:")
        print(f"   Начальный размер: {initial_capacity:,}")
        print(f"   Диапазон: {min_capacity:,} - {max_capacity:,}")
        print(f"   Защищенные выигрыши: {int(initial_capacity * win_experience_keep_ratio):,}")
    
    def _get_memory_usage(self) -> float:
        """Получение текущего использования памяти системы"""
        try:
            return psutil.virtual_memory().percent / 100.0
        except:
            return 0.5  # Fallback если psutil недоступен
    
    def _get_buffer_memory_mb(self) -> float:
        """Оценка размера буфера в мегабайтах"""
        if len(self.buffer) == 0:
            return 0
        # Примерная оценка: состояние игры ~16x16x3 float32 + метаданные
        bytes_per_experience = (16 * 16 * 3 * 4 * 2) + 100  # state + next_state + metadata
        total_bytes = len(self.buffer) * bytes_per_experience
        return total_bytes / (1024 * 1024)
    
    def _calculate_priority(self, reward: float, done: bool, win: bool, episode_length: int = 1) -> float:
        """Вычисление приоритета опыта"""
        priority = abs(reward) + 1.0  # Базовый приоритет
        
        # Бонусы за важные события
        if win:
            priority *= 10.0  # Выигрыши очень важны
        elif done and reward < 0:
            priority *= 5.0   # Поражения тоже важны для обучения
        elif reward > 10:
            priority *= 3.0   # Высокие награды
        elif reward < -10:
            priority *= 2.0   # Большие штрафы
        
        # Бонус за длину эпизода (длинные игры важнее)
        if episode_length > 50:
            priority *= 1.5
        elif episode_length < 5:
            priority *= 0.5  # Короткие игры менее информативны
            
        return max(priority, 0.1)  # Минимальный приоритет
    
    def _should_expand_buffer(self) -> bool:
        """Определение необходимости расширения буфера"""
        # Проверяем каждые 1000 добавлений
        if self.total_added - self.last_memory_check < 1000:
            return False
            
        self.last_memory_check = self.total_added
        
        # Проверяем использование памяти
        memory_usage = self._get_memory_usage()
        self.memory_usage_history.append(memory_usage)
        
        # Проверяем производительность обучения
        if len(self.performance_history) > 20:
            recent_performance = np.mean(list(self.performance_history)[-20:])
            old_performance = np.mean(list(self.performance_history)[:20])
            performance_improving = recent_performance > old_performance
        else:
            performance_improving = True
        
        # Критерии для расширения
        expand_conditions = [
            self.current_capacity < self.max_capacity,  # Есть место для роста
            memory_usage < self.memory_threshold,       # Память не переполнена
            len(self.buffer) >= self.current_capacity * 0.9,  # Буфер почти полный
            performance_improving,                      # Производительность растет
            self.current_capacity < 50000              # Не слишком большой уже
        ]
        
        return all(expand_conditions)
    
    def _should_shrink_buffer(self) -> bool:
        """Определение необходимости сокращения буфера"""
        memory_usage = self._get_memory_usage()
        
        # Критерии для сокращения
        shrink_conditions = [
            memory_usage > 0.9,  # Критическое использование памяти
            self.current_capacity > self.min_capacity,  # Можно уменьшить
        ]
        
        return any(shrink_conditions)
    
    def _resize_buffer(self, new_capacity: int):
        """Изменение размера буфера с сохранением важных опытов"""
        if new_capacity == self.current_capacity:
            return
            
        old_capacity = self.current_capacity
        self.current_capacity = max(self.min_capacity, min(new_capacity, self.max_capacity))
        
        # Создаем новый буфер
        old_buffer = list(self.buffer)
        self.buffer = deque(maxlen=self.current_capacity)
        
        if len(old_buffer) == 0:
            return
            
        # Если увеличиваем - просто копируем все
        if self.current_capacity >= old_capacity:
            self.buffer.extend(old_buffer)
        else:
            # Если уменьшаем - сохраняем важные опыты
            experiences_with_priority = [(exp, exp.priority if hasattr(exp, 'priority') else 1.0) 
                                       for exp in old_buffer]
            
            # Сортируем по приоритету
            experiences_with_priority.sort(key=lambda x: x[1], reverse=True)
            
            # Берем топ опытов
            selected_experiences = [exp for exp, _ in experiences_with_priority[:self.current_capacity]]
            self.buffer.extend(selected_experiences)
        
        self.dynamic_adjustments += 1
        direction = "увеличен" if self.current_capacity > old_capacity else "уменьшен"
        print(f"🔄 Буфер {direction}: {old_capacity:,} → {self.current_capacity:,} "
              f"({self._get_buffer_memory_mb():.1f} MB)")
    
    def _adaptive_resize(self):
        """Автоматическое изменение размера буфера"""
        if self._should_expand_buffer():
            # Увеличиваем на 50%
            new_capacity = int(self.current_capacity * 1.5)
            self._resize_buffer(new_capacity)
        elif self._should_shrink_buffer():
            # Уменьшаем на 30%
            new_capacity = int(self.current_capacity * 0.7)
            self._resize_buffer(new_capacity)
    
    def push(self, state, action, reward, next_state, done, 
             episode: int = 0, win: bool = False, episode_length: int = 1):
        """Добавление опыта в буфер с автоматическим управлением"""
        
        # Вычисляем приоритет
        priority = self._calculate_priority(reward, done, win, episode_length)
        
        # Создаем опыт
        experience = Experience(
            state=state,
            action=action,
            reward=reward,
            next_state=next_state,
            done=done,
            priority=priority,
            episode=episode,
            timestamp=time.time(),
            win=win
        )
        
        # Добавляем в основной буфер
        self.buffer.append(experience)
        
        # Добавляем в специальные буферы для важных опытов
        if win:
            self.win_experiences.append(experience)
        elif reward > 10:
            self.high_reward_experiences.append(experience)
        elif abs(reward) > 20:  # Редкие события (очень большие награды/штрафы)
            self.rare_experiences.append(experience)
        
        self.total_added += 1
        
        # Периодическая адаптация размера
        if self.total_added % 500 == 0:
            self._adaptive_resize()
            
        # Периодическая очистка памяти
        if self.total_added % 5000 == 0:
            gc.collect()
    
    def sample(self, batch_size: int) -> Tuple:
        """Приоритизированное сэмплирование батча"""
        if len(self.buffer) < batch_size:
            return None
            
        # Основная выборка из главного буфера
        main_sample_size = int(batch_size * 0.7)
        special_sample_size = batch_size - main_sample_size
        
        # Приоритизированная выборка из основного буфера
        if self.priority_alpha > 0 and len(self.buffer) > 0:
            priorities = np.array([exp.priority for exp in self.buffer])
            # Применяем затухание приоритетов
            for exp in self.buffer:
                if hasattr(exp, 'priority'):
                    exp.priority *= self.priority_decay
                    
            probs = priorities ** self.priority_alpha
            probs = probs / probs.sum() if probs.sum() > 0 else np.ones_like(probs) / len(probs)
            
            indices = np.random.choice(len(self.buffer), main_sample_size, p=probs)
            main_experiences = [self.buffer[i] for i in indices]
        else:
            main_experiences = random.sample(list(self.buffer), main_sample_size)
        
        # Добавляем важные опыты
        special_experiences = []
        special_buffers = [
            (self.win_experiences, 0.5),
            (self.high_reward_experiences, 0.3),
            (self.rare_experiences, 0.2)
        ]
        
        for special_buffer, ratio in special_buffers:
            if len(special_buffer) > 0:
                count = max(1, int(special_sample_size * ratio))
                count = min(count, len(special_buffer))
                special_experiences.extend(random.sample(list(special_buffer), count))
        
        # Дополняем до нужного размера
        while len(special_experiences) < special_sample_size and len(self.buffer) > 0:
            special_experiences.append(random.choice(list(self.buffer)))
        
        # Объединяем выборки
        all_experiences = main_experiences + special_experiences[:special_sample_size]
        
        # Конвертируем в нужный формат
        states = np.array([exp.state for exp in all_experiences])
        actions = np.array([exp.action for exp in all_experiences])
        rewards = np.array([exp.reward for exp in all_experiences])
        next_states = np.array([exp.next_state for exp in all_experiences])
        dones = np.array([exp.done for exp in all_experiences])
        
        return states, actions, rewards, next_states, dones
    
    def update_performance(self, win_rate: float, avg_reward: float):
        """Обновление метрик производительности для адаптации"""
        performance_score = win_rate * 0.7 + (avg_reward + 100) / 200 * 0.3  # Нормализованная метрика
        self.performance_history.append(performance_score)
    
    def __len__(self):
        return len(self.buffer)
    
    def get_stats(self) -> dict:
        """Получение подробной статистики буфера"""
        total_experiences = (len(self.buffer) + len(self.win_experiences) + 
                           len(self.high_reward_experiences) + len(self.rare_experiences))
        
        return {
            'main_buffer_size': len(self.buffer),
            'current_capacity': self.current_capacity,
            'win_experiences': len(self.win_experiences),
            'high_reward_experiences': len(self.high_reward_experiences),
            'rare_experiences': len(self.rare_experiences),
            'total_experiences': total_experiences,
            'memory_usage_mb': self._get_buffer_memory_mb(),
            'system_memory_usage': self._get_memory_usage(),
            'total_added': self.total_added,
            'dynamic_adjustments': self.dynamic_adjustments,
            'avg_priority': np.mean([exp.priority for exp in self.buffer]) if len(self.buffer) > 0 else 0
        }
    
    def get_state(self) -> dict:
        """Получение состояния для сохранения"""
        return {
            'buffer': list(self.buffer),
            'win_experiences': list(self.win_experiences),
            'high_reward_experiences': list(self.high_reward_experiences),
            'rare_experiences': list(self.rare_experiences),
            'current_capacity': self.current_capacity,
            'total_added': self.total_added,
            'episode_count': self.episode_count,
            'dynamic_adjustments': self.dynamic_adjustments
        }
    
    def load_state(self, state: dict):
        """Загрузка состояния буфера"""
        self.current_capacity = state.get('current_capacity', self.current_capacity)
        self.total_added = state.get('total_added', 0)
        self.episode_count = state.get('episode_count', 0)
        self.dynamic_adjustments = state.get('dynamic_adjustments', 0)
        
        # Восстанавливаем буферы
        self.buffer = deque(state.get('buffer', []), maxlen=self.current_capacity)
        self.win_experiences = deque(state.get('win_experiences', []), 
                                   maxlen=int(self.current_capacity * self.win_experience_keep_ratio))
        self.high_reward_experiences = deque(state.get('high_reward_experiences', []), maxlen=2000)
        self.rare_experiences = deque(state.get('rare_experiences', []), maxlen=1000)
        
        print(f"📁 Загружен динамический буфер: {len(self.buffer):,} основных опытов")


class ReplayBuffer(DynamicReplayBuffer):
    """Обратная совместимость со старым интерфейсом"""
    
    def __init__(self, capacity: int):
        super().__init__(initial_capacity=capacity, max_capacity=capacity*10)
        print(f"⚙️ Используется динамический буфер в режиме совместимости")
    
    def push(self, state, action, reward, next_state, done):
        """Совместимость со старым интерфейсом"""
        win = done and reward > 0
        super().push(state, action, reward, next_state, done, win=win) 