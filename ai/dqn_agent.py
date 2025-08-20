import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
import random
import psutil
import gc
from collections import deque, namedtuple
from typing import Tuple, List, Optional
import os

class DQN(nn.Module):
    """Deep Q-Network для сапёра"""
    
    def __init__(self, input_channels: int = 3, board_size: int = 16, action_size: int = 512):
        """
        Инициализация нейронной сети
        
        Args:
            input_channels: Количество входных каналов (состояния клеток, числа, мины)
            board_size: Размер доски (предполагается квадратная)
            action_size: Количество возможных действий (board_size^2 * 2)
        """
        super(DQN, self).__init__()
        
        # Свёрточные слои для обработки поля
        self.conv1 = nn.Conv2d(input_channels, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        
        # Batch normalization
        self.bn1 = nn.BatchNorm2d(32)
        self.bn2 = nn.BatchNorm2d(64)
        self.bn3 = nn.BatchNorm2d(128)
        
        # Dropout для регуляризации
        self.dropout = nn.Dropout(0.3)
        
        # MaxPooling для уменьшения размерности
        self.pool = nn.MaxPool2d(2, 2)
        
        # После двух пуллингов размер доски уменьшается в 4 раза
        pooled_size = board_size // 4
        conv_output_size = 128 * pooled_size * pooled_size
        self.fc1 = nn.Linear(conv_output_size, 512)
        self.fc2 = nn.Linear(512, 256)
        self.fc3 = nn.Linear(256, action_size)
        
        self._init_weights()
    
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d) or isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        """Прямой проход через сеть. Важно: входные данные должны быть нормализованы!"""
        # Свёрточные слои с активацией и нормализацией
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = self.pool(x)
        x = F.relu(self.bn3(self.conv3(x)))
        x = self.pool(x)
        
        # Flatten для полносвязных слоёв
        x = x.reshape(x.size(0), -1)
        
        # Полносвязные слои с dropout
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = F.relu(self.fc2(x))
        x = self.dropout(x)
        x = self.fc3(x)
        
        return x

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
        return psutil.virtual_memory().percent / 100.0
    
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
        import time
        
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
    
    def sample(self, batch_size: int) -> Optional[Tuple]:
        """Приоритизированное сэмплирование батча"""
        if len(self.buffer) < batch_size:
            return None
            
        # Основная выборка из главного буфера
        main_sample_size = int(batch_size * 0.7)
        special_sample_size = batch_size - main_sample_size
        
        # Приоритизированная выборка из основного буфера
        if self.priority_alpha > 0:
            priorities = np.array([exp.priority for exp in self.buffer])
            # Применяем затухание приоритетов (создаем новые приоритеты)
            decayed_priorities = priorities * self.priority_decay
            
            probs = decayed_priorities ** self.priority_alpha
            probs = probs / probs.sum() if probs.sum() > 0 else np.ones_like(probs) / len(probs)
            
            indices = np.random.choice(len(self.buffer), main_sample_size, p=probs)
            main_experiences = [self.buffer[i] for i in indices]
            
            # Обновляем приоритеты в буфере (создаем новые Experience объекты)
            for i in indices:
                old_exp = self.buffer[i]
                new_exp = Experience(
                    state=old_exp.state,
                    action=old_exp.action,
                    reward=old_exp.reward,
                    next_state=old_exp.next_state,
                    done=old_exp.done,
                    priority=old_exp.priority * self.priority_decay,
                    episode=old_exp.episode,
                    timestamp=old_exp.timestamp,
                    win=old_exp.win
                )
                self.buffer[i] = new_exp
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
    
    def push(self, state, action, reward, next_state, done, episode: int = 0, win: bool = False, episode_length: int = 1):
        """Совместимость со старым интерфейсом"""
        # Если win не передан, определяем его из reward и done
        if not win and done and reward > 0:
            win = True
        super().push(state, action, reward, next_state, done, episode, win, episode_length)

class DQNAgent:
    """ИИ агент для игры в сапёра использующий DQN"""
    
    def __init__(self, 
                 board_width: int = 16,
                 board_height: int = 16,
                 learning_rate: float = 0.001,
                 epsilon_start: float = 1.0,
                 epsilon_end: float = 0.01,
                 epsilon_decay: float = 0.995,
                 memory_size: int = 10000,
                 batch_size: int = 32,
                 target_update: int = 100,
                 device: str = None):
        """
        Инициализация агента
        
        Args:
            board_width: Ширина игрового поля
            board_height: Высота игрового поля
            learning_rate: Скорость обучения
            epsilon_start: Начальная вероятность случайного действия
            epsilon_end: Конечная вероятность случайного действия
            epsilon_decay: Коэффициент затухания epsilon
            memory_size: Размер буфера опыта
            batch_size: Размер батча для обучения
            target_update: Частота обновления целевой сети
            device: Устройство для вычислений (cuda/cpu)
        """
        self.board_width = board_width
        self.board_height = board_height
        self.action_size = board_width * board_height * 2  # reveal + flag для каждой клетки
        
        # Hyperparameters
        self.epsilon = epsilon_start
        self.epsilon_start = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.batch_size = batch_size
        self.target_update = target_update
        
        # Device setup
        self.device = self._setup_device(device)
        self._print_device_info()
        
        # Mixed precision setup for GPU
        self.use_mixed_precision = False
        if self.device.type == 'cuda':
            self.scaler = torch.cuda.amp.GradScaler()
            print(f"✅ GPU готов для ускоренного обучения")
        
        # Нейронные сети
        self.q_network = DQN(input_channels=3, 
                           board_size=max(board_width, board_height),
                           action_size=self.action_size).to(self.device)
        self.target_network = DQN(input_channels=3,
                                board_size=max(board_width, board_height), 
                                action_size=self.action_size).to(self.device)
        
        # Копируем веса в целевую сеть
        self.target_network.load_state_dict(self.q_network.state_dict())
        
        # Оптимизатор
        self.optimizer = optim.Adam(self.q_network.parameters(), lr=learning_rate)
        
        # Буфер опыта
        self.memory = ReplayBuffer(memory_size)
        
        # Счётчики
        self.steps_done = 0
        self.episode_count = 0
        
        # Статистика
        self.training_stats = {
            'episode_rewards': [],
            'episode_lengths': [],
            'win_rate': [],
            'loss_values': []
        }
    
    def _setup_device(self, device: str = None) -> torch.device:
        """Настройка вычислительного устройства"""
        if device is None or device == "auto":
            if torch.cuda.is_available():
                return torch.device("cuda")
            else:
                return torch.device("cpu")
        else:
            return torch.device(device)
    
    def _print_device_info(self):
        """Вывод информации об устройстве"""
        print(f"🔧 Используется устройство: {self.device}")
        
        if self.device.type == 'cuda':
            print(f"   GPU: {torch.cuda.get_device_name(0)}")
            print(f"   Память: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
            print(f"   Compute Capability: {torch.cuda.get_device_capability(0)}")
        else:
            print(f"   CPU: {torch.get_num_threads()} потоков")
    
    def enable_mixed_precision(self):
        """Включить смешанную точность для GPU"""
        if self.device.type == 'cuda':
            self.use_mixed_precision = True
            print("✅ Смешанная точность включена для ускорения обучения")
        else:
            print("⚠️ Смешанная точность доступна только для GPU")
    
    def set_batch_size_for_gpu(self, batch_size: int):
        """Установить размер батча для GPU"""
        if self.device.type == 'cuda':
            self.batch_size = batch_size
            print(f"📊 Размер батча для GPU: {batch_size}")
    
    def _normalize_state(self, state_tensor: torch.Tensor) -> torch.Tensor:
        """
        Нормализация входных данных для стабильности обучения
        
        Args:
            state_tensor: Тензор состояния [batch, channels, height, width]
            
        Returns:
            Нормализованный тензор
        """
        # Нормализация по каналам
        # Канал 0 (состояния клеток): 0-2 -> 0-1
        # Канал 1 (числа): уже нормализованы в игре (0-1)
        # Канал 2 (мины): 0-1 -> 0-1
        
        normalized = state_tensor.clone()
        if len(normalized.shape) == 4:  # [batch, channels, height, width]
            normalized[:, 0] = normalized[:, 0] / 2.0  # Состояния клеток
            # Канал 1 и 2 уже в диапазоне [0, 1]
        else:  # [channels, height, width]
            normalized[0] = normalized[0] / 2.0
        
        return normalized
    
    def get_action(self, state: np.ndarray, action_mask: np.ndarray = None, training: bool = True) -> int:
        """
        Выбор действия с помощью epsilon-greedy стратегии
        
        Args:
            state: Состояние игры
            action_mask: Маска допустимых действий
            training: Режим обучения (влияет на epsilon)
            
        Returns:
            Индекс выбранного действия
        """
        if training and random.random() < self.epsilon:
            # Случайное действие из допустимых
            if action_mask is not None:
                valid_actions = np.where(action_mask)[0]
                if len(valid_actions) > 0:
                    return random.choice(valid_actions)
            return random.randint(0, self.action_size - 1)
        
        # Greedy действие
        with torch.no_grad():
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            # Перестановка для PyTorch: [batch, channels, height, width]
            state_tensor = state_tensor.permute(0, 3, 1, 2)
            q_values = self.q_network(state_tensor)
            
            # Применяем маску если она есть
            if action_mask is not None:
                q_values = q_values.cpu().numpy()[0]
                q_values[~action_mask] = -float('inf')
                return np.argmax(q_values)
            
            return q_values.max(1)[1].item()
    
    def remember(self, state, action, reward, next_state, done, episode: int = 0, win: bool = False, episode_length: int = 1):
        """Сохранение опыта в динамический буфер с расширенными параметрами"""
        self.memory.push(state, action, reward, next_state, done, episode, win, episode_length)
    
    def replay(self):
        """Обучение на батче из буфера опыта с поддержкой GPU"""
        if len(self.memory) < self.batch_size:
            return
        
        # Сэмплируем батч
        sample_result = self.memory.sample(self.batch_size)
        if sample_result is None:
            return
        states, actions, rewards, next_states, dones = sample_result
        
        # Конвертируем в тензоры и перемещаем на устройство
        states = torch.FloatTensor(states).to(self.device, non_blocking=True).permute(0, 3, 1, 2)
        actions = torch.LongTensor(actions).to(self.device, non_blocking=True)
        rewards = torch.FloatTensor(rewards).to(self.device, non_blocking=True)
        next_states = torch.FloatTensor(next_states).to(self.device, non_blocking=True).permute(0, 3, 1, 2)
        dones = torch.BoolTensor(dones).to(self.device, non_blocking=True)
        
        # Обучение с mixed precision для GPU
        if self.use_mixed_precision and self.device.type == 'cuda':
            self._train_with_mixed_precision(states, actions, rewards, next_states, dones)
        else:
            self._train_standard(states, actions, rewards, next_states, dones)
    
    def _train_standard(self, states, actions, rewards, next_states, dones):
        """
        Стандартное обучение
        """
        # Нормализация входных данных для стабильности
        states = self._normalize_state(states)
        next_states = self._normalize_state(next_states)
        
        # Текущие Q-значения
        current_q_values = self.q_network(states).gather(1, actions.unsqueeze(1))
        
        # Q-значения следующего состояния от целевой сети
        with torch.no_grad():
            next_q_values = self.target_network(next_states).max(1)[0]
            target_q_values = rewards + (0.99 * next_q_values * ~dones)
        
        # Вычисляем Huber loss (устойчивее к выбросам)
        loss = F.smooth_l1_loss(current_q_values.squeeze(), target_q_values)
        
        # Проверка на NaN/Inf
        if not torch.isfinite(loss):
            print("⚠️ WARNING: NaN/Inf в loss! Пропускаем шаг.")
            return
        if not torch.isfinite(current_q_values).all() or not torch.isfinite(target_q_values).all():
            print("⚠️ WARNING: NaN/Inf в Q-значениях! Пропускаем шаг.")
            return
        
        # Обратное распространение
        self.optimizer.zero_grad()
        loss.backward()
        # Gradient clipping для стабильности
        torch.nn.utils.clip_grad_norm_(self.q_network.parameters(), 1.0)
        self.optimizer.step()
        
        # Сохраняем статистику
        if 'loss_values' not in self.training_stats:
            self.training_stats['loss_values'] = []
        self.training_stats['loss_values'].append(loss.item())
    
    def _train_with_mixed_precision(self, states, actions, rewards, next_states, dones):
        """
        Обучение с смешанной точностью (только для GPU)
        """
        # Forward pass с автоматическим кастингом
        with torch.cuda.amp.autocast():
            current_q_values = self.q_network(states).gather(1, actions.unsqueeze(1))
            
            # Q-значения следующего состояния от целевой сети
            with torch.no_grad():
                next_q_values = self.target_network(next_states).max(1)[0]
                target_q_values = rewards + (0.99 * next_q_values * ~dones)
            
            # Вычисляем Huber loss (устойчивее к выбросам)
            loss = F.smooth_l1_loss(current_q_values.squeeze(), target_q_values)
        
        # Проверка на NaN/Inf
        if not torch.isfinite(loss):
            print("[WARNING] NaN/Inf в loss! Пропускаем шаг.")
            return
        if not torch.isfinite(current_q_values).all() or not torch.isfinite(target_q_values).all():
            print("[WARNING] NaN/Inf в Q-значениях! Пропускаем шаг.")
            return
        
        # Обратное распространение с масштабированием
        self.optimizer.zero_grad()
        self.scaler.scale(loss).backward()
        
        # Gradient clipping с учётом масштабирования
        self.scaler.unscale_(self.optimizer)
        torch.nn.utils.clip_grad_norm_(self.q_network.parameters(), 1.0)
        
        # Обновление весов
        self.scaler.step(self.optimizer)
        self.scaler.update()
        
        # Сохраняем статистику
        if 'loss_values' not in self.training_stats:
            self.training_stats['loss_values'] = []
        self.training_stats['loss_values'].append(loss.item())
    
    def update_target_network(self):
        """Обновление целевой сети"""
        self.target_network.load_state_dict(self.q_network.state_dict())
    
    def decay_epsilon(self, adaptive: bool = False, performance_metric: float = None, 
                     episode: Optional[int] = None, use_winrate_proportional: bool = False):
        """
        Уменьшение epsilon после завершения эпизода
        
        Args:
            adaptive: Использовать адаптивное затухание
            performance_metric: Метрика производительности (win_rate)
            episode: Номер эпизода
            use_winrate_proportional: Использовать пропорциональный epsilon
        """
        if use_winrate_proportional and performance_metric is not None:
            # Используем пропорциональную логику
            target_epsilon = max(0.1 * (1 - performance_metric), self.epsilon_end)
            self.epsilon = max(target_epsilon, self.epsilon_end)
        elif adaptive and performance_metric is not None:
            # Старая адаптивная логика
            if self.epsilon > self.epsilon_end:
                if performance_metric < 0.1:  # Если процент побед < 10%
                    decay_rate = self.epsilon_decay * 0.999  # Медленнее затухание
                elif performance_metric > 0.5:  # Если процент побед > 50%
                    decay_rate = self.epsilon_decay * 1.001  # Быстрее затухание
                else:
                    decay_rate = self.epsilon_decay
                
                self.epsilon *= max(decay_rate, self.epsilon_decay * 0.995)
        else:
            # Стандартное затухание
            if self.epsilon > self.epsilon_end:
                self.epsilon *= self.epsilon_decay

    def reset_epsilon_if_needed(self, win_rate: float, episodes_since_reset: int):
        """
        Сброс epsilon если производительность упала
        
        Args:
            win_rate: Текущий процент побед
            episodes_since_reset: Эпизодов с последнего сброса
        """
        # Сброс epsilon если:
        # 1. Процент побед очень низкий И прошло много эпизодов
        # 2. Или прошло очень много эпизодов с последнего сброса
        
        if (win_rate < 0.05 and episodes_since_reset > 1000) or episodes_since_reset > 5000:
            # Частичный сброс epsilon для возобновления исследования
            self.epsilon = min(self.epsilon * 10, 0.3)  # Увеличиваем до 30% макс
            print(f"🔄 Epsilon сброшен для исследования: {self.epsilon:.4f}")
            return True
        return False
    
    def apply_epsilon_schedule(self, episode: int, schedule_type: str = "standard"):
        """
        Применение различных расписаний epsilon
        
        Args:
            episode: Номер эпизода
            schedule_type: Тип расписания
        """
        if schedule_type == "cyclic":
            # Циклическое изменение epsilon
            cycle_length = 2000
            cycle_position = episode % cycle_length
            
            if cycle_position < cycle_length * 0.8:
                # 80% цикла - обычное затухание
                pass  # Стандартное затухание
            else:
                # 20% цикла - увеличение для исследования
                self.epsilon = min(self.epsilon * 1.02, 0.2)
        
        elif schedule_type == "stepped":
            # Ступенчатое увеличение epsilon каждые N эпизодов
            if episode % 3000 == 0 and episode > 0:
                self.epsilon = min(self.epsilon * 5, 0.25)
                print(f"📈 Epsilon увеличен на эпизоде {episode}: {self.epsilon:.4f}")
    
    def action_to_position(self, action: int) -> Tuple[int, int, str]:
        """
        Конвертация индекса действия в координаты и тип действия
        
        Args:
            action: Индекс действия
            
        Returns:
            (x, y, action_type) где action_type = 'reveal' или 'flag'
        """
        total_cells = self.board_width * self.board_height
        
        if action < total_cells:
            # Действие reveal
            y = action // self.board_width
            x = action % self.board_width
            return x, y, 'reveal'
        else:
            # Действие flag
            action_idx = action - total_cells
            y = action_idx // self.board_width
            x = action_idx % self.board_width
            return x, y, 'flag'
    
    def save_model(self, filepath: str, episode: int = None, save_memory: bool = True):
        """
        Сохранение модели и состояния обучения
        
        Args:
            filepath: Путь для сохранения
            episode: Номер эпизода (для информации)
            save_memory: Сохранять ли буфер опыта (может быть большим)
        """
        checkpoint = {
            'q_network_state_dict': self.q_network.state_dict(),
            'target_network_state_dict': self.target_network.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'epsilon': self.epsilon,
            'steps_done': self.steps_done,
            'episode_count': self.episode_count,
            'training_stats': self.training_stats,
            'episode': episode
        }
        
        # Сохраняем буфер опыта если requested
        if save_memory:
            checkpoint['memory_state'] = self.memory.get_state()
            print(f"Сохранён буфер опыта: {len(self.memory)} записей")
        
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        torch.save(checkpoint, filepath)
        print(f"Модель сохранена: {filepath}")
    
    def load_model(self, filepath: str, load_memory: bool = True) -> bool:
        """
        Загрузка модели и состояния обучения
        
        Args:
            filepath: Путь к файлу модели
            load_memory: Загружать ли буфер опыта
            
        Returns:
            True если загрузка прошла успешно
        """
        try:
            checkpoint = torch.load(filepath, map_location=self.device, weights_only=False)
            
            self.q_network.load_state_dict(checkpoint['q_network_state_dict'])
            self.target_network.load_state_dict(checkpoint['target_network_state_dict'])
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            
            self.epsilon = checkpoint.get('epsilon', self.epsilon_end)
            self.steps_done = checkpoint.get('steps_done', 0)
            self.episode_count = checkpoint.get('episode_count', 0)
            self.training_stats = checkpoint.get('training_stats', self.training_stats)
            
            # Загружаем буфер опыта если есть
            if load_memory and 'memory_state' in checkpoint:
                self.memory.load_state(checkpoint['memory_state'])
                print(f"Загружен буфер опыта: {len(self.memory)} записей")
            elif load_memory:
                print("Буфер опыта в файле не найден, начинаем с пустого")
            
            print(f"Модель загружена: {filepath}")
            print(f"Эпизод: {checkpoint.get('episode', 'неизвестно')}")
            print(f"Epsilon: {self.epsilon:.4f}")
            print(f"Шагов выполнено: {self.steps_done}")
            
            return True
            
        except Exception as e:
            print(f"Ошибка загрузки модели: {e}")
            return False
    
    def update_memory_performance(self, win_rate: float, avg_reward: float):
        """Обновление метрик производительности для адаптации буфера"""
        if hasattr(self.memory, 'update_performance'):
            self.memory.update_performance(win_rate, avg_reward)
    
    def get_memory_stats(self) -> dict:
        """Получение статистики динамического буфера"""
        if hasattr(self.memory, 'get_stats'):
            return self.memory.get_stats()
        return {}
    
    def get_training_stats(self) -> dict:
        """Получение статистики обучения"""
        stats = self.training_stats.copy()
        stats['current_epsilon'] = self.epsilon
        stats['steps_done'] = self.steps_done
        stats['episode_count'] = self.episode_count
        
        # Добавляем статистику буфера
        memory_stats = self.get_memory_stats()
        stats['memory_stats'] = memory_stats
        
        return stats 