"""
Enhanced DQN Agent с интеграцией PAFG стратегий (упрощенная версия)
Использует PAFG как teacher для улучшения обучения DQN
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from collections import deque
import random
import math
from typing import Tuple, Optional, Dict, List
import warnings

from ai.dqn_agent import DQNAgent, DQN
from ai.pafg_solver import PAFGSolver, CellType


class PAFGTeacher:
    """
    Класс для использования PAFG как учителя для DQN
    """
    
    def __init__(self, board_width: int, board_height: int, mines_count: int):
        self.pafg_solver = PAFGSolver(board_width, board_height, mines_count)
        self.board_width = board_width
        self.board_height = board_height
        
        # Статистика эффективности учителя
        self.teaching_stats = {
            'lessons_given': 0,
            'successful_lessons': 0,
            'strategy_usage': {
                'primary_reasoning': 0,
                'advanced_reasoning': 0,
                'guessing': 0,
                'first_action': 0
            }
        }
    
    def convert_game_state_to_pafg(self, game_state: np.ndarray) -> np.ndarray:
        """Конвертировать состояние игры в формат PAFG"""
        if len(game_state.shape) == 3:
            height, width, channels = game_state.shape
        else:
            height, width = game_state.shape
            game_state = game_state.reshape(height, width, 1)
        
        pafg_board = np.zeros((height, width), dtype=int)
        
        for y in range(height):
            for x in range(width):
                cell_state = game_state[y, x, 0]  # Состояние клетки
                
                if len(game_state.shape) == 3 and game_state.shape[2] > 1:
                    cell_number = game_state[y, x, 1] * 8  # Денормализовать число
                else:
                    cell_number = 0
                
                if cell_state == 0:  # Скрытая клетка
                    pafg_board[y, x] = CellType.HIDDEN.value
                elif cell_state == 1:  # Открытая клетка
                    pafg_board[y, x] = max(0, min(8, int(cell_number)))
                elif cell_state == 2:  # Флаг
                    pafg_board[y, x] = CellType.FLAGGED.value
        
        return pafg_board
    
    def get_teacher_action(self, game_state: np.ndarray) -> Optional[Tuple[int, int, str, float]]:
        """
        Получить действие от PAFG учителя
        
        Returns:
            (x, y, action_type, confidence) или None если нет рекомендации
        """
        try:
            pafg_board = self.convert_game_state_to_pafg(game_state)
            result = self.pafg_solver.solve_step(pafg_board)
            
            self.teaching_stats['lessons_given'] += 1
            
            # Определить confidence на основе стратегии
            strategy_used = str(result.get('strategy_used', 'unknown'))
            
            confidence_map = {
                'primary_reasoning': 0.95,    # Очень высокая уверенность
                'advanced_reasoning': 0.85,   # Высокая уверенность
                'first_action': 0.9,          # Высокая уверенность для первого хода
                'guessing': 0.6               # Средняя уверенность для угадывания
            }
            
            confidence = confidence_map.get(strategy_used, 0.5)
            
            # Обновить статистику
            if strategy_used in self.teaching_stats['strategy_usage']:
                self.teaching_stats['strategy_usage'][strategy_used] += 1
            
            # Определить действие
            safe_cells = result.get('safe_cells', set())
            mine_cells = result.get('mine_cells', set())
            guess_cell = result.get('guess_cell', None)
            
            if safe_cells:
                cell = next(iter(safe_cells))
                return int(cell[0]), int(cell[1]), 'reveal', confidence
            elif mine_cells:
                cell = next(iter(mine_cells))
                return int(cell[0]), int(cell[1]), 'flag', confidence
            elif guess_cell:
                return int(guess_cell[0]), int(guess_cell[1]), 'reveal', confidence
            
            return None
            
        except Exception as e:
            print(f"Ошибка в PAFG учителе: {e}")
            return None


class EnhancedDQNAgent(DQNAgent):
    """
    Улучшенный DQN агент с интеграцией PAFG стратегий
    """
    
    def __init__(self, board_width: int = 16, board_height: int = 16, 
                 mines_count: int = 40, learning_rate: float = 0.001,
                 epsilon_start: float = 0.9, epsilon_end: float = 0.01,
                 epsilon_decay: float = 0.995, memory_size: int = 50000,
                 batch_size: int = 32, target_update: int = 1000,
                 use_pafg_teacher: bool = True, teacher_confidence_threshold: float = 0.8):
        
        # Инициализация базового агента
        super().__init__(board_width, board_height, learning_rate, epsilon_start, 
                        epsilon_end, epsilon_decay, memory_size, batch_size, target_update)
        
        # PAFG интеграция
        self.use_pafg_teacher = use_pafg_teacher
        self.teacher_confidence_threshold = teacher_confidence_threshold
        self.mines_count = mines_count
        
        if use_pafg_teacher:
            self.pafg_teacher = PAFGTeacher(board_width, board_height, mines_count)
        
        # Статистика обучения
        self.learning_stats = {
            'teacher_lessons': 0,
            'teacher_accepted': 0,
            'dqn_decisions': 0,
            'hybrid_decisions': 0,
            'teacher_accuracy': deque(maxlen=1000)
        }
    
    def get_action(self, state: np.ndarray, action_mask: np.ndarray, 
                  training: bool = True) -> int:
        """
        Получить действие с возможностью использования PAFG учителя
        """
        # Проверить рекомендацию учителя
        if self.use_pafg_teacher and training:
            teacher_action = self.pafg_teacher.get_teacher_action(state)
            
            if teacher_action is not None:
                x, y, action_type, confidence = teacher_action
                self.learning_stats['teacher_lessons'] += 1
                
                # Если уверенность учителя высока, использовать его рекомендацию
                if confidence >= self.teacher_confidence_threshold:
                    action_index = self.position_to_action(x, y, action_type)
                    
                    # Проверить валидность действия
                    if action_index < len(action_mask) and action_mask[action_index]:
                        self.learning_stats['teacher_accepted'] += 1
                        return action_index
                
                # Если учитель дал рекомендацию, но уверенность низкая,
                # используем гибридный подход (влияние на epsilon)
                if confidence > 0.5:
                    # Уменьшаем epsilon для этого хода (больше доверяем DQN)
                    original_epsilon = self.epsilon
                    self.epsilon = max(0.1, self.epsilon * 0.5)
                    action = super().get_action(state, action_mask, training)
                    self.epsilon = original_epsilon
                    
                    self.learning_stats['hybrid_decisions'] += 1
                    return action
        
        # Стандартное DQN решение
        self.learning_stats['dqn_decisions'] += 1
        return super().get_action(state, action_mask, training)
    
    def position_to_action(self, x: int, y: int, action_type: str) -> int:
        """Конвертировать позицию и тип действия в индекс действия"""
        if action_type == 'reveal':
            return y * self.board_width + x
        elif action_type == 'flag':
            return (y * self.board_width + x) + (self.board_width * self.board_height)
        else:
            return y * self.board_width + x
    
    def action_to_position(self, action: int) -> Tuple[int, int, str]:
        """Конвертировать индекс действия в позицию и тип"""
        if action < self.board_width * self.board_height:
            # Reveal action
            y = action // self.board_width
            x = action % self.board_width
            return x, y, 'reveal'
        else:
            # Flag action
            flag_action = action - (self.board_width * self.board_height)
            y = flag_action // self.board_width
            x = flag_action % self.board_width
            return x, y, 'flag'
    
    def remember(self, state: np.ndarray, action: int, reward: float, 
                next_state: np.ndarray, done: bool, episode: int = 0, win: bool = False):
        """Сохранить опыт с дополнительной информацией для обучения"""
        super().remember(state, action, reward, next_state, done, episode, win)
        
        # Оценить качество решения учителя для этого опыта
        if self.use_pafg_teacher and not done:
            teacher_action = self.pafg_teacher.get_teacher_action(state)
            if teacher_action is not None:
                x, y, action_type, confidence = teacher_action
                teacher_action_index = self.position_to_action(x, y, action_type)
                
                # Если учитель рекомендовал то же действие, что и мы выбрали
                if teacher_action_index == action:
                    # Оценить качество на основе награды
                    teacher_accuracy = 1.0 if reward > 0 else 0.0
                    self.learning_stats['teacher_accuracy'].append(teacher_accuracy)
    
    def get_learning_statistics(self) -> Dict:
        """Получить статистику обучения"""
        stats = super().get_training_stats()
        
        # Добавить статистику учителя
        if self.use_pafg_teacher:
            total_decisions = (self.learning_stats['teacher_accepted'] + 
                             self.learning_stats['dqn_decisions'] + 
                             self.learning_stats['hybrid_decisions'])
            
            if total_decisions > 0:
                stats['teacher_usage_rate'] = self.learning_stats['teacher_accepted'] / total_decisions
                stats['hybrid_usage_rate'] = self.learning_stats['hybrid_decisions'] / total_decisions
                stats['dqn_usage_rate'] = self.learning_stats['dqn_decisions'] / total_decisions
            
            if self.learning_stats['teacher_lessons'] > 0:
                stats['teacher_acceptance_rate'] = (self.learning_stats['teacher_accepted'] / 
                                                   self.learning_stats['teacher_lessons'])
            
            if self.learning_stats['teacher_accuracy']:
                stats['teacher_accuracy'] = np.mean(self.learning_stats['teacher_accuracy'])
            
            # Статистика PAFG стратегий
            stats['pafg_strategy_usage'] = self.pafg_teacher.teaching_stats['strategy_usage']
        
        return stats
    
    def save_model(self, filepath: str, episode: int, save_memory: bool = False):
        """Сохранить модель с дополнительной информацией"""
        model_data = {
            'episode': episode,
            'q_network_state': self.q_network.state_dict(),
            'target_network_state': self.target_network.state_dict(),
            'optimizer_state': self.optimizer.state_dict(),
            'epsilon': self.epsilon,
            'learning_stats': self.learning_stats,
            'use_pafg_teacher': self.use_pafg_teacher,
            'teacher_confidence_threshold': self.teacher_confidence_threshold
        }
        
        if save_memory:
            memory_state = self.memory.get_state()
            model_data['memory_state'] = memory_state
        
        if self.use_pafg_teacher:
            model_data['pafg_teaching_stats'] = self.pafg_teacher.teaching_stats
        
        torch.save(model_data, filepath)
    
    def load_model(self, filepath: str, load_memory: bool = False):
        """Загрузить модель с дополнительной информацией"""
        model_data = torch.load(filepath, map_location=self.device)
        
        self.q_network.load_state_dict(model_data['q_network_state'])
        self.target_network.load_state_dict(model_data['target_network_state'])
        self.optimizer.load_state_dict(model_data['optimizer_state'])
        
        if 'epsilon' in model_data:
            self.epsilon = model_data['epsilon']
        
        if 'learning_stats' in model_data:
            self.learning_stats = model_data['learning_stats']
        
        if load_memory and 'memory_state' in model_data:
            self.memory.load_state(model_data['memory_state'])
        
        if self.use_pafg_teacher and 'pafg_teaching_stats' in model_data:
            self.pafg_teacher.teaching_stats = model_data['pafg_teaching_stats']
        
        print(f"Модель загружена из {filepath}")
        print(f"Эпизод: {model_data.get('episode', 'неизвестно')}")
        print(f"Epsilon: {self.epsilon:.4f}")
        
        if self.use_pafg_teacher:
            print(f"Уроки учителя: {self.learning_stats.get('teacher_lessons', 0)}")
            print(f"Принято уроков: {self.learning_stats.get('teacher_accepted', 0)}")


if __name__ == "__main__":
    # Тестирование Enhanced DQN Agent
    print("🧪 Тестирование Enhanced DQN Agent...")
    
    agent = EnhancedDQNAgent(
        board_width=16,
        board_height=16,
        mines_count=40,
        use_pafg_teacher=True,
        teacher_confidence_threshold=0.8
    )
    
    # Создать тестовое состояние
    test_state = np.random.rand(16, 16, 3)
    test_action_mask = np.ones(16*16*2, dtype=bool)
    
    # Получить действие
    action = agent.get_action(test_state, test_action_mask, training=True)
    print(f"Выбранное действие: {action}")
    
    # Получить статистику
    stats = agent.get_learning_statistics()
    print(f"Статистика обучения: {stats}")
    
    print("✅ Тестирование завершено успешно!") 