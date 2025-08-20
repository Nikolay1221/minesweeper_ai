import yaml
import numpy as np
import pygame
import sys
import os
from typing import Dict, List, Optional
import matplotlib.pyplot as plt
from tqdm import tqdm
import time

from game.minesweeper import Minesweeper, GameState
from ai.dqn_agent import DQNAgent
from gui.renderer import GameRenderer

class MinesweeperTrainer:
    """Класс для обучения ИИ агента игре в сапёра"""
    
    def __init__(self, config_path: str = "config.yaml"):
        """
        Инициализация тренера
        
        Args:
            config_path: Путь к конфигурационному файлу
        """
        # Загрузка конфигурации
        with open(config_path, 'r', encoding='utf-8') as f:
            self.config = yaml.safe_load(f)
        
        # Параметры игры
        game_config = self.config['game']
        self.game_width = game_config['width']
        self.game_height = game_config['height']
        self.mines_count = game_config['mines']
        self.cell_size = game_config['cell_size']
        
        # Параметры обучения
        training_config = self.config['training']
        self.episodes = training_config['episodes']
        self.save_interval = training_config['save_interval']
        
        # Параметры награды
        self.rewards = self.config['rewards']
        
        # Параметры отображения
        display_config = self.config['display']
        self.show_training = display_config['show_training']
        self.window_width = display_config['window_width']
        self.window_height = display_config['window_height']
        self.fps = display_config['fps']
        
        # Пути
        paths_config = self.config['paths']
        self.models_path = paths_config['models']
        self.logs_path = paths_config['logs']
        self.checkpoints_path = paths_config['checkpoints']
        
        # Создание директорий
        os.makedirs(self.models_path, exist_ok=True)
        os.makedirs(self.logs_path, exist_ok=True)
        os.makedirs(self.checkpoints_path, exist_ok=True)
        
        # Инициализация игры и агента
        self.game = Minesweeper(self.game_width, self.game_height, self.mines_count)
        
        # Подготовка параметров для агента (исключая настройки динамического буфера)
        agent_config = training_config.copy()
        dynamic_memory_config = agent_config.pop('dynamic_memory', {})
        
        self.agent = DQNAgent(
            board_width=self.game_width,
            board_height=self.game_height,
            **agent_config
        )
        
        # Если агент использует динамический буфер, обновляем его параметры
        if hasattr(self.agent.memory, 'min_capacity') and dynamic_memory_config:
            memory = self.agent.memory
            memory.min_capacity = dynamic_memory_config.get('min_capacity', memory.min_capacity)
            memory.max_capacity = dynamic_memory_config.get('max_capacity', memory.max_capacity)
            memory.memory_threshold = dynamic_memory_config.get('memory_threshold', memory.memory_threshold)
            memory.priority_alpha = dynamic_memory_config.get('priority_alpha', memory.priority_alpha)
            memory.win_experience_keep_ratio = dynamic_memory_config.get('win_experience_keep_ratio', memory.win_experience_keep_ratio)
            
            print(f"🔧 Динамический буфер настроен:")
            print(f"   Диапазон: {memory.min_capacity:,} - {memory.max_capacity:,}")
            print(f"   Приоритизация: {memory.priority_alpha:.1f}")
            print(f"   Порог памяти: {memory.memory_threshold:.1%}")
        
        # Графический интерфейс
        self.renderer = None
        if self.show_training:
            self.renderer = GameRenderer(
                window_width=self.window_width,
                window_height=self.window_height,
                cell_size=self.cell_size,
                fps=self.fps
            )
        
        # Статистика обучения
        self.episode_rewards = []
        self.episode_lengths = []
        self.win_rates = []
        self.recent_wins = []
        
        # Контроль обучения
        self.running = True
        self.paused = False
        self.step_by_step = False
        
    def calculate_reward(self, game: Minesweeper, action_result: bool, 
                        prev_revealed: int, action_type: str) -> float:
        """
        Вычисление награды за действие
        
        Args:
            game: Состояние игры
            action_result: Результат действия (True - успех, False - неудача)
            prev_revealed: Количество открытых клеток до действия
            action_type: Тип действия ('reveal' или 'flag')
            
        Returns:
            Значение награды
        """
        game_info = game.get_game_info()
        reward = 0.0
        
        if game_info['game_state'] == GameState.LOST:
            # Штраф за подрыв на мине
            reward = self.rewards['mine_hit']
        elif game_info['game_state'] == GameState.WON:
            # Большая награда за победу
            reward = self.rewards['game_won']
        elif action_type == 'reveal' and action_result:
            # Награда за открытие безопасной клетки
            new_revealed = game_info['cells_revealed']
            cells_opened = new_revealed - prev_revealed
            reward = self.rewards['safe_cell'] * cells_opened
            
            # Бонус за прогресс
            progress = game_info['progress']
            if progress > 0.5:  # Бонус за значительный прогресс
                reward += progress * 2
                
        elif action_type == 'flag':
            # За флаги пока не даём награду, так как сложно определить правильность
            reward = 0.0
        
        # Небольшой штраф за каждый ход для стимуляции быстрого решения
        reward -= 0.05  # Уменьшенный штраф для менее агрессивного поведения
        
        return reward
    
    def train_episode(self, episode: int) -> Dict:
        """
        Обучение одного эпизода
        
        Args:
            episode: Номер эпизода
            
        Returns:
            Статистика эпизода
        """
        self.game.reset()
        total_reward = 0.0
        moves = 0
        
        while not self.game.is_game_over() and moves < 1000:  # Лимит ходов
            # Получение состояния
            state = self.game.get_state_array()
            action_mask = self.game.get_action_mask()
            
            # Выбор действия
            action = self.agent.get_action(state, action_mask, training=True)
            x, y, action_type = self.agent.action_to_position(action)
            
            # Запоминаем состояние до действия
            prev_revealed = self.game.get_game_info()['cells_revealed']
            
            # Выполнение действия
            if action_type == 'reveal':
                action_result = self.game.reveal_cell(x, y)
            else:  # flag
                action_result = self.game.toggle_flag(x, y)
            
            # Получение нового состояния
            next_state = self.game.get_state_array()
            
            # Вычисление награды
            reward = self.calculate_reward(self.game, action_result, prev_revealed, action_type)
            total_reward += reward
            
            # Сохранение опыта с расширенными параметрами
            done = self.game.is_game_over()
            win = done and self.game.get_game_info()['game_state'] == GameState.WON
            self.agent.remember(state, action, reward, next_state, done, episode, win, moves)
            
            # Обучение агента
            self.agent.replay()
            
            moves += 1
            
            # Обновление целевой сети
            if self.agent.steps_done % self.agent.target_update == 0:
                self.agent.update_target_network()
            
            self.agent.steps_done += 1
            
            # Отображение (если включено)
            if self.show_training and self.renderer:
                self.handle_events()
                if not self.running:
                    break
                    
                if not self.paused:
                    ai_stats = self.agent.get_training_stats()
                    self.renderer.render_frame(
                        self.game, 
                        episode, 
                        ai_stats, 
                        highlighted_cell=(x, y)
                    )
                    
                    if self.step_by_step:
                        self.paused = True
        
        # Статистика эпизода
        game_info = self.game.get_game_info()
        win = game_info['game_state'] == GameState.WON
        
        episode_stats = {
            'episode': episode,
            'reward': total_reward,
            'moves': moves,
            'win': win,
            'progress': game_info['progress'],
            'epsilon': self.agent.epsilon
        }
        
        return episode_stats
    
    def handle_events(self):
        """Обработка событий pygame"""
        if not self.renderer:
            return
            
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_SPACE:
                    self.paused = not self.paused
                elif event.key == pygame.K_s:
                    self.step_by_step = not self.step_by_step
                elif event.key == pygame.K_q:
                    self.running = False
                elif event.key == pygame.K_r:
                    # Быстрый рестарт эпизода
                    self.game.reset()
    
    def update_statistics(self, episode_stats: Dict):
        """
        Обновление статистики обучения
        
        Args:
            episode_stats: Статистика эпизода
        """
        self.episode_rewards.append(episode_stats['reward'])
        self.episode_lengths.append(episode_stats['moves'])
        self.recent_wins.append(episode_stats['win'])
        
        # Подсчёт процента побед за последние 100 эпизодов
        if len(self.recent_wins) > 100:
            self.recent_wins.pop(0)
        
        win_rate = sum(self.recent_wins) / len(self.recent_wins)
        self.win_rates.append(win_rate)
        
        # Обновление статистики агента
        self.agent.training_stats['episode_rewards'] = self.episode_rewards
        self.agent.training_stats['episode_lengths'] = self.episode_lengths
        self.agent.training_stats['win_rate'] = self.win_rates
        
        # Обновляем производительность для динамического буфера
        avg_reward = float(np.mean(self.episode_rewards[-10:])) if len(self.episode_rewards) >= 10 else 0.0
        self.agent.update_memory_performance(win_rate, avg_reward)
    
    def save_checkpoint(self, episode: int):
        """
        Сохранение чекпоинта модели
        
        Args:
            episode: Номер эпизода
        """
        checkpoint_path = os.path.join(self.checkpoints_path, f"checkpoint_episode_{episode}.pth")
        self.agent.save_model(checkpoint_path, episode)
        
        # Сохранение статистики
        stats_path = os.path.join(self.logs_path, f"training_stats_{episode}.npz")
        np.savez(stats_path,
                episode_rewards=self.episode_rewards,
                episode_lengths=self.episode_lengths,
                win_rates=self.win_rates)
        
        print(f"Чекпоинт сохранён: эпизод {episode}")
    
    def load_checkpoint(self, checkpoint_path: str) -> bool:
        """
        Загрузка чекпоинта для продолжения обучения
        
        Args:
            checkpoint_path: Путь к чекпоинту
            
        Returns:
            True если загрузка успешна
        """
        if self.agent.load_model(checkpoint_path):
            # Попытка загрузить статистику
            episode = self.agent.episode_count
            stats_path = os.path.join(self.logs_path, f"training_stats_{episode}.npz")
            
            try:
                stats = np.load(stats_path)
                self.episode_rewards = stats['episode_rewards'].tolist()
                self.episode_lengths = stats['episode_lengths'].tolist()
                self.win_rates = stats['win_rates'].tolist()
                
                # Восстанавливаем recent_wins из последних результатов
                recent_episodes = min(100, len(self.episode_rewards))
                if recent_episodes > 0:
                    # Приблизительно восстанавливаем wins из win_rate
                    last_win_rate = self.win_rates[-1] if self.win_rates else 0
                    self.recent_wins = [True] * int(last_win_rate * recent_episodes)
                    self.recent_wins.extend([False] * (recent_episodes - len(self.recent_wins)))
                
                print(f"Статистика загружена из {stats_path}")
            except:
                print("Не удалось загрузить статистику, начинаем с пустой")
            
            return True
        
        return False
    
    def print_progress(self, episode: int, episode_stats: Dict):
        """
        Вывод прогресса обучения
        
        Args:
            episode: Номер эпизода
            episode_stats: Статистика эпизода
        """
        if episode % 100 == 0:
            avg_reward = np.mean(self.episode_rewards[-100:]) if self.episode_rewards else 0
            avg_length = np.mean(self.episode_lengths[-100:]) if self.episode_lengths else 0
            win_rate = self.win_rates[-1] if self.win_rates else 0
            
            print(f"\nЭпизод {episode}")
            print(f"Средняя награда (последние 100): {avg_reward:.2f}")
            print(f"Средняя длина эпизода: {avg_length:.1f}")
            print(f"Процент побед: {win_rate:.1%}")
            print(f"Epsilon: {self.agent.epsilon:.4f}")
            
            # Статистика динамического буфера
            memory_stats = self.agent.get_memory_stats()
            if memory_stats:
                print(f"\n📊 Статистика буфера опыта:")
                print(f"   Размер: {memory_stats['main_buffer_size']:,} / {memory_stats['current_capacity']:,}")
                print(f"   Выигрыши: {memory_stats['win_experiences']} защищенных")
                print(f"   Память: {memory_stats['memory_usage_mb']:.1f} MB")
                print(f"   Системная память: {memory_stats['system_memory_usage']:.1%}")
                print(f"   Адаптаций: {memory_stats['dynamic_adjustments']}")
    
    def train(self, start_episode: int = 0):
        """
        Основной цикл обучения
        
        Args:
            start_episode: Начальный эпизод (для продолжения обучения)
        """
        print(f"Начинаем обучение с эпизода {start_episode}")
        print("Управление:")
        print("  SPACE - пауза/продолжить")
        print("  S - пошаговый режим")
        print("  R - перезапуск эпизода")
        print("  Q - выход")
        
        try:
            for episode in range(start_episode, self.episodes):
                if not self.running:
                    break
                
                # Обучение эпизода
                episode_stats = self.train_episode(episode)
                
                # Обновление статистики
                self.update_statistics(episode_stats)
                
                # Вывод прогресса
                self.print_progress(episode, episode_stats)
                
                # Сохранение чекпоинта
                if (episode + 1) % self.save_interval == 0:
                    self.save_checkpoint(episode + 1)
                
                # Обновление счётчика эпизодов в агенте
                self.agent.episode_count = episode + 1
            
            # Финальное сохранение
            if self.running:
                final_path = os.path.join(self.models_path, "final_model.pth")
                self.agent.save_model(final_path, self.episodes)
                print(f"\nОбучение завершено! Финальная модель сохранена: {final_path}")
            
        except KeyboardInterrupt:
            print("\nОбучение прервано пользователем")
            emergency_path = os.path.join(self.models_path, "emergency_save.pth")
            self.agent.save_model(emergency_path, episode)
            print(f"Аварийное сохранение: {emergency_path}")
        
        finally:
            if self.renderer:
                self.renderer.quit()
    
    def evaluate(self, model_path: str, num_games: int = 100) -> Dict:
        """
        Оценка обученной модели
        
        Args:
            model_path: Путь к модели
            num_games: Количество игр для оценки
            
        Returns:
            Статистика оценки
        """
        if not self.agent.load_model(model_path):
            print(f"Не удалось загрузить модель: {model_path}")
            return {}
        
        print(f"Оценка модели на {num_games} играх...")
        
        wins = 0
        total_moves = 0
        rewards = []
        
        for game_num in tqdm(range(num_games)):
            self.game.reset()
            game_reward = 0
            moves = 0
            
            while not self.game.is_game_over() and moves < 1000:
                state = self.game.get_state_array()
                action_mask = self.game.get_action_mask()
                
                # Используем модель без исследования (epsilon=0)
                action = self.agent.get_action(state, action_mask, training=False)
                x, y, action_type = self.agent.action_to_position(action)
                
                prev_revealed = self.game.get_game_info()['cells_revealed']
                
                if action_type == 'reveal':
                    self.game.reveal_cell(x, y)
                else:
                    self.game.toggle_flag(x, y)
                
                reward = self.calculate_reward(self.game, True, prev_revealed, action_type)
                game_reward += reward
                moves += 1
            
            if self.game.get_game_info()['game_state'] == GameState.WON:
                wins += 1
            
            total_moves += moves
            rewards.append(game_reward)
        
        stats = {
            'win_rate': wins / num_games,
            'avg_moves': total_moves / num_games,
            'avg_reward': np.mean(rewards),
            'total_games': num_games
        }
        
        print(f"\nРезультаты оценки:")
        print(f"Процент побед: {stats['win_rate']:.1%}")
        print(f"Среднее количество ходов: {stats['avg_moves']:.1f}")
        print(f"Средняя награда: {stats['avg_reward']:.2f}")
        
        return stats 