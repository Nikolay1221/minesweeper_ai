#!/usr/bin/env python3
"""
MINESWEEPER AI - ЕДИНАЯ ТОЧКА ВХОДА ДЛЯ ОБУЧЕНИЯ
=================================================

Поддерживает все виды обучения:
- DQN: классическое обучение нейронной сети
- PAFG: обучение с использованием алгоритма PAFG
- Adaptive: адаптивное обучение с постепенным переходом от PAFG к DQN
- Collaborative: коллаборативное обучение с несколькими агентами
- GUI: визуальное обучение с графическим интерфейсом

Примеры использования:
    python train.py --mode dqn --episodes 5000                     # DQN обучение
    python train.py --mode pafg --episodes 1000                    # PAFG обучение
    python train.py --mode adaptive --episodes 10000               # Адаптивное обучение
    python train.py --mode collaborative --agents 4                # Коллаборативное обучение
    python train.py --mode gui                                      # GUI обучение
"""

import yaml
import numpy as np
import pygame
import sys
import os
from typing import Dict, List, Optional, Union
import time
import argparse
from pathlib import Path

# Импорты для разных режимов обучения
from game.minesweeper import Minesweeper, GameState
from ai.dqn_agent import DQNAgent
from gui.game_renderer import GameRenderer
from visualization.training_monitor import TrainingMonitor


class UnifiedTrainer:
    """Унифицированный класс для всех видов обучения"""
    
    def __init__(self, config_path: str = "config.yaml"):
        print("🎮 MINESWEEPER AI - ЕДИНАЯ СИСТЕМА ОБУЧЕНИЯ")
        print("=" * 60)
        
        # Загрузка конфигурации
        self.config = self._load_config(config_path)
        
        # Базовые параметры
        self._setup_basic_params()
        self._setup_paths()
        
        # Состояние обучения
        self.running = True
        self.paused = False
        self.current_episode = 0
        
        # Статистика
        self.training_stats = {
            'episode_rewards': [],
            'episode_lengths': [],
            'win_rates': [],
            'recent_wins': []
        }
        
        # Инициализация будет выполнена в зависимости от режима
        self.trainer = None
        self.renderer = None
        self.monitor = None
    
    def _load_config(self, config_path: str) -> dict:
        """Загрузить конфигурацию"""
        try:
            with open(config_path, 'r', encoding='utf-8') as f:
                return yaml.safe_load(f)
        except FileNotFoundError:
            print(f"❌ Конфигурационный файл не найден: {config_path}")
            print("Создаю базовую конфигурацию...")
            return self._create_default_config()
        except yaml.YAMLError as e:
            print(f"❌ Ошибка в конфигурационном файле: {e}")
            sys.exit(1)
    
    def _create_default_config(self) -> dict:
        """Создать базовую конфигурацию"""
        return {
            'game': {
                'width': 16,
                'height': 16,
                'mines': 40,
                'cell_size': 25
            },
            'training': {
                'episodes': 10000,
                'save_interval': 1000,
                'learning_rate': 0.001,
                'epsilon_start': 1.0,
                'epsilon_end': 0.01,
                'epsilon_decay': 0.995,
                'memory_size': 10000,
                'batch_size': 32,
                'target_update': 100,
                'device': 'auto'
            },
            'display': {
                'show_training': False,
                'window_width': 800,
                'window_height': 600,
                'fps': 60
            },
            'paths': {
                'models': 'models',
                'logs': 'logs',
                'checkpoints': 'checkpoints'
            },
            'rewards': {
                'game_won': 100,
                'mine_hit': -100,
                'safe_cell': 1
            }
        }
    
    def _setup_basic_params(self):
        """Настроить базовые параметры"""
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
        
        # Параметры отображения
        display_config = self.config['display']
        self.show_training = display_config['show_training']
        self.window_width = display_config['window_width']
        self.window_height = display_config['window_height']
        self.fps = display_config['fps']
        
        # Параметры награды
        self.rewards = self.config['rewards']
    
    def _setup_paths(self):
        """Настроить пути к файлам"""
        paths_config = self.config['paths']
        self.models_path = paths_config['models']
        self.logs_path = paths_config['logs']
        self.checkpoints_path = paths_config['checkpoints']
        
        # Создание директорий
        for path in [self.models_path, self.logs_path, self.checkpoints_path]:
            os.makedirs(path, exist_ok=True)
    
    def setup_dqn_training(self):
        """Настроить DQN обучение"""
        print("🧠 Настройка DQN обучения...")
        
        # Создание игры и агента
        self.game = Minesweeper(self.game_width, self.game_height, self.mines_count)
        
        # Параметры DQN агента
        training_config = self.config['training']
        agent_params = {
            'learning_rate': training_config.get('learning_rate', 0.001),
            'epsilon_start': training_config.get('epsilon_start', 1.0),
            'epsilon_end': training_config.get('epsilon_end', 0.01),
            'epsilon_decay': training_config.get('epsilon_decay', 0.995),
            'memory_size': training_config.get('memory_size', 10000),
            'batch_size': training_config.get('batch_size', 32),
            'target_update': training_config.get('target_update', 100),
            'device': training_config.get('device', 'auto')
        }
        
        self.agent = DQNAgent(
            board_width=self.game_width,
            board_height=self.game_height,
            **agent_params
        )
        
        # Настройка отображения
        if self.show_training:
            self.renderer = GameRenderer(
                window_width=self.window_width,
                window_height=self.window_height,
                cell_size=self.cell_size,
                fps=self.fps
            )
        
        # Мониторинг
        self.monitor = TrainingMonitor(
            save_dir=self.logs_path,
            update_interval=50
        )
        
        print("✅ DQN обучение настроено")
    
    def setup_pafg_training(self):
        """Настроить PAFG обучение"""
        print("🎯 Настройка PAFG обучения...")
        
        try:
            from ai.pafg_solver import PAFGSolver
            
            self.game = Minesweeper(self.game_width, self.game_height, self.mines_count)
            self.solver = PAFGSolver(
                board_width=self.game_width,
                board_height=self.game_height,
                mines_count=self.mines_count
            )
            
            print("✅ PAFG обучение настроено")
            
        except ImportError as e:
            print(f"❌ Не удалось импортировать PAFG модули: {e}")
            sys.exit(1)
    
    def setup_adaptive_training(self):
        """Настроить адаптивное обучение"""
        print("🔄 Настройка адаптивного обучения PAFG → DQN...")
        
        try:
            from ai.adaptive_training import AdaptiveTrainingSystem
            
            self.trainer = AdaptiveTrainingSystem(config_path="config.yaml")
            print("✅ Адаптивное обучение настроено")
            
        except ImportError as e:
            print(f"❌ Не удалось импортировать адаптивное обучение: {e}")
            sys.exit(1)
    
    def setup_collaborative_training(self, num_agents: int = 4):
        """Настроить коллаборативное обучение"""
        print(f"🤖 Настройка коллаборативного обучения ({num_agents} агентов)...")
        
        try:
            from ai.collaborative_pafg_training import CollaborativePAFGTraining
            
            self.trainer = CollaborativePAFGTraining(
                config_path="config.yaml",
                num_agents=num_agents
            )
            print("✅ Коллаборативное обучение настроено")
            
        except ImportError as e:
            print(f"❌ Не удалось импортировать коллаборативное обучение: {e}")
            sys.exit(1)
    
    def setup_gui_training(self):
        """Настроить GUI обучение"""
        print("🎮 Настройка GUI обучения...")
        
        try:
            # Импортируем новый единый GUI
            import subprocess
            print("Запуск единого GUI интерфейса...")
            
            # Запускаем unified_gui.py как отдельный процесс
            subprocess.Popen([sys.executable, "unified_gui.py"])
            print("✅ GUI запущен в отдельном процессе")
            
        except Exception as e:
            print(f"❌ Не удалось запустить GUI: {e}")
            print("Возможно, не установлен pygame. Установите: pip install pygame")
            sys.exit(1)
    
    def train_dqn(self):
        """Обучение DQN"""
        print(f"🚀 Начинаем DQN обучение на {self.episodes} эпизодов")
        
        try:
            for episode in range(self.episodes):
                if not self.running:
                    break
                
                # Обучение эпизода
                episode_stats = self._train_dqn_episode(episode)
                
                # Обновление статистики
                self._update_statistics(episode_stats)
                
                # Вывод прогресса
                if episode % 100 == 0:
                    self._print_progress(episode, episode_stats)
                
                # Сохранение чекпоинта
                if (episode + 1) % self.save_interval == 0:
                    self._save_checkpoint(episode + 1)
                
                # Обработка событий
                if self.renderer:
                    self._handle_events()
            
            # Финальное сохранение
            self._save_final_model()
            
        except KeyboardInterrupt:
            print("\n⏹️ Обучение прервано пользователем")
            self._save_emergency_model()
        finally:
            self._cleanup()
    
    def train_pafg(self):
        """Обучение PAFG"""
        print(f"🚀 Начинаем PAFG обучение на {self.episodes} игр")
        
        wins = 0
        total_moves = 0
        
        try:
            for episode in range(self.episodes):
                if not self.running:
                    break
                
                # Сброс игры и решателя
                self.game.reset()
                self.solver.reset_for_new_game()
                
                moves = 0
                while not self.game.is_game_over() and moves < 1000:
                    # Получить состояние для PAFG
                    pafg_board = self._convert_to_pafg_format()
                    
                    # Получить действие от PAFG
                    result = self.solver.solve_step(pafg_board)
                    
                    # Выполнить действие
                    if result['safe_cells']:
                        cell = next(iter(result['safe_cells']))
                        self.game.reveal_cell(cell[0], cell[1])
                    elif result['mine_cells']:
                        cell = next(iter(result['mine_cells']))
                        self.game.toggle_flag(cell[0], cell[1])
                    elif result['guess_cell'] is not None:
                        self.game.reveal_cell(result['guess_cell'][0], result['guess_cell'][1])
                    else:
                        break
                    
                    moves += 1
                
                # Статистика
                game_info = self.game.get_game_info()
                won = game_info['game_state'] == GameState.WON
                
                if won:
                    wins += 1
                total_moves += moves
                
                # Вывод прогресса
                if (episode + 1) % 100 == 0:
                    win_rate = wins / (episode + 1)
                    avg_moves = total_moves / (episode + 1)
                    print(f"Эпизод {episode + 1}: {win_rate:.1%} побед, {avg_moves:.1f} ходов")
            
            # Финальная статистика
            self._print_pafg_results(wins, total_moves)
            
        except KeyboardInterrupt:
            print("\n⏹️ Обучение прервано пользователем")
        finally:
            self._cleanup()
    
    def train_adaptive(self):
        """Адаптивное обучение"""
        print("🚀 Начинаем адаптивное обучение PAFG → DQN")
        
        try:
            if self.trainer:
                self.trainer.train(save_interval=self.save_interval)
            else:
                print("❌ Адаптивный тренер не настроен")
        except KeyboardInterrupt:
            print("\n⏹️ Обучение прервано пользователем")
        finally:
            self._cleanup()
    
    def train_collaborative(self):
        """Коллаборативное обучение"""
        print("🚀 Начинаем коллаборативное обучение")
        
        try:
            if self.trainer:
                self.trainer.train(episodes=self.episodes, save_interval=self.save_interval)
            else:
                print("❌ Коллаборативный тренер не настроен")
        except KeyboardInterrupt:
            print("\n⏹️ Обучение прервано пользователем")
        finally:
            self._cleanup()
    
    def train_gui(self):
        """GUI обучение"""
        print("🚀 GUI запущен в отдельном процессе")
        
        try:
            # GUI уже запущен в setup_gui_training()
            # Просто ожидаем завершения
            print("GUI интерфейс работает в отдельном окне.")
            print("Закройте окно GUI для завершения.")
            input("Нажмите Enter для выхода...")
        except KeyboardInterrupt:
            print("\n⏹️ GUI закрыт пользователем")
        finally:
            self._cleanup()
    
    def _train_dqn_episode(self, episode: int) -> dict:
        """Обучение одного эпизода DQN"""
        self.game.reset()
        total_reward = 0.0
        moves = 0
        
        while not self.game.is_game_over() and moves < 1000:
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
            reward = self._calculate_reward(action_result, prev_revealed, action_type)
            total_reward += reward
            
            # Сохранение опыта
            done = self.game.is_game_over()
            self.agent.remember(state, action, reward, next_state, done)
            
            # Обучение агента
            self.agent.replay()
            
            moves += 1
            
            # Обновление целевой сети
            if self.agent.steps_done % self.agent.target_update == 0:
                self.agent.update_target_network()
            
            self.agent.steps_done += 1
            
            # Отображение
            if self.renderer:
                self.renderer.render_frame_training(
                    self.game, episode, 
                    self.agent.get_training_stats(),
                    highlighted_cell=(x, y)
                )
        
        # Уменьшение epsilon
        self.agent.decay_epsilon()
        
        # Статистика эпизода
        game_info = self.game.get_game_info()
        return {
            'episode': episode,
            'reward': total_reward,
            'moves': moves,
            'win': game_info['game_state'] == GameState.WON,
            'progress': game_info['progress'],
            'epsilon': self.agent.epsilon
        }
    
    def _convert_to_pafg_format(self) -> np.ndarray:
        """Конвертировать состояние игры в формат PAFG"""
        from ai.pafg_solver import CellType
        
        state_array = self.game.get_state_array()
        height, width, _ = state_array.shape
        
        pafg_board = np.zeros((height, width), dtype=int)
        for y in range(height):
            for x in range(width):
                cell_state = state_array[y, x, 0]
                cell_number = state_array[y, x, 1] * 8
                
                if cell_state == 0:  # Скрытая клетка
                    pafg_board[y, x] = CellType.HIDDEN.value
                elif cell_state == 1:  # Открытая клетка
                    pafg_board[y, x] = int(cell_number)
                elif cell_state == 2:  # Флаг
                    pafg_board[y, x] = CellType.FLAGGED.value
        
        return pafg_board
    
    def _calculate_reward(self, action_result: bool, prev_revealed: int, action_type: str) -> float:
        """Вычисление награды за действие"""
        game_info = self.game.get_game_info()
        reward = 0.0
        
        if game_info['game_state'] == GameState.LOST:
            reward = self.rewards['mine_hit']
        elif game_info['game_state'] == GameState.WON:
            reward = self.rewards['game_won']
        elif action_type == 'reveal' and action_result:
            new_revealed = game_info['cells_revealed']
            cells_opened = new_revealed - prev_revealed
            reward = self.rewards['safe_cell'] * cells_opened
        
        # Небольшой штраф за каждый ход
        reward -= 0.1
        
        return reward
    
    def _update_statistics(self, episode_stats: dict):
        """Обновление статистики"""
        self.training_stats['episode_rewards'].append(episode_stats['reward'])
        self.training_stats['episode_lengths'].append(episode_stats['moves'])
        self.training_stats['recent_wins'].append(episode_stats['win'])
        
        # Ограничиваем размер recent_wins
        if len(self.training_stats['recent_wins']) > 100:
            self.training_stats['recent_wins'].pop(0)
        
        # Вычисляем процент побед
        win_rate = sum(self.training_stats['recent_wins']) / len(self.training_stats['recent_wins'])
        self.training_stats['win_rates'].append(win_rate)
    
    def _print_progress(self, episode: int, episode_stats: dict):
        """Вывод прогресса обучения"""
        avg_reward = np.mean(self.training_stats['episode_rewards'][-100:])
        win_rate = self.training_stats['win_rates'][-1] if self.training_stats['win_rates'] else 0
        
        print(f"🎯 Эпизод {episode:5d} | Награда: {avg_reward:7.1f} | Win Rate: {win_rate:5.1%} | Epsilon: {episode_stats.get('epsilon', 0):.4f}")
    
    def _print_pafg_results(self, wins: int, total_moves: int):
        """Вывод результатов PAFG"""
        win_rate = wins / self.episodes
        avg_moves = total_moves / self.episodes
        
        print(f"\n🎉 Результаты PAFG обучения:")
        print(f"   Процент побед: {win_rate:.1%}")
        print(f"   Среднее количество ходов: {avg_moves:.1f}")
        print(f"   Всего игр: {self.episodes}")
        
        # Статистика стратегий
        if hasattr(self.solver, 'get_statistics'):
            stats = self.solver.get_statistics()
            print(f"\n📊 Статистика стратегий:")
            print(f"   Primary Reasoning: {stats.get('primary_reasoning_usage', 0):.1f}")
            print(f"   Advanced Reasoning: {stats.get('advanced_reasoning_usage', 0):.1f}")
            print(f"   Guessing: {stats.get('guessing_usage', 0):.1f}")
    
    def _save_checkpoint(self, episode: int):
        """Сохранение чекпоинта"""
        if hasattr(self, 'agent'):
            checkpoint_path = os.path.join(self.checkpoints_path, f"checkpoint_episode_{episode}.pth")
            self.agent.save_model(checkpoint_path, episode)
            print(f"💾 Чекпоинт сохранён: эпизод {episode}")
    
    def _save_final_model(self):
        """Сохранение финальной модели"""
        if hasattr(self, 'agent'):
            final_path = os.path.join(self.models_path, "final_model.pth")
            self.agent.save_model(final_path, self.episodes)
            print(f"✅ Финальная модель сохранена: {final_path}")
    
    def _save_emergency_model(self):
        """Аварийное сохранение модели"""
        if hasattr(self, 'agent'):
            emergency_path = os.path.join(self.models_path, "emergency_save.pth")
            self.agent.save_model(emergency_path, self.current_episode)
            print(f"🚨 Аварийное сохранение: {emergency_path}")
    
    def _handle_events(self):
        """Обработка событий pygame"""
        if not self.renderer:
            return
        
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_SPACE:
                    self.paused = not self.paused
                elif event.key == pygame.K_q:
                    self.running = False
                elif event.key == pygame.K_r:
                    if hasattr(self, 'game'):
                        self.game.reset()
    
    def _cleanup(self):
        """Очистка ресурсов"""
        if self.renderer:
            self.renderer.quit()
        if self.monitor:
            self.monitor.close_plots()
        print("🧹 Ресурсы очищены")
    
    def demo_pafg(self, num_games: int = 100):
        """Демонстрация PAFG решателя"""
        print(f"🎯 Демонстрация PAFG решателя ({num_games} игр)")
        
        self.setup_pafg_training()
        
        # Переопределяем количество эпизодов для демо
        original_episodes = self.episodes
        self.episodes = num_games
        
        # Запускаем обучение
        self.train_pafg()
        
        # Восстанавливаем оригинальное количество эпизодов
        self.episodes = original_episodes


def main():
    """Главная функция"""
    parser = argparse.ArgumentParser(
        description="Minesweeper AI - Единая точка входа для обучения",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Режимы обучения:
  dqn           - Классическое DQN обучение нейронной сети
  pafg          - Обучение с использованием алгоритма PAFG
  adaptive      - Адаптивное обучение с переходом от PAFG к DQN
  collaborative - Коллаборативное обучение с несколькими агентами
  gui           - Визуальное обучение с графическим интерфейсом
  demo          - Демонстрация PAFG решателя

Примеры использования:
  %(prog)s --mode dqn --episodes 5000                     # DQN обучение
  %(prog)s --mode pafg --episodes 1000                    # PAFG обучение
  %(prog)s --mode adaptive --episodes 10000               # Адаптивное обучение
  %(prog)s --mode collaborative --agents 4                # Коллаборативное обучение
  %(prog)s --mode gui                                      # GUI обучение
  %(prog)s --mode demo --games 100                        # Демонстрация PAFG
        """
    )
    
    parser.add_argument(
        '--mode', 
        choices=['dqn', 'pafg', 'adaptive', 'collaborative', 'gui', 'demo'],
        default='dqn',
        help='Режим обучения (по умолчанию: dqn)'
    )
    
    parser.add_argument(
        '--config', 
        type=str,
        default='config.yaml',
        help='Путь к конфигурационному файлу'
    )
    
    parser.add_argument(
        '--episodes', 
        type=int,
        help='Количество эпизодов обучения (переопределяет конфиг)'
    )
    
    parser.add_argument(
        '--agents', 
        type=int,
        default=4,
        help='Количество агентов для коллаборативного обучения'
    )
    
    parser.add_argument(
        '--games', 
        type=int,
        default=100,
        help='Количество игр для демонстрации'
    )
    
    parser.add_argument(
        '--resume', 
        type=str,
        help='Путь к чекпоинту для продолжения обучения'
    )
    
    parser.add_argument(
        '--save-interval', 
        type=int,
        default=1000,
        help='Интервал сохранения модели'
    )
    
    parser.add_argument(
        '--show-training', 
        action='store_true',
        help='Показать процесс обучения'
    )
    
    args = parser.parse_args()
    
    # Проверка конфигурационного файла
    if not os.path.exists(args.config):
        print(f"⚠️  Конфигурационный файл не найден: {args.config}")
        print("Будет создана базовая конфигурация")
    
    # Создание тренера
    trainer = UnifiedTrainer(args.config)
    
    # Переопределение параметров из аргументов
    if args.episodes:
        trainer.episodes = args.episodes
    if args.save_interval:
        trainer.save_interval = args.save_interval
    if args.show_training:
        trainer.show_training = True
    
    # Выбор режима обучения
    try:
        if args.mode == 'dqn':
            trainer.setup_dqn_training()
            
            # Загрузка чекпоинта
            if args.resume and hasattr(trainer, 'agent'):
                if trainer.agent.load_model(args.resume):
                    print(f"🔄 Продолжение обучения с чекпоинта: {args.resume}")
                else:
                    print(f"❌ Не удалось загрузить чекпоинт: {args.resume}")
            
            trainer.train_dqn()
        
        elif args.mode == 'pafg':
            trainer.setup_pafg_training()
            trainer.train_pafg()
        
        elif args.mode == 'adaptive':
            trainer.setup_adaptive_training()
            trainer.train_adaptive()
        
        elif args.mode == 'collaborative':
            trainer.setup_collaborative_training(args.agents)
            trainer.train_collaborative()
        
        elif args.mode == 'gui':
            trainer.setup_gui_training()
            trainer.train_gui()
        
        elif args.mode == 'demo':
            trainer.demo_pafg(args.games)
        
    except Exception as e:
        print(f"❌ Критическая ошибка: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main() 