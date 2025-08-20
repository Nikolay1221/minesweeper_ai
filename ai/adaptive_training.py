"""
Адаптивная система обучения с постепенным переходом от PAFG к DQN
Позволяет нейронной сети постепенно перенимать знания от PAFG алгоритма
"""

import os
import numpy as np
import torch
import yaml
import random
import time
from typing import Dict, List, Tuple, Optional
from collections import deque
from dataclasses import dataclass

from game.minesweeper import Minesweeper, GameState
from ai.dqn_agent import DQNAgent
from ai.pafg_solver import PAFGSolver


@dataclass
class LearningPhase:
    """Фаза обучения"""
    name: str
    pafg_weight: float      # Вес PAFG решений (0.0 - 1.0)
    dqn_weight: float       # Вес DQN решений (0.0 - 1.0)
    episodes: int           # Количество эпизодов в фазе
    epsilon_start: float    # Начальный epsilon для DQN
    epsilon_end: float      # Конечный epsilon для DQN
    description: str        # Описание фазы


class AdaptiveTrainingSystem:
    """
    Система адаптивного обучения с постепенным переходом от PAFG к DQN
    """
    
    def __init__(self, config_path: str = "config.yaml"):
        # Загрузка конфигурации
        with open(config_path, 'r', encoding='utf-8') as f:
            self.config = yaml.safe_load(f)
        
        # Параметры игры
        game_config = self.config['game']
        self.game_width = game_config['width']
        self.game_height = game_config['height']
        self.mines_count = game_config['mines']
        
        # Создать агентов
        self.dqn_agent = DQNAgent(
            board_width=self.game_width,
            board_height=self.game_height,
            learning_rate=0.001,
            epsilon_start=0.9,
            epsilon_end=0.05,
            memory_size=50000
        )
        
        self.pafg_solver = PAFGSolver(
            board_width=self.game_width,
            board_height=self.game_height,
            mines_count=self.mines_count
        )
        
        # Создать игру
        self.game = Minesweeper(self.game_width, self.game_height, self.mines_count)
        
        # Фазы обучения
        self.learning_phases = [
            LearningPhase(
                name="PAFG_DOMINANCE",
                pafg_weight=0.9,
                dqn_weight=0.1,
                episodes=2000,
                epsilon_start=0.9,
                epsilon_end=0.7,
                description="Доминирование PAFG, DQN изучает основы"
            ),
            LearningPhase(
                name="COLLABORATION",
                pafg_weight=0.7,
                dqn_weight=0.3,
                episodes=3000,
                epsilon_start=0.7,
                epsilon_end=0.5,
                description="Активное сотрудничество PAFG и DQN"
            ),
            LearningPhase(
                name="TRANSITION",
                pafg_weight=0.5,
                dqn_weight=0.5,
                episodes=2000,
                epsilon_start=0.5,
                epsilon_end=0.3,
                description="Равное участие обеих стратегий"
            ),
            LearningPhase(
                name="DQN_DOMINANCE",
                pafg_weight=0.3,
                dqn_weight=0.7,
                episodes=2000,
                epsilon_start=0.3,
                epsilon_end=0.1,
                description="Доминирование DQN, PAFG как советник"
            ),
            LearningPhase(
                name="AUTONOMOUS",
                pafg_weight=0.1,
                dqn_weight=0.9,
                episodes=3000,
                epsilon_start=0.1,
                epsilon_end=0.05,
                description="Автономная работа DQN"
            )
        ]
        
        self.current_phase = 0
        self.current_episode = 0
        self.total_episodes = sum(phase.episodes for phase in self.learning_phases)
        
        # Статистика
        self.training_stats = {
            'phase_results': [],
            'episode_wins': [],
            'episode_rewards': [],
            'strategy_usage': {'pafg': 0, 'dqn': 0, 'combined': 0},
            'learning_progress': []
        }
        
        # Метрики качества обучения
        self.quality_metrics = {
            'pafg_agreement': deque(maxlen=100),  # Согласие DQN с PAFG
            'performance_trend': deque(maxlen=500),  # Тренд производительности
            'strategy_effectiveness': {'pafg': [], 'dqn': [], 'combined': []}
        }
    
    def get_current_phase(self) -> LearningPhase:
        """Получить текущую фазу обучения"""
        return self.learning_phases[self.current_phase]
    
    def convert_minesweeper_to_pafg_board(self, game: Minesweeper) -> np.ndarray:
        """Конвертировать состояние Minesweeper в формат PAFG"""
        from ai.pafg_solver import CellType
        
        state_array = game.get_state_array()
        height, width, _ = state_array.shape
        
        # Создать board в формате PAFG
        pafg_board = np.zeros((height, width), dtype=int)
        
        for y in range(height):
            for x in range(width):
                cell_state = state_array[y, x, 0]  # Канал состояний клеток
                cell_number = state_array[y, x, 1] * 8  # Денормализовать числа
                
                if cell_state == 0:  # Скрытая клетка
                    pafg_board[y, x] = CellType.HIDDEN.value
                elif cell_state == 1:  # Открытая клетка
                    pafg_board[y, x] = int(cell_number)
                elif cell_state == 2:  # Флаг
                    pafg_board[y, x] = CellType.FLAGGED.value
        
        return pafg_board
    
    def get_pafg_action(self, game: Minesweeper) -> Tuple[Optional[int], Optional[int], Optional[str]]:
        """Получить действие от PAFG"""
        pafg_board = self.convert_minesweeper_to_pafg_board(game)
        result = self.pafg_solver.solve_step(pafg_board)
        
        if result['safe_cells']:
            cell = next(iter(result['safe_cells']))
            return cell[0], cell[1], 'reveal'
        elif result['mine_cells']:
            cell = next(iter(result['mine_cells']))
            return cell[0], cell[1], 'flag'
        elif result['guess_cell'] is not None:
            return result['guess_cell'][0], result['guess_cell'][1], 'reveal'
        
        return None, None, None
    
    def get_dqn_action(self, game: Minesweeper) -> Tuple[int, int, str]:
        """Получить действие от DQN"""
        game_state = game.get_state_array()
        action_mask = game.get_action_mask()
        
        action_index = self.dqn_agent.get_action(game_state, action_mask, training=True)
        action_x, action_y, action_type = self.dqn_agent.action_to_position(action_index)
        
        return action_x, action_y, action_type
    
    def choose_action(self, game: Minesweeper) -> Tuple[int, int, str, str]:
        """Выбрать действие согласно текущей фазе обучения"""
        current_phase = self.get_current_phase()
        
        # Получить предложения от обеих стратегий
        pafg_x, pafg_y, pafg_type = self.get_pafg_action(game)
        dqn_x, dqn_y, dqn_type = self.get_dqn_action(game)
        
        # Решить какую стратегию использовать
        if pafg_x is not None and random.random() < current_phase.pafg_weight:
            # Использовать PAFG
            action_x, action_y, action_type = pafg_x, pafg_y, pafg_type
            strategy_used = "pafg"
            
            # Проверить согласие DQN с PAFG
            if dqn_x == pafg_x and dqn_y == pafg_y:
                self.quality_metrics['pafg_agreement'].append(1.0)
            else:
                self.quality_metrics['pafg_agreement'].append(0.0)
        else:
            # Использовать DQN
            action_x, action_y, action_type = dqn_x, dqn_y, dqn_type
            strategy_used = "dqn"
        
        # Проверить валидность действия
        if not (0 <= action_x < self.game_width and 0 <= action_y < self.game_height):
            # Fallback к случайному действию
            action_mask = game.get_action_mask()
            valid_actions = np.where(action_mask)[0]
            if len(valid_actions) > 0:
                action_index = random.choice(valid_actions)
                action_x, action_y, action_type = self.dqn_agent.action_to_position(action_index)
                strategy_used = "fallback"
        
        return action_x, action_y, action_type, strategy_used
    
    def calculate_reward(self, game: Minesweeper, action_result: bool, 
                        prev_revealed: int, action_type: str) -> float:
        """Вычислить награду за действие"""
        game_info = game.get_game_info()
        reward = 0.0
        
        if game_info['game_state'] == GameState.LOST:
            reward = self.config['rewards']['mine_hit']
        elif game_info['game_state'] == GameState.WON:
            reward = self.config['rewards']['game_won']
        elif action_type == 'reveal' and action_result:
            new_revealed = game_info['cells_revealed']
            cells_opened = new_revealed - prev_revealed
            reward = self.config['rewards']['safe_cell'] * cells_opened
            
            # Бонус за прогресс
            progress = game_info['progress']
            if progress > 0.5:
                reward += progress * 2
        elif action_type == 'flag':
            reward = 0.0  # Нейтральная награда за флаги
        
        # Штраф за ход
        reward -= 0.01
        
        return reward
    
    def train_episode(self, episode: int) -> Dict:
        """Обучить один эпизод"""
        self.game.reset()
        self.pafg_solver.reset_for_new_game()
        
        total_reward = 0.0
        moves = 0
        strategy_counts = {'pafg': 0, 'dqn': 0, 'fallback': 0}
        
        while not self.game.is_game_over() and moves < 1000:
            # Получить состояние
            state = self.game.get_state_array()
            
            # Выбрать действие
            action_x, action_y, action_type, strategy_used = self.choose_action(self.game)
            strategy_counts[strategy_used] += 1
            
            # Запомнить состояние до действия
            prev_revealed = self.game.get_game_info()['cells_revealed']
            
            # Выполнить действие
            if action_type == 'reveal':
                action_result = self.game.reveal_cell(action_x, action_y)
            else:  # flag
                action_result = self.game.toggle_flag(action_x, action_y)
            
            # Получить новое состояние и вычислить награду
            next_state = self.game.get_state_array()
            reward = self.calculate_reward(self.game, action_result, prev_revealed, action_type)
            total_reward += reward
            
            # Сохранить опыт в DQN
            done = self.game.is_game_over()
            win = done and self.game.get_game_info()['game_state'] == GameState.WON
            
            # Конвертировать действие для DQN
            action_index = action_y * self.game_width + action_x
            if action_type == 'flag':
                action_index += self.game_width * self.game_height
            
            self.dqn_agent.remember(state, action_index, reward, next_state, done, episode, win)
            
            # Обучить DQN
            if len(self.dqn_agent.memory) > 100:
                self.dqn_agent.replay()
            
            moves += 1
        
        # Обновить целевую сеть
        if episode % self.dqn_agent.target_update == 0:
            self.dqn_agent.update_target_network()
        
        # Собрать статистику эпизода
        game_info = self.game.get_game_info()
        win = game_info['game_state'] == GameState.WON
        
        episode_stats = {
            'episode': episode,
            'phase': self.get_current_phase().name,
            'win': win,
            'moves': moves,
            'reward': total_reward,
            'strategy_counts': strategy_counts,
            'progress': game_info['progress']
        }
        
        return episode_stats
    
    def update_learning_progress(self, episode_stats: Dict):
        """Обновить прогресс обучения"""
        # Обновить статистику
        self.training_stats['episode_wins'].append(episode_stats['win'])
        self.training_stats['episode_rewards'].append(episode_stats['reward'])
        
        for strategy, count in episode_stats['strategy_counts'].items():
            if strategy in self.training_stats['strategy_usage']:
                self.training_stats['strategy_usage'][strategy] += count
        
        # Обновить метрики качества
        win_rate = np.mean(self.training_stats['episode_wins'][-100:])
        self.quality_metrics['performance_trend'].append(win_rate)
        
        # Оценить эффективность стратегий
        if episode_stats['win']:
            dominant_strategy = max(episode_stats['strategy_counts'], 
                                  key=episode_stats['strategy_counts'].get)
            self.quality_metrics['strategy_effectiveness'][dominant_strategy].append(1.0)
        
        # Добавить данные о прогрессе
        self.training_stats['learning_progress'].append({
            'episode': episode_stats['episode'],
            'phase': episode_stats['phase'],
            'win_rate': win_rate,
            'pafg_agreement': np.mean(self.quality_metrics['pafg_agreement']) if self.quality_metrics['pafg_agreement'] else 0.0,
            'strategy_balance': episode_stats['strategy_counts']
        })
    
    def advance_phase(self):
        """Перейти к следующей фазе обучения"""
        current_phase = self.get_current_phase()
        
        # Сохранить результаты текущей фазы
        phase_episodes = current_phase.episodes
        recent_wins = self.training_stats['episode_wins'][-phase_episodes:]
        win_rate = np.mean(recent_wins) if recent_wins else 0.0
        
        phase_result = {
            'phase_name': current_phase.name,
            'episodes': phase_episodes,
            'win_rate': win_rate,
            'avg_reward': np.mean(self.training_stats['episode_rewards'][-phase_episodes:]),
            'pafg_agreement': np.mean(self.quality_metrics['pafg_agreement']) if self.quality_metrics['pafg_agreement'] else 0.0
        }
        
        self.training_stats['phase_results'].append(phase_result)
        
        # Перейти к следующей фазе
        self.current_phase += 1
        
        # Обновить epsilon для новой фазы
        if self.current_phase < len(self.learning_phases):
            next_phase = self.learning_phases[self.current_phase]
            self.dqn_agent.epsilon = next_phase.epsilon_start
        
        print(f"\n🎯 Фаза '{current_phase.name}' завершена!")
        print(f"   Процент побед: {win_rate:.1%}")
        print(f"   Согласие с PAFG: {phase_result['pafg_agreement']:.1%}")
        
        if self.current_phase < len(self.learning_phases):
            next_phase = self.learning_phases[self.current_phase]
            print(f"🚀 Переход к фазе '{next_phase.name}'")
            print(f"   {next_phase.description}")
    
    def print_progress(self, episode: int, episode_stats: Dict):
        """Вывести прогресс обучения"""
        if episode % 100 == 0:
            current_phase = self.get_current_phase()
            phase_progress = (episode % current_phase.episodes) / current_phase.episodes
            
            # Статистика последних 100 эпизодов
            recent_wins = self.training_stats['episode_wins'][-100:]
            win_rate = np.mean(recent_wins) if recent_wins else 0.0
            
            print(f"\n📊 Эпизод {episode}/{self.total_episodes}")
            print(f"   Фаза: {current_phase.name} ({phase_progress:.1%})")
            print(f"   Процент побед: {win_rate:.1%}")
            print(f"   Текущий эпизод: {'✅' if episode_stats['win'] else '❌'} {episode_stats['moves']} ходов")
            
            # Баланс стратегий
            total_actions = sum(episode_stats['strategy_counts'].values())
            if total_actions > 0:
                pafg_pct = episode_stats['strategy_counts']['pafg'] / total_actions * 100
                dqn_pct = episode_stats['strategy_counts']['dqn'] / total_actions * 100
                print(f"   Стратегии: PAFG {pafg_pct:.1f}%, DQN {dqn_pct:.1f}%")
            
            # Согласие с PAFG
            if self.quality_metrics['pafg_agreement']:
                agreement = np.mean(self.quality_metrics['pafg_agreement'])
                print(f"   Согласие DQN с PAFG: {agreement:.1%}")
    
    def train(self, save_interval: int = 1000):
        """Основной цикл адаптивного обучения"""
        print("🧠 Начало адаптивного обучения PAFG → DQN")
        print(f"Всего эпизодов: {self.total_episodes}")
        print(f"Фаз обучения: {len(self.learning_phases)}")
        
        for phase in self.learning_phases:
            print(f"\n🎯 Фаза '{phase.name}': {phase.description}")
            print(f"   PAFG: {phase.pafg_weight:.1%}, DQN: {phase.dqn_weight:.1%}")
        
        try:
            for episode in range(self.total_episodes):
                # Обучить эпизод
                episode_stats = self.train_episode(episode)
                
                # Обновить прогресс
                self.update_learning_progress(episode_stats)
                
                # Вывести прогресс
                self.print_progress(episode, episode_stats)
                
                # Проверить переход к следующей фазе
                current_phase = self.get_current_phase()
                if (episode + 1) % current_phase.episodes == 0 and self.current_phase < len(self.learning_phases) - 1:
                    self.advance_phase()
                
                # Сохранить модель
                if (episode + 1) % save_interval == 0:
                    self.save_model(episode + 1)
                
                # Обновить epsilon
                self.dqn_agent.decay_epsilon()
                
        except KeyboardInterrupt:
            print("\n⏹️ Обучение прервано пользователем")
        
        finally:
            self.save_model(self.current_episode, final=True)
            self.print_final_statistics()
    
    def save_model(self, episode: int, final: bool = False):
        """Сохранить модель"""
        models_dir = self.config['paths']['models']
        os.makedirs(models_dir, exist_ok=True)
        
        if final:
            model_path = os.path.join(models_dir, "adaptive_trained_model_final.pth")
        else:
            model_path = os.path.join(models_dir, f"adaptive_trained_model_episode_{episode}.pth")
        
        self.dqn_agent.save_model(model_path, episode, save_memory=True)
        print(f"💾 Модель сохранена: {model_path}")
    
    def print_final_statistics(self):
        """Вывести финальную статистику"""
        print("\n" + "="*60)
        print("📊 ФИНАЛЬНАЯ СТАТИСТИКА АДАПТИВНОГО ОБУЧЕНИЯ")
        print("="*60)
        
        # Результаты по фазам
        print("\n🎯 Результаты по фазам:")
        for result in self.training_stats['phase_results']:
            print(f"   {result['phase_name']}: {result['win_rate']:.1%} побед, "
                  f"согласие {result['pafg_agreement']:.1%}")
        
        # Общие результаты
        overall_win_rate = np.mean(self.training_stats['episode_wins'])
        print(f"\n📈 Общий процент побед: {overall_win_rate:.1%}")
        
        # Использование стратегий
        total_actions = sum(self.training_stats['strategy_usage'].values())
        if total_actions > 0:
            print(f"\n🤖 Использование стратегий:")
            for strategy, count in self.training_stats['strategy_usage'].items():
                pct = count / total_actions * 100
                print(f"   {strategy}: {pct:.1f}% ({count:,} действий)")
        
        print("\n🎉 Адаптивное обучение завершено!")


if __name__ == "__main__":
    trainer = AdaptiveTrainingSystem()
    trainer.train() 