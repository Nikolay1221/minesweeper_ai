"""
Улучшенная система коллаборативного обучения PAFG + DQN (исправленная версия)
Комбинирует нейронные сети с классическими алгоритмами решения Minesweeper
"""

import os
import numpy as np
import torch
import yaml
import random
import time
import pickle
from typing import Dict, List, Tuple, Optional, Set
from collections import defaultdict, deque
from dataclasses import dataclass
from enum import Enum

from game.minesweeper import Minesweeper, GameState
from ai.dqn_agent import DQNAgent
from ai.pafg_solver import PAFGSolver, CellType


class AgentStrategy(Enum):
    """Стратегии принятия решений агентом"""
    DQN_ONLY = "dqn_only"           # Только нейронная сеть
    PAFG_ONLY = "pafg_only"         # Только PAFG алгоритм
    HYBRID_DQN_FIRST = "hybrid_dqn_first"  # Сначала DQN, потом PAFG
    HYBRID_PAFG_FIRST = "hybrid_pafg_first"  # Сначала PAFG, потом DQN
    ADAPTIVE = "adaptive"           # Адаптивное переключение


@dataclass
class StrategyPerformance:
    """Статистика производительности стратегии"""
    strategy: AgentStrategy
    wins: int = 0
    games: int = 0
    avg_moves: float = 0.0
    avg_reward: float = 0.0
    pafg_usage: Optional[Dict[str, int]] = None
    
    def __post_init__(self):
        if self.pafg_usage is None:
            self.pafg_usage = {
                'primary_reasoning': 0,
                'advanced_reasoning': 0,
                'guessing': 0,
                'first_action': 0
            }
    
    @property
    def win_rate(self) -> float:
        return self.wins / max(1, self.games)


@dataclass
class GameExperience:
    """Опыт игры для обмена между агентами"""
    board_state: np.ndarray
    action_taken: Tuple[int, int, str]  # (x, y, action_type)
    strategy_used: str
    outcome: str  # 'safe', 'mine', 'win', 'lose'
    moves_count: int
    success_score: float  # Оценка успешности хода


class SharedKnowledgeBase:
    """База знаний для обмена между агентами (исправленная версия)"""
    
    def __init__(self, max_experiences: int = 10000):
        self.max_experiences = max_experiences
        self.successful_patterns: deque = deque(maxlen=max_experiences)
        self.failed_patterns: deque = deque(maxlen=max_experiences // 2)
        self.strategy_effectiveness: Dict[str, StrategyPerformance] = {}
        
        # Статистика по типам ситуаций (исправлено)
        self.situation_stats: Dict[str, Dict] = {}
    
    def _create_situation_stat(self) -> Dict:
        """Создать статистику для новой ситуации"""
        return {
            'total_attempts': 0,
            'successful_attempts': 0,
            'best_strategy': None,
            'strategy_success': {}
        }
    
    def add_experience(self, experience: GameExperience):
        """Добавить опыт в базу знаний"""
        if experience.success_score > 0.7:  # Успешный опыт
            self.successful_patterns.append(experience)
        elif experience.success_score < 0.3:  # Неудачный опыт
            self.failed_patterns.append(experience)
        
        # Обновить статистику стратегий
        situation_key = self._get_situation_key(experience.board_state)
        
        # Создать статистику если её нет
        if situation_key not in self.situation_stats:
            self.situation_stats[situation_key] = self._create_situation_stat()
        
        stats = self.situation_stats[situation_key]
        stats['total_attempts'] += 1
        
        if experience.outcome in ['safe', 'win']:
            stats['successful_attempts'] += 1
            if experience.strategy_used not in stats['strategy_success']:
                stats['strategy_success'][experience.strategy_used] = 0
            stats['strategy_success'][experience.strategy_used] += 1
            
            # Обновить лучшую стратегию для данной ситуации
            if stats['strategy_success']:
                best_strategy = max(stats['strategy_success'].items(), 
                                  key=lambda x: x[1])
                stats['best_strategy'] = best_strategy[0]
    
    def _get_situation_key(self, board_state: np.ndarray) -> str:
        """Получить ключ ситуации для классификации"""
        # Простая классификация по количеству открытых клеток и frontier
        total_cells = board_state.size
        hidden_cells = np.sum(board_state == CellType.HIDDEN.value)
        revealed_cells = total_cells - hidden_cells
        
        # Подсчет frontier клеток
        frontier_count = 0
        height, width = board_state.shape
        for y in range(height):
            for x in range(width):
                if board_state[y, x] == CellType.HIDDEN.value:
                    # Проверить есть ли соседи с числами
                    has_number_neighbor = False
                    for dx in [-1, 0, 1]:
                        for dy in [-1, 0, 1]:
                            if dx == 0 and dy == 0:
                                continue
                            nx, ny = x + dx, y + dy
                            if (0 <= nx < width and 0 <= ny < height and 
                                1 <= board_state[ny, nx] <= 8):
                                has_number_neighbor = True
                                break
                        if has_number_neighbor:
                            break
                    if has_number_neighbor:
                        frontier_count += 1
        
        # Классифицировать ситуацию
        if revealed_cells < total_cells * 0.1:
            return "early_game"
        elif revealed_cells < total_cells * 0.5:
            return f"mid_game_frontier_{min(frontier_count // 5, 5)}"
        else:
            return f"late_game_frontier_{min(frontier_count // 3, 5)}"
    
    def get_best_strategy(self, board_state: np.ndarray) -> Optional[str]:
        """Получить лучшую стратегию для данной ситуации"""
        situation_key = self._get_situation_key(board_state)
        stats = self.situation_stats.get(situation_key)
        
        if stats and stats['best_strategy'] and stats['total_attempts'] > 5:
            return stats['best_strategy']
        return None
    
    def get_similar_successful_patterns(self, board_state: np.ndarray, 
                                      limit: int = 10) -> List[GameExperience]:
        """Получить похожие успешные паттерны"""
        situation_key = self._get_situation_key(board_state)
        similar_patterns = []
        
        for experience in self.successful_patterns:
            exp_situation_key = self._get_situation_key(experience.board_state)
            if exp_situation_key == situation_key:
                similar_patterns.append(experience)
        
        # Отсортировать по успешности и вернуть топ-N
        similar_patterns.sort(key=lambda x: x.success_score, reverse=True)
        return similar_patterns[:limit]


class HybridPAFGAgent:
    """Гибридный агент, объединяющий DQN и PAFG стратегии (исправленная версия)"""
    
    def __init__(self, agent_id: int, board_width: int = 16, board_height: int = 16,
                 mines_count: int = 40, strategy: AgentStrategy = AgentStrategy.ADAPTIVE,
                 shared_knowledge: Optional[SharedKnowledgeBase] = None):
        self.agent_id = agent_id
        self.board_width = board_width
        self.board_height = board_height
        self.mines_count = mines_count
        self.strategy = strategy
        self.shared_knowledge = shared_knowledge
        
        # Инициализация компонентов
        self.dqn_agent = DQNAgent(
            board_width=board_width,
            board_height=board_height,
            learning_rate=0.001,
            epsilon_start=0.8,  # Немного меньше для гибридных агентов
            epsilon_end=0.01,
            memory_size=10000
        )
        
        self.pafg_solver = PAFGSolver(
            board_width=board_width,
            board_height=board_height,
            mines_count=mines_count
        )
        
        # Статистика производительности (исправлено)
        self.performance_stats = {}
        for strategy in AgentStrategy:
            self.performance_stats[strategy.value] = StrategyPerformance(strategy)
        
        # Адаптивные параметры
        self.strategy_confidence = defaultdict(float)
        self.recent_results = deque(maxlen=100)  # Последние результаты для адаптации
        
        # Параметры для адаптивного переключения
        self.adaptation_threshold = 0.1  # Порог для смены стратегии
        self.exploration_rate = 0.2      # Вероятность попробовать другую стратегию
    
    def convert_minesweeper_to_pafg_board(self, game: Minesweeper) -> np.ndarray:
        """Конвертировать состояние Minesweeper в формат PAFG"""
        state_array = game.get_state_array()
        height, width, _ = state_array.shape
        
        # Создать board в формате PAFG (CellType values)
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
    
    def choose_strategy(self, game_state: np.ndarray) -> AgentStrategy:
        """Выбрать стратегию для текущего хода"""
        if self.strategy == AgentStrategy.ADAPTIVE:
            # Получить рекомендацию от базы знаний
            if self.shared_knowledge:
                best_strategy = self.shared_knowledge.get_best_strategy(game_state)
                if best_strategy:
                    # Конвертировать строку в AgentStrategy
                    for strategy in AgentStrategy:
                        if strategy.value == best_strategy:
                            return strategy
            
            # Адаптивный выбор на основе недавних результатов
            if len(self.recent_results) > 10:
                recent_success_rate = sum(self.recent_results) / len(self.recent_results)
                
                # Если текущая стратегия работает плохо, попробовать другую
                if recent_success_rate < 0.3:
                    # Выбрать стратегию с лучшей историей
                    best_perf = max(self.performance_stats.values(), 
                                  key=lambda x: x.win_rate if x.games > 5 else 0)
                    return best_perf.strategy
            
            # Случайное исследование
            if random.random() < self.exploration_rate:
                strategies = [s for s in AgentStrategy if s != AgentStrategy.ADAPTIVE]
                return random.choice(strategies)
            
            # По умолчанию гибридная стратегия
            return AgentStrategy.HYBRID_PAFG_FIRST
        
        return self.strategy
    
    def get_action(self, game: Minesweeper, training: bool = True) -> Tuple[int, int, str, str]:
        """Получить действие от агента"""
        # Конвертировать состояние игры
        game_state = game.get_state_array()
        pafg_board = self.convert_minesweeper_to_pafg_board(game)
        action_mask = game.get_action_mask()
        
        # Выбрать стратегию
        chosen_strategy = self.choose_strategy(pafg_board)
        
        action_x, action_y, action_type = None, None, None
        strategy_used = chosen_strategy.value
        
        try:
            if chosen_strategy == AgentStrategy.DQN_ONLY:
                action_index = self.dqn_agent.get_action(game_state, action_mask, training)
                action_x, action_y, action_type = self.dqn_agent.action_to_position(action_index)
            
            elif chosen_strategy == AgentStrategy.PAFG_ONLY:
                result = self.pafg_solver.solve_step(pafg_board)
                if result['safe_cells']:
                    cell = next(iter(result['safe_cells']))
                    action_x, action_y, action_type = cell[0], cell[1], 'reveal'
                elif result['mine_cells']:
                    cell = next(iter(result['mine_cells']))
                    action_x, action_y, action_type = cell[0], cell[1], 'flag'
                elif result['guess_cell'] is not None:
                    action_x, action_y, action_type = result['guess_cell'][0], result['guess_cell'][1], 'reveal'
                strategy_used = f"pafg_{result['strategy_used']}"
            
            elif chosen_strategy in [AgentStrategy.HYBRID_DQN_FIRST, AgentStrategy.HYBRID_PAFG_FIRST]:
                # Попробовать первую стратегию
                first_is_pafg = chosen_strategy == AgentStrategy.HYBRID_PAFG_FIRST
                
                if first_is_pafg:
                    # Сначала PAFG
                    result = self.pafg_solver.solve_step(pafg_board)
                    if result['safe_cells'] or result['mine_cells'] or result['guess_cell']:
                        if result['safe_cells']:
                            cell = next(iter(result['safe_cells']))
                            action_x, action_y, action_type = cell[0], cell[1], 'reveal'
                        elif result['mine_cells']:
                            cell = next(iter(result['mine_cells']))
                            action_x, action_y, action_type = cell[0], cell[1], 'flag'
                        elif result['guess_cell'] is not None:
                            action_x, action_y, action_type = result['guess_cell'][0], result['guess_cell'][1], 'reveal'
                        strategy_used = f"pafg_{result['strategy_used']}"
                    else:
                        # Fallback to DQN
                        action_index = self.dqn_agent.get_action(game_state, action_mask, training)
                        action_x, action_y, action_type = self.dqn_agent.action_to_position(action_index)
                        strategy_used = "dqn_fallback"
                else:
                    # Сначала DQN, но с высоким epsilon для исследования
                    if training and random.random() < 0.3:  # 30% времени пробуем PAFG
                        result = self.pafg_solver.solve_step(pafg_board)
                        if result['safe_cells'] or result['mine_cells']:
                            if result['safe_cells']:
                                cell = next(iter(result['safe_cells']))
                                action_x, action_y, action_type = cell[0], cell[1], 'reveal'
                            else:
                                cell = next(iter(result['mine_cells']))
                                action_x, action_y, action_type = cell[0], cell[1], 'flag'
                            strategy_used = f"pafg_{result['strategy_used']}"
                    
                    if action_x is None:  # Если PAFG не дал результата
                        action_index = self.dqn_agent.get_action(game_state, action_mask, training)
                        action_x, action_y, action_type = self.dqn_agent.action_to_position(action_index)
                        strategy_used = "dqn_primary"
            
            # Проверить валидность действия
            if action_x is None or not (0 <= action_x < self.board_width and 0 <= action_y < self.board_height):
                # Fallback: случайное валидное действие
                valid_actions = np.where(action_mask)[0]
                if len(valid_actions) > 0:
                    action_index = random.choice(valid_actions)
                    action_x, action_y, action_type = self.dqn_agent.action_to_position(action_index)
                    strategy_used = "random_fallback"
                else:
                    action_x, action_y, action_type = 0, 0, 'reveal'
                    strategy_used = "emergency_fallback"
        
        except Exception as e:
            print(f"Ошибка в выборе действия агента {self.agent_id}: {e}")
            # Emergency fallback
            action_x, action_y, action_type = 0, 0, 'reveal'
            strategy_used = "error_fallback"
        
        return action_x, action_y, action_type, strategy_used
    
    def remember_experience(self, state, action, reward, next_state, done, 
                          episode: int = 0, win: bool = False, 
                          strategy_used: str = "unknown", moves_count: int = 0):
        """Сохранить опыт для обучения"""
        # Сохранить в DQN
        self.dqn_agent.remember(state, action, reward, next_state, done, episode, win)
        
        # Создать опыт для базы знаний
        if self.shared_knowledge:
            # Оценить успешность хода
            success_score = 0.5  # Нейтральная оценка по умолчанию
            outcome = "unknown"
            
            if win:
                success_score = 1.0
                outcome = "win"
            elif done and not win:
                success_score = 0.0
                outcome = "lose"
            elif reward > 0:
                success_score = 0.7
                outcome = "safe"
            elif reward < 0:
                success_score = 0.3
                outcome = "mine"
            
            # Конвертировать действие
            action_pos = self.dqn_agent.action_to_position(action) if isinstance(action, int) else action
            
            experience = GameExperience(
                board_state=state[:, :, 0] if len(state.shape) == 3 else state,  # Использовать только канал состояний
                action_taken=action_pos,
                strategy_used=strategy_used,
                outcome=outcome,
                moves_count=moves_count,
                success_score=success_score
            )
            
            self.shared_knowledge.add_experience(experience)
        
        # Обновить статистику производительности (исправлено)
        strategy_map = {
            'pafg': AgentStrategy.PAFG_ONLY,
            'dqn': AgentStrategy.DQN_ONLY,
            'hybrid': AgentStrategy.ADAPTIVE,
            'random': AgentStrategy.ADAPTIVE,
            'error': AgentStrategy.ADAPTIVE
        }
        strategy_key = strategy_used.split('_')[0] if '_' in strategy_used else strategy_used
        current_strategy = strategy_map.get(strategy_key, AgentStrategy.ADAPTIVE)
        
        strategy_key = current_strategy.value
        if strategy_key in self.performance_stats:
            perf = self.performance_stats[strategy_key]
            perf.games += 1
            if win:
                perf.wins += 1
            perf.avg_moves = (perf.avg_moves * (perf.games - 1) + moves_count) / perf.games
            perf.avg_reward = (perf.avg_reward * (perf.games - 1) + reward) / perf.games
        
        # Обновить недавние результаты для адаптации
        self.recent_results.append(1.0 if win else 0.0)
    
    def train(self):
        """Обучить DQN компонент"""
        self.dqn_agent.replay()
    
    def update_target_network(self):
        """Обновить целевую сеть DQN"""
        self.dqn_agent.update_target_network()
    
    def get_performance_stats(self) -> Dict:
        """Получить статистику производительности"""
        stats = {}
        for strategy, perf in self.performance_stats.items():
            stats[strategy] = {
                'win_rate': perf.win_rate,
                'games': perf.games,
                'avg_moves': perf.avg_moves,
                'avg_reward': perf.avg_reward
            }
        
        # Добавить статистику PAFG
        stats['pafg_stats'] = self.pafg_solver.get_statistics()
        
        return stats


class CollaborativePAFGTraining:
    """Система коллаборативного обучения с PAFG стратегиями (исправленная версия)"""
    
    def __init__(self, config_path: str = "config.yaml", num_agents: int = 4):
        # Загрузка конфигурации
        with open(config_path, 'r', encoding='utf-8') as f:
            self.config = yaml.safe_load(f)
        
        self.num_agents = num_agents
        
        # Параметры игры
        game_config = self.config['game']
        self.game_width = game_config['width']
        self.game_height = game_config['height']
        self.mines_count = game_config['mines']
        
        # Создать общую базу знаний
        self.shared_knowledge = SharedKnowledgeBase(max_experiences=50000)
        
        # Создать агентов с разными стратегиями
        strategies = [
            AgentStrategy.HYBRID_PAFG_FIRST,
            AgentStrategy.HYBRID_DQN_FIRST,
            AgentStrategy.ADAPTIVE,
            AgentStrategy.PAFG_ONLY
        ]
        
        self.agents = []
        for i in range(num_agents):
            strategy = strategies[i % len(strategies)]
            agent = HybridPAFGAgent(
                agent_id=i,
                board_width=self.game_width,
                board_height=self.game_height,
                mines_count=self.mines_count,
                strategy=strategy,
                shared_knowledge=self.shared_knowledge
            )
            self.agents.append(agent)
        
        # Создать игры для каждого агента
        self.games = [
            Minesweeper(self.game_width, self.game_height, self.mines_count) 
            for _ in range(num_agents)
        ]
        
        # Статистика
        self.training_stats = {
            'episodes_completed': 0,
            'total_wins': 0,
            'agent_performance': defaultdict(list),
            'strategy_usage': defaultdict(int),
            'knowledge_base_size': 0
        }
    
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
        
        # Штраф за ход (уменьшенный)
        reward -= 0.02
        
        return reward
    
    def train_episode(self, episode: int) -> Dict:
        """Обучение одного эпизода для всех агентов"""
        episode_stats = {
            'wins': 0,
            'total_moves': 0,
            'total_reward': 0,
            'strategy_usage': defaultdict(int),
            'agent_results': []
        }
        
        # Параллельное обучение всех агентов
        for agent_idx, (agent, game) in enumerate(zip(self.agents, self.games)):
            game.reset()
            agent.pafg_solver.reset_for_new_game()
            
            total_reward = 0.0
            moves = 0
            strategy_counts = defaultdict(int)
            
            while not game.is_game_over() and moves < 1000:
                # Получить состояние
                state = game.get_state_array()
                
                # Выбрать действие
                action_x, action_y, action_type, strategy_used = agent.get_action(game, training=True)
                strategy_counts[strategy_used] += 1
                
                # Запомнить состояние до действия
                prev_revealed = game.get_game_info()['cells_revealed']
                
                # Выполнить действие
                if action_type == 'reveal':
                    action_result = game.reveal_cell(action_x, action_y)
                else:  # flag
                    action_result = game.toggle_flag(action_x, action_y)
                
                # Получить новое состояние и вычислить награду
                next_state = game.get_state_array()
                reward = self.calculate_reward(game, action_result, prev_revealed, action_type)
                total_reward += reward
                
                # Сохранить опыт
                done = game.is_game_over()
                win = done and game.get_game_info()['game_state'] == GameState.WON
                
                # Конвертировать действие для DQN
                action_index = action_y * self.game_width + action_x
                if action_type == 'flag':
                    action_index += self.game_width * self.game_height
                
                agent.remember_experience(
                    state, action_index, reward, next_state, done,
                    episode, win, strategy_used, moves
                )
                
                # Обучить агента
                agent.train()
                
                moves += 1
            
            # Обновить целевую сеть
            if episode % agent.dqn_agent.target_update == 0:
                agent.update_target_network()
            
            # Сохранить результаты агента
            game_info = game.get_game_info()
            win = game_info['game_state'] == GameState.WON
            
            agent_result = {
                'agent_id': agent_idx,
                'strategy': agent.strategy.value,
                'win': win,
                'moves': moves,
                'reward': total_reward,
                'strategy_counts': dict(strategy_counts)
            }
            
            episode_stats['agent_results'].append(agent_result)
            episode_stats['total_moves'] += moves
            episode_stats['total_reward'] += total_reward
            
            if win:
                episode_stats['wins'] += 1
            
            for strategy, count in strategy_counts.items():
                episode_stats['strategy_usage'][strategy] += count
        
        return episode_stats
    
    def print_progress(self, episode: int, episode_stats: Dict):
        """Вывести прогресс обучения"""
        if episode % 100 == 0:
            win_rate = episode_stats['wins'] / self.num_agents
            avg_moves = episode_stats['total_moves'] / self.num_agents
            avg_reward = episode_stats['total_reward'] / self.num_agents
            
            print(f"\nЭпизод {episode}")
            print(f"Общий процент побед: {win_rate:.1%}")
            print(f"Среднее количество ходов: {avg_moves:.1f}")
            print(f"Средняя награда: {avg_reward:.2f}")
            
            # Статистика использования стратегий
            total_actions = sum(episode_stats['strategy_usage'].values())
            if total_actions > 0:
                print("\n📊 Использование стратегий:")
                for strategy, count in episode_stats['strategy_usage'].items():
                    percentage = count / total_actions * 100
                    print(f"   {strategy}: {percentage:.1f}%")
            
            # Статистика базы знаний
            print(f"\n🧠 База знаний: {len(self.shared_knowledge.successful_patterns)} успешных паттернов")
            
            # Производительность агентов
            print("\n🤖 Производительность агентов:")
            for result in episode_stats['agent_results']:
                agent_id = result['agent_id']
                win_symbol = "✅" if result['win'] else "❌"
                print(f"   Агент {agent_id} ({result['strategy']}): {win_symbol} "
                      f"{result['moves']} ходов, {result['reward']:.1f} награда")
    
    def train(self, episodes: int = 10000, save_interval: int = 1000):
        """Основной цикл коллаборативного обучения"""
        print(f"🚀 Начало коллаборативного обучения PAFG + DQN")
        print(f"Агентов: {self.num_agents}, Эпизодов: {episodes}")
        print(f"Стратегии агентов: {[agent.strategy.value for agent in self.agents]}")
        
        try:
            for episode in range(episodes):
                # Обучение эпизода
                episode_stats = self.train_episode(episode)
                
                # Обновление статистики
                self.training_stats['episodes_completed'] = episode + 1
                self.training_stats['total_wins'] += episode_stats['wins']
                
                for result in episode_stats['agent_results']:
                    agent_id = result['agent_id']
                    self.training_stats['agent_performance'][agent_id].append(result)
                
                for strategy, count in episode_stats['strategy_usage'].items():
                    self.training_stats['strategy_usage'][strategy] += count
                
                self.training_stats['knowledge_base_size'] = len(self.shared_knowledge.successful_patterns)
                
                # Вывод прогресса
                self.print_progress(episode, episode_stats)
                
                # Сохранение моделей
                if (episode + 1) % save_interval == 0:
                    self.save_models(episode + 1)
                
                # Обновление epsilon для исследования
                for agent in self.agents:
                    agent.dqn_agent.decay_epsilon()
        
        except KeyboardInterrupt:
            print("\n⏹️ Обучение прервано пользователем")
        
        finally:
            # Финальное сохранение
            self.save_models(self.training_stats['episodes_completed'], final=True)
            self.print_final_statistics()
    
    def save_models(self, episode: int, final: bool = False):
        """Сохранить модели всех агентов"""
        models_dir = self.config['paths']['models']
        os.makedirs(models_dir, exist_ok=True)
        
        for i, agent in enumerate(self.agents):
            if final:
                model_path = os.path.join(models_dir, f"collaborative_pafg_agent_{i}_final.pth")
            else:
                model_path = os.path.join(models_dir, f"collaborative_pafg_agent_{i}_episode_{episode}.pth")
            
            agent.dqn_agent.save_model(model_path, episode, save_memory=True)
        
        # Сохранить базу знаний (исправлено - используем простую сериализацию)
        knowledge_path = os.path.join(models_dir, f"shared_knowledge_episode_{episode}.pkl")
        try:
            # Создаем упрощенную версию для сериализации
            knowledge_data = {
                'successful_patterns': list(self.shared_knowledge.successful_patterns),
                'failed_patterns': list(self.shared_knowledge.failed_patterns),
                'situation_stats': dict(self.shared_knowledge.situation_stats)
            }
            with open(knowledge_path, 'wb') as f:
                pickle.dump(knowledge_data, f)
        except Exception as e:
            print(f"Предупреждение: не удалось сохранить базу знаний: {e}")
        
        print(f"💾 Модели сохранены для эпизода {episode}")
    
    def print_final_statistics(self):
        """Вывести финальную статистику"""
        print("\n" + "="*60)
        print("📊 ФИНАЛЬНАЯ СТАТИСТИКА КОЛЛАБОРАТИВНОГО ОБУЧЕНИЯ")
        print("="*60)
        
        total_episodes = self.training_stats['episodes_completed']
        total_games = total_episodes * self.num_agents
        overall_win_rate = self.training_stats['total_wins'] / total_games
        
        print(f"\n🎯 Общие результаты:")
        print(f"   Эпизодов завершено: {total_episodes}")
        print(f"   Общий процент побед: {overall_win_rate:.1%}")
        print(f"   Размер базы знаний: {self.training_stats['knowledge_base_size']}")
        
        # Статистика по агентам
        print(f"\n🤖 Статистика агентов:")
        for i, agent in enumerate(self.agents):
            agent_games = len(self.training_stats['agent_performance'][i])
            if agent_games > 0:
                wins = sum(1 for result in self.training_stats['agent_performance'][i] if result['win'])
                win_rate = wins / agent_games
                avg_moves = np.mean([result['moves'] for result in self.training_stats['agent_performance'][i]])
                
                print(f"   Агент {i} ({agent.strategy.value}):")
                print(f"     Процент побед: {win_rate:.1%}")
                print(f"     Среднее ходов: {avg_moves:.1f}")
                print(f"     Игр сыграно: {agent_games}")
        
        # Использование стратегий
        total_actions = sum(self.training_stats['strategy_usage'].values())
        if total_actions > 0:
            print(f"\n📈 Использование стратегий:")
            for strategy, count in sorted(self.training_stats['strategy_usage'].items(), 
                                        key=lambda x: x[1], reverse=True):
                percentage = count / total_actions * 100
                print(f"   {strategy}: {percentage:.1f}% ({count:,} действий)")
        
        print("\n🎉 Коллаборативное обучение завершено!")


if __name__ == "__main__":
    trainer = CollaborativePAFGTraining(num_agents=4)
    trainer.train(episodes=5000) 