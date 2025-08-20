#!/usr/bin/env python3
"""
Основной скрипт для запуска коллаборативного обучения PAFG + DQN
Поддерживает как консольный, так и графический режимы
"""

import argparse
import sys
import os
import yaml
import numpy as np
from typing import Optional

# Добавить путь к модулям
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from ai.adaptive_training import AdaptiveTrainingSystem
from ai.collaborative_pafg_training import CollaborativePAFGTraining
from gui.training_visualizer import TrainingVisualizer


def load_config(config_path: str) -> dict:
    """Загрузить конфигурацию"""
    try:
        with open(config_path, 'r', encoding='utf-8') as f:
            return yaml.safe_load(f)
    except FileNotFoundError:
        print(f"❌ Конфигурационный файл не найден: {config_path}")
        sys.exit(1)
    except yaml.YAMLError as e:
        print(f"❌ Ошибка в конфигурационном файле: {e}")
        sys.exit(1)


def run_adaptive_training(config_path: str, episodes: int, save_interval: int):
    """Запустить адаптивное обучение в консольном режиме"""
    print("🧠 Запуск адаптивного обучения PAFG → DQN")
    print(f"Конфигурация: {config_path}")
    print(f"Эпизодов: {episodes}")
    
    try:
        trainer = AdaptiveTrainingSystem(config_path)
        trainer.total_episodes = episodes  # Переопределить количество эпизодов
        trainer.train(save_interval=save_interval)
        
    except KeyboardInterrupt:
        print("\n⏹️ Обучение прервано пользователем")
    except Exception as e:
        print(f"❌ Ошибка при обучении: {e}")
        import traceback
        traceback.print_exc()


def run_collaborative_training(config_path: str, episodes: int, num_agents: int, save_interval: int):
    """Запустить коллаборативное обучение в консольном режиме"""
    print("🤖 Запуск коллаборативного обучения PAFG")
    print(f"Конфигурация: {config_path}")
    print(f"Эпизодов: {episodes}")
    print(f"Агентов: {num_agents}")
    
    try:
        trainer = CollaborativePAFGTraining(config_path, num_agents=num_agents)
        trainer.train(episodes=episodes, save_interval=save_interval)
        
    except KeyboardInterrupt:
        print("\n⏹️ Обучение прервано пользователем")
    except Exception as e:
        print(f"❌ Ошибка при обучении: {e}")
        import traceback
        traceback.print_exc()


def run_visual_training(config_path: str):
    """Запустить обучение с визуализацией"""
    print("🎮 Запуск обучения с визуализацией")
    print(f"Конфигурация: {config_path}")
    
    try:
        # Проверить доступность pygame
        try:
            import pygame
        except ImportError:
            print("❌ pygame не установлен. Для визуализации необходимо установить pygame:")
            print("   pip install pygame")
            sys.exit(1)
        
        visualizer = TrainingVisualizer()
        visualizer.run()
        
    except KeyboardInterrupt:
        print("\n⏹️ Визуализация прервана пользователем")
    except Exception as e:
        print(f"❌ Ошибка при визуализации: {e}")
        import traceback
        traceback.print_exc()


def demo_pafg_solver(config_path: str, num_games: int):
    """Демонстрация PAFG решателя"""
    print("🎯 Демонстрация PAFG решателя")
    print(f"Конфигурация: {config_path}")
    print(f"Игр: {num_games}")
    
    try:
        from ai.pafg_solver import PAFGSolver
        from game.minesweeper import Minesweeper, GameState
        
        config = load_config(config_path)
        game_config = config['game']
        
        solver = PAFGSolver(
            board_width=game_config['width'],
            board_height=game_config['height'],
            mines_count=game_config['mines']
        )
        
        wins = 0
        total_moves = 0
        
        for game_num in range(num_games):
            game = Minesweeper(game_config['width'], game_config['height'], game_config['mines'])
            solver.reset_for_new_game()
            
            moves = 0
            while not game.is_game_over() and moves < 1000:
                # Конвертировать состояние игры в формат PAFG
                from ai.pafg_solver import CellType
                state_array = game.get_state_array()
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
                
                # Получить действие от PAFG
                result = solver.solve_step(pafg_board)
                
                if result['safe_cells']:
                    cell = next(iter(result['safe_cells']))
                    game.reveal_cell(cell[0], cell[1])
                elif result['mine_cells']:
                    cell = next(iter(result['mine_cells']))
                    game.toggle_flag(cell[0], cell[1])
                elif result['guess_cell'] is not None:
                    game.reveal_cell(result['guess_cell'][0], result['guess_cell'][1])
                else:
                    break
                
                moves += 1
            
            game_info = game.get_game_info()
            won = game_info['game_state'] == GameState.WON
            
            if won:
                wins += 1
            total_moves += moves
            
            if (game_num + 1) % 10 == 0:
                current_win_rate = wins / (game_num + 1)
                avg_moves = total_moves / (game_num + 1)
                print(f"Игра {game_num + 1}: {current_win_rate:.1%} побед, {avg_moves:.1f} ходов в среднем")
        
        final_win_rate = wins / num_games
        avg_moves = total_moves / num_games
        
        print(f"\n🎉 Результаты PAFG решателя:")
        print(f"   Процент побед: {final_win_rate:.1%}")
        print(f"   Среднее количество ходов: {avg_moves:.1f}")
        print(f"   Всего игр: {num_games}")
        
        # Статистика стратегий
        stats = solver.get_statistics()
        print(f"\n📊 Статистика стратегий:")
        print(f"   Primary Reasoning: {stats['primary_reasoning_usage']:.1f} раз в среднем")
        print(f"   Advanced Reasoning: {stats['advanced_reasoning_usage']:.1f} раз в среднем")
        print(f"   Guessing: {stats['guessing_usage']:.1f} раз в среднем")
        
    except Exception as e:
        print(f"❌ Ошибка при демонстрации: {e}")
        import traceback
        traceback.print_exc()


def main():
    """Основная функция"""
    parser = argparse.ArgumentParser(
        description="Minesweeper AI - Коллаборативное обучение PAFG + DQN",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Примеры использования:
  %(prog)s --mode adaptive --episodes 5000          # Адаптивное обучение
  %(prog)s --mode collaborative --agents 4          # Коллаборативное обучение
  %(prog)s --mode visual                            # Обучение с визуализацией
  %(prog)s --mode demo --games 100                  # Демонстрация PAFG решателя
        """
    )
    
    parser.add_argument(
        '--mode', 
        choices=['adaptive', 'collaborative', 'visual', 'demo'],
        default='adaptive',
        help='Режим работы (по умолчанию: adaptive)'
    )
    
    parser.add_argument(
        '--config', 
        type=str,
        default='config.yaml',
        help='Путь к конфигурационному файлу (по умолчанию: config.yaml)'
    )
    
    parser.add_argument(
        '--episodes', 
        type=int,
        default=10000,
        help='Количество эпизодов обучения (по умолчанию: 10000)'
    )
    
    parser.add_argument(
        '--agents', 
        type=int,
        default=4,
        help='Количество агентов для коллаборативного обучения (по умолчанию: 4)'
    )
    
    parser.add_argument(
        '--save-interval', 
        type=int,
        default=1000,
        help='Интервал сохранения модели (по умолчанию: 1000)'
    )
    
    parser.add_argument(
        '--games', 
        type=int,
        default=100,
        help='Количество игр для демонстрации (по умолчанию: 100)'
    )
    
    args = parser.parse_args()
    
    # Проверить существование конфигурационного файла
    if not os.path.exists(args.config):
        print(f"❌ Конфигурационный файл не найден: {args.config}")
        sys.exit(1)
    
    # Вывести заголовок
    print("=" * 60)
    print("🎮 MINESWEEPER AI - КОЛЛАБОРАТИВНОЕ ОБУЧЕНИЕ PAFG + DQN")
    print("=" * 60)
    print(f"Режим: {args.mode}")
    print(f"Конфигурация: {args.config}")
    
    # Запустить выбранный режим
    try:
        if args.mode == 'adaptive':
            run_adaptive_training(args.config, args.episodes, args.save_interval)
        
        elif args.mode == 'collaborative':
            run_collaborative_training(args.config, args.episodes, args.agents, args.save_interval)
        
        elif args.mode == 'visual':
            run_visual_training(args.config)
        
        elif args.mode == 'demo':
            demo_pafg_solver(args.config, args.games)
        
    except Exception as e:
        print(f"❌ Критическая ошибка: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main() 