#!/usr/bin/env python3
"""
Демонстрация работы алгоритма PAFG
"""

import numpy as np
import os
import sys

# Добавить путь к модулям
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from ai.pafg_solver import PAFGSolver, CellType
from ai.enhanced_dqn_agent import EnhancedDQNAgent
from ai.collaborative_pafg_training import HybridPAFGAgent, AgentStrategy
from game.minesweeper import Minesweeper


def print_board(board: np.ndarray, title: str = "Доска"):
    """Красивый вывод доски Minesweeper"""
    height, width = board.shape
    
    print(f"\n{title}:")
    print("   " + " ".join(f"{i:2d}" for i in range(width)))
    print("   " + "---" * width)
    
    for y in range(height):
        row_str = f"{y:2d}|"
        for x in range(width):
            cell = board[y, x]
            if cell == CellType.HIDDEN.value:
                row_str += " ? "
            elif cell == CellType.FLAGGED.value:
                row_str += " F "
            elif cell == CellType.EXPLODED_MINE.value:
                row_str += " X "
            elif cell == 0:
                row_str += " . "
            else:
                row_str += f" {cell} "
        print(row_str)


def demo_pafg_solver():
    """Демонстрация работы PAFG solver"""
    print("🧠 Демонстрация алгоритма PAFG")
    print("=" * 50)
    
    # Создать PAFG solver
    solver = PAFGSolver(board_width=9, board_height=9, mines_count=10)
    
    # Создать тестовую доску
    test_board = np.full((9, 9), CellType.HIDDEN.value, dtype=int)
    
    # Добавить некоторые открытые клетки для демонстрации
    test_board[1, 1] = 1  # Клетка с числом 1
    test_board[1, 2] = 2  # Клетка с числом 2
    test_board[2, 1] = 1  # Клетка с числом 1
    test_board[3, 3] = 3  # Клетка с числом 3
    
    # Добавить некоторые флаги
    test_board[0, 1] = CellType.FLAGGED.value
    test_board[2, 3] = CellType.FLAGGED.value
    
    print_board(test_board, "Тестовая доска")
    
    # Применить PAFG стратегии
    print("\n📊 Применение PAFG стратегий:")
    
    # 1. Primary Reasoning Strategy
    print("\n1️⃣ Primary Reasoning Strategy:")
    safe_cells, mine_cells = solver.primary_reasoning_strategy(test_board)
    print(f"   Безопасные клетки: {safe_cells}")
    print(f"   Клетки с минами: {mine_cells}")
    
    # 2. Advanced Reasoning Strategy
    print("\n2️⃣ Advanced Reasoning Strategy:")
    safe_cells_adv, mine_cells_adv = solver.advanced_reasoning_strategy(test_board)
    print(f"   Безопасные клетки: {safe_cells_adv}")
    print(f"   Клетки с минами: {mine_cells_adv}")
    
    # 3. First Action Strategy
    print("\n3️⃣ First Action Strategy:")
    first_action = solver.first_action_strategy(use_safe_neighborhood=True)
    print(f"   Рекомендованный первый ход: {first_action}")
    
    # 4. Guessing Strategy
    print("\n4️⃣ Guessing Strategy:")
    guess_cell = solver.guessing_strategy(test_board)
    print(f"   Рекомендованная клетка для угадывания: {guess_cell}")
    
    # 5. Полный шаг PAFG
    print("\n🔄 Полный шаг PAFG:")
    result = solver.solve_step(test_board)
    print(f"   Стратегия: {result['strategy_used']}")
    print(f"   Безопасные клетки: {result['safe_cells']}")
    print(f"   Клетки с минами: {result['mine_cells']}")
    print(f"   Угадывание: {result['guess_cell']}")
    
    # Статистика
    print("\n📈 Статистика использования:")
    stats = solver.get_statistics()
    for key, value in stats.items():
        print(f"   {key}: {value:.2f}")


def demo_enhanced_dqn():
    """Демонстрация Enhanced DQN Agent"""
    print("\n🤖 Демонстрация Enhanced DQN Agent")
    print("=" * 50)
    
    # Создать Enhanced DQN Agent
    agent = EnhancedDQNAgent(
        board_width=9,
        board_height=9,
        mines_count=10,
        use_pafg_teacher=True,
        teacher_confidence_threshold=0.8
    )
    
    # Создать тестовое состояние игры
    test_state = np.random.rand(9, 9, 3)
    test_state[:, :, 0] = 0  # Все клетки скрыты
    
    # Добавить некоторые открытые клетки
    test_state[1, 1, 0] = 1  # Открытая клетка
    test_state[1, 1, 1] = 1/8  # Число 1 (нормализованное)
    test_state[2, 2, 0] = 1  # Открытая клетка
    test_state[2, 2, 1] = 2/8  # Число 2 (нормализованное)
    
    # Создать маску действий
    action_mask = np.ones(9*9*2, dtype=bool)
    
    print("🎯 Получение действия от Enhanced DQN Agent...")
    action = agent.get_action(test_state, action_mask, training=True)
    x, y, action_type = agent.action_to_position(action)
    
    print(f"   Выбранное действие: {action_type} на клетке ({x}, {y})")
    
    # Статистика обучения
    print("\n📊 Статистика обучения:")
    learning_stats = agent.get_learning_statistics()
    for key, value in learning_stats.items():
        print(f"   {key}: {value}")


def demo_collaborative_training():
    """Демонстрация коллаборативного обучения"""
    print("\n🤝 Демонстрация коллаборативного обучения")
    print("=" * 50)
    
    # Создать гибридных агентов с разными стратегиями
    agents = [
        HybridPAFGAgent(0, strategy=AgentStrategy.PAFG_ONLY),
        HybridPAFGAgent(1, strategy=AgentStrategy.DQN_ONLY),
        HybridPAFGAgent(2, strategy=AgentStrategy.HYBRID_PAFG_FIRST),
        HybridPAFGAgent(3, strategy=AgentStrategy.ADAPTIVE)
    ]
    
    # Создать игру
    game = Minesweeper(width=9, height=9, mines=10)
    
    print("🎮 Демонстрация различных стратегий:")
    
    for i, agent in enumerate(agents):
        print(f"\n🤖 Агент {i} ({agent.strategy.value}):")
        
        # Получить действие
        try:
            action_x, action_y, action_type, strategy_used = agent.get_action(game, training=False)
            print(f"   Действие: {action_type} на клетке ({action_x}, {action_y})")
            print(f"   Использованная стратегия: {strategy_used}")
        except Exception as e:
            print(f"   Ошибка при получении действия: {e}")
        
        # Статистика производительности
        perf_stats = agent.get_performance_stats()
        print(f"   Статистика: {perf_stats}")


def demo_full_game():
    """Демонстрация полной игры с PAFG"""
    print("\n🎮 Демонстрация полной игры")
    print("=" * 50)
    
    # Создать игру
    game = Minesweeper(width=9, height=9, mines=10)
    
    # Создать PAFG solver
    solver = PAFGSolver(board_width=9, board_height=9, mines_count=10)
    
    print("🎯 Игра начинается!")
    moves = 0
    max_moves = 20  # Ограничить количество ходов для демонстрации
    
    while not game.is_game_over() and moves < max_moves:
        print(f"\n--- Ход {moves + 1} ---")
        
        # Получить текущее состояние
        game_info = game.get_game_info()
        print(f"Открыто клеток: {game_info['cells_revealed']}")
        print(f"Прогресс: {game_info['progress']:.1%}")
        
        # Конвертировать состояние для PAFG
        state_array = game.get_state_array()
        pafg_board = np.zeros((9, 9), dtype=int)
        
        for y in range(9):
            for x in range(9):
                cell_state = state_array[y, x, 0]
                if cell_state == 0:  # Скрытая
                    pafg_board[y, x] = CellType.HIDDEN.value
                elif cell_state == 1:  # Открытая
                    cell_number = state_array[y, x, 1] * 8
                    pafg_board[y, x] = max(0, min(8, int(cell_number)))
                elif cell_state == 2:  # Флаг
                    pafg_board[y, x] = CellType.FLAGGED.value
        
        # Получить решение от PAFG
        result = solver.solve_step(pafg_board)
        
        print(f"PAFG стратегия: {result['strategy_used']}")
        
        # Выполнить действие
        action_taken = False
        
        if result['safe_cells']:
            cell = next(iter(result['safe_cells']))
            print(f"Открываем безопасную клетку: {cell}")
            success = game.reveal_cell(cell[0], cell[1])
            action_taken = True
        elif result['mine_cells']:
            cell = next(iter(result['mine_cells']))
            print(f"Помечаем флагом мину: {cell}")
            game.toggle_flag(cell[0], cell[1])
            action_taken = True
        elif result['guess_cell']:
            cell = result['guess_cell']
            print(f"Угадываем клетку: {cell}")
            success = game.reveal_cell(cell[0], cell[1])
            action_taken = True
        
        if not action_taken:
            print("Нет доступных действий, случайный ход...")
            # Случайный ход
            for y in range(9):
                for x in range(9):
                    if pafg_board[y, x] == CellType.HIDDEN.value:
                        game.reveal_cell(x, y)
                        break
                else:
                    continue
                break
        
        moves += 1
    
    # Результат игры
    final_info = game.get_game_info()
    print(f"\n🏁 Игра завершена!")
    print(f"Состояние: {final_info['game_state']}")
    print(f"Открыто клеток: {final_info['cells_revealed']}")
    print(f"Прогресс: {final_info['progress']:.1%}")
    print(f"Сделано ходов: {moves}")
    
    # Финальная статистика PAFG
    print(f"\n📊 Статистика PAFG:")
    final_stats = solver.get_statistics()
    for key, value in final_stats.items():
        print(f"   {key}: {value:.2f}")


def main():
    """Главная функция демонстрации"""
    print("🎉 Демонстрация алгоритма PAFG для Minesweeper")
    print("=" * 60)
    
    try:
        # 1. Демонстрация PAFG solver
        demo_pafg_solver()
        
        # 2. Демонстрация Enhanced DQN Agent
        demo_enhanced_dqn()
        
        # 3. Демонстрация коллаборативного обучения
        demo_collaborative_training()
        
        # 4. Демонстрация полной игры
        demo_full_game()
        
        print("\n✅ Демонстрация завершена успешно!")
        
    except Exception as e:
        print(f"\n❌ Ошибка во время демонстрации: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main() 