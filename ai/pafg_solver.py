"""
PAFG Solver для Minesweeper
Реализация алгоритма из статьи: "A solver of single-agent stochastic puzzle: A case study with Minesweeper"

PAFG расшифровывается как:
- P: Primary Reasoning Strategy
- A: Advanced Reasoning Strategy  
- F: First Action Strategy
- G: Guessing Strategy
"""

import numpy as np
import torch
from typing import List, Tuple, Set, Dict, Optional, Union
from enum import Enum
from collections import defaultdict
import itertools
from dataclasses import dataclass


class CellType(Enum):
    """Типы клеток согласно статье"""
    EXPLODED_MINE = -1  # Взорвавшаяся мина
    BLANK = 0          # Пустая клетка (число 0)
    NUMBER_1 = 1       # Числа 1-8
    NUMBER_2 = 2
    NUMBER_3 = 3
    NUMBER_4 = 4
    NUMBER_5 = 5
    NUMBER_6 = 6
    NUMBER_7 = 7
    NUMBER_8 = 8
    HIDDEN = 9         # Скрытая клетка
    FLAGGED = 10       # Помеченная флагом


@dataclass
class Cell:
    """Клетка на поле"""
    x: int
    y: int
    cell_type: CellType
    
    def __hash__(self):
        return hash((self.x, self.y))
    
    def __eq__(self, other):
        return self.x == other.x and self.y == other.y


class PAFGSolver:
    """
    Реализация алгоритма PAFG для решения Minesweeper
    """
    
    def __init__(self, board_width: int = 16, board_height: int = 16, mines_count: int = 40):
        self.width = board_width
        self.height = board_height
        self.mines_count = mines_count
        self.board: np.ndarray = None
        self.first_move = True
        
        # Статистика
        self.stats = {
            'primary_reasoning_used': 0,
            'advanced_reasoning_used': 0,
            'guessing_used': 0,
            'games_played': 0,
            'games_won': 0
        }
    
    def get_neighbors(self, x: int, y: int) -> List[Tuple[int, int]]:
        """Получить соседние клетки для позиции (x, y)"""
        neighbors = []
        for dx in range(-1, 2):
            for dy in range(-1, 2):
                if dx == 0 and dy == 0:
                    continue
                nx, ny = x + dx, y + dy
                if 0 <= nx < self.width and 0 <= ny < self.height:
                    neighbors.append((nx, ny))
        return neighbors
    
    def is_corner_cell(self, x: int, y: int) -> bool:
        """Проверить является ли клетка угловой"""
        return len(self.get_neighbors(x, y)) == 3
    
    def is_border_cell(self, x: int, y: int) -> bool:
        """Проверить является ли клетка граничной"""
        return len(self.get_neighbors(x, y)) == 5
    
    def is_unsolved_number_cell(self, x: int, y: int) -> bool:
        """Проверить является ли клетка неразрешенной числовой клеткой"""
        if self.board is None:
            return False
        
        cell_value = self.board[y, x]
        if not (1 <= cell_value <= 8):
            return False
        
        # Проверить есть ли скрытые соседи
        for nx, ny in self.get_neighbors(x, y):
            if self.board[ny, nx] == CellType.HIDDEN.value:
                return True
        return False
    
    def get_frontier_cells(self, x: int, y: int) -> Set[Tuple[int, int]]:
        """Получить frontier клетки для данной позиции"""
        frontier = set()
        if not self.is_unsolved_number_cell(x, y):
            return frontier
        
        for nx, ny in self.get_neighbors(x, y):
            if self.board[ny, nx] == CellType.HIDDEN.value:
                frontier.add((nx, ny))
        return frontier
    
    # =================== PRIMARY REASONING STRATEGY (P) ===================
    
    def primary_reasoning_strategy(self, board: np.ndarray) -> Tuple[Set[Tuple[int, int]], Set[Tuple[int, int]]]:
        """
        Primary Reasoning Strategy - простые правила вывода
        
        Returns:
            (safe_cells, mine_cells) - множества безопасных клеток и мин
        """
        self.board = board
        safe_cells = set()
        mine_cells = set()
        
        # Проходим по всем неразрешенным числовым клеткам
        for y in range(self.height):
            for x in range(self.width):
                if not self.is_unsolved_number_cell(x, y):
                    continue
                
                cell_number = int(board[y, x])
                neighbors = self.get_neighbors(x, y)
                
                # Собираем информацию о соседях
                flagged_neighbors = set()
                hidden_neighbors = set()
                
                for nx, ny in neighbors:
                    if board[ny, nx] == CellType.FLAGGED.value:
                        flagged_neighbors.add((nx, ny))
                    elif board[ny, nx] == CellType.HIDDEN.value:
                        hidden_neighbors.add((nx, ny))
                
                # Правило 1: если |hidden| = cell_number - |flagged|, то все hidden = мины
                if len(hidden_neighbors) == cell_number - len(flagged_neighbors):
                    mine_cells.update(hidden_neighbors)
                
                # Правило 2: если cell_number = |flagged|, то все hidden = безопасные
                elif cell_number == len(flagged_neighbors):
                    safe_cells.update(hidden_neighbors)
        
        if safe_cells or mine_cells:
            self.stats['primary_reasoning_used'] += 1
        
        return safe_cells, mine_cells
    
    # =================== ADVANCED REASONING STRATEGY (A) ===================
    
    def get_unsolved_blocks(self) -> List[Set[Tuple[int, int]]]:
        """Получить блоки неразрешенных числовых клеток"""
        unsolved_cells = set()
        
        # Найти все неразрешенные числовые клетки
        for y in range(self.height):
            for x in range(self.width):
                if self.is_unsolved_number_cell(x, y):
                    unsolved_cells.add((x, y))
        
        # Группировать связанные клетки
        blocks = []
        visited = set()
        
        for cell in unsolved_cells:
            if cell in visited:
                continue
                
            # BFS для поиска связанного блока
            block = set()
            queue = [cell]
            
            while queue:
                current = queue.pop(0)
                if current in visited:
                    continue
                    
                visited.add(current)
                block.add(current)
                
                # Добавить соседние неразрешенные клетки
                cx, cy = current
                for nx, ny in self.get_neighbors(cx, cy):
                    neighbor = (nx, ny)
                    if neighbor in unsolved_cells and neighbor not in visited:
                        # Проверить Manhattan distance = 1
                        if abs(nx - cx) + abs(ny - cy) == 1:
                            queue.append(neighbor)
            
            if block:
                blocks.append(block)
        
        return blocks
    
    def frontier_division(self) -> List[Set[Tuple[int, int]]]:
        """Разделение на независимые frontiers"""
        blocks = self.get_unsolved_blocks()
        frontiers = []
        
        for block in blocks:
            frontier = set()
            for bx, by in block:
                frontier.update(self.get_frontier_cells(bx, by))
            
            if frontier:
                frontiers.append(frontier)
        
        # Объединить пересекающиеся frontiers
        merged_frontiers = []
        for frontier in frontiers:
            merged = False
            for i, existing in enumerate(merged_frontiers):
                if frontier & existing:  # Если пересекаются
                    merged_frontiers[i] = existing | frontier
                    merged = True
                    break
            
            if not merged:
                merged_frontiers.append(frontier)
        
        return merged_frontiers
    
    def create_linear_system(self, frontier: Set[Tuple[int, int]]) -> Tuple[np.ndarray, np.ndarray, List[Tuple[int, int]]]:
        """
        Создать систему линейных уравнений для frontier
        
        Returns:
            (A, b, variables) - матрица коэффициентов, вектор правых частей, список переменных
        """
        variables = list(frontier)
        equations = []
        
        # Найти все числовые клетки, влияющие на frontier
        number_cells = set()
        for fx, fy in frontier:
            for nx, ny in self.get_neighbors(fx, fy):
                if 1 <= self.board[ny, nx] <= 8:
                    number_cells.add((nx, ny))
        
        # Создать уравнения
        for nx, ny in number_cells:
            cell_value = int(self.board[ny, nx])
            neighbors = self.get_neighbors(nx, ny)
            
            # Подсчитать уже помеченные флагами мины
            flagged_count = sum(1 for nnx, nny in neighbors 
                              if self.board[nny, nnx] == CellType.FLAGGED.value)
            
            # Создать уравнение: сумма переменных = cell_value - flagged_count
            equation = np.zeros(len(variables))
            for i, (vx, vy) in enumerate(variables):
                if (vx, vy) in neighbors:
                    equation[i] = 1
            
            equations.append((equation, cell_value - flagged_count))
        
        if not equations:
            return np.array([]), np.array([]), variables
        
        A = np.array([eq[0] for eq in equations])
        b = np.array([eq[1] for eq in equations])
        
        return A, b, variables
    
    def gauss_jordan_elimination(self, A: np.ndarray, b: np.ndarray) -> np.ndarray:
        """
        Gauss-Jordan elimination для приведения к ступенчатому виду
        
        Returns:
            Augmented matrix в reduced row echelon form
        """
        if A.size == 0:
            return np.array([])
        
        # Создать расширенную матрицу
        augmented = np.column_stack([A, b])
        rows, cols = augmented.shape
        
        current_row = 0
        for col in range(cols - 1):  # Не включаем последний столбец (b)
            # Найти опорный элемент
            pivot_row = current_row
            for row in range(current_row + 1, rows):
                if abs(augmented[row, col]) > abs(augmented[pivot_row, col]):
                    pivot_row = row
            
            # Если опорный элемент равен 0, переходим к следующему столбцу
            if abs(augmented[pivot_row, col]) < 1e-10:
                continue
            
            # Поменять строки местами
            if pivot_row != current_row:
                augmented[[current_row, pivot_row]] = augmented[[pivot_row, current_row]]
            
            # Нормализовать опорную строку
            augmented[current_row] /= augmented[current_row, col]
            
            # Обнулить остальные элементы в столбце
            for row in range(rows):
                if row != current_row and abs(augmented[row, col]) > 1e-10:
                    augmented[row] -= augmented[row, col] * augmented[current_row]
            
            current_row += 1
            if current_row >= rows:
                break
        
        return augmented
    
    def find_invariables(self, augmented_matrix: np.ndarray) -> Tuple[Dict[int, int], List[int]]:
        """
        Найти invariables (переменные с фиксированными значениями)
        
        Returns:
            (invariables_dict, free_variables) - словарь invariables и список свободных переменных
        """
        if augmented_matrix.size == 0:
            return {}, []
        
        rows, cols = augmented_matrix.shape
        invariables = {}
        free_variables = []
        
        for row in range(rows):
            # Найти ненулевые коэффициенты
            nonzero_cols = []
            for col in range(cols - 1):
                if abs(augmented_matrix[row, col]) > 1e-10:
                    nonzero_cols.append(col)
            
            # Если только одна переменная в уравнении
            if len(nonzero_cols) == 1:
                var_index = nonzero_cols[0]
                value = augmented_matrix[row, cols - 1] / augmented_matrix[row, var_index]
                
                # Значение должно быть 0 или 1
                if abs(value - round(value)) < 1e-10:
                    invariables[var_index] = int(round(value))
            
            # Если все коэффициенты одного знака и правая часть = 0
            elif len(nonzero_cols) > 1 and abs(augmented_matrix[row, cols - 1]) < 1e-10:
                coeffs = [augmented_matrix[row, col] for col in nonzero_cols]
                if all(c > 0 for c in coeffs) or all(c < 0 for c in coeffs):
                    for col in nonzero_cols:
                        invariables[col] = 0
        
        return invariables, free_variables
    
    def advanced_reasoning_strategy(self, board: np.ndarray) -> Tuple[Set[Tuple[int, int]], Set[Tuple[int, int]]]:
        """
        Advanced Reasoning Strategy - использует Gauss-Jordan elimination
        """
        self.board = board
        safe_cells = set()
        mine_cells = set()
        
        # Разделить на независимые frontiers
        frontiers = self.frontier_division()
        
        for frontier in frontiers:
            if not frontier:
                continue
            
            # Создать систему линейных уравнений
            A, b, variables = self.create_linear_system(frontier)
            
            if A.size == 0:
                continue
            
            # Решить систему с помощью Gauss-Jordan elimination
            augmented = self.gauss_jordan_elimination(A, b)
            
            # Найти invariables
            invariables, _ = self.find_invariables(augmented)
            
            # Применить invariables
            for var_index, value in invariables.items():
                if var_index < len(variables):
                    cell = variables[var_index]
                    if value == 0:
                        safe_cells.add(cell)
                    elif value == 1:
                        mine_cells.add(cell)
        
        if safe_cells or mine_cells:
            self.stats['advanced_reasoning_used'] += 1
        
        return safe_cells, mine_cells
    
    # =================== FIRST ACTION STRATEGY (F) ===================
    
    def get_safe_first_action_corner(self) -> Tuple[int, int]:
        """Получить оптимальную угловую клетку для первого хода (safe first action rule)"""
        corners = [
            (0, 0), (0, self.height - 1),
            (self.width - 1, 0), (self.width - 1, self.height - 1)
        ]
        # Возвращаем случайный угол
        import random
        return random.choice(corners)
    
    def get_safe_neighborhood_center(self) -> Tuple[int, int]:
        """Получить центральную клетку для первого хода (safe neighborhood rule)"""
        # Клетка ближе к центру для получения большего количества информации
        center_x = self.width // 2
        center_y = self.height // 2
        return center_x, center_y
    
    def first_action_strategy(self, use_safe_neighborhood: bool = True) -> Tuple[int, int]:
        """
        First Action Strategy - выбор оптимального первого хода
        
        Args:
            use_safe_neighborhood: если True, использует safe neighborhood rule,
                                 иначе safe first action rule
        """
        if use_safe_neighborhood:
            return self.get_safe_neighborhood_center()
        else:
            return self.get_safe_first_action_corner()
    
    # =================== GUESSING STRATEGY (G) ===================
    
    def calculate_cell_safety_probability(self, frontier: Set[Tuple[int, int]], 
                                        cell: Tuple[int, int]) -> float:
        """Вычислить вероятность безопасности клетки"""
        if not frontier or cell not in frontier:
            return 0.5  # Неопределенная вероятность
        
        # Создать систему уравнений
        A, b, variables = self.create_linear_system(frontier)
        
        if A.size == 0 or cell not in variables:
            return 0.5
        
        cell_index = variables.index(cell)
        
        # Простая эвристика: если клетка участвует в многих уравнениях с высокими значениями,
        # вероятность того что она мина выше
        mine_probability = 0.0
        equation_count = 0
        
        for i in range(A.shape[0]):
            if A[i, cell_index] > 0:
                # Клетка участвует в этом уравнении
                equation_count += 1
                # Простая оценка: вероятность = (правая часть) / (количество переменных в уравнении)
                nonzero_vars = np.sum(A[i, :] > 0)
                if nonzero_vars > 0:
                    mine_probability += b[i] / nonzero_vars
        
        if equation_count > 0:
            mine_probability /= equation_count
        
        # Ограничить вероятность между 0 и 1
        mine_probability = max(0.0, min(1.0, mine_probability))
        
        return 1.0 - mine_probability  # Вероятность безопасности
    
    def guessing_strategy(self, board: np.ndarray) -> Tuple[int, int]:
        """
        Guessing Strategy - выбор наиболее безопасной клетки для угадывания
        """
        self.board = board
        
        # Получить все frontiers
        frontiers = self.frontier_division()
        
        best_cell = None
        best_probability = -1.0
        
        # Проверить все клетки во всех frontiers
        for frontier in frontiers:
            for cell in frontier:
                probability = self.calculate_cell_safety_probability(frontier, cell)
                if probability > best_probability:
                    best_probability = probability
                    best_cell = cell
        
        # Если не найдено подходящей клетки в frontiers, выбрать случайную скрытую клетку
        if best_cell is None:
            hidden_cells = []
            for y in range(self.height):
                for x in range(self.width):
                    if board[y, x] == CellType.HIDDEN.value:
                        hidden_cells.append((x, y))
            
            if hidden_cells:
                import random
                best_cell = random.choice(hidden_cells)
        
        if best_cell:
            self.stats['guessing_used'] += 1
        
        return best_cell
    
    # =================== MAIN PAFG ALGORITHM ===================
    
    def solve_step(self, board: np.ndarray) -> Dict[str, Union[Set[Tuple[int, int]], Tuple[int, int]]]:
        """
        Выполнить один шаг алгоритма PAFG
        
        Returns:
            {
                'safe_cells': set,
                'mine_cells': set,
                'guess_cell': tuple or None,
                'strategy_used': str
            }
        """
        self.board = board
        
        # Если это первый ход
        if self.first_move:
            self.first_move = False
            guess_cell = self.first_action_strategy(use_safe_neighborhood=True)
            return {
                'safe_cells': set(),
                'mine_cells': set(),
                'guess_cell': guess_cell,
                'strategy_used': 'first_action'
            }
        
        # 1. Попробовать Primary Reasoning Strategy
        safe_cells, mine_cells = self.primary_reasoning_strategy(board)
        if safe_cells or mine_cells:
            return {
                'safe_cells': safe_cells,
                'mine_cells': mine_cells,
                'guess_cell': None,
                'strategy_used': 'primary_reasoning'
            }
        
        # 2. Попробовать Advanced Reasoning Strategy
        safe_cells, mine_cells = self.advanced_reasoning_strategy(board)
        if safe_cells or mine_cells:
            return {
                'safe_cells': safe_cells,
                'mine_cells': mine_cells,
                'guess_cell': None,
                'strategy_used': 'advanced_reasoning'
            }
        
        # 3. Использовать Guessing Strategy
        guess_cell = self.guessing_strategy(board)
        return {
            'safe_cells': set(),
            'mine_cells': set(),
            'guess_cell': guess_cell,
            'strategy_used': 'guessing'
        }
    
    def get_statistics(self) -> Dict[str, float]:
        """Получить статистику использования стратегий"""
        total_games = max(1, self.stats['games_played'])
        return {
            'win_rate': self.stats['games_won'] / total_games,
            'primary_reasoning_usage': self.stats['primary_reasoning_used'] / total_games,
            'advanced_reasoning_usage': self.stats['advanced_reasoning_used'] / total_games,
            'guessing_usage': self.stats['guessing_used'] / total_games,
        }
    
    def reset_for_new_game(self):
        """Сбросить состояние для новой игры"""
        self.first_move = True
        self.board = None
        self.stats['games_played'] += 1 