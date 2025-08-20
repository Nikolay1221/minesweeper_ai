import random
import numpy as np
from enum import Enum
from typing import List, Tuple, Optional

class CellState(Enum):
    """Состояния клетки на поле"""
    HIDDEN = 0      # Скрытая клетка
    REVEALED = 1    # Открытая клетка
    FLAGGED = 2     # Помеченная флагом

class GameState(Enum):
    """Состояния игры"""
    PLAYING = 0     # Игра продолжается
    WON = 1         # Победа
    LOST = 2        # Поражение

class Minesweeper:
    """Основной класс игры Сапёр"""
    
    def __init__(self, width: int = 16, height: int = 16, mines: int = 40):
        """
        Инициализация игры
        
        Args:
            width: Ширина поля
            height: Высота поля  
            mines: Количество мин
        """
        self.width = width
        self.height = height
        self.mines_count = mines
        
        # Проверка на разумное количество мин
        max_possible_mines = width * height - 1  # Минимум 1 клетка должна быть без мины
        if mines > max_possible_mines:
            raise ValueError(f"Слишком много мин: {mines}. Максимум для поля {width}x{height}: {max_possible_mines}")
        
        self.reset()
    
    def reset(self):
        """Сброс игры к начальному состоянию"""
        # Игровое поле: True = мина, False = пустая клетка
        self.board = np.zeros((self.height, self.width), dtype=bool)
        
        # Состояния клеток
        self.cell_states = np.full((self.height, self.width), CellState.HIDDEN)
        
        # Количество соседних мин для каждой клетки
        self.neighbor_counts = np.zeros((self.height, self.width), dtype=int)
        
        # Состояние игры
        self.game_state = GameState.PLAYING
        
        # Флаги инициализации
        self.first_move = True
        self.mines_placed = False
        
        # Счётчики
        self.cells_revealed = 0
        self.flags_placed = 0
        self.moves_count = 0
        
        # Размещение мин сразу в начале игры
        self.place_mines_standard()
        self.mines_placed = True
    
    def place_mines_standard(self):
        """
        Размещение мин в стандартном режиме (сразу в начале игры)
        """
        if self.mines_placed:
            return
            
        # Создаём список всех позиций
        all_positions = []
        for y in range(self.height):
            for x in range(self.width):
                all_positions.append((x, y))
        
        # Размещаём точно запрошенное количество мин
        mine_positions = random.sample(all_positions, self.mines_count)
        
        for x, y in mine_positions:
            self.board[y, x] = True
        
        # Вычисляем количество соседних мин для каждой клетки
        self._calculate_neighbor_counts()
        

    
    def _calculate_neighbor_counts(self):
        """Вычисление количества соседних мин для каждой клетки"""
        for y in range(self.height):
            for x in range(self.width):
                if not self.board[y, x]:  # Если не мина
                    count = 0
                    for dy in range(-1, 2):
                        for dx in range(-1, 2):
                            if dy == 0 and dx == 0:
                                continue
                            nx, ny = x + dx, y + dy
                            if (0 <= nx < self.width and 0 <= ny < self.height 
                                and self.board[ny, nx]):
                                count += 1
                    self.neighbor_counts[y, x] = count
    
    def get_neighbors(self, x: int, y: int) -> List[Tuple[int, int]]:
        """
        Получение списка соседних клеток
        
        Args:
            x, y: Координаты клетки
            
        Returns:
            Список координат соседних клеток
        """
        neighbors = []
        for dy in range(-1, 2):
            for dx in range(-1, 2):
                if dy == 0 and dx == 0:
                    continue
                nx, ny = x + dx, y + dy
                if 0 <= nx < self.width and 0 <= ny < self.height:
                    neighbors.append((nx, ny))
        return neighbors
    
    def reveal_cell(self, x: int, y: int) -> bool:
        """
        Открытие клетки
        
        Args:
            x, y: Координаты клетки
            
        Returns:
            True если ход успешен, False если попали на мину
        """
        if (self.game_state != GameState.PLAYING or 
            not self._is_valid_position(x, y) or
            self.cell_states[y, x] != CellState.HIDDEN):
            return False
        
        # Отмечаем первый ход (мины уже размещены в начале игры)
        if self.first_move:
            self.first_move = False
        
        self.moves_count += 1
        
        # Проверяем на мину
        if self.board[y, x]:
            self.cell_states[y, x] = CellState.REVEALED
            self.game_state = GameState.LOST
            return False
        
        # Открываем клетку и соседние пустые клетки
        self._reveal_recursive(x, y)
        
        # Проверяем условие победы
        self._check_win_condition()
        
        return True
    
    def _reveal_recursive(self, x: int, y: int):
        """
        Рекурсивное открытие клеток (для пустых областей)
        
        Args:
            x, y: Координаты клетки
        """
        if (not self._is_valid_position(x, y) or
            self.cell_states[y, x] != CellState.HIDDEN or
            self.board[y, x]):  # Если мина
            return
        
        # Открываем клетку
        self.cell_states[y, x] = CellState.REVEALED
        self.cells_revealed += 1
        
        # Если клетка пустая (0 соседних мин), открываем соседние
        if self.neighbor_counts[y, x] == 0:
            for nx, ny in self.get_neighbors(x, y):
                self._reveal_recursive(nx, ny)
    
    def toggle_flag(self, x: int, y: int) -> bool:
        """
        Переключение флага на клетке
        
        Args:
            x, y: Координаты клетки
            
        Returns:
            True если операция успешна
        """
        if (self.game_state != GameState.PLAYING or 
            not self._is_valid_position(x, y) or
            self.cell_states[y, x] == CellState.REVEALED):
            return False
        
        if self.cell_states[y, x] == CellState.FLAGGED:
            self.cell_states[y, x] = CellState.HIDDEN
            self.flags_placed -= 1
        else:
            self.cell_states[y, x] = CellState.FLAGGED
            self.flags_placed += 1
        
        return True
    
    def _is_valid_position(self, x: int, y: int) -> bool:
        """Проверка валидности координат"""
        return 0 <= x < self.width and 0 <= y < self.height
    
    def _check_win_condition(self):
        """Проверка условия победы"""
        total_cells = self.width * self.height
        if self.cells_revealed == total_cells - self.mines_count:
            self.game_state = GameState.WON
    
    def get_state_array(self) -> np.ndarray:
        """
        Получение состояния игры в виде массива для ИИ
        
        Returns:
            3D массив [height, width, channels] где channels:
            0 - видимые клетки (0=скрыта, 1=открыта, 2=флаг)
            1 - количество соседних мин (для открытых клеток)
            2 - мины (только для обучения, в реальной игре недоступно)
        """
        state = np.zeros((self.height, self.width, 3), dtype=np.float32)
        
        # Канал 0: состояния клеток
        for y in range(self.height):
            for x in range(self.width):
                state[y, x, 0] = self.cell_states[y, x].value
        
        # Канал 1: количество соседних мин (только для открытых клеток)
        for y in range(self.height):
            for x in range(self.width):
                if self.cell_states[y, x] == CellState.REVEALED:
                    state[y, x, 1] = self.neighbor_counts[y, x] / 8.0  # Нормализация
        
        # Канал 2: мины (для обучения)
        state[:, :, 2] = self.board.astype(np.float32)
        
        return state
    
    def get_action_mask(self) -> np.ndarray:
        """
        Получение маски возможных действий
        
        Returns:
            Массив с допустимыми действиями (1=можно, 0=нельзя)
        """
        mask = np.zeros(self.width * self.height * 2, dtype=bool)  # *2 для reveal/flag
        
        if self.game_state != GameState.PLAYING:
            return mask
        
        for y in range(self.height):
            for x in range(self.width):
                idx_reveal = y * self.width + x
                idx_flag = self.width * self.height + y * self.width + x
                
                # Можно открыть скрытую клетку
                if self.cell_states[y, x] == CellState.HIDDEN:
                    mask[idx_reveal] = True
                
                # Можно поставить/убрать флаг на скрытой/помеченной клетке
                if self.cell_states[y, x] in [CellState.HIDDEN, CellState.FLAGGED]:
                    mask[idx_flag] = True
        
        return mask
    
    def is_game_over(self) -> bool:
        """Проверка окончания игры"""
        return self.game_state != GameState.PLAYING
    

    
    def get_game_info(self) -> dict:
        """Получение информации о состоянии игры"""
        return {
            'game_state': self.game_state,
            'cells_revealed': self.cells_revealed,
            'flags_placed': self.flags_placed,
            'mines_remaining': self.mines_count - self.flags_placed,
            'moves_count': self.moves_count,
            'progress': self.cells_revealed / (self.width * self.height - self.mines_count),
            'first_move': self.first_move
        } 