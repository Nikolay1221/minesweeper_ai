import pygame
import numpy as np
from typing import Optional, Tuple

from game.minesweeper import Minesweeper, CellState, GameState

class Colors:
    """Константы цветов для игры"""
    WHITE = (255, 255, 255)
    BLACK = (0, 0, 0)
    GRAY = (128, 128, 128)
    LIGHT_GRAY = (192, 192, 192)
    
    # Цвета клеток
    HIDDEN_CELL = (160, 160, 160)
    REVEALED_CELL = (240, 240, 240)
    FLAGGED_CELL = (255, 215, 0)
    
    # Цвета чисел
    NUMBER_COLORS = {
        0: (240, 240, 240), 1: (0, 0, 255), 2: (0, 128, 0), 3: (255, 0, 0),
        4: (128, 0, 128), 5: (128, 0, 0), 6: (0, 128, 128), 7: (0, 0, 0), 8: (128, 128, 128)
    }
    
    MINE_COLOR = (255, 0, 0)
    EXPLOSION_COLOR = (255, 100, 100)
    BACKGROUND = (230, 230, 230)
    TEXT_COLOR = (0, 0, 0)

class GameRenderer:
    """Графический рендерер для игры в сапёра"""
    
    def __init__(self, window_width: int = 800, window_height: int = 600, 
                 cell_size: int = 32, fps: int = 60):
        pygame.init()
        
        self.window_width = window_width
        self.window_height = window_height
        self.cell_size = cell_size
        self.fps = fps
        
        self.screen = pygame.display.set_mode((window_width, window_height))
        pygame.display.set_caption("Сапёр - ИИ Обучение")
        
        self.clock = pygame.time.Clock()
        
        # Шрифты
        self.font_small = pygame.font.Font(None, 24)
        self.font_medium = pygame.font.Font(None, 36)
        self.font_large = pygame.font.Font(None, 48)
        
        # Анимация
        self.animation_time = 0
        self.last_explosion_pos = None
        self.show_stats = True
    
    def calculate_board_position(self, game: Minesweeper) -> Tuple[int, int]:
        """Вычисление позиции для центрирования поля"""
        board_width = game.width * self.cell_size
        board_height = game.height * self.cell_size
        
        ui_height = 150
        available_width = self.window_width
        available_height = self.window_height - ui_height
        
        offset_x = max(10, (available_width - board_width) // 2)
        offset_y = max(ui_height, ui_height + (available_height - board_height) // 2)
        
        return offset_x, offset_y
    
    def draw_cell(self, x: int, y: int, game: Minesweeper, 
                  screen_x: int, screen_y: int, highlight: bool = False):
        """Отрисовка одной клетки"""
        cell_rect = pygame.Rect(screen_x, screen_y, self.cell_size, self.cell_size)
        cell_state = game.cell_states[y, x]
        
        # Цвет клетки
        if cell_state == CellState.HIDDEN:
            color = Colors.HIDDEN_CELL
        elif cell_state == CellState.FLAGGED:
            color = Colors.FLAGGED_CELL
        else:  # REVEALED
            color = Colors.REVEALED_CELL
            
        if highlight:
            color = tuple(min(255, c + 30) for c in color)
        
        pygame.draw.rect(self.screen, color, cell_rect)
        pygame.draw.rect(self.screen, Colors.BLACK, cell_rect, 2)
        
        # Содержимое клетки
        if cell_state == CellState.REVEALED:
            if game.board[y, x]:  # Мина
                # Показываем мины только если игра окончена
                if game.is_game_over():
                    center = (screen_x + self.cell_size // 2, screen_y + self.cell_size // 2)
                    radius = min(self.cell_size // 4, 10)
                    pygame.draw.circle(self.screen, Colors.MINE_COLOR, center, radius)
                    
                    # Анимация взрыва
                    if (self.last_explosion_pos and 
                        self.last_explosion_pos == (x, y) and 
                        self.animation_time < 30):
                        explosion_radius = radius + self.animation_time
                        pygame.draw.circle(self.screen, Colors.EXPLOSION_COLOR, 
                                         center, explosion_radius, 3)
            else:
                # Число соседних мин
                neighbor_count = game.neighbor_counts[y, x]
                if neighbor_count > 0:
                    text_color = Colors.NUMBER_COLORS.get(neighbor_count, Colors.BLACK)
                    text = self.font_medium.render(str(neighbor_count), True, text_color)
                    text_rect = text.get_rect(center=(screen_x + self.cell_size // 2,
                                                    screen_y + self.cell_size // 2))
                    self.screen.blit(text, text_rect)
        

        
        elif cell_state == CellState.FLAGGED:
            # Флаг
            flag_points = [
                (screen_x + self.cell_size // 4, screen_y + self.cell_size // 4),
                (screen_x + 3 * self.cell_size // 4, screen_y + self.cell_size // 4),
                (screen_x + 3 * self.cell_size // 4, screen_y + self.cell_size // 2),
                (screen_x + self.cell_size // 4, screen_y + 3 * self.cell_size // 4)
            ]
            pygame.draw.polygon(self.screen, Colors.MINE_COLOR, flag_points)
            pygame.draw.line(self.screen, Colors.BLACK,
                           (screen_x + self.cell_size // 4, screen_y + self.cell_size // 4),
                           (screen_x + self.cell_size // 4, screen_y + 3 * self.cell_size // 4), 3)
    
    def draw_board(self, game: Minesweeper, highlighted_cell: Optional[Tuple[int, int]] = None):
        """Отрисовка игрового поля"""
        offset_x, offset_y = self.calculate_board_position(game)
        
        for y in range(game.height):
            for x in range(game.width):
                screen_x = offset_x + x * self.cell_size
                screen_y = offset_y + y * self.cell_size
                
                highlight = bool(highlighted_cell and highlighted_cell == (x, y))
                self.draw_cell(x, y, game, screen_x, screen_y, highlight)
    
    def draw_ui(self, game: Minesweeper, episode: int = 0, ai_stats: Optional[dict] = None):
        """Отрисовка интерфейса"""
        ui_rect = pygame.Rect(0, 0, self.window_width, 90)
        pygame.draw.rect(self.screen, Colors.BACKGROUND, ui_rect)
        
        game_info = game.get_game_info()
        
        # Заголовок
        title_text = self.font_large.render("Сапёр - ИИ Обучение", True, Colors.TEXT_COLOR)
        self.screen.blit(title_text, (10, 10))
        
        # Информация об игре
        info_y = 50
        mines_text = f"Мины: {game_info['mines_remaining']}"
        moves_text = f"Ходы: {game_info['moves_count']}"
        progress_text = f"Прогресс: {game_info['progress']:.1%}"
        
        if game_info['game_state'] == GameState.WON:
            status_text = "ПОБЕДА!"
            status_color = (0, 255, 0)
        elif game_info['game_state'] == GameState.LOST:
            status_text = "ПОРАЖЕНИЕ"
            status_color = (255, 0, 0)
        else:
            status_text = "ИГРА"
            status_color = Colors.TEXT_COLOR
        
        texts = [
            self.font_small.render(mines_text, True, Colors.TEXT_COLOR),
            self.font_small.render(moves_text, True, Colors.TEXT_COLOR),
            self.font_small.render(progress_text, True, Colors.TEXT_COLOR),
            self.font_medium.render(status_text, True, status_color)
        ]
        
        x_positions = [10, 120, 220, 350]
        for i, text in enumerate(texts):
            self.screen.blit(text, (x_positions[i], info_y))
        
        # ИИ статистика
        if ai_stats and self.show_stats:
            ai_y = 70
            episode_text = f"Эпизод: {episode}"
            epsilon_text = f"Epsilon: {ai_stats.get('current_epsilon', 0):.3f}"
            
            ai_texts = [
                self.font_small.render(episode_text, True, Colors.TEXT_COLOR),
                self.font_small.render(epsilon_text, True, Colors.TEXT_COLOR)
            ]
            
            for i, text in enumerate(ai_texts):
                self.screen.blit(text, (500 + i * 120, ai_y))
    
    def handle_click(self, pos: Tuple[int, int], game: Minesweeper) -> Optional[Tuple[int, int, str]]:
        """Обработка клика мыши"""
        offset_x, offset_y = self.calculate_board_position(game)
        click_x, click_y = pos
        
        board_width = game.width * self.cell_size
        board_height = game.height * self.cell_size
        
        if (offset_x <= click_x <= offset_x + board_width and
            offset_y <= click_y <= offset_y + board_height):
            
            cell_x = (click_x - offset_x) // self.cell_size
            cell_y = (click_y - offset_y) // self.cell_size
            
            if 0 <= cell_x < game.width and 0 <= cell_y < game.height:
                return cell_x, cell_y, 'reveal'
        
        return None
    
    def render_frame(self, game: Minesweeper, episode: int = 0, 
                    ai_stats: Optional[dict] = None, 
                    highlighted_cell: Optional[Tuple[int, int]] = None):
        """Отрисовка кадра"""
        self.screen.fill(Colors.WHITE)
        self.draw_ui(game, episode, ai_stats)
        self.draw_board(game, highlighted_cell)
        
        self.animation_time += 1
        if self.animation_time > 60:
            self.animation_time = 0
            self.last_explosion_pos = None
        
        pygame.display.flip()
        self.clock.tick(self.fps)
    
    def set_explosion(self, x: int, y: int):
        """Установка взрыва для анимации"""
        self.last_explosion_pos = (x, y)
        self.animation_time = 0
    
    def quit(self):
        """Завершение"""
        pygame.quit() 