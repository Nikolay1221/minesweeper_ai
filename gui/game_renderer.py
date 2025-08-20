import pygame
import numpy as np
from typing import Optional, Tuple
import os

from game.minesweeper import Minesweeper, CellState, GameState

class Colors:
    """Константы цветов для игры"""
    # Основные цвета
    WHITE = (255, 255, 255)
    BLACK = (0, 0, 0)
    GRAY = (128, 128, 128)
    LIGHT_GRAY = (192, 192, 192)
    DARK_GRAY = (64, 64, 64)
    
    # Цвета клеток
    HIDDEN_CELL = (160, 160, 160)
    REVEALED_CELL = (240, 240, 240)
    FLAGGED_CELL = (255, 215, 0)  # Золотой
    
    # Цвета текста (числа соседних мин)
    NUMBER_COLORS = {
        0: (240, 240, 240),  # Белый
        1: (0, 0, 255),      # Синий
        2: (0, 128, 0),      # Зелёный
        3: (255, 0, 0),      # Красный
        4: (128, 0, 128),    # Фиолетовый
        5: (128, 0, 0),      # Бордовый
        6: (0, 128, 128),    # Бирюзовый
        7: (0, 0, 0),        # Чёрный
        8: (128, 128, 128)   # Серый
    }
    
    # Особые цвета
    MINE_COLOR = (255, 0, 0)      # Красный для мин
    EXPLOSION_COLOR = (255, 100, 100)  # Красный для взорвавшейся мины
    
    # UI цвета
    BACKGROUND = (230, 230, 230)
    BUTTON_COLOR = (200, 200, 200)
    BUTTON_HOVER = (180, 180, 180)
    TEXT_COLOR = (0, 0, 0)

class GameRenderer:
    """Графический рендерер для игры в сапёра"""
    
    def __init__(self, window_width: int = 800, window_height: int = 600, 
                 cell_size: int = 32, fps: int = 60,
                 show_mines_during_training: bool = False, mine_transparency: float = 0.3):
        """
        Инициализация рендерера
        
        Args:
            window_width: Ширина окна
            window_height: Высота окна
            cell_size: Размер клетки в пикселях
            fps: Количество кадров в секунду
            show_mines_during_training: Показывать мины с прозрачностью во время тренировки
            mine_transparency: Прозрачность мин (0.0-1.0)
        """
        pygame.init()
        
        self.window_width = window_width
        self.window_height = window_height
        self.cell_size = cell_size
        self.fps = fps
        
        # Создаём окно
        self.screen = pygame.display.set_mode((window_width, window_height))
        pygame.display.set_caption("Сапёр - ИИ Обучение")
        
        # Часы для контроля FPS
        self.clock = pygame.time.Clock()
        
        # Шрифты
        self.font_small = pygame.font.Font(None, 24)
        self.font_medium = pygame.font.Font(None, 36)
        self.font_large = pygame.font.Font(None, 48)
        
        # Позиция игрового поля
        self.board_offset_x = 50
        self.board_offset_y = 100
        
        # Переменные для анимации
        self.animation_time = 0
        self.last_explosion_pos = None
        
        # Статистика отображения
        self.show_stats = True
        self.show_ai_thinking = True
        
        # Настройки просвечивания мин для тренировки
        self.show_mines_during_training = show_mines_during_training
        self.mine_transparency = max(0.0, min(1.0, mine_transparency))  # Ограничиваем 0.0-1.0
        
    def calculate_board_position(self, game: Minesweeper) -> Tuple[int, int]:
        """
        Вычисление позиции игрового поля для центрирования
        
        Args:
            game: Экземпляр игры
            
        Returns:
            (offset_x, offset_y) смещение для центрирования поля
        """
        board_width = game.width * self.cell_size
        board_height = game.height * self.cell_size
        
        # Оставляем место для UI элементов
        ui_height = 150
        available_width = self.window_width
        available_height = self.window_height - ui_height
        
        offset_x = max(10, (available_width - board_width) // 2)
        offset_y = max(ui_height, ui_height + (available_height - board_height) // 2)
        
        return offset_x, offset_y
    
    def draw_cell(self, x: int, y: int, game: Minesweeper, 
                  screen_x: int, screen_y: int, highlight: bool = False, is_training: bool = False):
        """
        Отрисовка одной клетки
        
        Args:
            x, y: Координаты клетки в игре
            game: Экземпляр игры
            screen_x, screen_y: Экранные координаты
            highlight: Подсветить клетку
            is_training: Флаг режима тренировки (для просвечивания мин)
        """
        cell_rect = pygame.Rect(screen_x, screen_y, self.cell_size, self.cell_size)
        cell_state = game.cell_states[y, x]
        
        # Определяем цвет клетки
        if cell_state == CellState.HIDDEN:
            color = Colors.HIDDEN_CELL
        elif cell_state == CellState.FLAGGED:
            color = Colors.FLAGGED_CELL
        else:  # REVEALED
            color = Colors.REVEALED_CELL
            
        # Подсветка для выделения
        if highlight:
            color = tuple(min(255, c + 30) for c in color)
        
        # Рисуем клетку
        pygame.draw.rect(self.screen, color, cell_rect)
        pygame.draw.rect(self.screen, Colors.BLACK, cell_rect, 2)
        
        # Содержимое клетки
        if cell_state == CellState.REVEALED:
            if game.board[y, x]:  # Мина
                center = (screen_x + self.cell_size // 2, screen_y + self.cell_size // 2)
                radius = min(self.cell_size // 4, 10)
                
                # Показываем мины только если игра окончена ИЛИ во время тренировки (с прозрачностью)
                if game.is_game_over():
                    # Полная непрозрачность при окончании игры
                    pygame.draw.circle(self.screen, Colors.MINE_COLOR, center, radius)
                    
                    # Анимация взрыва если это последняя взорвавшаяся мина
                    if (self.last_explosion_pos and 
                        self.last_explosion_pos == (x, y) and 
                        self.animation_time < 30):
                        explosion_radius = radius + self.animation_time
                        pygame.draw.circle(self.screen, Colors.EXPLOSION_COLOR, 
                                         center, explosion_radius, 3)
                
                elif is_training and self.show_mines_during_training and not game.is_game_over():
                    # Создаём прозрачную поверхность для мины во время тренировки
                    transparent_surface = pygame.Surface((self.cell_size, self.cell_size), pygame.SRCALPHA)
                    
                    # Рисуем мину с прозрачностью
                    alpha = int(255 * self.mine_transparency)
                    transparent_color = (*Colors.MINE_COLOR, alpha)
                    
                    # Рисуем прозрачную мину
                    relative_center = (self.cell_size // 2, self.cell_size // 2)
                    pygame.draw.circle(transparent_surface, transparent_color, relative_center, radius)
                    
                    # Накладываем прозрачную поверхность на основной экран
                    self.screen.blit(transparent_surface, (screen_x, screen_y))
            else:
                # Рисуем число соседних мин
                neighbor_count = game.neighbor_counts[y, x]
                if neighbor_count > 0:
                    text_color = Colors.NUMBER_COLORS.get(neighbor_count, Colors.BLACK)
                    text = self.font_medium.render(str(neighbor_count), True, text_color)
                    text_rect = text.get_rect(center=(screen_x + self.cell_size // 2,
                                                    screen_y + self.cell_size // 2))
                    self.screen.blit(text, text_rect)
        
        elif cell_state == CellState.FLAGGED:
            # Рисуем флаг
            flag_points = [
                (screen_x + self.cell_size // 4, screen_y + self.cell_size // 4),
                (screen_x + 3 * self.cell_size // 4, screen_y + self.cell_size // 4),
                (screen_x + 3 * self.cell_size // 4, screen_y + self.cell_size // 2),
                (screen_x + self.cell_size // 4, screen_y + 3 * self.cell_size // 4)
            ]
            pygame.draw.polygon(self.screen, Colors.MINE_COLOR, flag_points)
            # Древко флага
            pygame.draw.line(self.screen, Colors.BLACK,
                           (screen_x + self.cell_size // 4, screen_y + self.cell_size // 4),
                           (screen_x + self.cell_size // 4, screen_y + 3 * self.cell_size // 4), 3)
        
        # Просвечивание мин в скрытых клетках во время тренировки
        if (is_training and self.show_mines_during_training and 
            not game.is_game_over() and 
            cell_state in [CellState.HIDDEN, CellState.FLAGGED] and 
            game.board[y, x]):  # Если в клетке есть мина
            
            # Создаём прозрачную поверхность для просвечивания мины
            transparent_surface = pygame.Surface((self.cell_size, self.cell_size), pygame.SRCALPHA)
            
            # Рисуем мину с очень низкой прозрачностью
            alpha = int(255 * self.mine_transparency * 0.7)  # Ещё более прозрачно для скрытых клеток
            transparent_color = (*Colors.MINE_COLOR, alpha)
            
            center = (self.cell_size // 2, self.cell_size // 2)
            radius = min(self.cell_size // 6, 8)  # Меньший радиус для скрытых мин
            pygame.draw.circle(transparent_surface, transparent_color, center, radius)
            
            # Накладываем прозрачную поверхность
            self.screen.blit(transparent_surface, (screen_x, screen_y))
    
    def draw_board(self, game: Minesweeper, highlighted_cell: Optional[Tuple[int, int]] = None, is_training: bool = False):
        """
        Отрисовка игрового поля
        
        Args:
            game: Экземпляр игры
            highlighted_cell: Координаты клетки для подсветки
            is_training: Флаг режима тренировки
        """
        offset_x, offset_y = self.calculate_board_position(game)
        
        for y in range(game.height):
            for x in range(game.width):
                screen_x = offset_x + x * self.cell_size
                screen_y = offset_y + y * self.cell_size
                
                highlight = bool(highlighted_cell and highlighted_cell == (x, y))
                self.draw_cell(x, y, game, screen_x, screen_y, highlight, is_training)
    
    def draw_ui(self, game: Minesweeper, episode: int = 0, 
                ai_stats: Optional[dict] = None):
        """
        Отрисовка пользовательского интерфейса
        
        Args:
            game: Экземпляр игры
            episode: Номер текущего эпизода
            ai_stats: Статистика ИИ
        """
        # Фон для UI
        ui_rect = pygame.Rect(0, 0, self.window_width, 90)
        pygame.draw.rect(self.screen, Colors.BACKGROUND, ui_rect)
        
        # Игровая информация
        game_info = game.get_game_info()
        
        # Заголовок
        title_text = self.font_large.render("Сапёр - ИИ Обучение", True, Colors.TEXT_COLOR)
        self.screen.blit(title_text, (10, 10))
        
        # Счётчики игры
        info_y = 50
        mines_text = f"Мины: {game_info['mines_remaining']}"
        moves_text = f"Ходы: {game_info['moves_count']}"
        progress_text = f"Прогресс: {game_info['progress']:.1%}"
        
        # Статус игры
        if game_info['game_state'] == GameState.WON:
            status_text = "ПОБЕДА!"
            status_color = (0, 255, 0)
        elif game_info['game_state'] == GameState.LOST:
            status_text = "ПОРАЖЕНИЕ"
            status_color = (255, 0, 0)
        else:
            status_text = "ИГРА"
            status_color = Colors.TEXT_COLOR
        
        # Отображение текста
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
            
            ai_x_positions = [500, 620]
            for i, text in enumerate(ai_texts):
                self.screen.blit(text, (ai_x_positions[i], ai_y))
    
    def draw_training_stats(self, stats: dict, x: int = 10, y: int = None):
        """
        Отрисовка статистики обучения
        
        Args:
            stats: Словарь со статистикой
            x, y: Позиция для отображения
        """
        if y is None:
            y = self.window_height - 100
            
        if not stats or not self.show_stats:
            return
        
        # Фон для статистики
        stats_rect = pygame.Rect(x, y, 300, 80)
        pygame.draw.rect(self.screen, Colors.LIGHT_GRAY, stats_rect)
        pygame.draw.rect(self.screen, Colors.BLACK, stats_rect, 2)
        
        # Заголовок
        title = self.font_small.render("Статистика обучения:", True, Colors.TEXT_COLOR)
        self.screen.blit(title, (x + 5, y + 5))
        
        # Статистика
        stats_y = y + 25
        if 'episode_rewards' in stats and stats['episode_rewards']:
            recent_rewards = stats['episode_rewards'][-10:]  # Последние 10 эпизодов
            avg_reward = sum(recent_rewards) / len(recent_rewards)
            reward_text = f"Средняя награда: {avg_reward:.1f}"
            
            reward_render = self.font_small.render(reward_text, True, Colors.TEXT_COLOR)
            self.screen.blit(reward_render, (x + 5, stats_y))
        
        if 'win_rate' in stats and stats['win_rate']:
            win_rate = stats['win_rate'][-1] if stats['win_rate'] else 0
            win_text = f"Процент побед: {win_rate:.1%}"
            
            win_render = self.font_small.render(win_text, True, Colors.TEXT_COLOR)
            self.screen.blit(win_render, (x + 5, stats_y + 20))
    
    def handle_click(self, pos: Tuple[int, int], game: Minesweeper) -> Optional[Tuple[int, int, str]]:
        """
        Обработка клика мыши на игровом поле
        
        Args:
            pos: Позиция клика (x, y)
            game: Экземпляр игры
            
        Returns:
            (x, y, action) координаты клетки и тип действия или None
        """
        offset_x, offset_y = self.calculate_board_position(game)
        click_x, click_y = pos
        
        # Проверяем, что клик в пределах игрового поля
        board_width = game.width * self.cell_size
        board_height = game.height * self.cell_size
        
        if (offset_x <= click_x <= offset_x + board_width and
            offset_y <= click_y <= offset_y + board_height):
            
            # Вычисляем координаты клетки
            cell_x = (click_x - offset_x) // self.cell_size
            cell_y = (click_y - offset_y) // self.cell_size
            
            # Проверяем границы
            if 0 <= cell_x < game.width and 0 <= cell_y < game.height:
                return cell_x, cell_y, 'reveal'  # По умолчанию reveal
        
        return None
    
    def update_animation(self):
        """Обновление анимации"""
        self.animation_time += 1
        if self.animation_time > 60:  # Сброс анимации через 1 секунду
            self.animation_time = 0
            self.last_explosion_pos = None
    
    def set_explosion(self, x: int, y: int):
        """
        Установка позиции взрыва для анимации
        
        Args:
            x, y: Координаты взорвавшейся мины
        """
        self.last_explosion_pos = (x, y)
        self.animation_time = 0
    
    def render_frame(self, game: Minesweeper, episode: int = 0, 
                    ai_stats: Optional[dict] = None, 
                    highlighted_cell: Optional[Tuple[int, int]] = None):
        """
        Отрисовка одного кадра
        
        Args:
            game: Экземпляр игры
            episode: Номер эпизода
            ai_stats: Статистика ИИ
            highlighted_cell: Клетка для подсветки
        """
        # Очистка экрана
        self.screen.fill(Colors.WHITE)
        
        # Отрисовка компонентов
        self.draw_ui(game, episode, ai_stats)
        self.draw_board(game, highlighted_cell)
        
        if ai_stats:
            self.draw_training_stats(ai_stats)
        
        # Обновление анимации
        self.update_animation()
        
        # Обновление экрана
        pygame.display.flip()
        self.clock.tick(self.fps)
    
    def quit(self):
        """Завершение работы рендерера"""
        pygame.quit()
    
    def toggle_stats_display(self):
        """Переключение отображения статистики"""
        self.show_stats = not self.show_stats
    
    def toggle_ai_thinking_display(self):
        """Переключение отображения мышления ИИ"""
        self.show_ai_thinking = not self.show_ai_thinking
    
    def render_frame_training(self, game: Minesweeper, episode: int = 0, 
                             ai_stats: Optional[dict] = None, 
                             highlighted_cell: Optional[Tuple[int, int]] = None):
        """
        Отрисовка кадра во время тренировки (с просвечиванием мин)
        
        Args:
            game: Экземпляр игры
            episode: Номер эпизода
            ai_stats: Статистика ИИ
            highlighted_cell: Выделенная клетка
        """
        # Очистка экрана
        self.screen.fill(Colors.WHITE)
        
        # Отрисовка компонентов с включённым режимом тренировки
        self.draw_ui(game, episode, ai_stats)
        self.draw_board(game, highlighted_cell, is_training=True)  # Включаем просвечивание мин
        
        if ai_stats:
            self.draw_training_stats(ai_stats)
        
        # Добавляем индикатор режима тренировки
        if self.show_mines_during_training:
            training_text = self.font_small.render("🔍 Мины просвечиваются", True, (255, 165, 0))
            self.screen.blit(training_text, (self.window_width - 200, 10))
        
        # Обновление анимации
        self.update_animation()
        
        # Обновление экрана
        pygame.display.flip()
        self.clock.tick(self.fps) 