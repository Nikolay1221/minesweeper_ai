"""
Pygame визуализация для коллаборативного обучения PAFG
Показывает в реальном времени процесс обучения с красивым интерфейсом
"""

import pygame
import numpy as np

# Принудительно устанавливаем Agg backend для matplotlib (без GUI, thread-safe)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_agg import FigureCanvasAgg
import matplotlib.patches as patches
from typing import Dict, List, Optional, Tuple
import time
from collections import deque
import threading
import queue

from game.minesweeper import Minesweeper, GameState
from ai.adaptive_training import AdaptiveTrainingSystem


class TrainingVisualizer:
    """Визуализатор процесса обучения"""
    
    def __init__(self, width: int = 1400, height: int = 900):
        pygame.init()
        self.width = width
        self.height = height
        self.screen = pygame.display.set_mode((width, height))
        pygame.display.set_caption("Minesweeper AI - Коллаборативное обучение PAFG")
        
        # Цвета
        self.colors = {
            'background': (15, 15, 20),
            'panel': (25, 25, 35),
            'border': (60, 60, 70),
            'text': (255, 255, 255),
            'text_dim': (150, 150, 150),
            'success': (46, 204, 113),
            'danger': (231, 76, 60),
            'warning': (241, 196, 15),
            'info': (52, 152, 219),
            'pafg': (155, 89, 182),
            'dqn': (26, 188, 156),
            'hybrid': (230, 126, 34),
            'cell_hidden': (70, 70, 80),
            'cell_revealed': (240, 240, 245),
            'cell_flagged': (231, 76, 60),
            'cell_mine': (192, 57, 43),
            'cell_number': (44, 62, 80)
        }
        
        # Шрифты
        self.fonts = {
            'title': pygame.font.Font(None, 32),
            'subtitle': pygame.font.Font(None, 24),
            'text': pygame.font.Font(None, 20),
            'small': pygame.font.Font(None, 16),
            'mono': pygame.font.Font(None, 18)
        }
        
        # Области экрана
        self.areas = {
            'game_board': pygame.Rect(20, 20, 400, 400),
            'stats_panel': pygame.Rect(440, 20, 360, 400),
            'progress_panel': pygame.Rect(820, 20, 360, 400),
            'charts_panel': pygame.Rect(20, 440, 780, 440),
            'controls_panel': pygame.Rect(820, 440, 360, 440)
        }
        
        # Состояние
        self.running = False
        self.paused = False
        self.training_system = None
        self.current_episode = 0
        self.episode_stats = {}
        self.training_stats = {
            'win_rates': deque(maxlen=1000),
            'rewards': deque(maxlen=1000),
            'strategy_usage': deque(maxlen=1000),
            'phase_transitions': []
        }
        
        # Очередь для обмена данными с потоком обучения
        self.data_queue = queue.Queue()
        self.training_thread = None
        
        # Параметры анимации
        self.animation_time = 0
        self.last_update = time.time()
        
        # Графики
        self.charts = {
            'win_rate': None,
            'strategy_usage': None,
            'phase_progress': None
        }
        
        # Кнопки
        self.buttons = {
            'start': pygame.Rect(840, 460, 100, 40),
            'pause': pygame.Rect(950, 460, 100, 40),
            'reset': pygame.Rect(1060, 460, 100, 40),
            'save': pygame.Rect(840, 510, 100, 40),
            'load': pygame.Rect(950, 510, 100, 40),
            'export': pygame.Rect(1060, 510, 100, 40)
        }
        
        self.button_states = {name: False for name in self.buttons.keys()}
    
    def start_training(self, config_path: str = "config.yaml"):
        """Начать обучение в отдельном потоке"""
        if self.training_thread and self.training_thread.is_alive():
            return
        
        self.training_system = AdaptiveTrainingSystem(config_path)
        self.training_thread = threading.Thread(
            target=self._training_worker,
            daemon=True
        )
        self.training_thread.start()
        self.running = True
        print("🚀 Обучение запущено в отдельном потоке")
    
    def _training_worker(self):
        """Рабочий поток для обучения"""
        try:
            # Переопределить методы для отправки данных в очередь
            original_train_episode = self.training_system.train_episode
            original_print_progress = self.training_system.print_progress
            
            def custom_train_episode(episode):
                episode_stats = original_train_episode(episode)
                
                # Отправить данные в очередь
                self.data_queue.put({
                    'type': 'episode_complete',
                    'episode': episode,
                    'stats': episode_stats,
                    'game_state': self.training_system.game.get_state_array().copy(),
                    'game_info': self.training_system.game.get_game_info(),
                    'phase': self.training_system.get_current_phase().name,
                    'training_stats': {
                        'win_rates': list(self.training_system.training_stats['episode_wins'][-100:]),
                        'rewards': list(self.training_system.training_stats['episode_rewards'][-100:]),
                        'learning_progress': self.training_system.training_stats['learning_progress'][-10:]
                    }
                })
                
                return episode_stats
            
            def custom_print_progress(episode, episode_stats):
                # Не печатать в консоль, данные уже в очереди
                pass
            
            # Заменить методы
            self.training_system.train_episode = custom_train_episode
            self.training_system.print_progress = custom_print_progress
            
            # Запустить обучение
            self.training_system.train(save_interval=500)
            
        except Exception as e:
            print(f"Ошибка в потоке обучения: {e}")
            self.data_queue.put({
                'type': 'error',
                'message': str(e)
            })
    
    def process_training_data(self):
        """Обработать данные из очереди обучения"""
        try:
            while not self.data_queue.empty():
                data = self.data_queue.get_nowait()
                
                if data['type'] == 'episode_complete':
                    self.current_episode = data['episode']
                    self.episode_stats = data['stats']
                    
                    # Обновить статистику
                    win_rate = np.mean(data['training_stats']['win_rates']) if data['training_stats']['win_rates'] else 0.0
                    self.training_stats['win_rates'].append(win_rate)
                    
                    avg_reward = np.mean(data['training_stats']['rewards']) if data['training_stats']['rewards'] else 0.0
                    self.training_stats['rewards'].append(avg_reward)
                    
                    # Обновить использование стратегий
                    strategy_counts = data['stats']['strategy_counts']
                    total_actions = sum(strategy_counts.values())
                    if total_actions > 0:
                        pafg_pct = strategy_counts.get('pafg', 0) / total_actions
                        dqn_pct = strategy_counts.get('dqn', 0) / total_actions
                        self.training_stats['strategy_usage'].append({
                            'pafg': pafg_pct,
                            'dqn': dqn_pct,
                            'other': 1.0 - pafg_pct - dqn_pct
                        })
                    
                    # Обновить графики
                    self.update_charts()
                
                elif data['type'] == 'error':
                    print(f"Ошибка обучения: {data['message']}")
                    self.running = False
                    
        except queue.Empty:
            pass
    
    def update_charts(self):
        """Обновить графики"""
        if not self.training_stats['win_rates']:
            return
        
        # График процента побед
        plt.style.use('dark_background')
        fig, ax = plt.subplots(figsize=(6, 2))
        fig.patch.set_facecolor('#191920')
        ax.set_facecolor('#191920')
        
        x = range(len(self.training_stats['win_rates']))
        ax.plot(x, self.training_stats['win_rates'], color='#2ecc71', linewidth=2)
        ax.set_title('Процент побед', color='white', fontsize=12)
        ax.set_xlabel('Эпизод', color='white')
        ax.set_ylabel('Win Rate', color='white')
        ax.tick_params(colors='white')
        ax.grid(True, alpha=0.3)
        
        # Конвертировать в Surface
        canvas = FigureCanvasAgg(fig)
        canvas.draw()
        # Используем buffer_rgba() вместо tostring_rgb() для совместимости
        buf = canvas.buffer_rgba()
        size = canvas.get_width_height()
        
        self.charts['win_rate'] = pygame.image.frombuffer(buf, size, 'RGBA')
        plt.close(fig)
        
        # График использования стратегий
        if self.training_stats['strategy_usage']:
            fig, ax = plt.subplots(figsize=(6, 2))
            fig.patch.set_facecolor('#191920')
            ax.set_facecolor('#191920')
            
            pafg_data = [item['pafg'] for item in self.training_stats['strategy_usage']]
            dqn_data = [item['dqn'] for item in self.training_stats['strategy_usage']]
            
            x = range(len(pafg_data))
            ax.plot(x, pafg_data, color='#9b59b6', linewidth=2, label='PAFG')
            ax.plot(x, dqn_data, color='#1abc9c', linewidth=2, label='DQN')
            ax.set_title('Использование стратегий', color='white', fontsize=12)
            ax.set_xlabel('Эпизод', color='white')
            ax.set_ylabel('Доля использования', color='white')
            ax.tick_params(colors='white')
            ax.legend()
            ax.grid(True, alpha=0.3)
            
            canvas = FigureCanvasAgg(fig)
            canvas.draw()
            # Используем buffer_rgba() вместо tostring_rgb() для совместимости
            buf = canvas.buffer_rgba()
            size = canvas.get_width_height()
            
            self.charts['strategy_usage'] = pygame.image.frombuffer(buf, size, 'RGBA')
            plt.close(fig)
    
    def draw_game_board(self):
        """Отрисовать игровое поле"""
        area = self.areas['game_board']
        
        # Фон панели
        pygame.draw.rect(self.screen, self.colors['panel'], area)
        pygame.draw.rect(self.screen, self.colors['border'], area, 2)
        
        # Заголовок
        title = self.fonts['subtitle'].render("Игровое поле", True, self.colors['text'])
        self.screen.blit(title, (area.x + 10, area.y + 10))
        
        # Если есть данные об игре, отрисовать поле
        if hasattr(self.training_system, 'game') and self.training_system:
            game = self.training_system.game
            game_info = game.get_game_info()
            
            # Размеры клеток
            board_area = pygame.Rect(area.x + 10, area.y + 40, area.width - 20, area.height - 80)
            cell_size = min(board_area.width // game.width, board_area.height // game.height)
            
            # Отрисовать клетки
            for y in range(game.height):
                for x in range(game.width):
                    cell_rect = pygame.Rect(
                        board_area.x + x * cell_size,
                        board_area.y + y * cell_size,
                        cell_size - 1,
                        cell_size - 1
                    )
                    
                    # Определить состояние клетки
                    from game.minesweeper import CellState
                    cell_state = game.cell_states[y, x]
                    
                    if cell_state == CellState.FLAGGED:
                        color = self.colors['cell_flagged']
                        text = "🚩"
                    elif cell_state == CellState.REVEALED:
                        if game.board[y, x]:  # Мина
                            color = self.colors['cell_mine']
                            text = "💣"
                        else:
                            color = self.colors['cell_revealed']
                            mine_count = game.neighbor_counts[y, x]
                            text = str(mine_count) if mine_count > 0 else ""
                    else:  # HIDDEN
                        color = self.colors['cell_hidden']
                        text = ""
                    
                    # Нарисовать клетку
                    pygame.draw.rect(self.screen, color, cell_rect)
                    pygame.draw.rect(self.screen, self.colors['border'], cell_rect, 1)
                    
                    # Нарисовать текст
                    if text:
                        text_color = self.colors['text'] if color == self.colors['cell_hidden'] else self.colors['cell_number']
                        text_surface = self.fonts['small'].render(text, True, text_color)
                        text_rect = text_surface.get_rect(center=cell_rect.center)
                        self.screen.blit(text_surface, text_rect)
            
            # Информация об игре
            info_y = board_area.bottom + 10
            info_text = f"Прогресс: {game_info['progress']:.1%} | Ходов: {game_info.get('moves', 0)}"
            info_surface = self.fonts['text'].render(info_text, True, self.colors['text'])
            self.screen.blit(info_surface, (area.x + 10, info_y))
    
    def draw_stats_panel(self):
        """Отрисовать панель статистики"""
        area = self.areas['stats_panel']
        
        # Фон панели
        pygame.draw.rect(self.screen, self.colors['panel'], area)
        pygame.draw.rect(self.screen, self.colors['border'], area, 2)
        
        # Заголовок
        title = self.fonts['subtitle'].render("Статистика обучения", True, self.colors['text'])
        self.screen.blit(title, (area.x + 10, area.y + 10))
        
        y_offset = 50
        
        # Текущий эпизод
        episode_text = f"Эпизод: {self.current_episode}"
        episode_surface = self.fonts['text'].render(episode_text, True, self.colors['text'])
        self.screen.blit(episode_surface, (area.x + 10, area.y + y_offset))
        y_offset += 30
        
        # Текущая фаза
        if self.training_system:
            phase = self.training_system.get_current_phase()
            phase_text = f"Фаза: {phase.name}"
            phase_surface = self.fonts['text'].render(phase_text, True, self.colors['info'])
            self.screen.blit(phase_surface, (area.x + 10, area.y + y_offset))
            y_offset += 20
            
            # Баланс стратегий в фазе
            balance_text = f"PAFG: {phase.pafg_weight:.1%} | DQN: {phase.dqn_weight:.1%}"
            balance_surface = self.fonts['small'].render(balance_text, True, self.colors['text_dim'])
            self.screen.blit(balance_surface, (area.x + 10, area.y + y_offset))
            y_offset += 30
        
        # Последний эпизод
        if self.episode_stats:
            result_color = self.colors['success'] if self.episode_stats.get('win', False) else self.colors['danger']
            result_text = "Победа" if self.episode_stats.get('win', False) else "Поражение"
            result_surface = self.fonts['text'].render(f"Результат: {result_text}", True, result_color)
            self.screen.blit(result_surface, (area.x + 10, area.y + y_offset))
            y_offset += 25
            
            # Количество ходов
            moves_text = f"Ходов: {self.episode_stats.get('moves', 0)}"
            moves_surface = self.fonts['text'].render(moves_text, True, self.colors['text'])
            self.screen.blit(moves_surface, (area.x + 10, area.y + y_offset))
            y_offset += 25
            
            # Награда
            reward_text = f"Награда: {self.episode_stats.get('reward', 0):.1f}"
            reward_surface = self.fonts['text'].render(reward_text, True, self.colors['text'])
            self.screen.blit(reward_surface, (area.x + 10, area.y + y_offset))
            y_offset += 30
            
            # Использование стратегий
            strategy_counts = self.episode_stats.get('strategy_counts', {})
            total_actions = sum(strategy_counts.values())
            
            if total_actions > 0:
                strategies_title = self.fonts['text'].render("Использование стратегий:", True, self.colors['text'])
                self.screen.blit(strategies_title, (area.x + 10, area.y + y_offset))
                y_offset += 25
                
                for strategy, count in strategy_counts.items():
                    if count > 0:
                        pct = count / total_actions * 100
                        color = {'pafg': self.colors['pafg'], 'dqn': self.colors['dqn']}.get(strategy, self.colors['text_dim'])
                        strategy_text = f"  {strategy.upper()}: {pct:.1f}%"
                        strategy_surface = self.fonts['small'].render(strategy_text, True, color)
                        self.screen.blit(strategy_surface, (area.x + 10, area.y + y_offset))
                        y_offset += 20
        
        # Общая статистика
        if self.training_stats['win_rates']:
            y_offset += 20
            overall_title = self.fonts['text'].render("Общая статистика:", True, self.colors['text'])
            self.screen.blit(overall_title, (area.x + 10, area.y + y_offset))
            y_offset += 25
            
            # Средний процент побед
            avg_win_rate = np.mean(list(self.training_stats['win_rates'])[-100:])
            win_rate_text = f"Процент побед: {avg_win_rate:.1%}"
            win_rate_surface = self.fonts['small'].render(win_rate_text, True, self.colors['success'])
            self.screen.blit(win_rate_surface, (area.x + 10, area.y + y_offset))
            y_offset += 20
            
            # Средняя награда
            avg_reward = np.mean(list(self.training_stats['rewards'])[-100:])
            reward_text = f"Средняя награда: {avg_reward:.1f}"
            reward_surface = self.fonts['small'].render(reward_text, True, self.colors['info'])
            self.screen.blit(reward_surface, (area.x + 10, area.y + y_offset))
    
    def draw_progress_panel(self):
        """Отрисовать панель прогресса"""
        area = self.areas['progress_panel']
        
        # Фон панели
        pygame.draw.rect(self.screen, self.colors['panel'], area)
        pygame.draw.rect(self.screen, self.colors['border'], area, 2)
        
        # Заголовок
        title = self.fonts['subtitle'].render("Прогресс обучения", True, self.colors['text'])
        self.screen.blit(title, (area.x + 10, area.y + 10))
        
        if not self.training_system:
            return
        
        # Общий прогресс
        progress = self.current_episode / self.training_system.total_episodes
        progress_rect = pygame.Rect(area.x + 10, area.y + 50, area.width - 20, 20)
        pygame.draw.rect(self.screen, self.colors['border'], progress_rect)
        
        fill_width = int(progress_rect.width * progress)
        if fill_width > 0:
            fill_rect = pygame.Rect(progress_rect.x, progress_rect.y, fill_width, progress_rect.height)
            pygame.draw.rect(self.screen, self.colors['info'], fill_rect)
        
        progress_text = f"Общий прогресс: {progress:.1%}"
        progress_surface = self.fonts['text'].render(progress_text, True, self.colors['text'])
        self.screen.blit(progress_surface, (area.x + 10, area.y + 75))
        
        # Прогресс текущей фазы
        current_phase = self.training_system.get_current_phase()
        phase_progress = (self.current_episode % current_phase.episodes) / current_phase.episodes
        
        phase_progress_rect = pygame.Rect(area.x + 10, area.y + 110, area.width - 20, 20)
        pygame.draw.rect(self.screen, self.colors['border'], phase_progress_rect)
        
        phase_fill_width = int(phase_progress_rect.width * phase_progress)
        if phase_fill_width > 0:
            phase_fill_rect = pygame.Rect(phase_progress_rect.x, phase_progress_rect.y, phase_fill_width, phase_progress_rect.height)
            pygame.draw.rect(self.screen, self.colors['pafg'], phase_fill_rect)
        
        phase_text = f"Фаза '{current_phase.name}': {phase_progress:.1%}"
        phase_surface = self.fonts['text'].render(phase_text, True, self.colors['text'])
        self.screen.blit(phase_surface, (area.x + 10, area.y + 135))
        
        # Описание фазы
        desc_surface = self.fonts['small'].render(current_phase.description, True, self.colors['text_dim'])
        self.screen.blit(desc_surface, (area.x + 10, area.y + 160))
        
        # Фазы обучения
        phases_title = self.fonts['text'].render("Фазы обучения:", True, self.colors['text'])
        self.screen.blit(phases_title, (area.x + 10, area.y + 190))
        
        y_offset = 215
        for i, phase in enumerate(self.training_system.learning_phases):
            is_current = i == self.training_system.current_phase
            is_completed = i < self.training_system.current_phase
            
            if is_current:
                color = self.colors['info']
                status = "▶ "
            elif is_completed:
                color = self.colors['success']
                status = "✓ "
            else:
                color = self.colors['text_dim']
                status = "○ "
            
            phase_text = f"{status}{phase.name}"
            phase_surface = self.fonts['small'].render(phase_text, True, color)
            self.screen.blit(phase_surface, (area.x + 15, area.y + y_offset))
            y_offset += 20
    
    def draw_charts_panel(self):
        """Отрисовать панель с графиками"""
        area = self.areas['charts_panel']
        
        # Фон панели
        pygame.draw.rect(self.screen, self.colors['panel'], area)
        pygame.draw.rect(self.screen, self.colors['border'], area, 2)
        
        # Заголовок
        title = self.fonts['subtitle'].render("Графики производительности", True, self.colors['text'])
        self.screen.blit(title, (area.x + 10, area.y + 10))
        
        # Отрисовать графики
        chart_y = area.y + 40
        
        if self.charts['win_rate']:
            win_rate_title = self.fonts['text'].render("Процент побед", True, self.colors['text'])
            self.screen.blit(win_rate_title, (area.x + 10, chart_y))
            self.screen.blit(self.charts['win_rate'], (area.x + 10, chart_y + 25))
            chart_y += 200
        
        if self.charts['strategy_usage']:
            strategy_title = self.fonts['text'].render("Использование стратегий", True, self.colors['text'])
            self.screen.blit(strategy_title, (area.x + 10, chart_y))
            self.screen.blit(self.charts['strategy_usage'], (area.x + 10, chart_y + 25))
    
    def draw_controls_panel(self):
        """Отрисовать панель управления"""
        area = self.areas['controls_panel']
        
        # Фон панели
        pygame.draw.rect(self.screen, self.colors['panel'], area)
        pygame.draw.rect(self.screen, self.colors['border'], area, 2)
        
        # Заголовок
        title = self.fonts['subtitle'].render("Управление", True, self.colors['text'])
        self.screen.blit(title, (area.x + 10, area.y + 10))
        
        # Кнопки
        button_texts = {
            'start': '▶ Старт',
            'pause': '⏸ Пауза',
            'reset': '🔄 Сброс',
            'save': '💾 Сохранить',
            'load': '📁 Загрузить',
            'export': '📊 Экспорт'
        }
        
        for name, button_rect in self.buttons.items():
            # Цвет кнопки
            if self.button_states[name]:
                color = self.colors['info']
            elif name == 'start' and self.running:
                color = self.colors['success']
            elif name == 'pause' and self.paused:
                color = self.colors['warning']
            else:
                color = self.colors['border']
            
            # Рисовать кнопку
            pygame.draw.rect(self.screen, color, button_rect)
            pygame.draw.rect(self.screen, self.colors['text'], button_rect, 2)
            
            # Текст кнопки
            text = button_texts[name]
            text_surface = self.fonts['small'].render(text, True, self.colors['text'])
            text_rect = text_surface.get_rect(center=button_rect.center)
            self.screen.blit(text_surface, text_rect)
        
        # Статус
        status_y = area.y + 120
        if self.running:
            status_text = "🟢 Обучение активно"
            status_color = self.colors['success']
        elif self.paused:
            status_text = "🟡 Обучение приостановлено"
            status_color = self.colors['warning']
        else:
            status_text = "🔴 Обучение остановлено"
            status_color = self.colors['danger']
        
        status_surface = self.fonts['text'].render(status_text, True, status_color)
        self.screen.blit(status_surface, (area.x + 10, status_y))
        
        # Время обучения
        if hasattr(self, 'training_start_time'):
            elapsed = time.time() - self.training_start_time
            time_text = f"Время: {elapsed // 60:.0f}:{elapsed % 60:.0f}"
            time_surface = self.fonts['text'].render(time_text, True, self.colors['text'])
            self.screen.blit(time_surface, (area.x + 10, status_y + 25))
    
    def handle_events(self):
        """Обработать события"""
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return False
            
            elif event.type == pygame.MOUSEBUTTONDOWN:
                if event.button == 1:  # Левая кнопка мыши
                    pos = pygame.mouse.get_pos()
                    
                    # Проверить нажатие на кнопки
                    for name, button_rect in self.buttons.items():
                        if button_rect.collidepoint(pos):
                            self.handle_button_click(name)
            
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_SPACE:
                    self.handle_button_click('pause')
                elif event.key == pygame.K_s:
                    self.handle_button_click('save')
                elif event.key == pygame.K_r:
                    self.handle_button_click('reset')
        
        return True
    
    def handle_button_click(self, button_name: str):
        """Обработать нажатие кнопки"""
        if button_name == 'start':
            if not self.running:
                self.start_training()
                self.training_start_time = time.time()
        
        elif button_name == 'pause':
            self.paused = not self.paused
        
        elif button_name == 'reset':
            self.running = False
            self.paused = False
            self.current_episode = 0
            self.episode_stats = {}
            self.training_stats = {
                'win_rates': deque(maxlen=1000),
                'rewards': deque(maxlen=1000),
                'strategy_usage': deque(maxlen=1000),
                'phase_transitions': []
            }
            if self.training_thread:
                self.training_thread.join(timeout=1.0)
        
        elif button_name == 'save':
            if self.training_system:
                self.training_system.save_model(self.current_episode)
        
        elif button_name == 'export':
            # Экспорт данных в CSV
            self.export_data()
    
    def export_data(self):
        """Экспортировать данные обучения"""
        if not self.training_stats['win_rates']:
            return
        
        import csv
        import datetime
        
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"training_data_{timestamp}.csv"
        
        with open(filename, 'w', newline='', encoding='utf-8') as csvfile:
            writer = csv.writer(csvfile)
            writer.writerow(['Episode', 'Win_Rate', 'Reward', 'PAFG_Usage', 'DQN_Usage'])
            
            for i, (win_rate, reward) in enumerate(zip(self.training_stats['win_rates'], self.training_stats['rewards'])):
                strategy_usage = self.training_stats['strategy_usage'][i] if i < len(self.training_stats['strategy_usage']) else {'pafg': 0, 'dqn': 0}
                writer.writerow([i, win_rate, reward, strategy_usage['pafg'], strategy_usage['dqn']])
        
        print(f"Данные экспортированы в {filename}")
    
    def run(self):
        """Запустить визуализатор"""
        clock = pygame.time.Clock()
        
        print("🎮 Визуализатор запущен")
        print("Управление:")
        print("  Пробел - пауза/возобновление")
        print("  S - сохранить модель")
        print("  R - сброс")
        
        while True:
            # Обработать события
            if not self.handle_events():
                break
            
            # Обработать данные обучения
            if self.running and not self.paused:
                self.process_training_data()
            
            # Очистить экран
            self.screen.fill(self.colors['background'])
            
            # Отрисовать все панели
            self.draw_game_board()
            self.draw_stats_panel()
            self.draw_progress_panel()
            self.draw_charts_panel()
            self.draw_controls_panel()
            
            # Обновить экран
            pygame.display.flip()
            clock.tick(30)  # 30 FPS
        
        # Остановить обучение
        self.running = False
        if self.training_thread:
            self.training_thread.join(timeout=2.0)
        
        pygame.quit()
        print("👋 Визуализатор завершен")


if __name__ == "__main__":
    visualizer = TrainingVisualizer()
    visualizer.run() 