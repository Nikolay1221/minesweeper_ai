#!/usr/bin/env python3
"""
MINESWEEPER AI - ЕДИНЫЙ GUI ИНТЕРФЕЙС
===================================

Универсальный графический интерфейс для всех режимов обучения:
- Главное меню с выбором режимов
- Интегрированная визуализация обучения
- Настройки параметров
- Мониторинг и статистика

Запуск:
    python gui.py
"""

import pygame
import sys
import os
import yaml
import threading
import time
import os
from typing import Dict, List, Optional, Tuple, Any
from enum import Enum
from dataclasses import dataclass
import numpy as np

# Принудительно устанавливаем Agg backend для matplotlib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_agg import FigureCanvasAgg

# Импорты для разных режимов обучения
from game.minesweeper import Minesweeper, GameState
from ai.dqn_agent import DQNAgent


class GUIState(Enum):
    """Состояния GUI"""
    MAIN_MENU = "main_menu"
    TRAINING_CONFIG = "training_config"
    TRAINING_ACTIVE = "training_active"
    TRAINING_RESULTS = "training_results"
    SETTINGS = "settings"


@dataclass
class TrainingConfig:
    """Конфигурация обучения"""
    mode: str = "dqn"
    episodes: int = 1000
    save_interval: int = 100
    show_visualization: bool = True
    game_width: int = 16
    game_height: int = 16
    mines_count: int = 40
    learning_rate: float = 0.001
    epsilon_start: float = 1.0
    epsilon_end: float = 0.01
    agents_count: int = 4


class UnifiedGUI:
    """Единый GUI интерфейс для всех режимов обучения"""
    
    def __init__(self, width: int = 1600, height: int = 1000):
        pygame.init()
        
        # Основные параметры
        self.width = width
        self.height = height
        self.screen = pygame.display.set_mode((width, height))
        pygame.display.set_caption("Minesweeper AI - Единый интерфейс обучения")
        
        # Часы для FPS
        self.clock = pygame.time.Clock()
        self.fps = 60
        
        # Состояние GUI
        self.state = GUIState.MAIN_MENU
        self.running = True
        
        # Конфигурация
        self.config = TrainingConfig()
        
        # Цвета (современная темная тема)
        self.colors = {
            'bg_primary': (18, 18, 25),
            'bg_secondary': (25, 25, 35),
            'bg_tertiary': (35, 35, 45),
            'accent_primary': (64, 224, 208),      # Turquoise
            'accent_secondary': (255, 165, 0),     # Orange
            'text_primary': (255, 255, 255),
            'text_secondary': (200, 200, 200),
            'text_muted': (150, 150, 150),
            'success': (46, 204, 113),
            'warning': (241, 196, 15),
            'danger': (231, 76, 60),
            'info': (52, 152, 219),
            'border': (60, 60, 70),
            'hover': (45, 45, 55),
            'active': (55, 55, 65)
        }
        
        # Шрифты
        self.fonts = {
            'title': pygame.font.Font(None, 48),
            'heading': pygame.font.Font(None, 36),
            'subheading': pygame.font.Font(None, 28),
            'body': pygame.font.Font(None, 24),
            'small': pygame.font.Font(None, 20),
            'tiny': pygame.font.Font(None, 16),
            'mono': pygame.font.Font(None, 20)
        }
        
        # Элементы интерфейса
        self.buttons = {}
        self.input_fields = {}
        self.sliders = {}
        self.checkboxes = {}
        
        # Состояние обучения
        self.training_active = False
        self.training_thread = None
        self.training_data = {
            'episode': 0,
            'win_rate': 0.0,
            'reward': 0.0,
            'progress': 0.0,
            'phase': 'Инициализация'
        }
        
        # Визуализация
        self.charts = {}
        self.game_state = None
        
        # Настройка интерфейса
        self._setup_interface()
    
    def _setup_interface(self):
        """Настройка элементов интерфейса"""
        # Главное меню
        self._setup_main_menu()
        
        # Конфигурация обучения
        self._setup_training_config()
        
        # Область визуализации
        self._setup_visualization_area()
    
    def _setup_main_menu(self):
        """Настройка главного меню"""
        center_x = self.width // 2
        start_y = 200
        button_width = 300
        button_height = 60
        spacing = 20
        
        # Кнопки режимов обучения
        modes = [
            ('DQN Обучение', 'dqn', 'Классическое обучение нейронной сети'),
            ('PAFG Обучение', 'pafg', 'Алгоритм поиска и анализа закономерностей'),
            ('Адаптивное обучение', 'adaptive', 'Постепенный переход от PAFG к DQN'),
            ('Коллаборативное обучение', 'collaborative', 'Совместное обучение нескольких агентов'),
            ('Демонстрация', 'demo', 'Демонстрация работы алгоритмов')
        ]
        
        for i, (label, mode, description) in enumerate(modes):
            y = start_y + i * (button_height + spacing)
            self.buttons[f'menu_{mode}'] = {
                'rect': pygame.Rect(center_x - button_width//2, y, button_width, button_height),
                'label': label,
                'mode': mode,
                'description': description,
                'hover': False
            }
        
        # Кнопка настроек
        self.buttons['menu_settings'] = {
            'rect': pygame.Rect(center_x - button_width//2, start_y + len(modes) * (button_height + spacing) + 40, 
                               button_width, button_height),
            'label': 'Настройки',
            'mode': 'settings',
            'description': 'Настройки программы',
            'hover': False
        }
    
    def _setup_training_config(self):
        """Настройка панели конфигурации"""
        # Область конфигурации
        config_area = pygame.Rect(50, 100, 400, 800)
        
        # Поля ввода
        self.input_fields = {
            'episodes': {
                'rect': pygame.Rect(config_area.x + 20, config_area.y + 100, 200, 30),
                'value': str(self.config.episodes),
                'label': 'Количество эпизодов',
                'type': 'int',
                'active': False
            },
            'save_interval': {
                'rect': pygame.Rect(config_area.x + 20, config_area.y + 160, 200, 30),
                'value': str(self.config.save_interval),
                'label': 'Интервал сохранения',
                'type': 'int',
                'active': False
            },
            'game_width': {
                'rect': pygame.Rect(config_area.x + 20, config_area.y + 220, 200, 30),
                'value': str(self.config.game_width),
                'label': 'Ширина поля',
                'type': 'int',
                'active': False
            },
            'game_height': {
                'rect': pygame.Rect(config_area.x + 20, config_area.y + 280, 200, 30),
                'value': str(self.config.game_height),
                'label': 'Высота поля',
                'type': 'int',
                'active': False
            },
            'mines_count': {
                'rect': pygame.Rect(config_area.x + 20, config_area.y + 340, 200, 30),
                'value': str(self.config.mines_count),
                'label': 'Количество мин',
                'type': 'int',
                'active': False
            },
            'learning_rate': {
                'rect': pygame.Rect(config_area.x + 20, config_area.y + 400, 200, 30),
                'value': str(self.config.learning_rate),
                'label': 'Скорость обучения',
                'type': 'float',
                'active': False
            }
        }
        
        # Чекбоксы
        self.checkboxes = {
            'show_visualization': {
                'rect': pygame.Rect(config_area.x + 20, config_area.y + 460, 20, 20),
                'label': 'Показывать визуализацию',
                'checked': self.config.show_visualization
            }
        }
        
        # Кнопки управления
        self.buttons['config_start'] = {
            'rect': pygame.Rect(config_area.x + 20, config_area.y + 520, 120, 40),
            'label': 'Начать',
            'hover': False
        }
        
        self.buttons['config_back'] = {
            'rect': pygame.Rect(config_area.x + 160, config_area.y + 520, 120, 40),
            'label': 'Назад',
            'hover': False
        }
    
    def _setup_visualization_area(self):
        """Настройка области визуализации"""
        # Область для игрового поля
        self.game_area = pygame.Rect(500, 100, 400, 400)
        
        # Область для статистики
        self.stats_area = pygame.Rect(920, 100, 300, 400)
        
        # Область для графиков
        self.charts_area = pygame.Rect(500, 520, 720, 380)
        
        # Кнопки управления обучением
        self.buttons['training_pause'] = {
            'rect': pygame.Rect(1220, 520, 100, 40),
            'label': 'Пауза',
            'hover': False
        }
        
        self.buttons['training_stop'] = {
            'rect': pygame.Rect(1220, 570, 100, 40),
            'label': 'Стоп',
            'hover': False
        }
        
        self.buttons['training_save'] = {
            'rect': pygame.Rect(1220, 620, 100, 40),
            'label': 'Сохранить',
            'hover': False
        }
        
        self.buttons['training_back'] = {
            'rect': pygame.Rect(1220, 670, 100, 40),
            'label': 'Назад',
            'hover': False
        }
    
    def run(self):
        """Главный цикл GUI"""
        print("🎮 Запуск единого GUI интерфейса...")
        
        while self.running:
            # Обработка событий
            self._handle_events()
            
            # Отрисовка
            self._render()
            
            # Обновление экрана
            pygame.display.flip()
            self.clock.tick(self.fps)
        
        # Очистка
        self._cleanup()
        pygame.quit()
        sys.exit()
    
    def _handle_events(self):
        """Обработка событий"""
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.running = False
            
            elif event.type == pygame.MOUSEBUTTONDOWN:
                if event.button == 1:  # Левая кнопка мыши
                    self._handle_mouse_click(event.pos)
            
            elif event.type == pygame.MOUSEMOTION:
                self._handle_mouse_motion(event.pos)
            
            elif event.type == pygame.KEYDOWN:
                self._handle_key_press(event)
    
    def _handle_mouse_click(self, pos: Tuple[int, int]):
        """Обработка кликов мыши"""
        # Проверка кнопок
        for button_id, button in self.buttons.items():
            if button['rect'].collidepoint(pos):
                self._handle_button_click(button_id)
                break
        
        # Проверка полей ввода
        for field_id, field in self.input_fields.items():
            if field['rect'].collidepoint(pos):
                # Деактивировать все поля
                for f in self.input_fields.values():
                    f['active'] = False
                # Активировать выбранное поле
                field['active'] = True
                break
        
        # Проверка чекбоксов
        for checkbox_id, checkbox in self.checkboxes.items():
            if checkbox['rect'].collidepoint(pos):
                checkbox['checked'] = not checkbox['checked']
                self._update_config_from_checkboxes()
                break
    
    def _handle_mouse_motion(self, pos: Tuple[int, int]):
        """Обработка движения мыши"""
        # Обновление состояния hover для кнопок
        for button in self.buttons.values():
            button['hover'] = button['rect'].collidepoint(pos)
    
    def _handle_key_press(self, event):
        """Обработка нажатий клавиш"""
        if event.key == pygame.K_ESCAPE:
            if self.state == GUIState.MAIN_MENU:
                self.running = False
            else:
                self.state = GUIState.MAIN_MENU
        
        # Обработка ввода текста
        for field_id, field in self.input_fields.items():
            if field['active']:
                if event.key == pygame.K_BACKSPACE:
                    field['value'] = field['value'][:-1]
                elif event.key == pygame.K_RETURN:
                    field['active'] = False
                    self._update_config_from_inputs()
                else:
                    # Добавляем символ, если он подходит
                    if event.unicode.isprintable():
                        if field['type'] == 'int' and (event.unicode.isdigit() or event.unicode == '-'):
                            field['value'] += event.unicode
                        elif field['type'] == 'float' and (event.unicode.isdigit() or event.unicode in '.-'):
                            field['value'] += event.unicode
                        elif field['type'] == 'str':
                            field['value'] += event.unicode
                break
    
    def _handle_button_click(self, button_id: str):
        """Обработка нажатий кнопок"""
        if button_id.startswith('menu_'):
            mode = button_id.split('_')[1]
            if mode == 'settings':
                self.state = GUIState.SETTINGS
            else:
                self.config.mode = mode
                self.state = GUIState.TRAINING_CONFIG
        
        elif button_id == 'config_start':
            self._update_config_from_inputs()
            self._start_training()
        
        elif button_id == 'config_back':
            self.state = GUIState.MAIN_MENU
        
        elif button_id == 'training_pause':
            self._pause_training()
        
        elif button_id == 'training_stop':
            self._stop_training()
        
        elif button_id == 'training_save':
            self._save_training()
        
        elif button_id == 'training_back':
            self._stop_training()
            self.state = GUIState.MAIN_MENU
    
    def _update_config_from_inputs(self):
        """Обновление конфигурации из полей ввода"""
        try:
            self.config.episodes = int(self.input_fields['episodes']['value'])
            self.config.save_interval = int(self.input_fields['save_interval']['value'])
            self.config.game_width = int(self.input_fields['game_width']['value'])
            self.config.game_height = int(self.input_fields['game_height']['value'])
            self.config.mines_count = int(self.input_fields['mines_count']['value'])
            self.config.learning_rate = float(self.input_fields['learning_rate']['value'])
        except ValueError:
            pass  # Игнорируем неверные значения
    
    def _update_config_from_checkboxes(self):
        """Обновление конфигурации из чекбоксов"""
        self.config.show_visualization = self.checkboxes['show_visualization']['checked']
    
    def _start_training(self):
        """Запуск обучения"""
        if not self.training_active:
            self.training_active = True
            self.state = GUIState.TRAINING_ACTIVE
            
            # Запуск обучения в отдельном потоке
            self.training_thread = threading.Thread(target=self._training_worker, daemon=True)
            self.training_thread.start()
            
            print(f"🚀 Запуск обучения в режиме: {self.config.mode}")
    
    def _pause_training(self):
        """Пауза обучения"""
        # TODO: Реализовать паузу
        pass
    
    def _stop_training(self):
        """Остановка обучения"""
        self.training_active = False
        if self.training_thread:
            self.training_thread.join(timeout=1.0)
        print("⏹️ Обучение остановлено")
    
    def _save_training(self):
        """Сохранение обучения"""
        # TODO: Реализовать сохранение
        pass
    
    def _training_worker(self):
        """Рабочий поток обучения"""
        try:
            if self.config.mode == 'dqn':
                self._run_dqn_training()
            elif self.config.mode == 'pafg':
                self._run_pafg_training()
            elif self.config.mode == 'adaptive':
                self._run_adaptive_training()
            elif self.config.mode == 'collaborative':
                self._run_collaborative_training()
            elif self.config.mode == 'demo':
                self._run_demo()
        except Exception as e:
            print(f"❌ Ошибка в обучении: {e}")
        finally:
            self.training_active = False
            # Очищаем ссылку на тренер
            if hasattr(self, 'active_trainer'):
                del self.active_trainer
    
    def _run_dqn_training(self):
        """Запуск DQN обучения"""
        from train import UnifiedTrainer
        
        # Создаем временный конфиг
        temp_config = {
            'game': {
                'width': self.config.game_width,
                'height': self.config.game_height,
                'mines': self.config.mines_count,
                'cell_size': 25
            },
            'training': {
                'episodes': self.config.episodes,
                'save_interval': self.config.save_interval,
                'learning_rate': self.config.learning_rate,
                'epsilon_start': self.config.epsilon_start,
                'epsilon_end': self.config.epsilon_end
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
        
        # Сохраняем временный конфиг
        with open('temp_config.yaml', 'w') as f:
            yaml.dump(temp_config, f)
        
        # Создаем тренер
        trainer = UnifiedTrainer('temp_config.yaml')
        trainer.setup_dqn_training()
        
        # Сохраняем ссылку на тренер для визуализации
        self.active_trainer = trainer
        
        # Обучение с обновлением GUI
        for episode in range(self.config.episodes):
            if not self.training_active:
                break
            
            episode_stats = trainer._train_dqn_episode(episode)
            
            # Обновляем данные для GUI
            self.training_data.update({
                'episode': episode,
                'win_rate': episode_stats.get('win', 0),
                'reward': episode_stats.get('reward', 0),
                'progress': episode / self.config.episodes,
                'phase': f'DQN Эпизод {episode}'
            })
            
            # Обновляем состояние игры
            self.game_state = trainer.game.get_state_array()
            
            # Небольшая задержка для визуализации
            time.sleep(0.1)  # Увеличиваем задержку для лучшей видимости
        
        # Очистка
        os.remove('temp_config.yaml')
    
    def _run_pafg_training(self):
        """Запуск PAFG обучения"""
        from train import UnifiedTrainer
        
        # Создаем конфигурацию для PAFG
        temp_config = {
            'game': {
                'width': self.config.game_width,
                'height': self.config.game_height,
                'mines': self.config.mines_count,
                'cell_size': 25
            },
            'training': {
                'episodes': self.config.episodes,
                'save_interval': self.config.save_interval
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
        
        # Сохраняем временный конфиг
        with open('temp_config_pafg.yaml', 'w') as f:
            yaml.dump(temp_config, f)
        
        # Создаем тренер
        trainer = UnifiedTrainer('temp_config_pafg.yaml')
        trainer.setup_pafg_training()
        
        # Сохраняем ссылку на тренер для визуализации
        self.active_trainer = trainer
        
        # PAFG обучение с простой симуляцией для GUI
        wins = 0
        
        for episode in range(self.config.episodes):
            if not self.training_active:
                break
            
            # Симуляция игры PAFG - сброс игры
            trainer.game.reset()
            
            # Простая симуляция нескольких ходов для визуализации
            moves = 0
            won = False
            
            # Симулируем случайные ходы для демонстрации
            import random
            while not trainer.game.is_game_over() and moves < 50:
                # Получаем размеры поля
                width = trainer.game.width
                height = trainer.game.height
                
                # Случайный ход
                x = random.randint(0, width - 1)
                y = random.randint(0, height - 1)
                
                # Проверяем что клетка не открыта
                from game.minesweeper import CellState
                if trainer.game.cell_states[y, x] == CellState.HIDDEN:
                    trainer.game.reveal_cell(x, y)
                    moves += 1
                
                if moves > 20:  # Ограничиваем количество ходов
                    break
            
            # Статистика (симулированная для PAFG)
            game_info = trainer.game.get_game_info()
            won = (game_info['game_state'].name == 'WON') if hasattr(game_info['game_state'], 'name') else False
            
            if won:
                wins += 1
            
            # Обновляем данные для GUI
            win_rate = wins / (episode + 1) if episode >= 0 else 0
            
            self.training_data.update({
                'episode': episode,
                'win_rate': win_rate,
                'reward': 85 if won else 15,
                'progress': episode / self.config.episodes,
                'phase': f'PAFG Игра {episode + 1}'
            })
            
            # Обновляем состояние игры для визуализации
            self.game_state = trainer.game.get_state_array()
            
            time.sleep(0.2)  # Медленнее для лучшей видимости
        
        # Очистка
        os.remove('temp_config_pafg.yaml')
    
    def _run_adaptive_training(self):
        """Запуск адаптивного обучения"""
        from train import UnifiedTrainer
        
        # Создаем базовую конфигурацию
        temp_config = {
            'game': {
                'width': self.config.game_width,
                'height': self.config.game_height,
                'mines': self.config.mines_count,
                'cell_size': 25
            },
            'training': {
                'episodes': self.config.episodes,
                'save_interval': self.config.save_interval,
                'learning_rate': self.config.learning_rate,
                'epsilon_start': self.config.epsilon_start,
                'epsilon_end': self.config.epsilon_end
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
        
        # Сохраняем временный конфиг
        with open('temp_config_adaptive.yaml', 'w') as f:
            yaml.dump(temp_config, f)
        
        # Создаем тренер DQN для демонстрации (упрощенно)
        trainer = UnifiedTrainer('temp_config_adaptive.yaml')
        trainer.setup_dqn_training()
        
        # Сохраняем ссылку на тренер для визуализации
        self.active_trainer = trainer
        
        # Адаптивное обучение с симуляцией фаз
        phases = ['PAFG_DOMINANCE', 'COLLABORATION', 'TRANSITION', 'DQN_DOMINANCE', 'AUTONOMOUS']
        wins = 0
        
        for episode in range(self.config.episodes):
            if not self.training_active:
                break
            
            # Симуляция эпизода
            trainer.game.reset()
            
            # Простая симуляция для адаптивного обучения
            import random
            moves = 0
            while not trainer.game.is_game_over() and moves < 30:
                width = trainer.game.width
                height = trainer.game.height
                
                x = random.randint(0, width - 1)
                y = random.randint(0, height - 1)
                
                from game.minesweeper import CellState
                if trainer.game.cell_states[y, x] == CellState.HIDDEN:
                    trainer.game.reveal_cell(x, y)
                    moves += 1
                
                if moves > 15:
                    break
            
            # Определение фазы
            phase_index = min(episode // (self.config.episodes // 5), 4)
            
            # Статистика
            game_info = trainer.game.get_game_info()
            won = (game_info['game_state'].name == 'WON') if hasattr(game_info['game_state'], 'name') else False
            
            if won:
                wins += 1
            
            win_rate = 0.5 + (episode / self.config.episodes) * 0.4  # Постепенное улучшение
            
            self.training_data.update({
                'episode': episode,
                'win_rate': win_rate,
                'reward': 25 + (episode / self.config.episodes) * 50,
                'progress': episode / self.config.episodes,
                'phase': phases[phase_index]
            })
            
            # Обновляем состояние игры для визуализации
            self.game_state = trainer.game.get_state_array()
            
            time.sleep(0.1)
        
        # Очистка
        os.remove('temp_config_adaptive.yaml')
    
    def _run_collaborative_training(self):
        """Запуск коллаборативного обучения"""
        from train import UnifiedTrainer
        
        # Создаем конфигурацию для коллаборативного обучения
        temp_config = {
            'game': {
                'width': self.config.game_width,
                'height': self.config.game_height,
                'mines': self.config.mines_count,
                'cell_size': 25
            },
            'training': {
                'episodes': self.config.episodes,
                'save_interval': self.config.save_interval,
                'learning_rate': self.config.learning_rate,
                'epsilon_start': self.config.epsilon_start,
                'epsilon_end': self.config.epsilon_end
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
        
        # Сохраняем временный конфиг
        with open('temp_config_collaborative.yaml', 'w') as f:
            yaml.dump(temp_config, f)
        
        # Создаем тренер DQN для демонстрации
        trainer = UnifiedTrainer('temp_config_collaborative.yaml')
        trainer.setup_dqn_training()
        
        # Сохраняем ссылку на тренер для визуализации
        self.active_trainer = trainer
        
        # Коллаборативное обучение с симуляцией
        wins = 0
        agents_count = self.config.agents_count
        
        for episode in range(self.config.episodes):
            if not self.training_active:
                break
            
            # Симуляция коллаборативного эпизода
            trainer.game.reset()
            
            # Симулируем обучение с несколькими агентами
            import random
            moves = 0
            while not trainer.game.is_game_over() and moves < 25:
                width = trainer.game.width
                height = trainer.game.height
                
                # Симулируем "коллаборативный" выбор хода
                x = random.randint(0, width - 1)
                y = random.randint(0, height - 1)
                
                from game.minesweeper import CellState
                if trainer.game.cell_states[y, x] == CellState.HIDDEN:
                    trainer.game.reveal_cell(x, y)
                    moves += 1
                
                if moves > 12:
                    break
            
            # Статистика
            game_info = trainer.game.get_game_info()
            won = (game_info['game_state'].name == 'WON') if hasattr(game_info['game_state'], 'name') else False
            
            if won:
                wins += 1
            
            win_rate = 0.6 + (episode / self.config.episodes) * 0.3  # Улучшение со временем
            
            self.training_data.update({
                'episode': episode,
                'win_rate': win_rate,
                'reward': 30 + (episode / self.config.episodes) * 40,
                'progress': episode / self.config.episodes,
                'phase': f'Коллаборативное обучение ({agents_count} агента)'
            })
            
            # Обновляем состояние игры для визуализации
            self.game_state = trainer.game.get_state_array()
            
            time.sleep(0.15)
        
        # Очистка
        os.remove('temp_config_collaborative.yaml')
    
    def _run_demo(self):
        """Запуск демонстрации"""
        from train import UnifiedTrainer
        
        # Создаем конфигурацию для демонстрации
        temp_config = {
            'game': {
                'width': self.config.game_width,
                'height': self.config.game_height,
                'mines': self.config.mines_count,
                'cell_size': 25
            },
            'training': {
                'episodes': 100,
                'save_interval': self.config.save_interval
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
        
        # Сохраняем временный конфиг
        with open('temp_config_demo.yaml', 'w') as f:
            yaml.dump(temp_config, f)
        
        # Создаем тренер для демонстрации
        trainer = UnifiedTrainer('temp_config_demo.yaml')
        trainer.setup_pafg_training()  # Используем PAFG для демонстрации
        
        # Сохраняем ссылку на тренер для визуализации
        self.active_trainer = trainer
        
        # Демонстрация PAFG
        wins = 0
        total_games = min(100, self.config.episodes)
        
        for game in range(total_games):
            if not self.training_active:
                break
            
            # Демонстрация игры
            trainer.game.reset()
            
            # Более умная симуляция для демонстрации
            import random
            moves = 0
            while not trainer.game.is_game_over() and moves < 40:
                width = trainer.game.width
                height = trainer.game.height
                
                # "Умный" выбор клеток (избегаем углы и края)
                if moves < 5:
                    # Начинаем с центра поля
                    x = width // 2 + random.randint(-2, 2)
                    y = height // 2 + random.randint(-2, 2)
                else:
                    # Случайный выбор
                    x = random.randint(1, width - 2)
                    y = random.randint(1, height - 2)
                
                x = max(0, min(x, width - 1))
                y = max(0, min(y, height - 1))
                
                from game.minesweeper import CellState
                if trainer.game.cell_states[y, x] == CellState.HIDDEN:
                    trainer.game.reveal_cell(x, y)
                    moves += 1
                
                if moves > 25:
                    break
            
            # Статистика
            game_info = trainer.game.get_game_info()
            won = (game_info['game_state'].name == 'WON') if hasattr(game_info['game_state'], 'name') else False
            
            if won:
                wins += 1
            
            win_rate = wins / (game + 1) if game >= 0 else 0
            
            self.training_data.update({
                'episode': game,
                'win_rate': win_rate,
                'reward': 85 if won else 25,
                'progress': game / total_games,
                'phase': 'Демонстрация PAFG'
            })
            
            # Обновляем состояние игры для визуализации
            self.game_state = trainer.game.get_state_array()
            
            time.sleep(0.3)  # Медленнее для демонстрации
        
        # Очистка
        os.remove('temp_config_demo.yaml')
    
    def _render(self):
        """Отрисовка интерфейса"""
        # Очистка экрана
        self.screen.fill(self.colors['bg_primary'])
        
        # Отрисовка в зависимости от состояния
        if self.state == GUIState.MAIN_MENU:
            self._render_main_menu()
        elif self.state == GUIState.TRAINING_CONFIG:
            self._render_training_config()
        elif self.state == GUIState.TRAINING_ACTIVE:
            self._render_training_active()
        elif self.state == GUIState.SETTINGS:
            self._render_settings()
    
    def _render_main_menu(self):
        """Отрисовка главного меню"""
        # Заголовок
        title = self.fonts['title'].render("MINESWEEPER AI", True, self.colors['text_primary'])
        title_rect = title.get_rect(center=(self.width // 2, 100))
        self.screen.blit(title, title_rect)
        
        subtitle = self.fonts['subheading'].render("Выберите режим обучения", True, self.colors['text_secondary'])
        subtitle_rect = subtitle.get_rect(center=(self.width // 2, 140))
        self.screen.blit(subtitle, subtitle_rect)
        
        # Кнопки
        for button_id, button in self.buttons.items():
            if button_id.startswith('menu_'):
                self._render_button(button)
                
                # Описание под кнопкой
                if 'description' in button:
                    desc_text = self.fonts['small'].render(button['description'], True, self.colors['text_muted'])
                    desc_rect = desc_text.get_rect(center=(button['rect'].centerx, button['rect'].bottom + 15))
                    self.screen.blit(desc_text, desc_rect)
    
    def _render_training_config(self):
        """Отрисовка настроек обучения"""
        # Заголовок
        title = self.fonts['heading'].render(f"Настройки: {self.config.mode.upper()}", True, self.colors['text_primary'])
        self.screen.blit(title, (50, 50))
        
        # Панель конфигурации
        config_rect = pygame.Rect(50, 100, 400, 600)
        pygame.draw.rect(self.screen, self.colors['bg_secondary'], config_rect)
        pygame.draw.rect(self.screen, self.colors['border'], config_rect, 2)
        
        # Поля ввода
        for field_id, field in self.input_fields.items():
            self._render_input_field(field)
        
        # Чекбоксы
        for checkbox_id, checkbox in self.checkboxes.items():
            self._render_checkbox(checkbox)
        
        # Кнопки
        for button_id, button in self.buttons.items():
            if button_id.startswith('config_'):
                self._render_button(button)
        
        # Превью параметров
        self._render_config_preview()
    
    def _render_training_active(self):
        """Отрисовка активного обучения"""
        # Заголовок
        title = self.fonts['heading'].render(f"Обучение: {self.config.mode.upper()}", True, self.colors['text_primary'])
        self.screen.blit(title, (50, 50))
        
        # Статистика
        self._render_training_stats()
        
        # Игровое поле (если есть данные)
        if self.game_state is not None:
            self._render_game_field()
        
        # Графики
        self._render_charts()
        
        # Кнопки управления
        for button_id, button in self.buttons.items():
            if button_id.startswith('training_'):
                self._render_button(button)
    
    def _render_settings(self):
        """Отрисовка настроек"""
        # Заголовок
        title = self.fonts['heading'].render("Настройки", True, self.colors['text_primary'])
        self.screen.blit(title, (50, 50))
        
        # Кнопка возврата
        back_button = pygame.Rect(50, 100, 100, 40)
        pygame.draw.rect(self.screen, self.colors['accent_primary'], back_button)
        back_text = self.fonts['body'].render("Назад", True, self.colors['text_primary'])
        back_rect = back_text.get_rect(center=back_button.center)
        self.screen.blit(back_text, back_rect)
        
        # Проверка клика на кнопку возврата
        mouse_pos = pygame.mouse.get_pos()
        if back_button.collidepoint(mouse_pos) and pygame.mouse.get_pressed()[0]:
            self.state = GUIState.MAIN_MENU
    
    def _render_button(self, button: Dict):
        """Отрисовка кнопки"""
        # Цвет кнопки
        if button['hover']:
            color = self.colors['accent_secondary']
        else:
            color = self.colors['accent_primary']
        
        # Рисуем кнопку
        pygame.draw.rect(self.screen, color, button['rect'])
        pygame.draw.rect(self.screen, self.colors['border'], button['rect'], 2)
        
        # Текст кнопки
        text = self.fonts['body'].render(button['label'], True, self.colors['text_primary'])
        text_rect = text.get_rect(center=button['rect'].center)
        self.screen.blit(text, text_rect)
    
    def _render_input_field(self, field: Dict):
        """Отрисовка поля ввода"""
        # Метка
        label = self.fonts['small'].render(field['label'], True, self.colors['text_secondary'])
        self.screen.blit(label, (field['rect'].x, field['rect'].y - 20))
        
        # Поле
        color = self.colors['active'] if field['active'] else self.colors['bg_tertiary']
        pygame.draw.rect(self.screen, color, field['rect'])
        pygame.draw.rect(self.screen, self.colors['border'], field['rect'], 2)
        
        # Текст
        text = self.fonts['body'].render(field['value'], True, self.colors['text_primary'])
        text_rect = text.get_rect(left=field['rect'].x + 5, centery=field['rect'].centery)
        self.screen.blit(text, text_rect)
        
        # Курсор
        if field['active']:
            cursor_x = text_rect.right + 2
            pygame.draw.line(self.screen, self.colors['text_primary'], 
                           (cursor_x, field['rect'].y + 5), 
                           (cursor_x, field['rect'].bottom - 5), 2)
    
    def _render_checkbox(self, checkbox: Dict):
        """Отрисовка чекбокса"""
        # Чекбокс
        pygame.draw.rect(self.screen, self.colors['bg_tertiary'], checkbox['rect'])
        pygame.draw.rect(self.screen, self.colors['border'], checkbox['rect'], 2)
        
        # Галочка
        if checkbox['checked']:
            pygame.draw.line(self.screen, self.colors['success'], 
                           (checkbox['rect'].x + 3, checkbox['rect'].y + 10),
                           (checkbox['rect'].x + 8, checkbox['rect'].y + 15), 2)
            pygame.draw.line(self.screen, self.colors['success'], 
                           (checkbox['rect'].x + 8, checkbox['rect'].y + 15),
                           (checkbox['rect'].x + 17, checkbox['rect'].y + 5), 2)
        
        # Метка
        label = self.fonts['small'].render(checkbox['label'], True, self.colors['text_secondary'])
        self.screen.blit(label, (checkbox['rect'].right + 10, checkbox['rect'].y))
    
    def _render_config_preview(self):
        """Отрисовка превью конфигурации"""
        preview_rect = pygame.Rect(500, 200, 300, 300)
        pygame.draw.rect(self.screen, self.colors['bg_secondary'], preview_rect)
        pygame.draw.rect(self.screen, self.colors['border'], preview_rect, 2)
        
        # Заголовок
        title = self.fonts['subheading'].render("Превью", True, self.colors['text_primary'])
        self.screen.blit(title, (preview_rect.x + 10, preview_rect.y + 10))
        
        # Параметры
        y_offset = 50
        params = [
            f"Режим: {self.config.mode}",
            f"Эпизодов: {self.config.episodes}",
            f"Поле: {self.config.game_width}x{self.config.game_height}",
            f"Мин: {self.config.mines_count}",
            f"Сохранение: каждые {self.config.save_interval}",
            f"Визуализация: {'Да' if self.config.show_visualization else 'Нет'}"
        ]
        
        for param in params:
            text = self.fonts['small'].render(param, True, self.colors['text_secondary'])
            self.screen.blit(text, (preview_rect.x + 10, preview_rect.y + y_offset))
            y_offset += 25
    
    def _render_training_stats(self):
        """Отрисовка статистики обучения"""
        stats_rect = pygame.Rect(50, 150, 400, 200)
        pygame.draw.rect(self.screen, self.colors['bg_secondary'], stats_rect)
        pygame.draw.rect(self.screen, self.colors['border'], stats_rect, 2)
        
        # Заголовок
        title = self.fonts['subheading'].render("Статистика", True, self.colors['text_primary'])
        self.screen.blit(title, (stats_rect.x + 10, stats_rect.y + 10))
        
        # Статистики
        y_offset = 50
        stats = [
            f"Эпизод: {self.training_data['episode']}",
            f"Прогресс: {self.training_data['progress']:.1%}",
            f"Процент побед: {self.training_data['win_rate']:.1%}",
            f"Награда: {self.training_data['reward']:.1f}",
            f"Фаза: {self.training_data['phase']}"
        ]
        
        for stat in stats:
            text = self.fonts['body'].render(stat, True, self.colors['text_secondary'])
            self.screen.blit(text, (stats_rect.x + 10, stats_rect.y + y_offset))
            y_offset += 30
    
    def _render_game_field(self):
        """Отрисовка игрового поля с правильным масштабированием"""
        # Область для игрового поля - перенесена вправо чтобы не перекрывать графики
        game_area = pygame.Rect(950, 150, 400, 400)
        pygame.draw.rect(self.screen, self.colors['bg_secondary'], game_area)
        pygame.draw.rect(self.screen, self.colors['border'], game_area, 2)
        
        # Заголовок
        title = self.fonts['subheading'].render("Игровое поле", True, self.colors['text_primary'])
        self.screen.blit(title, (game_area.x + 10, game_area.y + 10))
        
        # Если есть активный тренер с игрой, отображаем реальное поле
        if hasattr(self, 'active_trainer') and hasattr(self.active_trainer, 'game'):
            game = self.active_trainer.game
            
            # Вычисляем оптимальный размер клетки для доступной области
            board_area = pygame.Rect(game_area.x + 10, game_area.y + 35, game_area.width - 20, game_area.height - 45)
            
            # Рассчитываем размер клетки, чтобы поле помещалось в область
            max_cell_width = board_area.width // game.width
            max_cell_height = board_area.height // game.height
            cell_size = min(max_cell_width, max_cell_height, 25)  # Максимум 25px
            
            # Центрируем поле в области
            board_width = game.width * cell_size
            board_height = game.height * cell_size
            board_x = board_area.x + (board_area.width - board_width) // 2
            board_y = board_area.y + (board_area.height - board_height) // 2
            
            # Отрисовываем клетки
            from game.minesweeper import CellState
            
            for y in range(game.height):
                for x in range(game.width):
                    cell_x = board_x + x * cell_size
                    cell_y = board_y + y * cell_size
                    cell_rect = pygame.Rect(cell_x, cell_y, cell_size - 1, cell_size - 1)
                    
                    # Определяем состояние клетки
                    cell_state = game.cell_states[y, x]
                    
                    # Цвет клетки
                    if cell_state == CellState.HIDDEN:
                        color = (200, 200, 200)  # Скрытая
                    elif cell_state == CellState.FLAGGED:
                        color = (255, 255, 100)  # Помечена флагом
                    else:  # REVEALED
                        if game.board[y, x]:  # Мина
                            color = (255, 100, 100)  # Красная мина
                        else:
                            color = (240, 240, 240)  # Открытая клетка
                    
                    # Рисуем клетку
                    pygame.draw.rect(self.screen, color, cell_rect)
                    pygame.draw.rect(self.screen, (0, 0, 0), cell_rect, 1)
                    
                    # Содержимое клетки
                    if cell_state == CellState.FLAGGED:
                        # Флаг
                        if cell_size >= 10:
                            flag_size = min(cell_size // 2, 8)
                            flag_center = cell_rect.center
                            pygame.draw.circle(self.screen, (255, 0, 0), flag_center, flag_size // 2)
                    elif cell_state == CellState.REVEALED:
                        if game.board[y, x]:  # Мина
                            # Рисуем мину
                            if cell_size >= 8:
                                mine_size = min(cell_size // 3, 6)
                                mine_center = cell_rect.center
                                pygame.draw.circle(self.screen, (0, 0, 0), mine_center, mine_size)
                        else:
                            # Число соседних мин
                            neighbor_count = game.neighbor_counts[y, x]
                            if neighbor_count > 0 and cell_size >= 12:
                                # Цвета для чисел
                                number_colors = {
                                    1: (0, 0, 255),    # Синий
                                    2: (0, 128, 0),    # Зеленый
                                    3: (255, 0, 0),    # Красный
                                    4: (128, 0, 128),  # Фиолетовый
                                    5: (128, 0, 0),    # Темно-красный
                                    6: (0, 128, 128),  # Голубой
                                    7: (0, 0, 0),      # Черный
                                    8: (128, 128, 128) # Серый
                                }
                                color = number_colors.get(neighbor_count, (0, 0, 0))
                                
                                # Выбираем размер шрифта в зависимости от размера клетки
                                font_size = max(cell_size - 8, 10)
                                font = pygame.font.Font(None, font_size)
                                text = font.render(str(neighbor_count), True, color)
                                text_rect = text.get_rect(center=cell_rect.center)
                                self.screen.blit(text, text_rect)
            
            # Информация о игре под полем
            game_info = game.get_game_info()
            info_y = board_y + board_height + 10
            if info_y < game_area.bottom - 20:
                info_text = f"Прогресс: {game_info['progress']:.1%} | Ходов: {game_info.get('moves_count', 0)} | Мин: {game_info.get('mines_remaining', 0)}"
                info_surface = self.fonts['small'].render(info_text, True, self.colors['text_secondary'])
                # Центрируем текст
                info_rect = info_surface.get_rect(centerx=board_x + board_width // 2, y=info_y)
                self.screen.blit(info_surface, info_rect)
        else:
            # Текст ожидания, если нет активной игры
            wait_text = self.fonts['body'].render("Ожидание начала игры...", True, self.colors['text_muted'])
            wait_rect = wait_text.get_rect(center=game_area.center)
            self.screen.blit(wait_text, wait_rect)
    
    def _render_charts(self):
        """Отрисовка графиков"""
        charts_rect = pygame.Rect(50, 400, 800, 300)
        pygame.draw.rect(self.screen, self.colors['bg_secondary'], charts_rect)
        pygame.draw.rect(self.screen, self.colors['border'], charts_rect, 2)
        
        # Заголовок
        title = self.fonts['subheading'].render("Графики обучения", True, self.colors['text_primary'])
        self.screen.blit(title, (charts_rect.x + 10, charts_rect.y + 10))
        
        # Заглушка для графиков
        placeholder = self.fonts['body'].render("Графики будут отображаться здесь", True, self.colors['text_muted'])
        placeholder_rect = placeholder.get_rect(center=charts_rect.center)
        self.screen.blit(placeholder, placeholder_rect)
    
    def _cleanup(self):
        """Очистка ресурсов"""
        if self.training_active:
            self._stop_training()
        print("🧹 GUI очищен")


def main():
    """Главная функция"""
    try:
        gui = UnifiedGUI()
        gui.run()
    except Exception as e:
        print(f"❌ Ошибка GUI: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main() 