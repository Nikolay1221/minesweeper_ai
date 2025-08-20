#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Демонстрация обученной модели ИИ для игры в сапёра
"""

import yaml
import pygame
import sys
import os
import argparse
from typing import Optional

from game.minesweeper import Minesweeper, GameState
from ai.dqn_agent import DQNAgent
from gui.renderer import GameRenderer

class MinesweeperDemo:
    """Демонстрация обученного ИИ агента"""
    
    def __init__(self, config_path: str = "config.yaml", model_path: Optional[str] = None):
        """
        Инициализация демонстрации
        
        Args:
            config_path: Путь к конфигурационному файлу
            model_path: Путь к обученной модели
        """
        # Загрузка конфигурации
        with open(config_path, 'r', encoding='utf-8') as f:
            self.config = yaml.safe_load(f)
        
        # Параметры игры
        game_config = self.config['game']
        self.game_width = game_config['width']
        self.game_height = game_config['height']
        self.mines_count = game_config['mines']
        self.cell_size = game_config['cell_size']
        
        # Параметры отображения
        display_config = self.config['display']
        self.window_width = display_config['window_width']
        self.window_height = display_config['window_height']
        self.fps = display_config['fps']
        
        # Инициализация игры
        self.game = Minesweeper(self.game_width, self.game_height, self.mines_count)
        
        # Инициализация агента
        training_config = self.config['training']
        
        # Фильтруем параметры для DQNAgent
        agent_params = {
            'learning_rate': training_config.get('learning_rate', 0.001),
            'epsilon_start': training_config.get('epsilon_start', 1.0),
            'epsilon_end': training_config.get('epsilon_end', 0.01),
            'epsilon_decay': training_config.get('epsilon_decay', 0.995),
            'memory_size': training_config.get('memory_size', 10000),
            'batch_size': training_config.get('batch_size', 32),
            'target_update': training_config.get('target_update', 100),
            'device': training_config.get('device', 'auto')
        }
        
        self.agent = DQNAgent(
            board_width=self.game_width,
            board_height=self.game_height,
            **agent_params
        )
        
        # Загрузка модели
        if model_path and os.path.exists(model_path):
            if self.agent.load_model(model_path):
                print(f"Модель загружена: {model_path}")
            else:
                print(f"Ошибка загрузки модели: {model_path}")
                sys.exit(1)
        else:
            print("Модель не указана или не найдена. Используется необученная модель.")
        
        # Графический интерфейс
        self.renderer = GameRenderer(
            window_width=self.window_width,
            window_height=self.window_height,
            cell_size=self.cell_size,
            fps=self.fps
        )
        
        # Переменные управления
        self.running = True
        self.paused = False
        self.manual_mode = False
        self.auto_play = True
        self.step_delay = 0.5  # Задержка между ходами ИИ в секундах
        self.last_move_time = 0
        
        # Статистика
        self.games_played = 0
        self.games_won = 0
        self.total_moves = 0
    
    def handle_events(self):
        """Обработка событий"""
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.running = False
                
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_SPACE:
                    self.paused = not self.paused
                    print("Пауза" if self.paused else "Продолжить")
                    
                elif event.key == pygame.K_r:
                    self.reset_game()
                    print("Игра перезапущена")
                    
                elif event.key == pygame.K_m:
                    self.manual_mode = not self.manual_mode
                    self.auto_play = not self.manual_mode
                    mode = "ручной" if self.manual_mode else "автоматический"
                    print(f"Режим: {mode}")
                    
                elif event.key == pygame.K_q:
                    self.running = False
                    
                elif event.key == pygame.K_n:
                    if self.game.is_game_over():
                        self.reset_game()
                        print("Новая игра")
                        
                elif event.key == pygame.K_PLUS or event.key == pygame.K_EQUALS:
                    self.step_delay = min(2.0, self.step_delay + 0.1)
                    print(f"Задержка: {self.step_delay:.1f}с")
                    
                elif event.key == pygame.K_MINUS:
                    self.step_delay = max(0.0, self.step_delay - 0.1)
                    print(f"Задержка: {self.step_delay:.1f}с")
            
            elif event.type == pygame.MOUSEBUTTONDOWN and self.manual_mode:
                # Ручное управление
                if event.button == 1:  # Левая кнопка - открыть
                    result = self.renderer.handle_click(event.pos, self.game)
                    if result:
                        x, y, action_type = result
                        self.game.reveal_cell(x, y)
                        
                elif event.button == 3:  # Правая кнопка - флаг
                    result = self.renderer.handle_click(event.pos, self.game)
                    if result:
                        x, y, action_type = result
                        self.game.toggle_flag(x, y)
    
    def ai_move(self):
        """Ход ИИ"""
        if self.game.is_game_over():
            return
        
        # Получение действия от ИИ
        state = self.game.get_state_array()
        action_mask = self.game.get_action_mask()
        
        # Используем модель без исследования (epsilon=0)
        action = self.agent.get_action(state, action_mask, training=False)
        x, y, action_type = self.agent.action_to_position(action)
        
        # Выполнение действия
        if action_type == 'reveal':
            success = self.game.reveal_cell(x, y)
            if not success and self.game.get_game_info()['game_state'] == GameState.LOST:
                self.renderer.set_explosion(x, y)
        else:  # flag
            self.game.toggle_flag(x, y)
        
        self.total_moves += 1
        
        # Проверка окончания игры
        if self.game.is_game_over():
            self.games_played += 1
            if self.game.get_game_info()['game_state'] == GameState.WON:
                self.games_won += 1
            
            self.print_game_result()
    
    def reset_game(self):
        """Сброс игры"""
        self.game.reset()
        self.last_move_time = 0
    
    def print_game_result(self):
        """Вывод результата игры"""
        game_info = self.game.get_game_info()
        
        if game_info['game_state'] == GameState.WON:
            print(f"🎉 ПОБЕДА! Ходов: {game_info['moves_count']}")
        else:
            print(f"💥 ПОРАЖЕНИЕ! Ходов: {game_info['moves_count']}")
        
        if self.games_played > 0:
            win_rate = self.games_won / self.games_played
            avg_moves = self.total_moves / self.games_played
            print(f"Статистика: {self.games_won}/{self.games_played} ({win_rate:.1%}), "
                  f"среднее ходов: {avg_moves:.1f}")
    
    def draw_instructions(self):
        """Отрисовка инструкций"""
        if not self.renderer:
            return
        
        instructions = [
            "Управление:",
            "SPACE - пауза/продолжить",
            "R - перезапуск игры",
            "M - ручной/авто режим",
            "N - новая игра (после окончания)",
            "+/- - изменить скорость ИИ",
            "Q - выход"
        ]
        
        # Отображение в консоли при первом запуске
        if self.games_played == 0 and not hasattr(self, '_instructions_shown'):
            print("\n".join(instructions))
            if self.manual_mode:
                print("ЛКМ - открыть клетку, ПКМ - поставить флаг")
            self._instructions_shown = True
    
    def run(self):
        """Основной цикл демонстрации"""
        print("=== Демонстрация ИИ для игры в сапёра ===")
        self.draw_instructions()
        
        clock = pygame.time.Clock()
        
        while self.running:
            current_time = pygame.time.get_ticks() / 1000.0
            
            # Обработка событий
            self.handle_events()
            
            # ИИ ходы (если не на паузе и в автоматическом режиме)
            if (not self.paused and self.auto_play and not self.game.is_game_over() and
                current_time - self.last_move_time >= self.step_delay):
                
                self.ai_move()
                self.last_move_time = current_time
            
            # Отрисовка
            ai_stats = {
                'games_played': self.games_played,
                'win_rate': self.games_won / max(1, self.games_played),
                'current_epsilon': 0.0  # В демо режиме epsilon = 0
            }
            
            self.renderer.render_frame(self.game, self.games_played, ai_stats)
            
            # Автоматический перезапуск в автоматическом режиме
            if (self.auto_play and self.game.is_game_over() and 
                current_time - self.last_move_time >= 2.0):  # 2 сек задержка после окончания
                self.reset_game()
        
        self.renderer.quit()
        print("\nДемонстрация завершена!")
        print(f"Финальная статистика: {self.games_won}/{self.games_played} побед")

def main():
    """Главная функция"""
    parser = argparse.ArgumentParser(description='Демонстрация ИИ для игры в сапёра')
    parser.add_argument('--config', default='config.yaml', 
                       help='Путь к конфигурационному файлу')
    parser.add_argument('--model', 
                       help='Путь к обученной модели')
    parser.add_argument('--manual', action='store_true',
                       help='Запуск в ручном режиме')
    
    args = parser.parse_args()
    
    # Поиск модели если не указана
    if not args.model:
        # Ищем последнюю модель
        models_dir = "models"
        checkpoints_dir = "checkpoints"
        
        model_candidates = []
        
        # Проверяем финальную модель
        final_model = os.path.join(models_dir, "final_model.pth")
        if os.path.exists(final_model):
            model_candidates.append((final_model, float('inf')))  # Наивысший приоритет
        
        # Проверяем чекпоинты
        if os.path.exists(checkpoints_dir):
            for filename in os.listdir(checkpoints_dir):
                if filename.endswith('.pth') and 'checkpoint_episode_' in filename:
                    try:
                        episode = int(filename.split('_')[-1].replace('.pth', ''))
                        model_candidates.append((os.path.join(checkpoints_dir, filename), episode))
                    except ValueError:
                        continue
        
        if model_candidates:
            # Выбираем модель с наибольшим номером эпизода
            args.model = max(model_candidates, key=lambda x: x[1])[0]
            print(f"Автоматически выбрана модель: {args.model}")
        else:
            print("Обученные модели не найдены. Запуск с необученной моделью.")
    
    # Создание и запуск демонстрации
    demo = MinesweeperDemo(args.config, args.model)
    
    if args.manual:
        demo.manual_mode = True
        demo.auto_play = False
        print("Запуск в ручном режиме")
    
    demo.run()

if __name__ == "__main__":
    main() 