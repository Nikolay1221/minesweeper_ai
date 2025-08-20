#!/usr/bin/env python3
"""
Модуль мониторинга и визуализации прогресса обучения ИИ для сапёра
"""

import matplotlib.pyplot as plt
import matplotlib.animation as animation
import numpy as np
import json
import os
from datetime import datetime
from typing import Dict, List, Optional
import threading
import time

class TrainingMonitor:
    """Класс для мониторинга и визуализации обучения"""
    
    def __init__(self, save_dir: str = "logs", update_interval: int = 100):
        """
        Инициализация монитора
        
        Args:
            save_dir: Директория для сохранения графиков и данных
            update_interval: Интервал обновления графиков (в эпизодах)
        """
        self.save_dir = save_dir
        self.update_interval = update_interval
        
        # Создаём директории
        os.makedirs(save_dir, exist_ok=True)
        os.makedirs(os.path.join(save_dir, "plots"), exist_ok=True)
        
        # Данные для мониторинга
        self.data = {
            'episodes': [],
            'rewards': [],
            'win_rates': [],
            'epsilons': [],
            'episode_lengths': [],
            'exploration_rate': [],
            'avg_q_values': [],
            'loss_values': [],
            'mines_found': [],
            'flags_accuracy': [],
            'reaction_time': [],
            'efficiency_score': []
        }
        
        # Скользящие средние
        self.moving_averages = {
            'reward_ma': [],
            'winrate_ma': [],
            'length_ma': []
        }
        
        # Настройки графиков
        self.fig = None
        self.axes = None
        self.lines = {}
        
        # Параметры отображения
        self.ma_window = 100  # Окно для скользящего среднего
        self.show_realtime = True
        self.save_interval = 500  # Сохранять графики каждые N эпизодов
        
        # Статистика сессии
        self.session_start = datetime.now()
        self.best_win_rate = 0.0
        self.best_reward = float('-inf')
        self.total_games = 0
        self.total_wins = 0
        
    def setup_plots(self):
        """Настройка графиков для real-time отображения"""
        try:
            plt.style.use('seaborn-v0_8')
        except:
            plt.style.use('default')
        
        # Отключаем интерактивный режим для избежания конфликтов с pygame
        plt.ioff()
        
        self.fig, self.axes = plt.subplots(2, 3, figsize=(15, 10))
        self.fig.suptitle('Мониторинг обучения ИИ сапёра', fontsize=16)
        
        # График 1: Награды
        ax1 = self.axes[0, 0]
        ax1.set_title('Награды за эпизод')
        ax1.set_xlabel('Эпизод')
        ax1.set_ylabel('Награда')
        self.lines['reward'] = ax1.plot([], [], 'b-', alpha=0.6, linewidth=0.8)[0]
        self.lines['reward_ma'] = ax1.plot([], [], 'r-', linewidth=2, label='Скольз. среднее')[0]
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # График 2: Процент побед
        ax2 = self.axes[0, 1]  
        ax2.set_title('Процент побед')
        ax2.set_xlabel('Эпизод')
        ax2.set_ylabel('Win Rate (%)')
        self.lines['winrate'] = ax2.plot([], [], 'g-', linewidth=2)[0]
        self.lines['winrate_ma'] = ax2.plot([], [], 'orange', linewidth=2, label='Скольз. среднее')[0]
        ax2.set_ylim(0, 100)
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # График 3: Epsilon (исследование)
        ax3 = self.axes[0, 2]
        ax3.set_title('Epsilon (исследование)')
        ax3.set_xlabel('Эпизод')
        ax3.set_ylabel('Epsilon')
        self.lines['epsilon'] = ax3.plot([], [], 'purple', linewidth=2)[0]
        ax3.set_ylim(0, 1)
        ax3.grid(True, alpha=0.3)
        
        # График 4: Длина эпизодов
        ax4 = self.axes[1, 0]
        ax4.set_title('Длина эпизодов (ходы)')
        ax4.set_xlabel('Эпизод') 
        ax4.set_ylabel('Количество ходов')
        self.lines['length'] = ax4.plot([], [], 'brown', alpha=0.6, linewidth=0.8)[0]
        self.lines['length_ma'] = ax4.plot([], [], 'red', linewidth=2, label='Скольз. среднее')[0]
        ax4.legend()
        ax4.grid(True, alpha=0.3)
        
        # График 5: Эффективность
        ax5 = self.axes[1, 1]
        ax5.set_title('Эффективность ИИ')
        ax5.set_xlabel('Эпизод')
        ax5.set_ylabel('Различные метрики')
        self.lines['flags_accuracy'] = ax5.plot([], [], 'cyan', linewidth=2, label='Точность флагов')[0]
        self.lines['efficiency'] = ax5.plot([], [], 'magenta', linewidth=2, label='Эффективность')[0]
        ax5.set_ylim(0, 100)
        ax5.legend()
        ax5.grid(True, alpha=0.3)
        
        # График 6: Loss функции
        ax6 = self.axes[1, 2]
        ax6.set_title('Loss функция')
        ax6.set_xlabel('Эпизод')
        ax6.set_ylabel('Loss')
        self.lines['loss'] = ax6.plot([], [], 'red', linewidth=1, alpha=0.7)[0]
        ax6.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
    def add_episode_data(self, episode: int, episode_stats: Dict, ai_stats: Dict, game_info: Dict):
        """
        Добавление данных нового эпизода
        
        Args:
            episode: Номер эпизода
            episode_stats: Статистика эпизода
            ai_stats: Статистика ИИ
            game_info: Информация об игре
        """
        # Основные метрики
        self.data['episodes'].append(episode)
        self.data['rewards'].append(episode_stats['reward'])
        self.data['win_rates'].append(episode_stats.get('win_rate', 0) * 100)
        self.data['epsilons'].append(episode_stats['epsilon'])
        self.data['episode_lengths'].append(episode_stats['moves'])
        
        # Дополнительные метрики
        self.data['exploration_rate'].append(episode_stats['epsilon'] * 100)
        
        # Точность флагов
        flags_placed = game_info.get('flags_placed', 0)
        correct_flags = self._calculate_flag_accuracy(game_info)
        flag_accuracy = (correct_flags / max(1, flags_placed)) * 100
        self.data['flags_accuracy'].append(flag_accuracy)
        
        # Эффективность (открытые клетки / общее количество ходов)
        cells_revealed = game_info.get('cells_revealed', 0)
        total_moves = episode_stats['moves']
        efficiency = (cells_revealed / max(1, total_moves)) * 100
        self.data['efficiency_score'].append(efficiency)
        
        # Loss из ИИ
        if 'loss_values' in ai_stats and ai_stats['loss_values']:
            avg_loss = np.mean(ai_stats['loss_values'][-10:])  # Последние 10 значений
            self.data['loss_values'].append(avg_loss)
        else:
            self.data['loss_values'].append(0)
        
        # Вычисляем скользящие средние
        self._update_moving_averages()
        
        # Обновляем статистику сессии
        self._update_session_stats(episode_stats)
        
        # Выводим подробную статистику
        if episode % 10 == 0:  # Каждые 10 эпизодов
            self._print_detailed_stats(episode, episode_stats, game_info)
        
        # Сохраняем обновлённые графики
        if self.show_realtime and episode % self.update_interval == 0:
            self._update_plots()
        
        # Сохраняем данные
        if episode % self.save_interval == 0:
            self.save_data()
            self.save_plots()
    
    def _calculate_flag_accuracy(self, game_info: Dict) -> int:
        """Вычисление количества правильно поставленных флагов"""
        # Здесь мы можем только приблизительно оценить
        # В реальной реализации нужно передавать больше данных из игры
        flags_placed = game_info.get('flags_placed', 0)
        mines_remaining = game_info.get('mines_remaining', 40)
        
        # Простая эвристика: если флагов поставлено разумно
        if flags_placed <= mines_remaining:
            return flags_placed  # Предполагаем что все правильные
        else:
            return max(0, mines_remaining)  # Переставил флагов
    
    def _update_moving_averages(self):
        """Обновление скользящих средних"""
        window = min(self.ma_window, len(self.data['rewards']))
        
        if window > 0:
            # Награды
            ma_reward = np.mean(self.data['rewards'][-window:])
            self.moving_averages['reward_ma'].append(ma_reward)
            
            # Процент побед  
            ma_winrate = np.mean(self.data['win_rates'][-window:])
            self.moving_averages['winrate_ma'].append(ma_winrate)
            
            # Длина эпизодов
            ma_length = np.mean(self.data['episode_lengths'][-window:])
            self.moving_averages['length_ma'].append(ma_length)
    
    def _update_session_stats(self, episode_stats: Dict):
        """Обновление статистики сессии"""
        self.total_games += 1
        if episode_stats.get('win', False):
            self.total_wins += 1
        
        current_win_rate = episode_stats.get('win_rate', 0)
        if current_win_rate > self.best_win_rate:
            self.best_win_rate = current_win_rate
            
        if episode_stats['reward'] > self.best_reward:
            self.best_reward = episode_stats['reward']
    
    def _print_detailed_stats(self, episode: int, episode_stats: Dict, game_info: Dict):
        """Вывод подробной статистики в консоль"""
        print(f"\n{'='*60}")
        print(f"📊 ДЕТАЛЬНАЯ СТАТИСТИКА - Эпизод {episode}")
        print(f"{'='*60}")
        
        # Основные метрики
        print(f"🎮 Игровые метрики:")
        print(f"   Награда: {episode_stats['reward']:8.2f}")
        print(f"   Ходов:   {episode_stats['moves']:8d}")
        print(f"   Результат: {'🏆 ПОБЕДА' if episode_stats.get('win') else '💥 ПОРАЖЕНИЕ'}")
        print(f"   Прогресс: {game_info.get('progress', 0):7.1%}")
        
        # ИИ метрики
        print(f"\n🤖 ИИ метрики:")
        print(f"   Epsilon:  {episode_stats['epsilon']:7.4f}")
        print(f"   Win Rate: {episode_stats.get('win_rate', 0):7.1%}")
        
        # Эффективность
        flags_placed = game_info.get('flags_placed', 0)
        cells_revealed = game_info.get('cells_revealed', 0)
        print(f"\n⚡ Эффективность:")
        print(f"   Клеток открыто: {cells_revealed:4d}")
        print(f"   Флагов поставлено: {flags_placed:4d}")
        print(f"   Эффективность ходов: {(cells_revealed/max(1,episode_stats['moves'])):5.1%}")
        
        # Последние результаты
        if len(self.data['rewards']) >= 10:
            recent_rewards = self.data['rewards'][-10:]
            recent_winrate = self.data['win_rates'][-10:]
            print(f"\n📈 Последние 10 эпизодов:")
            print(f"   Средняя награда: {np.mean(recent_rewards):8.2f}")
            print(f"   Средний win rate: {np.mean(recent_winrate):7.1f}%")
            print(f"   Побед: {sum(1 for r in recent_rewards if r > 0):2d}/10")
        
        # Рекорды сессии
        session_time = datetime.now() - self.session_start
        print(f"\n🏆 Рекорды сессии:")
        print(f"   Лучший win rate: {self.best_win_rate:7.1%}")
        print(f"   Лучшая награда: {self.best_reward:8.2f}")
        print(f"   Время обучения: {str(session_time).split('.')[0]}")
        print(f"   Общий win rate: {(self.total_wins/max(1,self.total_games)):7.1%}")
    
    def _update_plots(self):
        """Создание и сохранение графиков (без real-time отображения)"""
        try:
            # Создаём графики заново каждый раз (избегаем накопления)
            self.setup_plots()
            
            if not self.data['episodes']:
                return
                
            episodes = self.data['episodes']
            
            # Награды
            self.lines['reward'].set_data(episodes, self.data['rewards'])
            if self.moving_averages['reward_ma']:
                self.lines['reward_ma'].set_data(episodes, self.moving_averages['reward_ma'])
            
            # Win rate
            self.lines['winrate'].set_data(episodes, self.data['win_rates'])
            if self.moving_averages['winrate_ma']:
                self.lines['winrate_ma'].set_data(episodes, self.moving_averages['winrate_ma'])
            
            # Epsilon
            self.lines['epsilon'].set_data(episodes, self.data['epsilons'])
            
            # Длина эпизодов
            self.lines['length'].set_data(episodes, self.data['episode_lengths'])
            if self.moving_averages['length_ma']:
                self.lines['length_ma'].set_data(episodes, self.moving_averages['length_ma'])
            
            # Эффективность
            self.lines['flags_accuracy'].set_data(episodes, self.data['flags_accuracy'])
            self.lines['efficiency'].set_data(episodes, self.data['efficiency_score'])
            
            # Loss
            if self.data['loss_values']:
                self.lines['loss'].set_data(episodes, self.data['loss_values'])
            
            # Автомасштабирование и сохранение
            if self.axes is not None:
                for ax in self.axes.flat:
                    ax.relim()
                    ax.autoscale_view()
                
                # Сохраняем текущий график
                plt.savefig(os.path.join(self.save_dir, "current_progress.png"), dpi=150, bbox_inches='tight')
                
            # Закрываем чтобы освободить память
            plt.close(self.fig)
            self.fig = None
            self.axes = None
            
        except Exception as e:
            print(f"⚠️ Ошибка при создании графика: {e}")
    
    def save_data(self):
        """Сохранение данных в JSON"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Основные данные
        data_file = os.path.join(self.save_dir, f"training_data_{timestamp}.json")
        with open(data_file, 'w', encoding='utf-8') as f:
            json.dump({
                'data': self.data,
                'moving_averages': self.moving_averages,
                'session_stats': {
                    'start_time': self.session_start.isoformat(),
                    'best_win_rate': self.best_win_rate,
                    'best_reward': self.best_reward,
                    'total_games': self.total_games,
                    'total_wins': self.total_wins
                }
            }, f, indent=2, ensure_ascii=False)
        
        print(f"💾 Данные сохранены: {data_file}")
    
    def save_plots(self):
        """Сохранение графиков в файлы"""
        if self.fig is None:
            return
            
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Сохраняем общий график
        plot_file = os.path.join(self.save_dir, "plots", f"training_progress_{timestamp}.png")
        self.fig.savefig(plot_file, dpi=300, bbox_inches='tight')
        
        # Создаём отчёт
        self._generate_report(timestamp)
        
        print(f"📊 Графики сохранены: {plot_file}")
    
    def _generate_report(self, timestamp: str):
        """Генерация текстового отчёта"""
        report_file = os.path.join(self.save_dir, f"training_report_{timestamp}.txt")
        
        with open(report_file, 'w', encoding='utf-8') as f:
            f.write("🎮 ОТЧЁТ ПО ОБУЧЕНИЮ ИИ САПЁРА\n")
            f.write("=" * 50 + "\n\n")
            
            f.write(f"Дата создания: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Время обучения: {datetime.now() - self.session_start}\n\n")
            
            if self.data['episodes']:
                f.write("📊 ОСНОВНАЯ СТАТИСТИКА:\n")
                f.write(f"Эпизодов обучено: {len(self.data['episodes'])}\n")
                f.write(f"Лучший win rate: {self.best_win_rate:.1%}\n")
                f.write(f"Лучшая награда: {self.best_reward:.2f}\n")
                f.write(f"Общий win rate: {(self.total_wins/max(1,self.total_games)):.1%}\n\n")
                
                f.write("📈 ПОСЛЕДНИЕ 100 ЭПИЗОДОВ:\n")
                recent_data = {
                    'rewards': self.data['rewards'][-100:],
                    'winrates': self.data['win_rates'][-100:],
                    'lengths': self.data['episode_lengths'][-100:]
                }
                
                for name, values in recent_data.items():
                    if values:
                        f.write(f"{name.capitalize()}:\n")
                        f.write(f"  Среднее: {np.mean(values):.2f}\n")
                        f.write(f"  Медиана: {np.median(values):.2f}\n")
                        f.write(f"  Мин/Макс: {np.min(values):.2f} / {np.max(values):.2f}\n\n")
        
        print(f"📋 Отчёт сохранён: {report_file}")
    
    def show_live_plots(self):
        """Показ графиков в реальном времени"""
        self.setup_plots()
        self.show_realtime = True
        
    def close_plots(self):
        """Закрытие графиков"""
        if self.fig:
            plt.close(self.fig)
        self.show_realtime = False
    
    def print_summary(self):
        """Вывод итоговой сводки"""
        print(f"\n{'='*60}")
        print(f"🏁 ИТОГОВАЯ СВОДКА ОБУЧЕНИЯ")
        print(f"{'='*60}")
        print(f"Время обучения: {datetime.now() - self.session_start}")
        print(f"Эпизодов обучено: {len(self.data['episodes'])}")
        print(f"Лучший win rate: {self.best_win_rate:.1%}")
        print(f"Лучшая награда: {self.best_reward:.2f}")
        print(f"Общий win rate сессии: {(self.total_wins/max(1,self.total_games)):.1%}")
        print(f"{'='*60}") 