#!/usr/bin/env python3
"""
Скрипт для запуска улучшенного коллаборативного обучения с PAFG стратегиями
"""

import os
import sys
import argparse
import yaml
import torch
import numpy as np
from datetime import datetime

# Добавить путь к модулям
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from ai.collaborative_pafg_training import CollaborativePAFGTraining
from ai.enhanced_dqn_agent import EnhancedDQNAgent
from game.minesweeper import Minesweeper


def parse_arguments():
    """Парсинг аргументов командной строки"""
    parser = argparse.ArgumentParser(description="Коллаборативное обучение PAFG + DQN для Minesweeper")
    
    parser.add_argument("--config", type=str, default="config.yaml",
                       help="Путь к файлу конфигурации")
    parser.add_argument("--episodes", type=int, default=10000,
                       help="Количество эпизодов обучения")
    parser.add_argument("--agents", type=int, default=4,
                       help="Количество агентов")
    parser.add_argument("--save-interval", type=int, default=1000,
                       help="Интервал сохранения моделей")
    parser.add_argument("--gpu", action="store_true",
                       help="Использовать GPU если доступно")
    parser.add_argument("--resume", type=str, default=None,
                       help="Путь к модели для продолжения обучения")
    parser.add_argument("--test-mode", action="store_true",
                       help="Режим тестирования (короткое обучение)")
    parser.add_argument("--strategy-mix", type=str, default="balanced",
                       choices=["balanced", "pafg-heavy", "dqn-heavy", "adaptive"],
                       help="Смешивание стратегий агентов")
    
    return parser.parse_args()


def setup_environment(args):
    """Настройка окружения"""
    # Проверка CUDA
    if args.gpu and torch.cuda.is_available():
        print("🔥 Используется GPU для обучения")
        torch.cuda.empty_cache()
    else:
        print("🖥️  Используется CPU для обучения")
    
    # Создать необходимые директории
    os.makedirs("logs", exist_ok=True)
    os.makedirs("models", exist_ok=True)
    os.makedirs("checkpoints", exist_ok=True)
    
    # Загрузить конфигурацию
    if not os.path.exists(args.config):
        print(f"❌ Файл конфигурации не найден: {args.config}")
        sys.exit(1)
    
    with open(args.config, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    return config


def create_training_session(config, args):
    """Создать сессию обучения"""
    print("🏗️  Создание сессии коллаборативного обучения...")
    
    # Настроить стратегии агентов
    if args.strategy_mix == "balanced":
        # Сбалансированное смешивание
        from ai.collaborative_pafg_training import AgentStrategy
        strategies = [
            AgentStrategy.HYBRID_PAFG_FIRST,
            AgentStrategy.HYBRID_DQN_FIRST,
            AgentStrategy.ADAPTIVE,
            AgentStrategy.PAFG_ONLY
        ]
    elif args.strategy_mix == "pafg-heavy":
        # Больше PAFG стратегий
        from ai.collaborative_pafg_training import AgentStrategy
        strategies = [
            AgentStrategy.PAFG_ONLY,
            AgentStrategy.HYBRID_PAFG_FIRST,
            AgentStrategy.HYBRID_PAFG_FIRST,
            AgentStrategy.ADAPTIVE
        ]
    elif args.strategy_mix == "dqn-heavy":
        # Больше DQN стратегий
        from ai.collaborative_pafg_training import AgentStrategy
        strategies = [
            AgentStrategy.DQN_ONLY,
            AgentStrategy.HYBRID_DQN_FIRST,
            AgentStrategy.HYBRID_DQN_FIRST,
            AgentStrategy.ADAPTIVE
        ]
    else:  # adaptive
        # Все адаптивные агенты
        from ai.collaborative_pafg_training import AgentStrategy
        strategies = [AgentStrategy.ADAPTIVE] * args.agents
    
    # Создать тренировочную сессию
    trainer = CollaborativePAFGTraining(
        config_path=args.config,
        num_agents=args.agents
    )
    
    # Переопределить стратегии агентов
    for i, strategy in enumerate(strategies[:args.agents]):
        if i < len(trainer.agents):
            trainer.agents[i].strategy = strategy
    
    return trainer


def load_checkpoint(trainer, checkpoint_path):
    """Загрузить checkpoint для продолжения обучения"""
    print(f"📂 Загрузка checkpoint: {checkpoint_path}")
    
    try:
        # Загрузить модели агентов
        checkpoint_dir = os.path.dirname(checkpoint_path)
        
        for i, agent in enumerate(trainer.agents):
            agent_model_path = os.path.join(checkpoint_dir, f"collaborative_pafg_agent_{i}_*.pth")
            # Найти последний файл модели
            import glob
            model_files = glob.glob(agent_model_path)
            if model_files:
                latest_model = max(model_files, key=os.path.getctime)
                agent.dqn_agent.load_model(latest_model, load_memory=True)
                print(f"   Агент {i} загружен из {latest_model}")
        
        # Загрузить базу знаний
        knowledge_files = glob.glob(os.path.join(checkpoint_dir, "shared_knowledge_*.pkl"))
        if knowledge_files:
            latest_knowledge = max(knowledge_files, key=os.path.getctime)
            import pickle
            with open(latest_knowledge, 'rb') as f:
                trainer.shared_knowledge = pickle.load(f)
            print(f"   База знаний загружена из {latest_knowledge}")
        
        print("✅ Checkpoint загружен успешно")
        
    except Exception as e:
        print(f"❌ Ошибка при загрузке checkpoint: {e}")
        print("Начинаем обучение с нуля...")


def run_training(trainer, args):
    """Запустить обучение"""
    print("\n" + "="*60)
    print("🚀 НАЧАЛО КОЛЛАБОРАТИВНОГО ОБУЧЕНИЯ PAFG + DQN")
    print("="*60)
    
    # Информация о конфигурации
    print(f"📊 Конфигурация обучения:")
    print(f"   Агентов: {args.agents}")
    print(f"   Эпизодов: {args.episodes}")
    print(f"   Стратегии: {args.strategy_mix}")
    print(f"   Интервал сохранения: {args.save_interval}")
    
    # Информация об агентах
    print(f"\n🤖 Стратегии агентов:")
    for i, agent in enumerate(trainer.agents):
        print(f"   Агент {i}: {agent.strategy.value}")
    
    # Загрузить checkpoint если указан
    if args.resume:
        load_checkpoint(trainer, args.resume)
    
    # Режим тестирования
    episodes = args.episodes
    if args.test_mode:
        episodes = min(100, episodes)
        print(f"\n🧪 Режим тестирования: {episodes} эпизодов")
    
    # Запуск обучения
    try:
        trainer.train(episodes=episodes, save_interval=args.save_interval)
        
    except KeyboardInterrupt:
        print("\n⏹️  Обучение прервано пользователем")
        
    except Exception as e:
        print(f"\n❌ Ошибка во время обучения: {e}")
        import traceback
        traceback.print_exc()
        
    finally:
        # Финальная статистика
        print("\n📊 Финальная статистика:")
        
        # Общая статистика
        total_episodes = trainer.training_stats['episodes_completed']
        total_games = total_episodes * trainer.num_agents
        overall_win_rate = trainer.training_stats['total_wins'] / max(1, total_games)
        
        print(f"   Эпизодов завершено: {total_episodes}")
        print(f"   Общий процент побед: {overall_win_rate:.1%}")
        print(f"   Размер базы знаний: {trainer.training_stats['knowledge_base_size']}")
        
        # Статистика агентов
        for i, agent in enumerate(trainer.agents):
            perf_stats = agent.get_performance_stats()
            print(f"   Агент {i}: {perf_stats}")
        
        print("\n🎉 Обучение завершено!")


def run_evaluation(trainer, num_games=100):
    """Запустить оценку обученных агентов"""
    print("\n" + "="*60)
    print("📊 ОЦЕНКА ОБУЧЕННЫХ АГЕНТОВ")
    print("="*60)
    
    evaluation_results = []
    
    for i, agent in enumerate(trainer.agents):
        print(f"\n🤖 Оценка Агента {i} ({agent.strategy.value})...")
        
        wins = 0
        total_moves = 0
        total_rewards = 0
        
        for game_idx in range(num_games):
            game = Minesweeper(trainer.game_width, trainer.game_height, trainer.mines_count)
            agent.pafg_solver.reset_for_new_game()
            
            moves = 0
            total_reward = 0
            
            while not game.is_game_over() and moves < 1000:
                state = game.get_state_array()
                action_x, action_y, action_type, _ = agent.get_action(game, training=False)
                
                if action_type == 'reveal':
                    game.reveal_cell(action_x, action_y)
                else:
                    game.toggle_flag(action_x, action_y)
                
                moves += 1
            
            game_info = game.get_game_info()
            if game_info['game_state'].value == 2:  # WON
                wins += 1
            
            total_moves += moves
            
            if (game_idx + 1) % 20 == 0:
                current_win_rate = wins / (game_idx + 1)
                print(f"   Игра {game_idx + 1}/{num_games}: {current_win_rate:.1%} побед")
        
        win_rate = wins / num_games
        avg_moves = total_moves / num_games
        
        result = {
            'agent_id': i,
            'strategy': agent.strategy.value,
            'win_rate': win_rate,
            'avg_moves': avg_moves,
            'wins': wins,
            'games': num_games
        }
        
        evaluation_results.append(result)
        
        print(f"   Результат: {win_rate:.1%} побед, {avg_moves:.1f} ходов в среднем")
    
    # Общие результаты
    print(f"\n📈 Сводная оценка:")
    best_agent = max(evaluation_results, key=lambda x: x['win_rate'])
    avg_win_rate = np.mean([r['win_rate'] for r in evaluation_results])
    
    print(f"   Лучший агент: Агент {best_agent['agent_id']} ({best_agent['strategy']})")
    print(f"   Лучший результат: {best_agent['win_rate']:.1%}")
    print(f"   Средний процент побед: {avg_win_rate:.1%}")
    
    return evaluation_results


def main():
    """Главная функция"""
    args = parse_arguments()
    
    # Настройка окружения
    config = setup_environment(args)
    
    # Создание тренировочной сессии
    trainer = create_training_session(config, args)
    
    # Запуск обучения
    run_training(trainer, args)
    
    # Оценка результатов
    if not args.test_mode:
        print("\n🔍 Запуск оценки обученных агентов...")
        evaluation_results = run_evaluation(trainer, num_games=50)
        
        # Сохранить результаты оценки
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        results_file = f"logs/evaluation_results_{timestamp}.yaml"
        
        with open(results_file, 'w', encoding='utf-8') as f:
            yaml.dump(evaluation_results, f, default_flow_style=False)
        
        print(f"📝 Результаты оценки сохранены в {results_file}")


if __name__ == "__main__":
    main() 