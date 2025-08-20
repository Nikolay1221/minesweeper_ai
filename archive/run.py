#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Универсальный скрипт запуска для проекта Сапёр-ИИ
"""

import os
import sys
import argparse

def main():
    """Главная функция с выбором режима"""
    parser = argparse.ArgumentParser(
        description='Сапёр - ИИ Обучение',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Примеры использования:
  python run.py train                    # Обучение с нуля
  python run.py train --resume model.pth # Продолжить обучение
  python run.py demo                     # Демонстрация ИИ
  python run.py demo --manual            # Ручная игра
  python run.py --help                   # Эта справка
        """
    )
    
    subparsers = parser.add_subparsers(dest='mode', help='Режим работы')
    
    # Режим обучения
    train_parser = subparsers.add_parser('train', help='Обучение ИИ')
    train_parser.add_argument('--config', default='config.yaml', 
                             help='Путь к конфигурационному файлу')
    train_parser.add_argument('--resume', 
                             help='Путь к чекпоинту для продолжения обучения')
    train_parser.add_argument('--episodes', type=int, 
                             help='Количество эпизодов (переопределяет конфиг)')
    
    # Режим демонстрации
    demo_parser = subparsers.add_parser('demo', help='Демонстрация обученной модели')
    demo_parser.add_argument('--config', default='config.yaml',
                            help='Путь к конфигурационному файлу')
    demo_parser.add_argument('--model',
                            help='Путь к обученной модели')
    demo_parser.add_argument('--manual', action='store_true',
                            help='Запуск в ручном режиме')
    
    args = parser.parse_args()
    
    # Проверка наличия режима
    if not args.mode:
        print("Добро пожаловать в Сапёр - ИИ Обучение! 🎯")
        print()
        print("Выберите режим работы:")
        print("  train - Обучение ИИ")
        print("  demo  - Демонстрация обученной модели")
        print()
        print("Для получения справки: python run.py --help")
        print("Для справки по режиму: python run.py <режим> --help")
        return
    
    # Проверка наличия конфигурационного файла
    if not os.path.exists(args.config):
        print(f"❌ Конфигурационный файл не найден: {args.config}")
        print("Создайте файл config.yaml или укажите другой путь с --config")
        return
    
    # Запуск соответствующего режима
    if args.mode == 'train':
        print("🚀 Запуск режима обучения...")
        from train import main as train_main
        
        # Передача аргументов
        sys.argv = ['train.py']
        if args.config != 'config.yaml':
            sys.argv.extend(['--config', args.config])
        if args.resume:
            sys.argv.extend(['--resume', args.resume])
        if args.episodes:
            sys.argv.extend(['--episodes', str(args.episodes)])
        
        train_main()
        
    elif args.mode == 'demo':
        print("🎮 Запуск демонстрации...")
        from demo import main as demo_main
        
        # Передача аргументов
        sys.argv = ['demo.py']
        if args.config != 'config.yaml':
            sys.argv.extend(['--config', args.config])
        if args.model:
            sys.argv.extend(['--model', args.model])
        if args.manual:
            sys.argv.append('--manual')
        
        demo_main()

if __name__ == "__main__":
    main() 