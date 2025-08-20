#!/usr/bin/env python3
"""
Простой запускатель GUI для Minesweeper AI
"""

import subprocess
import sys
import os

def main():
    """Запуск единого GUI интерфейса"""
    try:
        print("🎮 Запуск Minesweeper AI GUI...")
        
        # Проверяем наличие unified_gui.py
        if not os.path.exists("unified_gui.py"):
            print("❌ Файл unified_gui.py не найден!")
            sys.exit(1)
        
        # Запускаем GUI
        subprocess.run([sys.executable, "unified_gui.py"])
        
    except KeyboardInterrupt:
        print("\n⏹️ GUI закрыт пользователем")
    except Exception as e:
        print(f"❌ Ошибка запуска GUI: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main() 