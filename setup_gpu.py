#!/usr/bin/env python3
"""
Скрипт для установки GPU версии PyTorch и проверки GPU
"""

import subprocess
import sys
import os

def check_gpu_support():
    """Проверка поддержки GPU"""
    print("🔍 Проверка поддержки GPU...")
    
    try:
        import torch
        print(f"✅ PyTorch версия: {torch.__version__}")
        
        # Проверка CUDA
        if torch.cuda.is_available():
            print("✅ CUDA доступно")
            print(f"✅ GPU: {torch.cuda.get_device_name(0)}")
            print(f"✅ Память GPU: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
            print(f"✅ Compute Capability: {torch.cuda.get_device_capability(0)}")
            
            # Тест производительности
            print("\n🧪 Тест производительности...")
            test_gpu_performance()
            
            return True
        else:
            print("❌ CUDA не доступно")
            return False
            
    except ImportError:
        print("❌ PyTorch не установлен")
        return False

def test_gpu_performance():
    """Тест производительности GPU vs CPU"""
    import torch
    import time
    
    # Создаём тестовые данные
    size = 1000
    device_gpu = torch.device('cuda')
    device_cpu = torch.device('cpu')
    
    # Тест на GPU
    start = time.time()
    a_gpu = torch.randn(size, size, device=device_gpu)
    b_gpu = torch.randn(size, size, device=device_gpu)
    c_gpu = torch.mm(a_gpu, b_gpu)
    torch.cuda.synchronize()
    gpu_time = time.time() - start
    
    # Тест на CPU
    start = time.time()
    a_cpu = torch.randn(size, size, device=device_cpu)
    b_cpu = torch.randn(size, size, device=device_cpu)
    c_cpu = torch.mm(a_cpu, b_cpu)
    cpu_time = time.time() - start
    
    print(f"   GPU время: {gpu_time:.3f}s")
    print(f"   CPU время: {cpu_time:.3f}s")
    print(f"   Ускорение: {cpu_time/gpu_time:.1f}x")

def install_gpu_pytorch():
    """Установка GPU версии PyTorch"""
    print("🚀 Установка GPU версии PyTorch...")
    
    # Определяем версию CUDA
    cuda_version = detect_cuda_version()
    
    if cuda_version:
        print(f"📦 Обнаружена CUDA {cuda_version}")
        
        # Выбираем соответствующую команду установки
        if cuda_version.startswith("11.8"):
            install_cmd = "pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118"
        elif cuda_version.startswith("12.1"):
            install_cmd = "pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121"
        else:
            install_cmd = "pip install torch torchvision torchaudio"
            print("⚠️ Версия CUDA не распознана, устанавливаем стандартную версию")
        
        print(f"Выполняем: {install_cmd}")
        
        try:
            subprocess.run(install_cmd, shell=True, check=True)
            print("✅ PyTorch с GPU поддержкой установлен!")
            return True
        except subprocess.CalledProcessError:
            print("❌ Ошибка установки PyTorch")
            return False
    else:
        print("❌ CUDA не найдена в системе")
        return False

def detect_cuda_version():
    """Определение версии CUDA"""
    try:
        result = subprocess.run(
            ["nvcc", "--version"], 
            capture_output=True, 
            text=True, 
            check=True
        )
        
        # Парсим вывод nvcc
        output = result.stdout
        for line in output.split('\n'):
            if 'release' in line.lower():
                # Извлекаем версию
                parts = line.split()
                for part in parts:
                    if part.startswith('V'):
                        return part[1:]  # Убираем 'V' в начале
        
        return None
        
    except (subprocess.CalledProcessError, FileNotFoundError):
        # Пробуем nvidia-smi
        try:
            result = subprocess.run(
                ["nvidia-smi"], 
                capture_output=True, 
                text=True, 
                check=True
            )
            
            # Парсим вывод nvidia-smi
            output = result.stdout
            for line in output.split('\n'):
                if 'CUDA Version' in line:
                    parts = line.split()
                    for i, part in enumerate(parts):
                        if part == 'Version:' and i + 1 < len(parts):
                            return parts[i + 1]
            
            return None
            
        except (subprocess.CalledProcessError, FileNotFoundError):
            return None

def print_gpu_installation_guide():
    """Вывод руководства по установке GPU"""
    print("\n📋 РУКОВОДСТВО ПО УСТАНОВКЕ GPU:")
    print("=" * 50)
    
    print("\n1. 🖥️ Проверьте наличие NVIDIA GPU:")
    print("   - Откройте Диспетчер устройств")
    print("   - Найдите раздел 'Видеоадаптеры'")
    print("   - Убедитесь что есть NVIDIA GPU")
    
    print("\n2. 🔧 Установите NVIDIA драйверы:")
    print("   - Скачайте последние драйверы с nvidia.com")
    print("   - Или используйте GeForce Experience")
    
    print("\n3. 🛠️ Установите CUDA Toolkit:")
    print("   - Скачайте с developer.nvidia.com/cuda-downloads")
    print("   - Рекомендуется CUDA 11.8 или 12.1")
    
    print("\n4. 🐍 Установите PyTorch с GPU поддержкой:")
    print("   - Для CUDA 11.8:")
    print("     pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118")
    print("   - Для CUDA 12.1:")
    print("     pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121")
    
    print("\n5. 🧪 Проверьте установку:")
    print("   python -c \"import torch; print('CUDA:', torch.cuda.is_available())\"")
    
    print("\n💡 АЛЬТЕРНАТИВЫ:")
    print("   • Google Colab (бесплатный GPU)")
    print("   • Kaggle Notebooks (бесплатный GPU)")
    print("   • Paperspace Gradient")
    print("   • AWS/Azure/GCP с GPU инстансами")

def main():
    """Главная функция"""
    print("🚀 НАСТРОЙКА GPU ДЛЯ САПЁР-ИИ")
    print("=" * 40)
    
    # Проверяем текущее состояние
    has_gpu = check_gpu_support()
    
    if has_gpu:
        print("\n🎉 GPU готов к использованию!")
        print("📝 Для включения GPU обучения:")
        print("   1. Откройте config.yaml")
        print("   2. Установите device: 'cuda'")
        print("   3. Установите mixed_precision: true")
        print("   4. Увеличьте batch_size_gpu: 128")
        
    else:
        print("\n❌ GPU не готов")
        
        # Спрашиваем пользователя
        choice = input("\n🤔 Хотите установить GPU версию PyTorch? (y/n): ")
        
        if choice.lower() in ['y', 'yes', 'да']:
            if install_gpu_pytorch():
                print("\n🎉 Установка завершена! Перезапустите скрипт для проверки.")
            else:
                print("\n❌ Установка не удалась")
                print_gpu_installation_guide()
        else:
            print("\n📋 Руководство по установке GPU:")
            print_gpu_installation_guide()

if __name__ == "__main__":
    main() 