import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
from typing import Optional, Tuple
import math


class ImprovedDQN(nn.Module):
    """
    Улучшенная архитектура DQN с Dueling Network и правильной инициализацией
    """
    
    def __init__(self, input_channels: int = 3, board_size: int = 16, action_size: int = 512):
        super(ImprovedDQN, self).__init__()
        
        self.board_size = board_size
        self.action_size = action_size
        
        # Более глубокая сверточная архитектура
        self.conv_layers = nn.Sequential(
            # Первый блок
            nn.Conv2d(input_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            
            # Второй блок
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            
            # Третий блок
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Dropout2d(0.2),
        )
        
        # Вычисляем размер после сверточных слоев
        conv_output_size = self._get_conv_output_size(input_channels, board_size)
        
        # Dueling DQN архитектура
        self.feature_layer = nn.Sequential(
            nn.Linear(conv_output_size, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
        )
        
        # Advantage stream
        self.advantage_layer = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, action_size)
        )
        
        # Value stream
        self.value_layer = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 1)
        )
        
        # Правильная инициализация весов
        self._init_weights()
        
        # Нормализация входных данных
        self.input_norm = nn.BatchNorm2d(input_channels)
        
    def _get_conv_output_size(self, input_channels: int, board_size: int) -> int:
        """Вычисляет размер выхода сверточных слоев"""
        # Создаем dummy tensor для вычисления размера
        dummy_input = torch.zeros(1, input_channels, board_size, board_size)
        with torch.no_grad():
            dummy_output = self.conv_layers(dummy_input)
            return dummy_output.numel()
    
    def _init_weights(self):
        """Правильная инициализация весов для стабильного обучения"""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                # He initialization для ReLU активации
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                # Xavier initialization для linear слоев
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Прямой проход через сеть с защитой от NaN
        
        Args:
            x: Входной тензор [batch_size, channels, height, width]
            
        Returns:
            Q-значения для всех действий
        """
        # Проверка на NaN/Inf во входных данных
        if not torch.isfinite(x).all():
            print("⚠️ Warning: NaN/Inf detected in input!")
            x = torch.nan_to_num(x, nan=0.0, posinf=1.0, neginf=0.0)
        
        # Нормализация входных данных
        x = self.input_norm(x)
        
        # Сверточные слои
        conv_out = self.conv_layers(x)
        
        # Проверка на NaN после сверточных слоев
        if not torch.isfinite(conv_out).all():
            print("⚠️ Warning: NaN/Inf detected after conv layers!")
            conv_out = torch.nan_to_num(conv_out, nan=0.0, posinf=1.0, neginf=0.0)
        
        # Flatten
        features = conv_out.view(conv_out.size(0), -1)
        
        # Извлечение признаков
        features = self.feature_layer(features)
        
        # Dueling DQN: разделение на advantage и value
        advantage = self.advantage_layer(features)
        value = self.value_layer(features)
        
        # Dueling DQN formula: Q(s,a) = V(s) + A(s,a) - mean(A(s,a))
        q_values = value + advantage - advantage.mean(dim=1, keepdim=True)
        
        # Финальная проверка на NaN
        if not torch.isfinite(q_values).all():
            print("⚠️ Warning: NaN/Inf detected in output!")
            q_values = torch.nan_to_num(q_values, nan=0.0, posinf=1.0, neginf=0.0)
        
        return q_values


class StableLoss(nn.Module):
    """
    Стабильная функция потерь с защитой от NaN и выбросов
    """
    
    def __init__(self, loss_type: str = 'huber', delta: float = 1.0):
        super(StableLoss, self).__init__()
        self.loss_type = loss_type
        self.delta = delta
        
    def forward(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Вычисление стабильной функции потерь
        
        Args:
            predictions: Предсказанные Q-значения
            targets: Целевые Q-значения
            
        Returns:
            Значение потерь
        """
        # Проверка на NaN/Inf
        if not torch.isfinite(predictions).all():
            print("⚠️ Warning: NaN/Inf in predictions!")
            predictions = torch.nan_to_num(predictions, nan=0.0, posinf=1.0, neginf=-1.0)
        
        if not torch.isfinite(targets).all():
            print("⚠️ Warning: NaN/Inf in targets!")
            targets = torch.nan_to_num(targets, nan=0.0, posinf=1.0, neginf=-1.0)
        
        if self.loss_type == 'huber':
            loss = F.huber_loss(predictions, targets, delta=self.delta)
        elif self.loss_type == 'smooth_l1':
            loss = F.smooth_l1_loss(predictions, targets)
        elif self.loss_type == 'mse':
            loss = F.mse_loss(predictions, targets)
        else:
            raise ValueError(f"Unknown loss type: {self.loss_type}")
        
        # Финальная проверка на NaN
        if not torch.isfinite(loss):
            print("⚠️ Warning: NaN/Inf in loss!")
            return torch.tensor(0.0, device=loss.device, requires_grad=True)
        
        return loss


class ImprovedOptimizer:
    """
    Улучшенный оптимизатор с планировщиком learning rate и стабилизацией
    """
    
    def __init__(self, 
                 model: nn.Module,
                 learning_rate: float = 0.001,
                 weight_decay: float = 1e-4,
                 scheduler_type: str = 'cosine',
                 warmup_steps: int = 1000):
        
        # Используем AdamW для лучшей стабилизации
        self.optimizer = optim.AdamW(
            model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay,
            eps=1e-8,
            betas=(0.9, 0.999)
        )
        
        # Планировщик learning rate
        if scheduler_type == 'cosine':
            self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=10000,
                eta_min=learning_rate * 0.01
            )
        elif scheduler_type == 'reduce_on_plateau':
            self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer,
                mode='min',
                factor=0.5,
                patience=1000,
                min_lr=learning_rate * 0.001
            )
        else:
            self.scheduler = None
        
        self.warmup_steps = warmup_steps
        self.step_count = 0
        self.base_lr = learning_rate
        
    def step(self, loss: Optional[float] = None):
        """Шаг оптимизации с warmup"""
        self.step_count += 1
        
        # Warmup learning rate
        if self.step_count <= self.warmup_steps:
            warmup_factor = self.step_count / self.warmup_steps
            for param_group in self.optimizer.param_groups:
                param_group['lr'] = self.base_lr * warmup_factor
        
        self.optimizer.step()
        
        # Обновляем планировщик
        if self.scheduler is not None:
            if isinstance(self.scheduler, optim.lr_scheduler.ReduceLROnPlateau):
                if loss is not None:
                    self.scheduler.step(loss)
            else:
                self.scheduler.step()
    
    def zero_grad(self):
        """Обнуление градиентов"""
        self.optimizer.zero_grad()
    
    def get_lr(self) -> float:
        """Получение текущего learning rate"""
        return self.optimizer.param_groups[0]['lr']
    
    def state_dict(self):
        """Состояние оптимизатора для сохранения"""
        return {
            'optimizer': self.optimizer.state_dict(),
            'scheduler': self.scheduler.state_dict() if self.scheduler else None,
            'step_count': self.step_count
        }
    
    def load_state_dict(self, state_dict):
        """Загрузка состояния оптимизатора"""
        self.optimizer.load_state_dict(state_dict['optimizer'])
        if self.scheduler and state_dict['scheduler']:
            self.scheduler.load_state_dict(state_dict['scheduler'])
        self.step_count = state_dict.get('step_count', 0)


def create_improved_dqn_agent(board_width: int = 16, 
                             board_height: int = 16,
                             learning_rate: float = 0.001,
                             device: str = 'auto') -> Tuple[ImprovedDQN, ImprovedDQN, ImprovedOptimizer, StableLoss]:
    """
    Создание улучшенного DQN агента с оптимизированными настройками
    
    Args:
        board_width: Ширина игрового поля
        board_height: Высота игрового поля
        learning_rate: Скорость обучения
        device: Устройство для вычислений
        
    Returns:
        Tuple с основной сетью, целевой сетью, оптимизатором и функцией потерь
    """
    # Настройка устройства
    if device == 'auto':
        device_obj = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device_obj = torch.device(device)
    
    # Создание сетей
    board_size = max(board_width, board_height)
    action_size = board_width * board_height * 2
    
    main_network = ImprovedDQN(
        input_channels=3,
        board_size=board_size,
        action_size=action_size
    ).to(device_obj)
    
    target_network = ImprovedDQN(
        input_channels=3,
        board_size=board_size,
        action_size=action_size
    ).to(device_obj)
    
    # Копируем веса в целевую сеть
    target_network.load_state_dict(main_network.state_dict())
    
    # Создание оптимизатора и функции потерь
    optimizer = ImprovedOptimizer(
        main_network,
        learning_rate=learning_rate,
        weight_decay=1e-4,
        scheduler_type='cosine',
        warmup_steps=1000
    )
    
    loss_function = StableLoss(loss_type='huber', delta=1.0)
    
    print(f"✅ Улучшенный DQN создан:")
    print(f"   Устройство: {device_obj}")
    print(f"   Параметры: {sum(p.numel() for p in main_network.parameters()):,}")
    print(f"   Обучаемые параметры: {sum(p.numel() for p in main_network.parameters() if p.requires_grad):,}")
    
    return main_network, target_network, optimizer, loss_function 