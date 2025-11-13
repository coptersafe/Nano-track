# Virtual Fitting Room 👔

Виртуальная примерочная с использованием Intel RealSense D435 камеры.

## Концепция

Hybrid подход, сочетающий:
- **Pose Detection** (MediaPipe) для определения позы тела
- **Body Segmentation** для точного выделения силуэта
- **Depth Processing** для реалистичной окклюзии (руки впереди одежды)
- **2.5D Rendering** для наложения одежды с учетом глубины

## Требования

### Аппаратные
- Intel RealSense D435/D435i камера
- CPU: Intel i5 или выше (рекомендуется i7)
- RAM: минимум 4GB (рекомендуется 8GB)
- GPU: опционально, для ускорения (NVIDIA/AMD)

### Программные
- Python 3.8+
- Ubuntu 18.04+ / Windows 10+ / macOS 10.14+
- Intel RealSense SDK 2.0

## Установка

### 1. Установка Intel RealSense SDK

**Ubuntu:**
```bash
sudo apt-get update
sudo apt-get install librealsense2-dkms librealsense2-utils librealsense2-dev
```

**Windows/macOS:**
Скачайте с https://github.com/IntelRealSense/librealsense/releases

### 2. Установка Python зависимостей

```bash
cd virtual_fitting_room
pip install -r requirements.txt
```

### 3. Проверка подключения камеры

```bash
python src/test_camera.py
```

## Использование

### Базовый запуск

```bash
python src/main.py
```

### С выбором одежды

```bash
python src/main.py --clothing assets/clothing/tshirt_blue.png
```

### Полные опции

```bash
python src/main.py \
  --clothing assets/clothing/tshirt_blue.png \
  --resolution 1280x720 \
  --fps 30 \
  --depth-threshold 0.5
```

## Структура проекта

```
virtual_fitting_room/
├── src/
│   ├── main.py                 # Главный скрипт
│   ├── camera_manager.py       # Работа с RealSense D435
│   ├── pose_detector.py        # Определение позы (MediaPipe)
│   ├── body_segmentation.py    # Сегментация тела
│   ├── depth_processor.py      # Обработка depth data
│   ├── clothing_overlay.py     # Наложение одежды
│   ├── renderer.py             # Финальный рендеринг
│   └── utils.py                # Вспомогательные функции
├── assets/
│   ├── clothing/               # Изображения одежды (PNG с прозрачностью)
│   └── models/                 # Опционально: 3D модели
├── config/
│   └── config.yaml             # Конфигурация
├── tests/                      # Тесты
└── requirements.txt            # Зависимости
```

## Формат одежды

Изображения одежды должны быть в формате PNG с прозрачным фоном. Рекомендуемая структура:

```
clothing_item/
├── front.png          # Вид спереди
├── front_left.png     # Вид спереди-слева (30°)
├── side_left.png      # Вид сбоку (90°)
├── front_right.png    # Вид спереди-справа (30°)
└── side_right.png     # Вид сбоку (90°)
```

## Горячие клавиши

- `ESC` или `Q` - Выход
- `1-9` - Переключение одежды
- `S` - Сохранить скриншот
- `D` - Показать depth map
- `P` - Показать pose landmarks
- `Space` - Пауза/возобновление

## Производительность

Ожидаемая производительность:
- **FPS**: 20-30 на CPU (Intel i7)
- **Latency**: <50ms
- **Resolution**: 1280x720 (оптимально)

Для улучшения производительности:
- Уменьшите разрешение камеры
- Снизьте частоту обработки depth data
- Используйте GPU acceleration (если доступно)

## Troubleshooting

### Камера не определяется
```bash
# Проверьте подключение
rs-enumerate-devices

# Обновите firmware
intel-realsense-viewer
```

### Низкий FPS
- Закройте другие приложения
- Уменьшите разрешение
- Проверьте USB 3.0 подключение

### Некорректное наложение одежды
- Откалибруйте освещение
- Проверьте depth threshold в config
- Убедитесь в правильном размере изображений одежды

## Лицензия

MIT License

## Авторы

Проект создан для демонстрации возможностей Intel RealSense D435.
