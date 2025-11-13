# Установка Virtual Fitting Room

Подробная инструкция по установке и настройке виртуальной примерочной.

## Требования

### Аппаратные
- Intel RealSense D435 или D435i
- Компьютер с USB 3.0+ портом
- CPU: Intel i5 или лучше (рекомендуется i7)
- RAM: минимум 4GB (рекомендуется 8GB+)
- GPU: опционально для ускорения

### Программные
- **Ubuntu 18.04+** (рекомендуется 20.04 или 22.04)
  - Также поддерживается Windows 10/11 и macOS
- Python 3.8 или выше
- pip (менеджер пакетов Python)

---

## Шаг 1: Установка Intel RealSense SDK

### Ubuntu

```bash
# Добавить репозиторий Intel RealSense
sudo apt-key adv --keyserver keyserver.ubuntu.com --recv-key F6E65AC044F831AC80A06380C8B3A55A6F3EFCDE
sudo add-apt-repository "deb https://librealsense.intel.com/Debian/apt-repo $(lsb_release -cs) main" -u

# Установить библиотеки
sudo apt-get update
sudo apt-get install -y \
    librealsense2-dkms \
    librealsense2-utils \
    librealsense2-dev \
    librealsense2-dbg

# Проверить установку
realsense-viewer
```

### Windows

1. Скачайте установщик: https://github.com/IntelRealSense/librealsense/releases
2. Установите Intel RealSense SDK 2.0
3. Перезагрузите компьютер

### macOS

```bash
brew install librealsense
```

---

## Шаг 2: Проверка подключения камеры

Подключите RealSense D435 к USB 3.0 порту и проверьте:

```bash
# Ubuntu/macOS
rs-enumerate-devices

# Должно показать что-то вроде:
# Device info:
#     Name                          : Intel RealSense D435
#     Serial Number                 : 123456789
#     Firmware Version              : 5.12.7.100
```

Если камера не определяется:
- Попробуйте другой USB порт
- Убедитесь что это USB 3.0 (синий разъем)
- Перезагрузите компьютер
- Обновите firmware через `realsense-viewer`

---

## Шаг 3: Установка Python зависимостей

### Создание виртуального окружения (рекомендуется)

```bash
cd virtual_fitting_room

# Создать виртуальное окружение
python3 -m venv venv

# Активировать
source venv/bin/activate  # Linux/macOS
# или
venv\Scripts\activate  # Windows
```

### Установка зависимостей

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

Это установит:
- `pyrealsense2` - работа с камерой
- `opencv-python` - обработка изображений
- `mediapipe` - определение позы
- `numpy`, `scipy` - математические операции
- `tensorflow` - машинное обучение для сегментации
- И другие зависимости

**Примечание:** Установка TensorFlow может занять несколько минут.

---

## Шаг 4: Тестирование камеры

Запустите тестовый скрипт:

```bash
python src/test_camera.py
```

Вы должны увидеть:
- ✓ Список подключенных устройств
- ✓ Окно с RGB и Depth потоками
- ✓ FPS около 25-30

Нажмите ESC для выхода.

### Устранение проблем

#### Низкий FPS (<20)
- Закройте другие приложения
- Проверьте USB 3.0 подключение
- Снизьте разрешение в config/config.yaml

#### Камера не определяется
```bash
# Проверить USB устройства
lsusb | grep Intel

# Проверить права доступа
sudo usermod -a -G video $USER
# Перелогиниться после этого
```

#### Ошибка "No module named 'pyrealsense2'"
```bash
# Переустановить
pip uninstall pyrealsense2
pip install pyrealsense2
```

---

## Шаг 5: Создание примеров одежды

Запустите скрипт для генерации примеров:

```bash
python src/create_sample_clothing.py
```

Это создаст 11 примеров одежды в `assets/clothing/`:
- 5 футболок (синяя, красная, зеленая, белая, черная)
- 3 худи (серая, темно-синяя, красная)
- 3 куртки (черная, коричневая, зеленая)

### Создание собственной одежды

Для лучших результатов используйте изображения с:
- **Формат:** PNG с прозрачным фоном (alpha channel)
- **Разрешение:** 300-500 пикселей в ширину
- **Вид:** спереди, расправленная одежда
- **Качество:** высокое разрешение, хорошее освещение

Примеры можно создать в:
- Photoshop / GIMP
- Figma / Canva
- Онлайн редакторы (remove.bg для удаления фона)

Сохраните в `assets/clothing/название.png`

#### Продвинутый вариант: мультивидовая одежда

Создайте папку для каждого предмета:
```
assets/clothing/
  my_tshirt/
    front.png          # Основной вид спереди
    front_left.png     # Вид спереди-слева (30°)
    front_right.png    # Вид спереди-справа (30°)
    side_left.png      # Вид сбоку (90°)
    side_right.png     # Вид сбоку (90°)
```

Это позволит системе выбирать правильный вид при повороте тела.

---

## Шаг 6: Запуск приложения

### Базовый запуск

```bash
python src/main.py
```

### С параметрами

```bash
# Указать конкретную одежду
python src/main.py --clothing assets/clothing/tshirt_blue.png

# Использовать другую конфигурацию
python src/main.py --config my_config.yaml

# Отключить режим зеркала
python src/main.py --no-mirror

# Указать папку с одеждой
python src/main.py --clothing-dir /path/to/my/clothes
```

---

## Шаг 7: Использование

### Управление

| Клавиша | Действие |
|---------|----------|
| `ESC` или `Q` | Выход из приложения |
| `←` / `→` | Переключение одежды |
| `P` | Показать/скрыть скелет позы |
| `D` | Показать/скрыть карту глубины |
| `SPACE` | Пауза/возобновление |
| `S` | Сохранить скриншот |

### Советы для лучших результатов

1. **Освещение:** Равномерное, без резких теней
2. **Расстояние:** 1.5-2 метра от камеры
3. **Поза:** Стойте прямо, руки вдоль тела или в стороны
4. **Фон:** Контрастный, однотонный
5. **Одежда:** Облегающая одежда для лучшего определения тела

---

## Настройка производительности

### Для более быстрой работы:

Отредактируйте `config/config.yaml`:

```yaml
camera:
  width: 640      # Было 1280
  height: 480     # Было 720
  fps: 30

pose:
  model_complexity: 0  # Было 1 (0 = быстрее, 2 = точнее)

rendering:
  skip_frames: 1  # Обрабатывать каждый 2-й кадр
```

### Для лучшего качества:

```yaml
camera:
  width: 1920
  height: 1080
  fps: 30

pose:
  model_complexity: 2
  min_detection_confidence: 0.7
  min_tracking_confidence: 0.7

segmentation:
  threshold: 0.6
  refine_edges: true

depth:
  bilateral_filter: true
```

---

## Устранение проблем

### Одежда не появляется
- Проверьте что файлы одежды загружены: смотрите вывод в консоли
- Убедитесь что PNG файлы имеют alpha канал
- Попробуйте создать примеры: `python src/create_sample_clothing.py`

### Одежда неправильно позиционируется
- Станьте на расстоянии 1.5-2м от камеры
- Убедитесь что тело полностью в кадре
- Включите отображение скелета (`P`) для проверки определения позы

### Руки просвечивают сквозь одежду
- Проверьте что depth stream работает
- Увеличьте `occlusion_threshold` в config.yaml
- Убедитесь что освещение равномерное

### Низкая производительность
- Снизьте разрешение в config
- Закройте другие приложения
- Используйте `model_complexity: 0`
- Установите `skip_frames: 1` или `2`

---

## Следующие шаги

✅ Система работает! Теперь вы можете:

1. **Добавить свою одежду** - создайте PNG файлы
2. **Настроить параметры** - экспериментируйте с config.yaml
3. **Улучшить точность** - добавьте мультивидовые изображения
4. **Записать видео** - используйте OBS или встроенные инструменты
5. **Поделиться** - покажите друзьям!

---

## Дополнительные ресурсы

- Intel RealSense: https://www.intelrealsense.com/
- MediaPipe: https://google.github.io/mediapipe/
- OpenCV: https://docs.opencv.org/

## Поддержка

При возникновении проблем:
1. Проверьте [Issues](https://github.com/yourusername/virtual-fitting-room/issues)
2. Запустите `python src/test_camera.py` для диагностики
3. Включите verbose режим в config: `debug: verbose: true`
