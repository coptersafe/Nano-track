# Quick Start Guide 🚀

Быстрый старт для Virtual Fitting Room

## Установка за 5 минут

### 1. Установите Intel RealSense SDK

**Ubuntu:**
```bash
sudo apt-get install librealsense2-dkms librealsense2-utils librealsense2-dev
```

**Windows/macOS:** Скачайте с https://github.com/IntelRealSense/librealsense/releases

### 2. Установите Python зависимости

```bash
cd virtual_fitting_room
pip install -r requirements.txt
```

### 3. Создайте примеры одежды

```bash
python src/create_sample_clothing.py
```

### 4. Запустите приложение

```bash
python src/main.py
```

## Проверка камеры

Если что-то не работает, сначала проверьте камеру:

```bash
python src/test_camera.py
```

## Управление

- `←` `→` - переключение одежды
- `P` - показать скелет
- `D` - показать глубину
- `S` - скриншот
- `ESC` - выход

## Советы

1. **Расстояние:** 1.5-2 метра от камеры
2. **Освещение:** равномерное, без теней
3. **Поза:** стойте прямо, руки в стороны
4. **USB:** используйте USB 3.0 порт (синий)

## Если возникли проблемы

### Камера не работает
```bash
# Проверьте подключение
rs-enumerate-devices

# Обновите права
sudo usermod -a -G video $USER
```

### Низкий FPS
Отредактируйте `config/config.yaml`:
```yaml
camera:
  width: 640
  height: 480

pose:
  model_complexity: 0
```

### Нет одежды
```bash
# Создайте примеры
python src/create_sample_clothing.py

# Или укажите путь
python src/main.py --clothing-dir /path/to/clothes
```

---

**Готово!** 🎉 Подробная документация: [INSTALLATION.md](INSTALLATION.md)
