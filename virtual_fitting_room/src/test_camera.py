#!/usr/bin/env python3
"""
Test RealSense D435 camera connection and streams
"""

import sys

try:
    import pyrealsense2 as rs
    import numpy as np
    import cv2
except ImportError as e:
    print(f"Error: Missing required library: {e}")
    print("\nPlease install dependencies:")
    print("  pip install pyrealsense2 opencv-python numpy")
    sys.exit(1)


def test_enumerate_devices():
    """Test if RealSense devices are connected"""
    print("=" * 50)
    print("Testing RealSense Device Enumeration")
    print("=" * 50)

    ctx = rs.context()
    devices = ctx.query_devices()

    if len(devices) == 0:
        print("❌ No RealSense devices found!")
        print("\nTroubleshooting:")
        print("1. Check USB connection (use USB 3.0 port)")
        print("2. Run: rs-enumerate-devices")
        print("3. Check camera permissions")
        print("4. Try: sudo apt-get install librealsense2-utils")
        return False

    print(f"✓ Found {len(devices)} RealSense device(s)\n")

    for i, dev in enumerate(devices):
        print(f"Device {i}:")
        print(f"  Name: {dev.get_info(rs.camera_info.name)}")
        print(f"  Serial: {dev.get_info(rs.camera_info.serial_number)}")
        print(f"  Firmware: {dev.get_info(rs.camera_info.firmware_version)}")
        print()

    return True


def test_streams():
    """Test RGB and Depth streams"""
    print("=" * 50)
    print("Testing Camera Streams")
    print("=" * 50)

    # Create pipeline
    pipeline = rs.pipeline()
    config = rs.config()

    # Configure streams
    config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
    config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)

    try:
        # Start pipeline
        print("Starting camera streams...")
        profile = pipeline.start(config)

        # Get depth scale
        depth_sensor = profile.get_device().first_depth_sensor()
        depth_scale = depth_sensor.get_depth_scale()
        print(f"✓ Depth scale: {depth_scale}")

        # Get intrinsics
        color_stream = profile.get_stream(rs.stream.color)
        intrinsics = color_stream.as_video_stream_profile().get_intrinsics()
        print(f"✓ RGB resolution: {intrinsics.width}x{intrinsics.height}")
        print(f"✓ Focal length: fx={intrinsics.fx:.1f}, fy={intrinsics.fy:.1f}")

        print("\n✓ Camera streams started successfully!")
        print("\nPress ESC to exit, S to save sample images...")

        # Align depth to color
        align = rs.align(rs.stream.color)

        frame_count = 0

        while True:
            # Wait for frames
            frames = pipeline.wait_for_frames()
            aligned_frames = align.process(frames)

            color_frame = aligned_frames.get_color_frame()
            depth_frame = aligned_frames.get_depth_frame()

            if not color_frame or not depth_frame:
                continue

            # Convert to numpy
            color_image = np.asanyarray(color_frame.get_data())
            depth_image = np.asanyarray(depth_frame.get_data())

            # Normalize depth for visualization
            depth_colormap = cv2.applyColorMap(
                cv2.convertScaleAbs(depth_image, alpha=0.03),
                cv2.COLORMAP_JET
            )

            # Stack images horizontally
            images = np.hstack((color_image, depth_colormap))

            # Add frame count
            cv2.putText(
                images,
                f"Frame: {frame_count}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

            cv2.imshow('RealSense Test (RGB | Depth)', images)

            frame_count += 1

            # Handle keyboard
            key = cv2.waitKey(1)

            if key == 27:  # ESC
                break
            elif key == ord('s') or key == ord('S'):
                cv2.imwrite('test_rgb.png', color_image)
                cv2.imwrite('test_depth.png', depth_colormap)
                print("✓ Sample images saved: test_rgb.png, test_depth.png")

        print(f"\n✓ Test completed! Processed {frame_count} frames")

    except Exception as e:
        print(f"❌ Error: {e}")
        return False

    finally:
        pipeline.stop()
        cv2.destroyAllWindows()

    return True


def test_frame_rate():
    """Test actual frame rate"""
    print("=" * 50)
    print("Testing Frame Rate")
    print("=" * 50)

    import time

    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.color, 1280, 720, rs.format.bgr8, 30)
    config.enable_stream(rs.stream.depth, 1280, 720, rs.format.z16, 30)

    try:
        pipeline.start(config)

        print("Measuring FPS for 5 seconds...")

        frame_count = 0
        start_time = time.time()
        test_duration = 5.0

        while time.time() - start_time < test_duration:
            frames = pipeline.wait_for_frames()
            frame_count += 1

        elapsed = time.time() - start_time
        fps = frame_count / elapsed

        print(f"✓ Processed {frame_count} frames in {elapsed:.2f}s")
        print(f"✓ Average FPS: {fps:.1f}")

        if fps >= 25:
            print("✓ Frame rate is good!")
        else:
            print("⚠ Frame rate is low. Check USB connection.")

    except Exception as e:
        print(f"❌ Error: {e}")
        return False

    finally:
        pipeline.stop()

    return True


def main():
    """Run all tests"""
    print("\n🔍 RealSense D435 Camera Test Suite\n")

    # Test 1: Enumerate devices
    if not test_enumerate_devices():
        sys.exit(1)

    # Test 2: Streams
    if not test_streams():
        print("\n❌ Stream test failed!")
        sys.exit(1)

    # Test 3: Frame rate
    if not test_frame_rate():
        print("\n⚠ Frame rate test failed, but camera works")

    print("\n" + "=" * 50)
    print("✓ All tests passed!")
    print("=" * 50)
    print("\nYour RealSense D435 is ready to use!")
    print("Run the main application with:")
    print("  python src/main.py")
    print()


if __name__ == "__main__":
    main()
