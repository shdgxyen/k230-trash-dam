import gc
import time

from machine import PWM
from libs.PipeLine import PipeLine
from libs.YOLO import YOLOv5
from libs.Utils import *


# Model files copied to the CanMV board. Change these values to match your board.
KMODEL_PATH = "/data/leaf_bottle_cls.kmodel"
LABELS = ["leaf", "bottle", "background"]
MODEL_INPUT_SIZE = [224, 224]
RGB888P_SIZE = [640, 360]
DISPLAY_MODE = "lcd"

# Classification threshold and debounce settings.
CONFIDENCE_THRESHOLD = 0.65
STABLE_FRAMES = 3
LOG_EVERY_MS = 500

# Servo PWM settings. Use a separate 5 V supply for the servo and common GND.
SERVO_PIN = 42
SERVO_FREQ_HZ = 50
GATE_CLOSED_US = 900
GATE_OPEN_US = 2100
SERVO_MIN_US = 500
SERVO_MAX_US = 2500

# Gate policy: bottles open the gate; leaves and background close it.
OPEN_LABELS = ("bottle", "water_bottle")
CLOSE_LABELS = ("leaf", "background")


def clamp(value, low, high):
    if value < low:
        return low
    if value > high:
        return high
    return value


class ServoGate:
    def __init__(self, pin, closed_us, open_us):
        self.closed_us = int(closed_us)
        self.open_us = int(open_us)
        self.state = None
        self.pwm = PWM(pin, freq=SERVO_FREQ_HZ, duty_ns=self.closed_us * 1000)
        self.close()

    def _write_us(self, pulse_us):
        pulse_us = clamp(int(pulse_us), SERVO_MIN_US, SERVO_MAX_US)
        self.pwm.duty_ns(pulse_us * 1000)

    def open(self):
        if self.state != "open":
            self._write_us(self.open_us)
            self.state = "open"
            print("gate=open")

    def close(self):
        if self.state != "closed":
            self._write_us(self.closed_us)
            self.state = "closed"
            print("gate=closed")

    def deinit(self):
        self.pwm.deinit()


class StableGateDecision:
    def __init__(self, stable_frames):
        self.stable_frames = stable_frames
        self.last_label = None
        self.streak = 0
        self.current_action = None

    def update(self, label, score):
        if label is None or score < CONFIDENCE_THRESHOLD:
            label = "background"

        if label == self.last_label:
            self.streak += 1
        else:
            self.last_label = label
            self.streak = 1

        if self.streak < self.stable_frames:
            return None

        if label in OPEN_LABELS:
            action = "open"
        elif label in CLOSE_LABELS:
            action = "close"
        else:
            action = None

        if action == self.current_action:
            return None

        self.current_action = action
        return action


def parse_classification_result(res, labels):
    """Return (label, score) from YOLO classify result."""
    if res is None:
        return None, 0.0

    item = res
    if isinstance(res, (list, tuple)) and len(res) > 0:
        if isinstance(res[0], (list, tuple)):
            item = res[0]

    if isinstance(item, (list, tuple)) and len(item) >= 2:
        class_id = int(item[0])
        score = float(item[1])
        if class_id >= 0 and class_id < len(labels):
            return labels[class_id], score

    return None, 0.0


def main():
    gate = None
    pl = None
    yolo = None
    last_log_ms = time.ticks_ms()

    try:
        gate = ServoGate(SERVO_PIN, GATE_CLOSED_US, GATE_OPEN_US)

        pl = PipeLine(rgb888p_size=RGB888P_SIZE, display_mode=DISPLAY_MODE)
        pl.create()
        display_size = pl.get_display_size()

        yolo = YOLOv5(
            task_type="classify",
            mode="video",
            kmodel_path=KMODEL_PATH,
            labels=LABELS,
            rgb888p_size=RGB888P_SIZE,
            model_input_size=MODEL_INPUT_SIZE,
            display_size=display_size,
            conf_thresh=CONFIDENCE_THRESHOLD,
            debug_mode=0,
        )
        yolo.config_preprocess()

        decision = StableGateDecision(STABLE_FRAMES)
        while True:
            with ScopedTiming("total", 0):
                img = pl.get_frame()
                res = yolo.run(img)
                label, score = parse_classification_result(res, LABELS)
                action = decision.update(label, score)

                if action == "open":
                    gate.open()
                elif action == "close":
                    gate.close()

                yolo.draw_result(res, pl.osd_img)
                pl.show_image()

                now = time.ticks_ms()
                if time.ticks_diff(now, last_log_ms) >= LOG_EVERY_MS:
                    print("label={}, score={:.2f}, gate={}".format(label, score, gate.state))
                    last_log_ms = now

                gc.collect()

    except KeyboardInterrupt:
        print("stopped")
    finally:
        if gate:
            gate.close()
            time.sleep_ms(300)
            gate.deinit()
        if yolo:
            yolo.deinit()
        if pl:
            pl.destroy()
        gc.collect()


if __name__ == "__main__":
    main()
