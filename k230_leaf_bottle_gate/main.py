"""CanMV K230 self-learning leaf/bottle gate controller.

Target environment: 01Studio CanMV K230 image V1.4-41, 3.5-inch LCD.
The bundled recognition.kmodel extracts image features. Press KEY to register
leaf, bottle, and empty-scene samples; no model training is required.
"""

import gc
import os
import time

import nncase_runtime as nn
import ulab.numpy as np
from libs.AI2D import Ai2d
from libs.AIBase import AIBase
from libs.PipeLine import PipeLine, ScopedTiming
from machine import FPIOA, PWM, Pin
from media.media import *
from media.sensor import *


# 01Studio V1.4-41 image resources.
KMODEL_PATH = "/sdcard/examples/kmodel/recognition.kmodel"
DATABASE_PATH = "/sdcard/leaf_bottle_features/"
READY_FILE = DATABASE_PATH + "_ready.txt"

# Two target classes plus an empty-scene safety class.
LABELS = ("leaf", "bottle", "empty")
FEATURE_COUNTS = (3, 3, 2)
DATABASE_SIGNATURE = "v1|leaf:3|bottle:3|empty:2"
FEATURE_ELEMENT_BYTES = 4

# Set True for one boot when all features must be registered again.
FORCE_RELEARN = False

# 3.5-inch 01Studio MIPI display configuration.
DISPLAY_MODE = "st7701"
DISPLAY_SIZE = [800, 480]
RGB888P_SIZE = [1920, 1080]
MODEL_INPUT_SIZE = [224, 224]
CROP_SIZE = 400

# Similarity filtering. Tune these after observing real board scores.
MATCH_THRESHOLD = 0.60
MIN_MARGIN = 0.05

# Board KEY and gate servo.
KEY_PIN = 21
SERVO_PIN = 42
SERVO_CHANNEL = 0
SERVO_FREQ_HZ = 50
GATE_CLOSED_US = 900
GATE_OPEN_US = 2100
SERVO_MIN_US = 500
SERVO_MAX_US = 2500

# Gate debounce and minimum-open time.
OPEN_STABLE_FRAMES = 3
CLOSE_STABLE_FRAMES = 5
MIN_OPEN_MS = 1200
LOG_EVERY_MS = 500


def clamp(value, low, high):
    if value < low:
        return low
    if value > high:
        return high
    return value


def path_exists(path):
    try:
        os.stat(path)
        return True
    except OSError:
        return False


def clear_database():
    if not path_exists(DATABASE_PATH):
        os.mkdir(DATABASE_PATH)
        return

    for name in os.listdir(DATABASE_PATH):
        path = DATABASE_PATH + name
        try:
            os.remove(path)
        except OSError:
            pass


def expected_feature_files():
    files = []
    for label_index in range(len(LABELS)):
        label = LABELS[label_index]
        for sample_index in range(FEATURE_COUNTS[label_index]):
            files.append((label, DATABASE_PATH + label + "_" + str(sample_index) + ".bin"))
    return files


def database_is_ready():
    if not path_exists(READY_FILE):
        return False

    try:
        with open(READY_FILE, "r") as marker:
            if marker.read() != DATABASE_SIGNATURE:
                return False

        expected_size = None
        for _, path in expected_feature_files():
            if not path_exists(path):
                return False
            size = os.stat(path)[6]
            if size <= 0 or size % FEATURE_ELEMENT_BYTES != 0:
                return False
            if expected_size is None:
                expected_size = size
            elif size != expected_size:
                return False
        return True
    except OSError:
        return False


def load_database():
    database = []
    for label, path in expected_feature_files():
        with open(path, "rb") as feature_file:
            data = feature_file.read()
        # np.frombuffer may reference the temporary bytes object. Make an
        # independent array because the main loop runs gc.collect() every frame.
        vector = np.array(np.frombuffer(data, dtype=np.float))
        database.append((label, vector))
    return database


def finish_database():
    with open(READY_FILE, "w") as marker:
        marker.write(DATABASE_SIGNATURE)


def key_pressed(key):
    if key.value() != 0:
        return False
    time.sleep_ms(10)
    if key.value() != 0:
        return False
    while key.value() == 0:
        time.sleep_ms(10)
    return True


def startup_relearn_requested(key, hold_ms=1500):
    if key.value() != 0:
        return False

    started = time.ticks_ms()
    while key.value() == 0:
        if time.ticks_diff(time.ticks_ms(), started) >= hold_ms:
            while key.value() == 0:
                time.sleep_ms(10)
            return True
        time.sleep_ms(20)
    return False


class ServoGate:
    def __init__(self):
        self.pwm = PWM(
            SERVO_CHANNEL,
            freq=SERVO_FREQ_HZ,
            duty_ns=GATE_CLOSED_US * 1000,
        )
        self.state = "closed"
        print("gate=closed")

    def _write_us(self, pulse_us):
        pulse_us = clamp(int(pulse_us), SERVO_MIN_US, SERVO_MAX_US)
        self.pwm.duty_ns(pulse_us * 1000)

    def open(self):
        if self.state != "open":
            self._write_us(GATE_OPEN_US)
            self.state = "open"
            print("gate=open")

    def close(self):
        if self.state != "closed":
            self._write_us(GATE_CLOSED_US)
            self.state = "closed"
            print("gate=closed")

    def deinit(self):
        self.pwm.deinit()


class GateDecision:
    def __init__(self):
        self.candidate = None
        self.streak = 0
        self.opened_at = 0

    def update(self, label, gate_state):
        desired = "open" if label == "bottle" else "closed"

        if desired == self.candidate:
            self.streak += 1
        else:
            self.candidate = desired
            self.streak = 1

        required = OPEN_STABLE_FRAMES if desired == "open" else CLOSE_STABLE_FRAMES
        if self.streak < required or desired == gate_state:
            return None

        now = time.ticks_ms()
        if desired == "closed" and gate_state == "open":
            if time.ticks_diff(now, self.opened_at) < MIN_OPEN_MS:
                return None

        if desired == "open":
            self.opened_at = now
        return desired


class SelfLearningApp(AIBase):
    def __init__(self, kmodel_path, rgb888p_size, display_size, debug_mode=0):
        super().__init__(kmodel_path, MODEL_INPUT_SIZE, rgb888p_size, debug_mode)
        self.rgb888p_size = [ALIGN_UP(rgb888p_size[0], 16), rgb888p_size[1]]
        self.display_size = [ALIGN_UP(display_size[0], 16), display_size[1]]
        self.debug_mode = debug_mode

        self.crop_w = CROP_SIZE
        self.crop_h = CROP_SIZE
        self.crop_x = self.rgb888p_size[0] / 2.0 - self.crop_w / 2.0
        self.crop_y = self.rgb888p_size[1] / 2.0 - self.crop_h / 2.0

        self.crop_x_osd = int(self.crop_x / self.rgb888p_size[0] * self.display_size[0])
        self.crop_y_osd = int(self.crop_y / self.rgb888p_size[1] * self.display_size[1])
        self.crop_w_osd = int(self.crop_w / self.rgb888p_size[0] * self.display_size[0])
        self.crop_h_osd = int(self.crop_h / self.rgb888p_size[1] * self.display_size[1])

        self.ai2d = Ai2d(debug_mode)
        self.ai2d.set_ai2d_dtype(
            nn.ai2d_format.NCHW_FMT,
            nn.ai2d_format.NCHW_FMT,
            np.uint8,
            np.uint8,
        )

    def config_preprocess(self, input_image_size=None):
        with ScopedTiming("set preprocess config", self.debug_mode > 0):
            input_size = input_image_size if input_image_size else self.rgb888p_size
            self.ai2d.crop(
                int(self.crop_x),
                int(self.crop_y),
                int(self.crop_w),
                int(self.crop_h),
            )
            self.ai2d.resize(nn.interp_method.tf_bilinear, nn.interp_mode.half_pixel)
            self.ai2d.build(
                [1, 3, input_size[1], input_size[0]],
                [1, 3, MODEL_INPUT_SIZE[1], MODEL_INPUT_SIZE[0]],
            )

    def postprocess(self, results):
        return results[0][0]

    def similarity(self, output_vec, saved_vec):
        product = sum(output_vec * saved_vec)
        output_norm = np.sqrt(sum(output_vec * output_vec))
        saved_norm = np.sqrt(sum(saved_vec * saved_vec))
        if output_norm == 0 or saved_norm == 0:
            return 0.0
        return product / (output_norm * saved_norm)

    def match_feature(self, feature, database):
        best_by_label = {}
        for label in LABELS:
            best_by_label[label] = -1.0

        for label, saved_vec in database:
            score = self.similarity(feature, saved_vec)
            if score > best_by_label[label]:
                best_by_label[label] = score

        ranked = []
        for label in LABELS:
            ranked.append((label, best_by_label[label]))
        ranked = sorted(ranked, key=lambda item: item[1], reverse=True)

        best_label, best_score = ranked[0]
        second_score = ranked[1][1] if len(ranked) > 1 else -1.0
        margin = best_score - second_score
        if best_score < MATCH_THRESHOLD or margin < MIN_MARGIN:
            return "unknown", best_score, margin
        return best_label, best_score, margin

    def draw_registration(self, pl, label, sample_number, sample_total):
        pl.osd_img.clear()
        pl.osd_img.draw_rectangle(
            self.crop_x_osd,
            self.crop_y_osd,
            self.crop_w_osd,
            self.crop_h_osd,
            color=(255, 255, 0, 255),
            thickness=4,
        )
        text = "LEARN {} {}/{}: place in box, press KEY".format(
            label,
            sample_number,
            sample_total,
        )
        pl.osd_img.draw_string_advanced(20, 20, 28, text, color=(255, 255, 255, 0))
        pl.osd_img.draw_string_advanced(
            20,
            55,
            24,
            "Use a dark matte background for the white bottle",
            color=(255, 255, 255, 0),
        )

    def draw_result(self, pl, label, score, margin, gate_state):
        pl.osd_img.clear()
        pl.osd_img.draw_rectangle(
            self.crop_x_osd,
            self.crop_y_osd,
            self.crop_w_osd,
            self.crop_h_osd,
            color=(255, 255, 0, 255),
            thickness=4,
        )
        text = "{} score={:.2f} gap={:.2f} gate={}".format(
            label,
            score,
            margin,
            gate_state,
        )
        color = (255, 0, 255, 0) if label == "bottle" else (255, 255, 255, 0)
        pl.osd_img.draw_string_advanced(20, 20, 30, text, color=color)


def main():
    fpioa = FPIOA()
    fpioa.set_function(KEY_PIN, FPIOA.GPIO21)
    fpioa.set_function(SERVO_PIN, FPIOA.PWM0)

    key = Pin(KEY_PIN, Pin.IN, Pin.PULL_UP)
    gate = None
    pipeline = None
    learner = None
    database = []
    last_log_ms = time.ticks_ms()

    try:
        gate = ServoGate()

        relearn = FORCE_RELEARN or startup_relearn_requested(key)
        if relearn or not database_is_ready():
            clear_database()
            learning = True
            label_index = 0
            sample_index = 0
            print("feature registration required")
        else:
            learning = False
            label_index = len(LABELS)
            sample_index = 0
            database = load_database()
            print("loaded {} saved features".format(len(database)))

        pipeline = PipeLine(
            rgb888p_size=RGB888P_SIZE,
            display_size=DISPLAY_SIZE,
            display_mode=DISPLAY_MODE,
        )
        pipeline.create(Sensor(width=RGB888P_SIZE[0], height=RGB888P_SIZE[1]))

        learner = SelfLearningApp(
            KMODEL_PATH,
            rgb888p_size=RGB888P_SIZE,
            display_size=DISPLAY_SIZE,
            debug_mode=0,
        )
        learner.config_preprocess()
        decision = GateDecision()

        while True:
            image = pipeline.get_frame()
            feature = learner.run(image)

            if learning:
                label = LABELS[label_index]
                learner.draw_registration(
                    pipeline,
                    label,
                    sample_index + 1,
                    FEATURE_COUNTS[label_index],
                )

                if key_pressed(key):
                    path = DATABASE_PATH + label + "_" + str(sample_index) + ".bin"
                    with open(path, "wb") as feature_file:
                        feature_file.write(feature.tobytes())
                    print("saved", path)

                    sample_index += 1
                    if sample_index >= FEATURE_COUNTS[label_index]:
                        label_index += 1
                        sample_index = 0

                    if label_index >= len(LABELS):
                        finish_database()
                        database = load_database()
                        learning = False
                        print("registration complete: {} features".format(len(database)))

            else:
                label, score, margin = learner.match_feature(feature, database)
                action = decision.update(label, gate.state)
                if action == "open":
                    gate.open()
                elif action == "closed":
                    gate.close()

                learner.draw_result(pipeline, label, score, margin, gate.state)

                now = time.ticks_ms()
                if time.ticks_diff(now, last_log_ms) >= LOG_EVERY_MS:
                    print(
                        "label={} score={:.3f} gap={:.3f} gate={}".format(
                            label,
                            score,
                            margin,
                            gate.state,
                        )
                    )
                    last_log_ms = now

            pipeline.show_image()
            gc.collect()

    except KeyboardInterrupt:
        print("stopped")
    finally:
        if gate:
            gate.close()
            time.sleep_ms(300)
            gate.deinit()
        if learner:
            learner.deinit()
        if pipeline:
            pipeline.destroy()
        gc.collect()


if __name__ == "__main__":
    main()
