import time
from machine import FPIOA, PWM


SERVO_PIN = 42
SERVO_CHANNEL = 0
SERVO_FREQ_HZ = 50
GATE_CLOSED_US = 900
GATE_OPEN_US = 2100


def write_us(pwm, pulse_us):
    pwm.duty_ns(int(pulse_us) * 1000)
    time.sleep_ms(800)


fpioa = FPIOA()
fpioa.set_function(SERVO_PIN, FPIOA.PWM0)

pwm = PWM(
    SERVO_CHANNEL,
    freq=SERVO_FREQ_HZ,
    duty_ns=GATE_CLOSED_US * 1000,
)

try:
    while True:
        print("closed", GATE_CLOSED_US)
        write_us(pwm, GATE_CLOSED_US)
        time.sleep(2)

        print("open", GATE_OPEN_US)
        write_us(pwm, GATE_OPEN_US)
        time.sleep(2)
finally:
    write_us(pwm, GATE_CLOSED_US)
    pwm.deinit()
