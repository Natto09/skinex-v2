# SKINEX dermatoscope light — CircuitPython for Seeed XIAO RP2040
# Copy this file + lib/neopixel.mpy to the CIRCUITPY drive.
# Wiring: LED ring DIN -> 330 ohm -> D10, 5V -> 5V, GND -> GND; push button D1 -> GND.
# (3.3 V data into a 5 V ring is borderline: if colours flicker, add a 74AHCT125 level
#  shifter or power the ring from 3V3.)
#
# Each press changes the light. Different colours reach different depths and are
# absorbed by different molecules, so they show different structures:
#   white  — normal cross-polarised dermoscopy (what the AI was trained on)
#   green  — hemoglobin absorbs strongly -> vessels / red areas stand out
#   blue   — shallow; melanin absorbs strongly -> superficial pigment
#   red    — deepest; melanin absorbs least -> deeper structures
#   off
import time

import board
import digitalio
import neopixel

N_LEDS = 12
BRIGHTNESS = 0.35          # enough for the phone; keeps the LEDs and skin cool
MODES = [("white", (255, 255, 255)), ("green", (0, 255, 0)), ("blue", (0, 0, 255)),
         ("red", (255, 0, 0)), ("off", (0, 0, 0))]

pixels = neopixel.NeoPixel(board.D10, N_LEDS, brightness=BRIGHTNESS, auto_write=True)
button = digitalio.DigitalInOut(board.D1)
button.switch_to_input(pull=digitalio.Pull.UP)

mode = 0
pixels.fill(MODES[mode][1])
was_pressed = False
while True:
    pressed = not button.value
    if pressed and not was_pressed:
        mode = (mode + 1) % len(MODES)
        pixels.fill(MODES[mode][1])
        print("light:", MODES[mode][0])
    was_pressed = pressed
    time.sleep(0.03)
