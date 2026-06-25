"""
GPIO relay control for greenhouse actuators.
Controls ventilation damper and alert LED based on detection severity level.
Falls back to simulation mode (log-only) if RPi.GPIO is unavailable.
"""

from __future__ import annotations

from typing import Optional

import structlog

logger = structlog.get_logger(__name__)

# Try importing RPi.GPIO — not available outside a Pi environment
try:
    import RPi.GPIO as GPIO  # type: ignore[import]
    _GPIO_AVAILABLE = True
except ImportError:
    _GPIO_AVAILABLE = False
    logger.info("rpigpio_not_available", fallback="simulation_mode")

# Default pin states (BCM numbering)
_PIN_LOW = 0   # GPIO.LOW
_PIN_HIGH = 1  # GPIO.HIGH

# Alert level → (ventilation_state, led_state)
# ventilation: HIGH = damper open, LOW = damper closed
# led: HIGH = illuminated, LOW = off
_LEVEL_ACTIONS: dict[str, tuple[int, int]] = {
    "healthy": (_PIN_LOW, _PIN_LOW),
    "watch":   (_PIN_LOW, _PIN_HIGH),
    "anomaly": (_PIN_HIGH, _PIN_HIGH),
    "critical": (_PIN_HIGH, _PIN_HIGH),
}


class ActuatorController:
    """
    Controls relay-driven actuators via GPIO.

    Pin mappings are supplied from config and default to BCM 17 (ventilation)
    and 27 (alert LED). In simulate=True mode all operations are logged but no
    GPIO calls are made — useful on non-Pi hardware.
    """

    def __init__(
        self,
        ventilation_pin: int = 17,
        alert_led_pin: int = 27,
        simulate: bool = False,
    ) -> None:
        self._ventilation_pin = ventilation_pin
        self._alert_led_pin = alert_led_pin
        self._simulate = simulate or not _GPIO_AVAILABLE

        if self._simulate and not simulate:
            logger.warning("gpio_unavailable_forced_simulate")

        if not self._simulate:
            self._gpio_setup()

    def _gpio_setup(self) -> None:
        GPIO.setmode(GPIO.BCM)
        GPIO.setwarnings(False)
        GPIO.setup(self._ventilation_pin, GPIO.OUT, initial=GPIO.LOW)
        GPIO.setup(self._alert_led_pin, GPIO.OUT, initial=GPIO.LOW)
        logger.info(
            "gpio_initialized",
            ventilation_pin=self._ventilation_pin,
            alert_led_pin=self._alert_led_pin,
        )

    def trigger_alert(self, level: str) -> None:
        """
        Set actuator states appropriate for the given detection level.

        Args:
            level: One of "healthy", "watch", "anomaly", "critical".
        """
        if level not in _LEVEL_ACTIONS:
            logger.warning("unknown_alert_level", level=level, defaulting_to="watch")
            level = "watch"

        vent_state, led_state = _LEVEL_ACTIONS[level]
        logger.info(
            "trigger_alert",
            level=level,
            ventilation=("open" if vent_state else "closed"),
            alert_led=("on" if led_state else "off"),
            simulate=self._simulate,
        )

        if self._simulate:
            return

        try:
            GPIO.output(self._ventilation_pin, vent_state)
            GPIO.output(self._alert_led_pin, led_state)
        except Exception as exc:
            logger.error(
                "gpio_output_failed",
                pin_vent=self._ventilation_pin,
                pin_led=self._alert_led_pin,
                error=str(exc),
            )
            raise

    def reset(self) -> None:
        """Return all actuators to their default (off/closed) state."""
        logger.info("actuators_reset", simulate=self._simulate)

        if self._simulate:
            return

        try:
            GPIO.output(self._ventilation_pin, GPIO.LOW)
            GPIO.output(self._alert_led_pin, GPIO.LOW)
        except Exception as exc:
            logger.error("gpio_reset_failed", error=str(exc))
            raise

    def cleanup(self) -> None:
        """Release GPIO resources. Call on shutdown."""
        self.reset()
        if not self._simulate:
            try:
                GPIO.cleanup([self._ventilation_pin, self._alert_led_pin])
                logger.info("gpio_cleanup_done")
            except Exception as exc:
                logger.error("gpio_cleanup_failed", error=str(exc))
