"""
Sensor reading abstraction for greenhouse edge nodes.
Reads temperature, humidity, CO2, pressure from SenseHAT and soil moisture
from an I2C ADC. Falls back to mock values when hardware is unavailable.
"""

from __future__ import annotations

import random
import time
from typing import Optional

import structlog
from pydantic import BaseModel, Field

logger = structlog.get_logger(__name__)

# Try importing SenseHAT — fails gracefully on non-Pi hardware
try:
    from sense_hat import SenseHat as _SenseHat  # type: ignore[import]
    _SENSEHAT_AVAILABLE = True
except ImportError:
    _SENSEHAT_AVAILABLE = False
    logger.info("sensehat_not_available", fallback="mock_sensors")

# Try importing SMBus for I2C soil moisture sensor (e.g. Capacitive v1.2 at 0x48)
try:
    import smbus2 as smbus  # type: ignore[import]
    _I2C_AVAILABLE = True
except ImportError:
    _I2C_AVAILABLE = False

# I2C address of the ADS1115 / soil moisture ADC
_SOIL_I2C_ADDRESS = 0x48
_SOIL_I2C_BUS = 1
_SOIL_DRY_RAW = 17000   # raw ADC count at 0% moisture
_SOIL_WET_RAW = 8500    # raw ADC count at 100% moisture


class SensorReading(BaseModel):
    timestamp: float = Field(..., description="Unix epoch seconds")
    temperature_c: float
    humidity_pct: float = Field(..., ge=0.0, le=100.0)
    co2_ppm: float
    pressure_hpa: float
    soil_moisture_pct: float = Field(..., ge=0.0, le=100.0)
    node_id: Optional[str] = None


class SensorReader:
    """
    Reads environmental sensors and returns SensorReading instances.

    On hardware: SenseHAT provides temperature, humidity, pressure.
    CO2 is read from an MH-Z19 (or mocked if unavailable).
    Soil moisture is read from a capacitive sensor via ADS1115.
    """

    def __init__(self, node_id: Optional[str] = None) -> None:
        self._node_id = node_id
        self._sense: Optional[object] = None
        self._i2c_bus: Optional[object] = None
        self._mock_mode = not _SENSEHAT_AVAILABLE

        if _SENSEHAT_AVAILABLE:
            try:
                self._sense = _SenseHat()  # type: ignore[operator]
                self._sense.clear()
                logger.info("sensehat_initialized")
            except Exception as exc:
                logger.warning("sensehat_init_failed", error=str(exc), fallback="mock_sensors")
                self._mock_mode = True

        if _I2C_AVAILABLE and not self._mock_mode:
            try:
                self._i2c_bus = smbus.SMBus(_SOIL_I2C_BUS)
                logger.info("i2c_initialized", bus=_SOIL_I2C_BUS, address=hex(_SOIL_I2C_ADDRESS))
            except Exception as exc:
                logger.warning("i2c_init_failed", error=str(exc))
                self._i2c_bus = None

    def read(self) -> SensorReading:
        """
        Read all sensors and return a SensorReading.
        Falls back to plausible mock values if hardware is unavailable.
        """
        if self._mock_mode:
            return self._mock_reading()

        return self._hardware_reading()

    def _hardware_reading(self) -> SensorReading:
        sense = self._sense

        try:
            temperature = sense.get_temperature_from_humidity()  # type: ignore[union-attr]
            humidity = sense.get_humidity()  # type: ignore[union-attr]
            pressure = sense.get_pressure()  # type: ignore[union-attr]
        except Exception as exc:
            logger.error("sensehat_read_failed", error=str(exc))
            raise RuntimeError(f"SenseHAT read failed: {exc}") from exc

        # Correct for Pi CPU heat bleed-through (empirical offset ~3-5°C)
        temperature = temperature - 4.0

        co2 = self._read_mhz19_co2()
        soil = self._read_soil_moisture()

        reading = SensorReading(
            timestamp=time.time(),
            temperature_c=round(temperature, 2),
            humidity_pct=round(min(max(humidity, 0.0), 100.0), 2),
            co2_ppm=round(co2, 1),
            pressure_hpa=round(pressure, 2),
            soil_moisture_pct=round(soil, 2),
            node_id=self._node_id,
        )
        logger.debug(
            "sensor_reading",
            temp=reading.temperature_c,
            humidity=reading.humidity_pct,
            co2=reading.co2_ppm,
        )
        return reading

    def _read_mhz19_co2(self) -> float:
        """
        Read CO2 ppm from MH-Z19B via UART at /dev/ttyAMA0.
        Returns 400.0 (atmospheric baseline) if sensor unavailable.
        """
        try:
            import serial  # type: ignore[import]
            cmd = b"\xff\x01\x86\x00\x00\x00\x00\x00\x79"
            with serial.Serial("/dev/ttyAMA0", 9600, timeout=2) as ser:
                ser.write(cmd)
                response = ser.read(9)
                if len(response) == 9 and response[0] == 0xFF and response[1] == 0x86:
                    ppm = (response[2] << 8) | response[3]
                    return float(ppm)
        except Exception as exc:
            logger.warning("mhz19_read_failed", error=str(exc), fallback=400.0)
        return 400.0

    def _read_soil_moisture(self) -> float:
        """
        Read soil moisture from capacitive sensor via ADS1115.
        Returns 50.0 (midpoint) if I2C unavailable.
        """
        if self._i2c_bus is None:
            return 50.0

        try:
            # ADS1115: write config register, then read conversion register
            config = [0xC3, 0x83]  # Single-shot, AIN0, ±4.096V, 128SPS
            self._i2c_bus.write_i2c_block_data(_SOIL_I2C_ADDRESS, 0x01, config)
            time.sleep(0.01)
            data = self._i2c_bus.read_i2c_block_data(_SOIL_I2C_ADDRESS, 0x00, 2)
            raw = (data[0] << 8) | data[1]
            if raw > 32767:
                raw -= 65536
            # Map raw → 0-100% (inverted: lower raw = wetter)
            pct = ((_SOIL_DRY_RAW - raw) / (_SOIL_DRY_RAW - _SOIL_WET_RAW)) * 100.0
            return float(min(max(pct, 0.0), 100.0))
        except Exception as exc:
            logger.warning("i2c_soil_read_failed", error=str(exc))
            return 50.0

    def _mock_reading(self) -> SensorReading:
        """Generate plausible mock sensor readings for dev/testing."""
        return SensorReading(
            timestamp=time.time(),
            temperature_c=round(random.uniform(18.0, 28.0), 2),
            humidity_pct=round(random.uniform(50.0, 85.0), 2),
            co2_ppm=round(random.uniform(400.0, 1200.0), 1),
            pressure_hpa=round(random.uniform(1008.0, 1020.0), 2),
            soil_moisture_pct=round(random.uniform(30.0, 80.0), 2),
            node_id=self._node_id,
        )

    def close(self) -> None:
        """Release hardware resources."""
        if self._i2c_bus is not None:
            try:
                self._i2c_bus.close()
            except Exception:
                pass
        if self._sense is not None:
            try:
                self._sense.clear()
            except Exception:
                pass
        logger.info("sensors_closed")
