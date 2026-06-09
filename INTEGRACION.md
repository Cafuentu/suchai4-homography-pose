# INTEGRACIÓN DE HARDWARE — lista de puntos a editar

La integración **crítica** son **3 puntos**: cámara + radio + un timestamp
sincronizado al bus. GPS/IMU son **opcionales/diferibles** (ver abajo). Cada punto
está marcado en el código con el tag exacto y buscable:

```
grep -rn "INTEGRAR HARDWARE" homopose/
```

No necesitas entender el pipeline: en cada punto enchufas el driver y fijas el
puerto/parámetro (que vive en `config/default.yaml`, parcheable por uplink).

### Crítico (debe funcionar onboard)

| # | Qué | Archivo | Función | Dependencia | Puerto / parámetro (config) |
|---|-----|---------|---------|-------------|-----------------------------|
| 1 | Cámara CSI (Pi Camera v2 / IMX219) | `homopose/inputs/camera.py` | `PiCameraFrameSource._open` | `picamera2` | `camera.csi_port` |
| 2 | Radio downlink | `homopose/comms.py` | `Downlink.send` | `pyserial` (o tu stack CSP/AX.25) | `comms.downlink_port` |
| 3 | **Timestamp bus-synced** | `homopose/main.py` (`_gather_burst`, `time.time()`) | — | — | el OBC debe mantener su reloj sincronizado al bus |

El payload corre con `python -m homopose.main` (el OBC lo invoca). La pose es
**monocular**: no usa GPS ni IMU.

### Opcional / diferible (validación; PPK en tierra)

GPS/IMU son la **referencia de validación**, no insumo de la pose. Por defecto van
**OFF** (`gps.enabled`/`imu.enabled` = false): el payload solo pone el timestamp y
la correlación de precisión (PPK) se hace **en tierra** con la telemetría del bus.
Solo cabléalos si quieres un quick-look `te°/re°` onboard.

| # | Qué | Archivo | Función | Dependencia | Puerto / parámetro |
|---|-----|---------|---------|-------------|--------------------|
| 4 | GPS Javad (serial) | `homopose/inputs/gps.py` | `JavadSerialGPS._open` | `pyserial` | `gps.port`, `gps.baudrate` |
| 5 | IMU (I2C) | `homopose/inputs/imu.py` | `I2CImu._open` | `smbus2` | `imu.port`, `imu.address` |

## Pasos

1. **Instala los drivers**: descomenta las líneas que necesites en
   [`requirements-flight.txt`](requirements-flight.txt) (único lugar con
   dependencias de hardware) y `pip install -r requirements-flight.txt`.
2. **Fija los puertos** en [`config/default.yaml`](config/default.yaml) (última
   columna). En vuelo se cambian por uplink, sin reflashear.
3. **Completa el cuerpo** de cada función marcada con `>>> INTEGRAR HARDWARE`
   (mínimo los 2 críticos: cámara y radio). El resto del código no se toca.

> Todo lo demás —trigger de brillo, sequencer, pipeline ORB→matcher→robust→
> homografía, pose, scheduler orbital, almacenamiento (ring-buffer) y el análisis
> de tierra— ya está implementado y corre sin hardware (`--simulate` / `--replay`).
