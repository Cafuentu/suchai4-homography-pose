# PARA MATI — integración HW en 3 puntos (checklist)

Todo lo demás ya corre solo. Solo necesitas tocar lo de abajo.

## 1. Instala esto (en la RPi)

```bash
pip install -r requirements-flight.txt
pip install picamera2 pyserial
```

(`picamera2` y `pyserial` están comentados en `requirements-flight.txt`; pínalos ahí cuando sepas las versiones.)

## 2. Edita estas líneas (3 puntos, nada más)

**a) Cámara CSI — `homopose/inputs/camera.py:165` (`PiCameraFrameSource._open`)**
El cuerpo ya está escrito con `picamera2`; solo verifica que corre en tu RPi y
ajusta si tu unidad necesita otro modo. Puerto en `config/default.yaml` →
`camera.csi_port` (default 0 = ribbon CSI).

**b) Radio downlink — `homopose/comms.py:207` (`Downlink.send`) y `comms.py:213` (`Downlink.send_blob`)**
Hoy son stubs que solo cuentan paquetes. Reemplaza el cuerpo de `send` por la
escritura real al radio, por ejemplo:

```python
import serial
ser = serial.Serial(self.cfg["downlink_port"], 115200, timeout=1)  # una vez, en __init__
for p in packets:
    ser.write(p)
```

En `send_blob`, además: si tu stack (¿CSP RDP?) confirma recepción, retorna ese
ACK real en vez de `self.cfg.get("radio_ack", False)` — con ACK las imágenes se
liberan solas del buffer. Puerto: `comms.downlink_port` (default `/dev/ttyS0`).

**c) Timestamp sincronizado al bus — `homopose/main.py:46` (`time.time()`)**
No hay código que cambiar AQUÍ: lo que se necesita es que el **reloj del OBC
esté sincronizado al bus** (NTP/PPS/lo que use SUCHAI-4). Si el bus expone otra
fuente de tiempo, reemplaza `time.time()` en esa línea por esa lectura.

## 3. Corre esto para verificar

```bash
python -m homopose.main --simulate
```

Salida esperada (sin hardware): termina sin error y las últimas líneas dicen

```
[comms] L1 metrics+H: 4 packet(s), ...   (max record ~320 B)
[comms] L2 matches: 4 blob(s), ...
[comms] L3 image dl_ev_... ~220000 B in ~550 packet(s), ack=False -> kept (ring buffer)
```

Con la cámara cableada: `python -m homopose.main` (mismas líneas finales).

## 4. Datos que necesitamos de ti

1. **Tasa de downlink real del radio** (¿9600 bps UHF? ¿bytes útiles por pasada?).
2. **Stack del radio**: ¿CSP/AX.25? ¿hay ACK por paquete o por archivo (RDP)?
3. **Referencia de reloj payload↔bus**: ¿cómo se sincroniza el reloj de la RPi
   y con qué deriva (ms)?
4. **Capacidad de almacenamiento** disponible para el payload en la RPi (el
   buffer de imágenes asume 0.5 GB — `acquisition.storage_cap_gb`).
