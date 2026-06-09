# homopose — SUCHAI-4 homography pose payload (flight subset)

On-board payload for the SUCHAI-4 CubeSat (RPi + Pi Camera v2): captures short
bursts of overlapping nadir images, estimates the inter-frame homography with a
deterministic ORB → BF → geometric-estimator pipeline, and downlinks in 3
automatic priority layers — (1) metrics + the estimated H, (2) per-pair match
coordinates, (3) reduced evidence JPEGs (FIFO queue, freed on radio ACK). The
pose is monocular: GPS/IMU are validation references, post-processed on the
ground (PPK), and stay off by default.

This repository is the **flight subset only** (what runs on the RPi + the
integration notes). The comparative ground study lives in the team's full
(private) repository.

## Install (RPi)

```bash
pip install -r requirements-flight.txt
pip install picamera2 pyserial        # hardware drivers (see PARA_MATI.md)
```

## Run

```bash
python -m homopose.main --simulate    # no hardware, synthetic inputs (smoke test)
python -m homopose.main --replay DIR  # process a folder of frames (ground)
python -m homopose.main               # flight (needs camera + radio wired)
```

`--simulate` must end with the three `[comms] L1/L2/L3 ...` lines and no error.

## Hardware integration (3 points)

See **[PARA_MATI.md](PARA_MATI.md)** (checklist with exact file:line) and
[INTEGRACION.md](INTEGRACION.md). Everything is tagged `>>> INTEGRAR HARDWARE`:

```bash
grep -rn "INTEGRAR HARDWARE" homopose/
```

## Configuration

`config/default.yaml` is the single source of truth; every value is
uplink-patchable at runtime (`Config.apply_patch` /
`comms.decode_uplink_patch`), including downlink layer toggles and the image
requeue command (`{"cmd":{"requeue_images":"all"}}`).
