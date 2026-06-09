"""homopose flight entrypoint.

On board: capture a short burst of cadence-spaced frames when the brightness
trigger fires, run the (geometric) pipeline over the burst's consecutive pairs,
downlink metrics, and keep 1-2 best-evidence annotated images in a capped ring
buffer. On the ground: ``--replay FOLDER`` or ``--simulate`` runs the exact same
pipeline without hardware.

Ground truth (te/re vs GPS+IMU) is NOT required on board: the pose is monocular.
GPS/IMU are disabled by default (``gps.enabled``/``imu.enabled``); the payload
timestamps each capture with the OBC clock -- which the bus must keep synced --
and the position/attitude correlation (PPK) is done on the ground after downlink.

    python -m homopose.main --replay captures/        # process a folder
    python -m homopose.main --simulate                # no hardware, sim inputs
    python -m homopose.main                            # flight (needs RPi HW)
"""
from __future__ import annotations

import argparse
import os
import time

from .comms import Downlink, packetize
from .config import Config
from .experiment import Experiment, FrameRecord
from .inputs import camera as cam_mod
from .inputs.gps import make_gps
from .inputs.imu import make_imu
from .acquisition.sequencer import Sequencer
from .acquisition.trigger import BrightnessTrigger
from .evidence import select_best, encode_annotated_pair, encode_downlink_copy
from .orbit import scheduler
from .pipeline import matchers, robust
from .storage import ImageRingBuffer


def _gather_burst(source, trigger, sequencer, gps, imu, daylight_only):
    """Yield brightness-gated candidates and assemble one burst."""
    def candidates():
        for img in source.frames():
            dec = trigger.evaluate(img)
            if daylight_only and not dec.fire:
                continue
            # OBC clock; the bus must keep it synced for ground PPK correlation.
            yield (time.time(), dec.grey, img)
    burst = sequencer.collect(candidates())
    records = []
    for kf in burst.frames:
        records.append(FrameRecord(t_unix=kf.t_unix, gray=kf.image,
                                    gps=gps.read(kf.t_unix),
                                    imu=imu.read(kf.t_unix)))
    return burst, records


def _save_evidence(cfg, exp, records, log, store) -> tuple:
    """Keep 1-2 best-evidence annotated pairs (full-frame + ROI border) in the
    hard-capped ring buffer (= layer-3 auto-download queue). Metrics and matches
    are downlinked separately and never evicted."""
    img_cfg = cfg.get("analysis.images", {}) or {}
    rows = select_best(log.rows, img_cfg.get("select_by", "inlier_ratio"),
                       int(img_cfg.get("max_per_run", 2)))
    if not rows:
        return 0, 0
    roi = float(cfg.get("pipeline.roi_fraction", 1.0))
    quality = int(img_cfg.get("jpeg_quality", 85))
    variants = {v.name: v for v in exp.variants}
    mc, rc = exp.pipe.match_cfg, exp.pipe.robust_cfg
    saved = 0
    for r in rows:
        var = variants[r["v"]]
        k = int(r["k"])
        fa, fb = records[k], records[k + 1]
        f1, f2 = exp.pipe.detect(fa.gray), exp.pipe.detect(fb.gray)
        ms = matchers.match(f1, f2, fa.gray.shape, matcher=var.matcher, gms=var.gms,
                            lowe_ratio=float(mc.get("lowe_ratio", 0.75)),
                            cross_check_bf=bool(mc.get("cross_check_bf", False)))
        pts1, pts2 = matchers.matched_points(f1, f2, ms)
        res = robust.estimate(pts1, pts2, fa.gray.shape, method=var.robust,
                              reproj_threshold_px=float(rc.get("reproj_threshold_px", 3.0)),
                              confidence=float(rc.get("confidence", 0.999)),
                              max_iters=int(rc.get("max_iters", 2000)))
        data = encode_annotated_pair(fa.gray, fb.gray, f1, f2, ms,
                                     res.inlier_mask, res.H, r["v"],
                                     f"pair {k}->{k+1}", quality, roi)
        name = f"ev_t{int(r['t'])}_{r['v']}_p{k}.jpg"
        # Full-res original: on-request only (ground requeues it by name).
        if data and store.add(name, data, meta=f"ir={r.get('ir')}", queue=False):
            saved += 1
            # Small downlink copy: this is what the layer-3 FIFO auto-sends.
            dl = encode_downlink_copy(data,
                                      float(cfg.get("comms.downlink_scale", 0.5)),
                                      int(cfg.get("comms.downlink_jpeg_quality", 60)))
            if dl:
                store.add("dl_" + name, dl, meta=f"downlink of {name}", queue=True)
    return saved, store.total_bytes


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="SUCHAI-4 homography pose payload")
    ap.add_argument("--config", default=None, help="path to config yaml")
    ap.add_argument("--replay", default=None, help="folder of frames (ground)")
    ap.add_argument("--simulate", action="store_true", help="sim inputs, no HW")
    ap.add_argument("--csv", default=None, help="write metrics CSV here")
    args = ap.parse_args(argv)

    cfg = Config.load(args.config)
    sim = args.simulate or bool(args.replay)

    cam_model = cam_mod.get_camera_model(cfg["camera"])
    # Orbit plan first: the burst time cap is the (N-1)*cadence window + margin.
    plan = scheduler.summarize(cfg["orbit"],
                               cam_model.footprint_km(cfg.get("orbit.altitude_km")),
                               cfg["acquisition"])
    margin = float(cfg.get("acquisition.burst_seconds_margin", 15.0))
    source = cam_mod.make_frame_source(cfg["camera"], replay_folder=args.replay,
                                       simulate=args.simulate)
    trigger = BrightnessTrigger(cfg["trigger"])
    sequencer = Sequencer(cfg["acquisition"],
                          jpeg_quality=cfg.get("camera.jpeg_quality", 85),
                          max_seconds=plan["burst_window_s"] + margin)
    gps = make_gps(cfg["gps"], simulate=sim)
    imu = make_imu(cfg["imu"], simulate=sim)

    print("[orbit] capture plan:", plan)
    print(f"[camera] K nominal={cam_model.nominal} hfov={cam_model.hfov_deg:.1f} deg "
          f"footprint={plan['footprint_km']} km | ROI={cfg.get('pipeline.roi_fraction', 1.0)}")

    burst, records = _gather_burst(source, trigger, sequencer, gps, imu,
                                   cfg.get("mission.daylight_only", True))
    print(f"[acq] burst: {burst.n} frames ({burst.n - 1} pairs), {burst.total_mb:.2f} MB, "
          f"stop={burst.stop_reason}")
    if burst.n < 2:
        print("[acq] not enough frames for a pair; nothing to do")
        return 0

    exp = Experiment(cfg, cam_model.K)
    log = exp.run(records)
    if args.csv:
        log.to_csv(args.csv)
        print(f"[exp] wrote {len(log.rows)} rows -> {args.csv}")
    print("[exp] per-variant summary:")
    for v, s in log.summary().items():
        print(f"   {v}: {s}")

    store = ImageRingBuffer(os.path.join(cfg.get("acquisition.output_dir", "captures"),
                                         "evidence"),
                            float(cfg.get("acquisition.storage_cap_gb", 0.5)))
    n_img, store_bytes = _save_evidence(cfg, exp, records, log, store)
    print(f"[img] kept {n_img} evidence image(s); store at {store_bytes/1e6:.2f} MB "
          f"(cap {cfg.get('acquisition.storage_cap_gb', 0.5)} GB)")

    dl = Downlink(cfg["comms"])
    # Downlink layer 1 -- metrics + estimated H (top priority, every burst).
    packets = packetize(log.rows, max_bytes=int(cfg.get("comms.max_packet_bytes", 200)))
    sent = dl.send(packets)
    print(f"[comms] L1 metrics+H: {sent} packet(s), "
          f"{sum(len(p) for p in packets)} B "
          f"(max record {max((len(p) for p in packets), default=0)} B)")
    # Layer 2 -- per-pair matches blobs (the geometry insurance).
    if bool(cfg.get("comms.send_matches", True)):
        m_pkts = sum(dl.send_blob(f"mx_p{i}.bin", blob)[0]
                     for i, blob in enumerate(log.matches))
        m_bytes = sum(len(b) for b in log.matches)
        print(f"[comms] L2 matches: {len(log.matches)} blob(s), {m_bytes} B "
              f"total in {m_pkts} packet(s)")
    # Layer 3 -- evidence imagery auto-drains FIFO; freed only on radio ACK.
    if bool(cfg.get("comms.image_auto_downlink", True)):
        queue = store.pending()[:int(cfg.get("comms.images_per_pass", 1))]
        for fname in queue:
            data = store.read(fname)
            n_pkts, acked = dl.send_blob(fname, data)
            if acked:
                store.release(fname)
            else:
                store.mark_sent(fname)
            print(f"[comms] L3 image {fname}: {len(data)} B in {n_pkts} packet(s), "
                  f"ack={acked} -> {'freed' if acked else 'kept (ring buffer)'}")
        print(f"[comms] L3 queue: {len(queue)} sent this pass, "
              f"{len(store.pending())} still pending")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
