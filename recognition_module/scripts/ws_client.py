"""Stream a video file to the live endpoint /ws the way the mobile app does (docs/RECOGNITION_API.md section 7).

Each frame: 8 bytes little-endian float64 capture time + JPEG. At most --in-flight frames wait for their "frame" reply.
Frames are sent at the video's own speed (--fast: as fast as the server takes them). Prints the server's
recognition / set / summary messages.

  python scripts/ws_client.py --url wss://coach.example.com/ws --token <token> --video squat.mp4
  python scripts/ws_client.py --url ws://127.0.0.1:8000/ws --video squat.mp4          # local, no token
"""
from __future__ import annotations

import argparse
import asyncio
import json
import struct
import sys
import time

import cv2

HEADER = struct.Struct("<d")


def frames(path: str, width: int, quality: int):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        sys.exit(f"cannot open {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    i = 0
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        h, w = bgr.shape[:2]
        if w > width:
            bgr = cv2.resize(bgr, (width, round(h * width / w)), interpolation=cv2.INTER_AREA)
        ok, jpg = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
        if ok:
            yield i / fps, jpg.tobytes()
        i += 1
    cap.release()


async def run(a) -> int:
    import websockets

    headers = {"Authorization": f"Bearer {a.token}"} if a.token else None
    stats = {"sent": 0, "skipped": 0, "frames": 0, "body": 0, "bytes": 0}
    replied = asyncio.Event()
    in_flight = 0
    done = asyncio.Event()
    t_start = time.monotonic()

    async with websockets.connect(a.url, additional_headers=headers, max_size=2**24) as ws:
        async def reader():
            nonlocal in_flight
            async for raw in ws:
                m = json.loads(raw)
                kind = m.get("type")
                if kind == "frame":
                    in_flight = max(0, in_flight - 1)
                    stats["frames"] += 1
                    stats["body"] += bool(m.get("present"))
                    replied.set()
                elif kind == "recognition":
                    if not a.quiet:
                        print(f"t={m['t']:6.2f}  {m['status']:<10} {m.get('voted_label') or '-':<20} "
                              f"conf={m.get('voted_conf', 0):.2f} stable={m.get('stable')}")
                elif kind == "set":
                    print(f"SET {m['kind']}: {m['label']} ({m['label_conf']:.2f}) reason={m['reason']}")
                elif kind == "summary":
                    print("SUMMARY", json.dumps(m, indent=1))
                    done.set()
                    return
                elif kind == "error":
                    print("ERROR", m)

        task = asyncio.create_task(reader())
        for t, jpg in frames(a.video, a.width, a.quality):
            if not a.fast:                                   # real time: wait until this frame's moment
                delay = t - (time.monotonic() - t_start)
                if delay > 0:
                    await asyncio.sleep(delay)
            if in_flight >= a.in_flight:
                if a.fast:
                    replied.clear()
                    await replied.wait()
                else:
                    stats["skipped"] += 1                    # the phone drops frames instead of queueing
                    continue
            await ws.send(HEADER.pack(t) + jpg)
            in_flight += 1
            stats["sent"] += 1
            stats["bytes"] += len(jpg) + HEADER.size
        while in_flight and not task.done():
            replied.clear()
            try:
                await asyncio.wait_for(replied.wait(), 5)
            except asyncio.TimeoutError:
                break
        await ws.send(json.dumps({"type": "end"}))
        await asyncio.wait_for(done.wait(), 30)
        task.cancel()

    secs = time.monotonic() - t_start
    print(f"\nsent {stats['sent']} frames ({stats['skipped']} dropped while {a.in_flight} were waiting), "
          f"{stats['frames']} processed, {stats['body']} with a body; {stats['sent'] / secs:.1f} fps, "
          f"{stats['bytes'] / secs / 1e6:.2f} MB/s upload over {secs:.1f} s")
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--url", required=True, help="ws://host:port/ws or wss://domain/ws")
    p.add_argument("--video", required=True)
    p.add_argument("--token", help="API key or Supabase access token")
    p.add_argument("--width", type=int, default=640, help="resize frames to this width (default 640)")
    p.add_argument("--quality", type=int, default=70, help="JPEG quality (default 70)")
    p.add_argument("--in-flight", type=int, default=2,
                   help="frames waiting for a reply at most; match the server's COACH_MAX_IN_FLIGHT (default 2)")
    p.add_argument("--fast", action="store_true", help="send as fast as the server answers, not in real time")
    p.add_argument("--quiet", action="store_true", help="print only sets and the summary")
    return asyncio.run(run(p.parse_args()))


if __name__ == "__main__":
    raise SystemExit(main())
