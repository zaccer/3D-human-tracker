# Multi-Camera 3D Human Tracker — Weekend Build Guide

> **Two engineers, 12 hours, one demo.**  
> Person A owns the sensing pipeline. Person B owns the integration layer.  
> Four integration checkpoints keep both tracks in sync.

---

## Roles & Hardware Split

| Device | Owner | Role |
|---|---|---|
| NVIDIA Linux laptop | **Person A** | GPU inference — cameras 1 & 2 |
| Linux laptop (no GPU) | **Person A** | CPU fallback — cameras 3 & 4 |
| RealSense #1, #2 | **Person A** | USB 3 → NVIDIA laptop |
| RealSense #3, #4 | **Person A** | USB 3 → second Linux laptop |
| Raspberry Pi 4 | **Person B** | MQTT broker, network hub |
| Windows laptop | **Person B** | Webots visualisation |

---

## M0 — Kickoff (Hour 0–1, BOTH)

### Goal
All machines on the same LAN. MQTT messages flow between them.

### Steps

**1. Assign & note IPs**
```bash
# On Pi
hostname -I           # e.g. 192.168.1.50  ← write this down as $PI_IP

# On each Linux laptop
ip addr show          # find your 192.168.x.x address

# On Windows
ipconfig              # IPv4 address
```

**2. Open mosquitto to the network (Person B, on Pi)**
```bash
sudo apt update && sudo apt install -y mosquitto mosquitto-clients python3-pip
sudo systemctl enable mosquitto

# Allow connections from other machines
echo "listener 1883 0.0.0.0" | sudo tee -a /etc/mosquitto/mosquitto.conf
echo "allow_anonymous true"   | sudo tee -a /etc/mosquitto/mosquitto.conf
sudo systemctl restart mosquitto
```

**3. Verify MQTT cross-machine (both run these)**
```bash
# Terminal 1 — on Pi (subscribe)
mosquitto_sub -h localhost -t "test/#" -v

# Terminal 2 — on NVIDIA laptop (publish)
mosquitto_pub -h $PI_IP -t "test/hello" -m "it works"
# ✅ Expected: "test/hello it works" appears on Pi terminal
```

**4. Install Python deps (Person A, NVIDIA laptop)**
```bash
pip install pyrealsense2 ultralytics paho-mqtt opencv-python numpy
python -c "import torch; print('CUDA:', torch.cuda.is_available())"
# ✅ Must print: CUDA: True
```

**5. Install Python deps (Person A, second Linux laptop)**
```bash
pip install pyrealsense2 mediapipe paho-mqtt opencv-python numpy
```

**6. Install Webots (Person B, Windows laptop)**
- Download Webots R2023b from cyberbotics.com  
- Set Python path: Webots → Tools → Preferences → Python command → `python`
- `pip install paho-mqtt`

### ✅ M0 Checkpoint
- [ ] Pi IP known and written down  
- [ ] `mosquitto_pub` from NVIDIA laptop → Pi subscriber shows message  
- [ ] `torch.cuda.is_available()` returns `True`  
- [ ] Webots opens without error  

---

## M1 — Core Infrastructure (Hours 1–6.5)

> Person A and Person B work in parallel from here.

---

### Person A — Camera Streaming & Detection (Hours 1–6.5)

#### Step A1: Single camera RGB-D stream

Save as `stream_test.py` and run on the NVIDIA laptop. Plug in RealSense #1 via USB 3 (blue port).

```python
# stream_test.py
import pyrealsense2 as rs
import numpy as np
import cv2

pipeline = rs.pipeline()
config   = rs.config()
config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
pipeline.start(config)

align = rs.align(rs.stream.color)

try:
    while True:
        frames  = pipeline.wait_for_frames()
        aligned = align.process(frames)
        color   = np.asanyarray(aligned.get_color_frame().get_data())
        depth   = np.asanyarray(aligned.get_depth_frame().get_data())

        depth_vis = cv2.applyColorMap(
            cv2.convertScaleAbs(depth, alpha=0.05), cv2.COLORMAP_JET
        )
        cv2.imshow("Color", color)
        cv2.imshow("Depth", depth_vis)
        if cv2.waitKey(1) == ord('q'):
            break
finally:
    pipeline.stop()
    cv2.destroyAllWindows()
```

**✅ Step A1 done when:** two windows open — colour feed and false-colour depth map.

---

#### Step A2: Add YOLOv8 person detection

Save as `detect_test.py`. YOLOv8n-pose is ~6 MB and downloads automatically.

```python
# detect_test.py
from ultralytics import YOLO
import pyrealsense2 as rs
import numpy as np
import cv2

model = YOLO("yolov8n-pose.pt")   # downloads on first run

pipeline = rs.pipeline()
config   = rs.config()
config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
pipeline.start(config)
align = rs.align(rs.stream.color)

try:
    while True:
        frames  = pipeline.wait_for_frames()
        aligned = align.process(frames)
        color   = np.asanyarray(aligned.get_color_frame().get_data())

        results   = model(color, verbose=False, classes=[0])   # class 0 = person
        annotated = results[0].plot()

        cv2.imshow("YOLOv8 Detections", annotated)
        if cv2.waitKey(1) == ord('q'):
            break
finally:
    pipeline.stop()
    cv2.destroyAllWindows()
```

**✅ Step A2 done when:** green skeleton overlays appear on people at ≥ 20 FPS.

---

#### Step A3: 3D projection + MQTT publish (the main script)

This becomes the production script for cameras 1 and 2. Change `CAMERA_ID` and
`PI_IP` at the top before running.

```python
# tracker_cam.py  — run once per camera (cam1, cam2)
import pyrealsense2 as rs
from ultralytics import YOLO
import numpy as np
import json, time
import paho.mqtt.client as mqtt

# ── Config — edit these ───────────────────────────────────────────────────────
CAMERA_ID = "cam1"          # "cam1" or "cam2"
PI_IP     = "192.168.x.x"  # replace with your Pi IP from M0
MQTT_PORT = 1883
MIN_DEPTH = 0.4             # metres — ignore anything closer
MAX_DEPTH = 6.0             # metres — ignore anything further
CONF      = 0.5             # detection confidence threshold
# ─────────────────────────────────────────────────────────────────────────────

model = YOLO("yolov8n-pose.pt")

mqtt_client = mqtt.Client()
mqtt_client.connect(PI_IP, MQTT_PORT, 60)
mqtt_client.loop_start()

pipeline = rs.pipeline()
config   = rs.config()
config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
profile  = pipeline.start(config)
align    = rs.align(rs.stream.color)

# Camera intrinsics — needed for deprojection
depth_intr = (profile
    .get_stream(rs.stream.depth)
    .as_video_stream_profile()
    .get_intrinsics())

print(f"[{CAMERA_ID}] Streaming → {PI_IP}:{MQTT_PORT}")

def get_3d(depth_frame, px, py):
    """Return (x, y, z) in metres or None if depth is out of range."""
    d = depth_frame.get_distance(int(px), int(py))
    if not (MIN_DEPTH < d < MAX_DEPTH):
        return None
    return rs.rs2_deproject_pixel_to_point(depth_intr, [px, py], d)

try:
    while True:
        frames  = pipeline.wait_for_frames()
        aligned = align.process(frames)
        c_frame = aligned.get_color_frame()
        d_frame = aligned.get_depth_frame()
        if not c_frame or not d_frame:
            continue

        color   = np.asanyarray(c_frame.get_data())
        results = model(color, verbose=False, classes=[0], conf=CONF)

        for i, box in enumerate(results[0].boxes):
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
            cx = (x1 + x2) / 2
            cy = (y1 + y2) / 2   # centre of bounding box

            pt = get_3d(d_frame, cx, cy)
            if pt is None:
                continue

            payload = json.dumps({
                "camera":    CAMERA_ID,
                "person_id": i,
                "x": round(pt[0], 3),   # right  (metres)
                "y": round(pt[1], 3),   # down   (metres)
                "z": round(pt[2], 3),   # forward (metres)
                "t": round(time.time(), 3)
            })
            mqtt_client.publish(f"tracker/{CAMERA_ID}/person/{i}", payload)

finally:
    pipeline.stop()
    mqtt_client.loop_stop()
```

**Run it:** `python tracker_cam.py`

**✅ Step A3 done when:** `mqtt_monitor.py` on Windows (Person B's test script)
shows JSON messages with non-zero x, y, z values arriving from cam1.

---

### Person B — MQTT Broker & Webots Scene (Hours 1–6.5)

#### Step B1: Write the MQTT monitor script

Run this on the Windows laptop throughout the day to see what's flowing:

```python
# mqtt_monitor.py — run this whenever you want to inspect the data stream
import paho.mqtt.client as mqtt
import json, datetime

PI_IP = "192.168.x.x"   # replace with your Pi IP

def on_connect(client, userdata, flags, rc):
    print(f"Connected (code {rc}). Listening on tracker/#")
    client.subscribe("tracker/#")

def on_message(client, userdata, msg):
    ts = datetime.datetime.now().strftime("%H:%M:%S")
    try:
        d = json.loads(msg.payload.decode())
        print(f"[{ts}] {msg.topic:<35} x={d['x']:+.2f}  y={d['y']:+.2f}  z={d['z']:+.2f}")
    except:
        print(f"[{ts}] {msg.topic}: {msg.payload}")

client = mqtt.Client()
client.on_connect = on_connect
client.on_message = on_message
client.connect(PI_IP, 1883, 60)
client.loop_forever()
```

#### Step B2: Build the Webots world

Open Webots → File → New World. Save as `tracker_world.wbt` in a project folder.

Paste this entire file content (replace the empty world):

```
#VRML_SIM R2023b utf8

WorldInfo {
  title "3D Human Tracker"
  basicTimeStep 32
}
Viewpoint {
  orientation -0.57 -0.57 -0.57 2.09
  position 0 7 9
}
TexturedBackground {}
TexturedBackgroundLight {}
RectangleArena {
  floorSize 6 6
  floorTileSize 1 1
  wallHeight 0.02
  floorAppearance Parquetry {}
}
DEF AVATAR_CAM1 Solid {
  translation 0 0.15 0
  children [
    Shape {
      appearance PBRAppearance {
        baseColor 0.85 0.2 0.2
        roughness 0.4
      }
      geometry Sphere { radius 0.18 }
    }
  ]
}
DEF AVATAR_CAM2 Solid {
  translation 1 0.15 0
  children [
    Shape {
      appearance PBRAppearance {
        baseColor 0.2 0.75 0.2
        roughness 0.4
      }
      geometry Sphere { radius 0.18 }
    }
  ]
}
DEF AVATAR_CAM3 Solid {
  translation -1 0.15 0
  children [
    Shape {
      appearance PBRAppearance {
        baseColor 0.2 0.4 0.9
        roughness 0.4
      }
      geometry Sphere { radius 0.18 }
    }
  ]
}
DEF AVATAR_CAM4 Solid {
  translation 0 0.15 1
  children [
    Shape {
      appearance PBRAppearance {
        baseColor 0.9 0.85 0.1
        roughness 0.4
      }
      geometry Sphere { radius 0.18 }
    }
  ]
}
Robot {
  supervisor TRUE
  controller "tracker_controller"
  children []
}
```

> **Note:** The four sphere colours are red (cam1), green (cam2), blue (cam3), yellow (cam4).

#### Step B3: Webots controller — placeholder

In your Webots project folder create:
```
controllers/
  tracker_controller/
    tracker_controller.py
```

```python
# tracker_controller.py — PLACEHOLDER (replaced at Integration #1)
from controller import Supervisor

supervisor = Supervisor()
timestep  = int(supervisor.getBasicTimeStep())

print("Controller started — waiting for Integration #1")

while supervisor.step(timestep) != -1:
    pass
```

Set the `Robot` node's `controller` field to `"tracker_controller"` in the scene tree
(it already is if you pasted the .wbt above). Press play — the world should run
with no errors.

**✅ M1 Checkpoint (Hour 6.5):**
- [ ] Person A: `mqtt_monitor.py` shows cam1 JSON data with valid x, y, z  
- [ ] Person B: Webots scene runs, four coloured spheres visible  
- [ ] Person B: `mqtt_monitor.py` running and printing incoming data  

---

## Integration #1 (Hours 6.5–7.5, BOTH)

> First wow moment — Person A walks in front of cam1,  
> the red sphere in Webots moves to match.

### What Person A does (15 min)
Verify `tracker_cam.py` is running and data is visible in `mqtt_monitor.py`.
Note the z-values: standing 2 m from the camera should show `z ≈ 2.0`.

### What Person B does — Full Webots supervisor

Replace the placeholder controller with the real one:

```python
# tracker_controller.py — FULL VERSION
from controller import Supervisor
import paho.mqtt.client as mqtt
import json, math, threading

supervisor = Supervisor()
timestep   = int(supervisor.getBasicTimeStep())

PI_IP = "192.168.x.x"   # replace with your Pi IP

# ── Load avatar nodes by DEF name ────────────────────────────────────────────
avatars = {
    "cam1": supervisor.getFromDef("AVATAR_CAM1"),
    "cam2": supervisor.getFromDef("AVATAR_CAM2"),
    "cam3": supervisor.getFromDef("AVATAR_CAM3"),
    "cam4": supervisor.getFromDef("AVATAR_CAM4"),
}

# Latest raw positions — written by MQTT thread, read by Webots loop
positions = {}

# ── One-Euro Filter (smooths jitter) ─────────────────────────────────────────
class OneEuroFilter:
    def __init__(self, freq=30, mincutoff=1.0, beta=0.05, dcutoff=1.0):
        self.freq = freq; self.mincutoff = mincutoff
        self.beta = beta; self.dcutoff  = dcutoff
        self.x_prev = None; self.dx_prev = 0.0

    def _alpha(self, cutoff):
        te  = 1.0 / self.freq
        tau = 1.0 / (2 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / te)

    def __call__(self, x):
        if self.x_prev is None:
            self.x_prev = x; return x
        dx      = (x - self.x_prev) * self.freq
        dx_hat  = self.dx_prev + self._alpha(self.dcutoff) * (dx - self.dx_prev)
        cutoff  = self.mincutoff + self.beta * abs(dx_hat)
        x_hat   = self.x_prev + self._alpha(cutoff) * (x - self.x_prev)
        self.x_prev = x_hat; self.dx_prev = dx_hat
        return x_hat

# One filter per camera per axis (x and z — y is floor-clamped)
filters = {cam: [OneEuroFilter(), OneEuroFilter()] for cam in avatars}

# ── MQTT callbacks ────────────────────────────────────────────────────────────
def on_connect(client, userdata, flags, rc):
    client.subscribe("tracker/+/person/0")   # person 0 from each camera
    print(f"MQTT connected (code {rc}), subscribed to tracker/#")

def on_message(client, userdata, msg):
    try:
        d   = json.loads(msg.payload.decode())
        cam = d["camera"]
        # Coordinate frame conversion:
        #   RealSense → Webots
        #   x (right)   → x (right)  [same]
        #   y (down)    → y (up)      [negate, then clamp to floor]
        #   z (forward) → z           [negate: RS forward = Webots backward]
        positions[cam] = [d["x"], -d["z"]]   # store as [x_world, z_world]
    except Exception as e:
        print(f"Parse error: {e}")

mc = mqtt.Client()
mc.on_connect = on_connect
mc.on_message = on_message
mc.connect(PI_IP, 1883, 60)
mc.loop_start()   # runs MQTT in background thread

print("Webots supervisor ready")

# ── Main simulation loop ──────────────────────────────────────────────────────
while supervisor.step(timestep) != -1:
    for cam, node in avatars.items():
        if node is None or cam not in positions:
            continue
        raw_x, raw_z = positions[cam]
        # Smooth each axis independently
        sx = filters[cam][0](raw_x)
        sz = filters[cam][1](raw_z)
        # Y = 0.18 keeps sphere centre just above the floor (sphere radius = 0.18)
        node.getField("translation").setSFVec3f([sx, 0.18, sz])
```

Press **Play** in Webots. Walk in front of cam1 — the red sphere should follow.

### ✅ Integration #1 checkpoint (Hour 7)
- [ ] Red sphere moves when Person A walks in front of cam1  
- [ ] Sphere stops when person leaves frame  
- [ ] No Webots Python errors in console  
- [ ] End-to-end latency feels < 500ms (will be tuned later)

---

## M2 — Full Pipeline (Hours 7–11)

---

### Person A — Add Cameras 2, 3, 4 (Hours 7–9)

**Camera 2:** Open a second terminal on the NVIDIA laptop, edit `CAMERA_ID = "cam2"`, run `tracker_cam.py` again. Linux supports two RealSense cameras on separate USB controllers simultaneously.

**Cameras 3 & 4:** On the second Linux laptop (no GPU), use the CPU-friendly MediaPipe version:

```python
# tracker_cam_cpu.py — for cameras 3 & 4 on the no-GPU laptop
import pyrealsense2 as rs
import mediapipe as mp
import numpy as np
import cv2, json, time
import paho.mqtt.client as mqtt

# ── Config ────────────────────────────────────────────────────────────────────
CAMERA_ID = "cam3"          # "cam3" or "cam4"
PI_IP     = "192.168.x.x"
MQTT_PORT = 1883
# ─────────────────────────────────────────────────────────────────────────────

mp_pose = mp.solutions.pose
pose    = mp_pose.Pose(model_complexity=0, min_detection_confidence=0.5)

mqtt_client = mqtt.Client()
mqtt_client.connect(PI_IP, MQTT_PORT, 60)
mqtt_client.loop_start()

pipeline = rs.pipeline()
config   = rs.config()
config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
profile  = pipeline.start(config)
align    = rs.align(rs.stream.color)
intr     = (profile
    .get_stream(rs.stream.depth)
    .as_video_stream_profile()
    .get_intrinsics())

print(f"[{CAMERA_ID}] Running MediaPipe CPU mode → {PI_IP}")

try:
    while True:
        frames  = pipeline.wait_for_frames()
        aligned = align.process(frames)
        c_frame = aligned.get_color_frame()
        d_frame = aligned.get_depth_frame()
        if not c_frame or not d_frame:
            continue

        color   = np.asanyarray(c_frame.get_data())
        rgb     = cv2.cvtColor(color, cv2.COLOR_BGR2RGB)
        results = pose.process(rgb)

        if results.pose_landmarks:
            # Use the nose landmark (index 0) as the person's 2D position
            lm = results.pose_landmarks.landmark[0]
            px, py = int(lm.x * 640), int(lm.y * 480)
            depth  = d_frame.get_distance(
                max(0, min(px, 639)), max(0, min(py, 479))
            )
            if 0.4 < depth < 6.0:
                pt = rs.rs2_deproject_pixel_to_point(intr, [px, py], depth)
                mqtt_client.publish(
                    f"tracker/{CAMERA_ID}/person/0",
                    json.dumps({
                        "camera": CAMERA_ID, "person_id": 0,
                        "x": round(pt[0], 3),
                        "y": round(pt[1], 3),
                        "z": round(pt[2], 3),
                        "t": round(time.time(), 3)
                    })
                )
finally:
    pipeline.stop()
    mqtt_client.loop_stop()
```

**✅ Person A done when:** `mqtt_monitor.py` shows data arriving from all four `tracker/cam{1-4}/person/0` topics simultaneously.

---

### Person A — Calibration & Tuning (Hours 9–11)

#### Latency measurement
Add this to `tracker_cam.py` to print latency at the publisher:
```python
# After publishing, add:
print(f"[{CAMERA_ID}] z={pt[2]:.2f}m  pub latency: {(time.time()-t_start)*1000:.0f}ms")
```

Target: detection + projection + MQTT publish in under 80ms on the NVIDIA laptop.

#### Depth range tuning
If people are being missed at the edges of the room, increase `MAX_DEPTH` from 6.0 to 8.0.
If ghost detections appear, tighten `MIN_DEPTH` to 0.6.

#### Multiple people
To track person 1 alongside person 0, the MQTT controller subscription needs to cover
`tracker/+/person/+`. Update Person B's `mc.subscribe` call:
```python
mc.subscribe("tracker/+/person/+")
```
And extend the `avatars` dict with `cam1_p1`, `cam2_p1` etc. if you add more DEF nodes.

---

### Person B — Multi-Avatar & Smoothing (Hours 7–9)

The `tracker_controller.py` already supports all four cameras via the `avatars` dict.
When data arrives for `cam2`, `cam3`, `cam4`, those spheres move automatically.

**To verify:** run `mqtt_monitor.py` alongside Webots. Each line printed by the monitor
should correspond to a sphere moving.

### Person B — Trails (Hours 9–11)

Add a visual trail by spawning small `PointLight` nodes at recent positions.
Add this helper to `tracker_controller.py`:

```python
# Trail renderer — add at top of file (after imports)
from collections import deque

TRAIL_LEN = 20
trails = {cam: deque(maxlen=TRAIL_LEN) for cam in avatars}
trail_nodes = {cam: [] for cam in avatars}

def update_trail(cam, x, z):
    trails[cam].append((x, z))
    # Remove old trail nodes
    for n in trail_nodes[cam]:
        n.remove()
    trail_nodes[cam].clear()
    # Spawn new trail nodes (fading with age)
    root = supervisor.getRoot().getField("children")
    for age, (tx, tz) in enumerate(reversed(trails[cam])):
        alpha = 1.0 - age / TRAIL_LEN
        size  = 0.06 * alpha
        root.importMFNodeFromString(-1,
            f'Solid {{ translation {tx} {size} {tz} '
            f'children [ Shape {{ appearance PBRAppearance '
            f'{{ baseColor 0.8 0.8 0.8 transparency {1-alpha:.2f} }} '
            f'geometry Sphere {{ radius {size:.3f} }} }} ] }}')
        trail_nodes[cam].append(
            supervisor.getRoot().getField("children").getMFNode(-1)
        )

# In the main loop, call after moving each avatar:
# update_trail(cam, sx, sz)
```

> **Note:** Trail rendering is visually impressive but CPU-intensive in Webots.
> Enable it only once the main tracking is stable.

### ✅ Integration #2 checkpoint (Hour 10)
- [ ] All four camera spheres moving independently  
- [ ] Spheres stop moving when people leave frame  
- [ ] No consistent coordinate offset (all avatars centred on floor)  
- [ ] Latency < 300ms end-to-end (measure with `t` field in JSON)

---

## M3 — Demo Polish (Hours 11–12, BOTH)

### 30-minute tasks

**Person A:**
1. Set `CONF = 0.6` in `tracker_cam.py` to reduce false detections
2. Print a per-camera FPS counter every 5 seconds
3. Test with two people in frame simultaneously (person 0 and person 1)

**Person B:**
1. Add camera zone labels to the Webots scene:
   - Add four `TextLabel` nodes at the corners of the arena labelling "CAM 1", "CAM 2", etc.
2. Adjust Webots camera viewpoint: drag the scene view to a nice overhead angle,  
   then **right-click → Copy Viewpoint** to preserve it
3. Open OBS or Windows Game Bar (Win + G) to screen-record the Webots window

### Demo script (run through this together)
1. Start `mqtt_monitor.py` — confirm data flowing
2. Press Play in Webots
3. Person A stands at cam1 → red sphere appears
4. Person A moves to cam2 view → green sphere appears, red disappears
5. Both people stand in two different camera zones simultaneously
6. Record 60-second clip showing the full effect

---

## Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `No module named pyrealsense2` | Wrong Python env | `pip install pyrealsense2` in active venv |
| Camera not found | USB 2 port | Must use USB 3 (blue port) — USB 2 gives bandwidth errors |
| `Connection refused` on MQTT | Mosquitto not external | Add `listener 1883 0.0.0.0` to `/etc/mosquitto/mosquitto.conf` |
| Sphere not moving | Wrong DEF name | Check `getFromDef("AVATAR_CAM1")` matches scene tree exactly (case-sensitive) |
| Sphere jittering violently | No filter | Confirm `OneEuroFilter` applied to x and z |
| Depth value is 0.0 | Alignment not applied | Use `align.process(frames)` before reading depth |
| YOLOv8 < 5 FPS | CUDA not used | `torch.cuda.is_available()` must return `True` |
| Position offset wrong | Coord frame mismatch | Apply `[d["x"], 0.18, -d["z"]]` in on_message |
| Two cameras on same laptop fail | USB controller bandwidth | One camera per USB controller (use USB hub carefully) |
| Webots `getFromDef` returns None | Controller runs before scene loads | Add a 1-second `time.sleep(1)` before loading nodes |

---

## File Reference

```
project/
├── stream_test.py              ← Person A, Step A1
├── detect_test.py              ← Person A, Step A2
├── tracker_cam.py              ← Person A, MAIN — NVIDIA laptop, cam1 & cam2
├── tracker_cam_cpu.py          ← Person A, MAIN — second laptop, cam3 & cam4
├── mqtt_monitor.py             ← Person B, diagnostic tool on Windows
└── webots_project/
    ├── tracker_world.wbt       ← Person B, Webots world
    └── controllers/
        └── tracker_controller/
            └── tracker_controller.py   ← Person B, MAIN supervisor
```

---

## Milestone Summary

| # | Hour | Who | Gate |
|---|------|-----|------|
| **M1** | 1 | Both | MQTT messages flow across all machines |
| **Integration #1** | 7 | Both | cam1 → red sphere moves in Webots |
| **Integration #2** | 10 | Both | All 4 cameras, multiple people tracked |
| **M4 Demo** | 12 | Both | 60-second recorded demo in the can |
