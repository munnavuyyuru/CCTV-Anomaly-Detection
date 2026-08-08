# CCTV Anomaly Detection System

**SmartWatch AI** — A production-ready, real-time video anomaly detection platform using a CNN-LSTM dual-model architecture for intelligent surveillance.

---

## 🏗️ System Architecture

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                        CCTV ANOMALY DETECTION PIPELINE                        │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  ┌──────────────┐    ┌──────────────────┐    ┌──────────────────────────┐  │
│  │  VIDEO       │    │  EfficientNet-B0 │    │  Attention LSTM          │  │
│  │  SOURCES     │───▶│  (Feature        │───▶│  (Temporal Classification)│  │
│  │              │    │   Extractor)     │    │                          │  │
│  │  • Webcam    │    │  • Pretrained    │    │  • Bidirectional LSTM    │  │
│  │  • RTSP      │    │  • 1280-dim feat │    │  • Self-Attention        │  │
│  │  • Upload    │    │  • Frozen weights│    │  • Dropout 0.4           │  │
│  └──────────────┘    └──────────────────┘    └───────────┬──────────────┘  │
│                                                          │                 │
│                                                          ▼                 │
│  ┌──────────────────────────────────────────────────────────────────────┐  │
│  │                    TEMPORAL SMOOTHING (State Machine)                 │  │
│  │  ┌─────────────┐    ┌─────────────┐    ┌─────────────────────────┐   │  │
│  │  │ Raw Score   │───▶│ Hysteresis  │───▶│ Smoothed Alert State    │   │  │
│  │  │ > Threshold │    │ Logic:      │    │ (Prevents "blinking")   │   │  │
│  │  │             │    │ trigger=3,  │    │                         │   │  │
│  │  │             │    │ clear=5     │    │                         │   │  │
│  │  └─────────────┘    └─────────────┘    └─────────────────────────┘   │  │
│  └──────────────────────────────────────────────────────────────────────┘  │
│                                      │                                      │
│                                      ▼                                      │
│  ┌──────────────────────────────────────────────────────────────────────┐  │
│  │                    EVENT-BASED ALERTING                               │  │
│  │  • One clip per sustained anomaly event                             │  │
│  │  • Auto-reset after N normal frames (configurable)                  │  │
│  │  • Email notifications with MP4 attachment                          │  │
│  │  • CSV audit logging                                                │  │
│  └──────────────────────────────────────────────────────────────────────┘  │
│                                      │                                      │
│                    ┌─────────────────┼─────────────────┐                   │
│                    ▼                 ▼                 ▼                   │
│           ┌─────────────┐    ┌─────────────┐    ┌─────────────┐           │
│           │ WebSocket   │    │ Alert Clips │    │ Dashboard   │           │
│           │ (Real-time) │    │ (MP4, 10s)  │    │ (Chart.js)  │           │
│           └─────────────┘    └─────────────┘    └─────────────┘           │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## ✨ Key Features

| Capability | Description |
|------------|-------------|
| **Multi-Source Input** | Webcam (device index), RTSP streams, video file upload (MP4/AVI/MOV/MKV) |
| **Dual-Model Inference** | EfficientNet-B0 (frozen) + Bidirectional Attention LSTM (1280→256→1) |
| **Temporal Smoothing** | Hysteresis-based state machine (configurable trigger/clear frames) |
| **Camera Motion Filter** | Optical flow analysis (Lucas-Kanade) suppresses PTZ/pan false positives |
| **Event-Based Alerting** | Single clip per anomaly event; auto-reset after sustained normal activity |
| **Real-Time Dashboard** | WebSocket streaming, live anomaly graph (Chart.js), alert timeline |
| **Email Notifications** | SMTP with clip attachment, configurable recipients |
| **Audit Logging** | CSV-based alert log with timestamps, scores, clip paths |
| **Config-Driven** | YAML (inference, alerts, dashboard) + JSON (camera sources) |

---

## 🤖 Model Architecture

### EfficientNet-B0 (Feature Extractor)
- **Role**: Spatial feature extraction per frame
- **Configuration**: `pretrained=True`, `num_classes=0` (global pooling output)
- **Output**: 1280-dim feature vector per frame
- **Device**: CPU/GPU configurable via `config/system.yaml`

### AttentionLSTMAnomaly (Temporal Classifier)
```python
class AttentionLSTMAnomaly(nn.Module):
    def __init__(self, feat_dim=1280, hidden=256):
        self.lstm = nn.LSTM(feat_dim, hidden, batch_first=True, bidirectional=True)
        self.attention = nn.Sequential(
            nn.Linear(hidden * 2, 128),
            nn.Tanh(),
            nn.Linear(128, 1)
        )
        self.classifier = nn.Linear(hidden * 2, 1)
        self.dropout = nn.Dropout(0.4)
```
- **Architecture**: Bi-LSTM (512-dim hidden) → Self-Attention → Dropout → Linear
- **Attention**: Learns temporal importance weights across sequence
- **Sequence Handling**: `pack_padded_sequence` for variable-length windows
- **Checkpoint**: `backend/models/best_lstm_multidataset.pt` (or `_robust` variants)

### Inference Pipeline (`backend/inference_engine.py`)
1. **Frame Preprocess**: BGR→RGB → Resize 224×224 → ImageNet Normalize
2. **CNN Forward**: EfficientNet-B0 → 1280-dim feature
3. **Buffer Management**: Rolling window (default 30 frames)
4. **LSTM Inference**: Every 5 frames when buffer ≥ 10 frames
5. **Temporal Smoothing**: State machine with hysteresis
6. **Output**: `(raw_score: float, smoothed_alert: bool)`

---

## ⚙️ Configuration

### `config/system.yaml`
```yaml
alerts:
  clip_duration_seconds: 10      # Seconds of video per alert clip
  cooldown_seconds: 2.0          # Legacy cooldown (fallback)
  save_clips: true               # Enable/disable clip saving

dashboard:
  max_alerts_display: 50         # Alert timeline limit
  refresh_rate_ms: 200           # UI polling interval

inference:
  device: cpu                    # "cpu" or "cuda"
  fps: 15                        # Target processing FPS
  threshold: 0.6                 # Anomaly score threshold [0,1]
  window_size: 30                # Rolling frame buffer size
  temporal_trigger_frames: 3     # Consecutive anomaly frames to trigger
  temporal_clear_frames: 5       # Consecutive normal frames to clear
```

### `config/cameras.json`
```json
{
  "cameras": [
    {
      "id": "camera_1",
      "name": "Main Entrance",
      "rtsp_url": "rtsp://user:pass@192.168.1.100:554/stream",
      "location": "Building A - Lobby",
      "enabled": true
    },
    {
      "id": "camera_2", 
      "name": "Parking Lot",
      "rtsp_url": "1",  // Device index for webcam
      "location": "Outdoor - Zone 1",
      "enabled": false
    }
  ]
}
```

---

## 🚀 Installation

### Prerequisites
- Python 3.10+
- FFmpeg (for video processing)
- SMTP server for email alerts (optional)

### Setup
```bash
# Clone repository
git clone https://github.com/munnavuyyuru/CCTV-Anomaly-Detection.git
cd CCTV-Anomaly-Detection

# Create virtual environment
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Verify model checkpoints exist
ls backend/models/
# Expected: best_lstm_multidataset.pt, best_lstm_multidataset_robust.pt, final_lstm_multidataset_robust.pt
```

### Dependencies (`requirements.txt`)
```txt
# Core
fastapi==0.104.1
uvicorn==0.24.0
pydantic==2.5.0

# Computer Vision
opencv-python==4.8.1.78
numpy>=1.24,<2

# Machine Learning
torch==2.1.0
torchvision==0.16.0
timm==0.9.12

# Web & Communication
python-socketio==5.8.0
websockets==12.0
aiofiles==23.2.1
jinja2==3.1.2

# Configuration
pyyaml==6.0.1

# Utilities
python-multipart==0.0.6
Pillow==10.1.0
```

---

## ▶️ Running the Application

### Development Mode
```bash
# Start server with auto-reload
python app.py
# Or with uvicorn directly
uvicorn app:app --host 0.0.0.0 --port 8000 --reload

# Access dashboard
open http://localhost:8000
```

### Production Mode
```bash
# Multi-worker production deployment
uvicorn app:app --host 0.0.0.0 --port 8000 --workers 4 --log-level info
```

### Environment Variables (`.env`)
```bash
# Model
MODEL_PATH=backend/models/best_lstm_multidataset.pt

# Email Alerts (optional)
SMTP_SERVER=smtp.gmail.com
SMTP_PORT=587
SMTP_USER=your-email@gmail.com
SMTP_PASS=your-app-password
EMAIL_RECIPIENT=security-team@yourorg.com
```

---

## 📡 API Reference

### REST Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/` | Dashboard HTML |
| `GET` | `/api/status` | System status (source, cameras, timestamp) |
| `GET` | `/api/alerts?limit=50` | Recent alerts from CSV log |
| `POST` | `/api/upload` | Upload video file (multipart/form-data) |
| `POST` | `/api/camera/start` | Start camera stream (`camera_type`, `rtsp_url`) |
| `POST` | `/api/camera/stop` | Stop all camera streams |

#### Example: Start RTSP Stream
```bash
curl -X POST http://localhost:8000/api/camera/start \
  -H "Content-Type: application/json" \
  -d '{"camera_type": "rtsp", "rtsp_url": "rtsp://192.168.1.100:554/stream"}'
```

#### Example: Upload Video
```bash
curl -X POST http://localhost:8000/api/upload \
  -F "file=@recording.mp4"
```

### WebSocket: `/ws/detection`

#### Client → Server Messages
```json
// Update detection threshold
{"type": "update_threshold", "threshold": 0.65}

// Update alert recipient email
{"type": "update_alert_email", "email": "security@org.com"}

// Control camera stream
{"type": "start_camera"}  // or "stop_camera"
```

#### Server → Client Messages
```json
{
  "timestamp": "2026-08-08T14:30:45.123456",
  "anomaly_score": 0.7823,
  "is_alert": true,
  "camera_id": "camera_1",
  "frame": "/9j/4AAQSkZJRgABAQ...",  // Base64 JPEG
  "camera_motion": false,
  "active_source": "camera",
  "score_history": [
    {"time": "14:30:40", "score": 0.12},
    {"time": "14:30:41", "score": 0.78}
  ],
  "alert_triggered": true,
  "clip_path": "data/alerts/20260808_143045_camera_1_alert.mp4"
}
```

---

## 🔔 Alerting System Design

### Event-Based Logic (`backend/alert_system.py`)

The system uses a **finite state machine** to prevent alert spam during sustained anomalies:

```
State: NORMAL
  │
  ├─ score > threshold ──▶ State: ALERT_ACTIVE (trigger clip, send email)
  │
State: ALERT_ACTIVE
  │
  ├─ score > threshold ──▶ Stay ALERT_ACTIVE (suppress new alerts)
  │
  ├─ score ≤ threshold ──▶ Count normal frames
  │                          │
  │                          └─ count ≥ required_normal_frames (default 10)
  │                                └─ State: NORMAL (ready for new event)
```

**Key Properties:**
- **One clip per event**: Sustained anomaly = single 10-second clip
- **Auto-recovery**: Returns to NORMAL after ~2 seconds of normal activity
- **Source-aware**: State resets when switching camera ↔ upload

### Alert Artifacts
| Artifact | Location | Format |
|----------|----------|--------|
| Video Clips | `data/alerts/` | `YYYYMMDD_HHMMSS_camera_N_alert.mp4` |
| Audit Log | `backend/data/logs/alerts.csv` | `timestamp, camera_id, camera_name, anomaly_score, clip_path` |
| Email | SMTP | Multipart with MP4 attachment |

---

## 🔧 Camera Motion Filter

Reduces false positives from PTZ movements, camera shake, or vibration.

**Algorithm** (`app.py:CameraMotionFilter`):
1. Extract Shi-Tomasi corners (`goodFeaturesToTrack`, max 200)
2. Track via Lucas-Kanade optical flow (`calcOpticalFlowPyrLK`)
3. Compute mean motion vector magnitude
4. **Threshold**: 0.25 px/frame (configurable)
5. **Suppression**: If motion detected, scale anomaly score × 0.3, clear alert

```python
# Usage in WebSocket loop
is_camera_motion = motion_filter.is_camera_motion(frame)
if is_camera_motion and score is not None:
    score = max(0.0, score * 0.3)
    is_alert = False
```

---

## 📁 Project Structure

```
cctv_anomaly_project/
├── app.py                          # FastAPI entry point, WebSocket handler
├── requirements.txt                # Python dependencies
├── setup_configs.py                # Config initialization script
├── config/
│   ├── system.yaml                 # Inference, alerts, dashboard config
│   └── cameras.json                # Camera source definitions
├── backend/
│   ├── inference_engine.py         # CNN+LSTM pipeline, temporal smoothing
│   ├── camera_manager.py           # RTSP/webcam stream management
│   ├── alert_system.py             # Event-based alerting, clips, email
│   └── models/
│       ├── lstm_model.py           # AttentionLSTMAnomaly definition
│       ├── best_lstm_multidataset.pt
│       ├── best_lstm_multidataset_robust.pt
│       └── final_lstm_multidataset_robust.pt
├── frontend/
│   ├── templates/
│   │   └── index.html              # Dashboard HTML
│   └── static/
│       ├── css/style.css           # Dashboard styling
│       └── js/dashboard.js         # WebSocket client, Chart.js, UI logic
├── data/
│   ├── uploads/                    # Temporary video uploads
│   ├── alerts/                     # Saved alert clips (MP4)
│   └── logs/
│       └── alerts.csv              # Audit log
└── before UI change/               # Legacy frontend (reference)
```

---

## 🎯 Performance Considerations

| Aspect | Configuration | Notes |
|--------|---------------|-------|
| **Inference Frequency** | Every 5 frames (buffer ≥ 10) | Balance latency vs compute |
| **Frame Buffer** | 30 frames (window_size) | ~2 seconds at 15 FPS |
| **Temporal Trigger** | 3 consecutive anomaly frames | Prevents single-frame spikes |
| **Temporal Clear** | 5 consecutive normal frames | Prevents flickering |
| **JPEG Quality** | 70% | WebSocket bandwidth optimization |
| **WebSocket Interval** | 50ms sleep (~20 FPS max) | CPU throttling |

### GPU Acceleration
Set `device: cuda` in `config/system.yaml` and ensure PyTorch CUDA build:
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

---

## 🔐 Security Notes

- **No authentication** on API/WebSocket by design (internal network deployment)
- **SMTP credentials** via environment variables only (never in config files)
- **File uploads** stored temporarily in `data/uploads/` (cleanup recommended)
- **CORS** not configured — restrict via reverse proxy (nginx) in production

---

## 📝 License

MIT License — see [LICENSE](LICENSE) for details.

---

## 🤝 Contributing

1. Fork the repository
2. Create feature branch (`git checkout -b feature/amazing-feature`)
3. Commit changes (`git commit -m 'Add amazing feature'`)
4. Push to branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

---

## 📞 Support

For issues, questions, or contributions:
- **Issues**: [GitHub Issues](https://github.com/munnavuyyuru/CCTV-Anomaly-Detection/issues)
- **Maintainer**: @munnavuyyuru