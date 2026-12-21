# VNS: Vehicle Nervous System 🏎️✨

![License](https://img.shields.io/badge/license-MIT-blue.svg)
![Python](https://img.shields.io/badge/python-3.10+-blue.svg)
![Next.js](https://img.shields.io/badge/Next.js-14-black)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0-red)
![Status](https://img.shields.io/badge/Status-Operational-green)

> **"Where Physics meets Intelligence."**  
> A Level-4 Digital Twin architecture capable of predicting vehicle breakdowns before they happen, visualizing them in real-time 3D, and diagnosing them with an LLM-powered Mechanic.

---

## 🌟 The Innovation

This isn't just a dashboard; it's a **Living Nervous System** for vehicles.
By converging **multi-modal AI** (TFT, GNN, VAE) with **high-fidelity 3D visualization** (React Three Fiber), "The Invictus" creates a bridge between raw telemetry and human understanding.

### 🧠 Core Capabilities
-   **Predictive Maintenance:** Experimental models for engine remaining useful life (RUL), brake/APS faults and battery health. No evaluation results are published yet; the earlier "92% accuracy" figure was not backed by any evaluation code and has been removed.
-   **3D Symbiosis:** The 3D car model is **procedural and reactive**. If the engine is dying, the 3D engine block glows red. If the battery is unstable, it pulses.
-   **Mechanic AI:** "Talk to your car." A Gemini-powered agent that translates complex sensor data into plain English advice (e.g., *"Check your Front-Left Tire pressure immediately"*).

---

## 🏗️ Architecture

The system operates on a **3-Layer Intelligent Architecture**:

| Layer | Component | Tech Stack | Role |
|-------|-----------|------------|------|
| **L3: Execution** | `execution/` | **PyTorch, XGBoost** | Training and inference scripts for the Engine, Brakes and Battery models. |
| **L4: Visualization** | `src/` | **Next.js, Three.js** | The "Body". A real-time 3D interface that renders vehicle state using React Three Fiber. |

---

## 📂 Project Structure

```bash
VNS-Vehicle-Nervous-System/
├── 📂 execution/        # ML Training & Inference Scripts (PyTorch)
│   ├── data_loader.py   # Data ingestion
│   ├── train.py         # Subsystem model training loop
│   └── config.py        # Central configuration
├── 📂 models/           # Trained Model Artifacts (.pth, .json)
├── 📂 src/              # Digital Twin Dashboard (Next.js 14)
│   ├── app/             # App Router & API Routes
│   ├── components/      # React Three Fiber Components (3D)
│   └── store/           # Global State (Zustand)
├── .env                 # Environment Config
└── requirements.txt     # Python Dependencies
```

## 🗺️ Roadmap

- [x] **Phase 1:** Core Architecture & Data Pipelines
- [ ] **Phase 2:** Model training with a reproducible evaluation on public data
- [x] **Phase 3:** Real-time 3D Visualization & Mechanic AI
- [ ] **Phase 4:** Edge Deployment Optimization (ONNX)
- [ ] **Phase 5:** Augmented Reality (AR) Interface
- [ ] **Phase 6:** Vehicle-to-Vehicle (V2V) Communication Protocol

---

## 🚀 Quick Start

### 1. Clone & Setup

> Datasets are no longer committed to the repository. Download NASA C-MAPSS separately (a download script follows in the next change).
```bash
git clone https://github.com/KanavjeetS/VNS---Vehicle-Nervous-System.git
cd VNS---Vehicle-Nervous-System
```

### 2. The Brain (Python)
Install dependencies and train the AI models.
```bash
pip install -r requirements.txt
python execution/train.py
# Output: Models saved to saved_models/
```

### 3. The Body (Next.js)
Launch the 3D Experience.
```bash
cd src
npm install
npm run dev
```
Open [http://localhost:3000](http://localhost:3000) to enter the cockpit.

---

## 🖼️ Visuals

### Real-time 3D Diagnostics
*The vehicle chassis is rendered procedurally. Components change color based on real-time inference.*

### "Mechanic AI" Chat
> **User:** "What's wrong with the brakes?"  
> **Invictus:** "I'm detecting a 45% probability of APS failure in the rear axle. This is likely due to a pressure leakage. Recommended action: Inspect the air compressor valve."

---

## 🛠️ Technologies Used

-   **Frontend:** Next.js 14, React Three Fiber (R3F), Drei, TailwindCSS, Zustand, Recharts.
-   **AI/ML:** PyTorch Lightning, PyTorch Forecasting (Temporal Fusion Transformer), XGBoost, Scikit-Learn.
-   **GenAI:** Google Gemini Pro (via Vercel AI SDK patterns).
-   **Backend:** Next.js API Routes (Serverless).

---

## 👤 Author

**Kanav Jeet Singh**  
*Visionary Developer & Architect*

---

*Built with ❤️ and ☕.*
