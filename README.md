# 🔍 VisionQC

**Automated visual inspection for the factory line: catches PCB defects, label misprints and damaged parts before they ship.**

<p>
  <img src="https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python"/>
  <img src="https://img.shields.io/badge/FastAPI-009688?style=flat-square&logo=fastapi&logoColor=white" alt="FastAPI"/>
  <img src="https://img.shields.io/badge/OpenCV-5C3EE8?style=flat-square&logo=opencv&logoColor=white" alt="OpenCV"/>
  <img src="https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch"/>
  <img src="https://img.shields.io/badge/React-20232A?style=flat-square&logo=react&logoColor=61DAFB" alt="React"/>
  <img src="https://img.shields.io/badge/TypeScript-3178C6?style=flat-square&logo=typescript&logoColor=white" alt="TypeScript"/>
  <img src="https://img.shields.io/badge/SQLite-003B57?style=flat-square&logo=sqlite&logoColor=white" alt="SQLite"/>
</p>

Manual visual inspection is slow, inconsistent and misses small defects. VisionQC replaces it with one inspection station that handles three product lines:

- **🟩 PCBs:** compares each board against a golden reference and flags six copper defect types (open, short, mousebite, spur, spurious copper, pin hole) with their exact location.
- **🏷️ Printed labels:** catches missing text, scratches, torn corners, faded print, smudges and stains, even on tilted, unevenly lit phone photos.
- **🍾 3D objects:** spots anomalies on bottles and metal nuts using PatchCore, trained only on good samples, so it catches defect types it has never seen (broken, contaminated, bent, flipped, discoloured, scratched).

Upload one image and get back a pass/fail verdict, the defect type and the defect highlighted on the image. Every result is saved to the inspection history, and the whole pipeline is graded against labelled test data.

Around the inspection itself, it works like a real QC station: results are grouped into **lots** with yield %, uncertain defects go to an **operator review queue** (confirm or mark as false alarm), and a **dashboard** shows yield by line and a defect Pareto.

## 📸 Screenshots

<p align="center"><b>PCB: 10 defects found and classified, with exact positions, in under 3 seconds</b><br/><img src="docs/screenshots/1_pcb.png" alt="PCB inspection result" width="100%"/></p>

| Label: smudge and torn corner caught on a tilted photo | Metal nut: scratch found by PatchCore anomaly scoring |
|---|---|
| ![Label inspection](docs/screenshots/2_label.png) | ![Metal nut inspection](docs/screenshots/3_metal_nut.png) |

## 📊 Results

Every number below comes from the grading scripts in this repo, run against labelled test images. Tuning used only part of each set, and the rest is reported as **held-out**.

| Line | Test set | Result |
|---|---|---|
| 🟩 **PCB** (Arduino Uno) | 20 boards, 135 defects | **100%** correct PASS/REJECT on every board · defect F1 **0.916** · precision **0.991** · **0.913** F1 on held-out boards never used for tuning |
| 🏷️ **Labels** (2 products) | Unseen set: 39 defects + 10 good labels | **39 / 39** defects found · **0** false alarms · **100%** PASS/REJECT |
| 🍾 **Bottle** (MVTec AD) | 42 images | Image AUROC **1.00** · accuracy **97.6%** · ~160 ms per image |
| 🔩 **Metal nut** (MVTec AD) | 59 images | Image AUROC **1.00** · accuracy **98.3%** · ~150 ms per image |

| PCB F1 by defect type | PCB robustness to real-world conditions |
|---|---|
| ![PCB per-type F1](backend/eval_out/charts/arduino_uno_per_type_f1.png) | ![PCB robustness](backend/eval_out/charts/arduino_uno_robustness.png) |

**Known limits:** PCB accuracy holds under ±10° rotation and blur (F1 0.83–0.90), but drops under heavy over-exposure (+30% brightness, F1 0.40) and strong JPEG compression (quality 60, F1 0.69). Controlled lighting at the station matters. The full breakdown is in [`backend/eval_out/report.md`](backend/eval_out/report.md).

## 🏗️ Architecture

```mermaid
%%{init: {"theme":"base","themeVariables":{"fontFamily":"Inter, Arial, sans-serif","fontSize":"18px","primaryTextColor":"#0f172a","lineColor":"#9ca3af","edgeLabelBackground":"#ffffff"},"flowchart":{"curve":"basis","nodeSpacing":18,"rankSpacing":38,"padding":10,"diagramPadding":4,"subGraphTitleMargin":{"top":6,"bottom":8}}}}%%
flowchart LR
    subgraph USERS["#nbsp;#nbsp;#nbsp;👥 Users#nbsp;#nbsp;#nbsp;"]
        direction TB
        A1["👷 Line<br/>operator"]:::user
        A2["👩‍💼 QA<br/>lead"]:::user
    end

    subgraph FE["#nbsp;#nbsp;#nbsp;💻 Frontend · React + TS#nbsp;#nbsp;#nbsp;"]
        direction TB
        F1["📤 Inspect<br/>upload image"]:::fe
        F2["✅ Review<br/>queue"]:::dash
        F3["📊 Lots ·<br/>Dashboard · Metrics"]:::dash
    end

    subgraph BE["#nbsp;#nbsp;#nbsp;⚙️ Backend · FastAPI#nbsp;#nbsp;#nbsp;"]
        direction TB
        B1["/api/inspect<br/>picks product + mode"]:::be
        B2["Reference mode<br/>align → diff → classify<br/>PCBs · labels"]:::be
        B3["Anomaly mode<br/>PatchCore<br/>bottle · metal nut"]:::be
        B4["/api/review · lots<br/>dashboard · metrics"]:::be
    end

    subgraph DB["#nbsp;#nbsp;#nbsp;🗄️ Storage#nbsp;#nbsp;#nbsp;"]
        direction TB
        D1[("SQLite<br/>inspection history")]:::db
        D2[("media/<br/>annotated images, crops")]:::db
        D3[("products/ + models/<br/>references, memory banks")]:::db
    end

    A1 --> F1
    A2 --> F2
    A2 --> F3
    F1 --> B1
    F2 --> B4
    F3 --> B4
    B1 --> B2
    B1 --> B3
    B2 --> D2
    B3 --> D3
    B1 --> D1
    B4 --> D1

    classDef user fill:#ffffff,stroke:#c084fc,stroke-width:2.2px,color:#581c87,rx:16,ry:16
    classDef fe fill:#ffffff,stroke:#60a5fa,stroke-width:2.2px,color:#1e3a8a,rx:16,ry:16
    classDef dash fill:#ffffff,stroke:#818cf8,stroke-width:2.2px,color:#312e81,rx:16,ry:16
    classDef be fill:#ffffff,stroke:#34d399,stroke-width:2.2px,color:#064e3b,rx:16,ry:16
    classDef db fill:#ffffff,stroke:#fbbf24,stroke-width:2.2px,color:#78350f
    style USERS fill:#f3e8ff,stroke:#e9d5ff,stroke-width:1px,rx:20,ry:20
    style FE fill:#dbeafe,stroke:#bfdbfe,stroke-width:1px,rx:20,ry:20
    style BE fill:#d1fae5,stroke:#a7f3d0,stroke-width:1px,rx:20,ry:20
    style DB fill:#fef3c7,stroke:#fde68a,stroke-width:1px,rx:20,ry:20
    linkStyle 0,1,2 stroke:#c084fc,stroke-width:2.2px
    linkStyle 3,4,5 stroke:#60a5fa,stroke-width:2.2px
    linkStyle 6,7 stroke:#34d399,stroke-width:2.2px
    linkStyle 8,9,10,11 stroke:#fbbf24,stroke-width:2.2px
```

## Setup

### 1. Data

The PCB and label datasets are included in `data/`. MVTec AD is downloaded separately (see below). Where each one comes from:

| Dataset | Source |
|---|---|
| `arduino_uno_pcb/` | Built for this project: a real KiCad-derived Arduino Uno Rev3 top-copper reference, plus 20 synthetic photo-style test boards with ground-truth defect boxes. **Included in this repo.** |
| `labels/` | Built for this project: 2 label products (herbal tea, organic honey) with phone-style test photos and answer files, plus a separate `unseen/` set used only for final scoring. **Included in this repo.** |
| `deeppcb/` | Optional public benchmark: [DeepPCB](https://github.com/tangsanli5201/DeepPCB) `PCBData` folder |
| `mvtec/` | Public: [MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad), see below |


```
data/
  arduino_uno_pcb/   reference.png, test_01..20.jpg, test_XX.txt, annotations.csv
  deeppcb/           DeepPCB's PCBData folder (optional — grading skips it if absent)
  labels/            herbal_tea/, organic_honey/: reference.png, test_01..20.jpg/.txt, unseen/
  mvtec/             bottle/, metal_nut/: standard MVTec AD layout (train/good,
                     test/<defect_type>, ground_truth/<defect_type>) — see below
```

#### MVTec AD (bottle + metal_nut)

The object/anomaly-mode line (`bottle`, `metal_nut`) trains on the
[MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad) dataset,
licensed CC BY-NC-SA 4.0 (non-commercial) — it is **not** redistributed here and
must be downloaded separately:

1. Download `bottle.tar.xz` and `metal_nut.tar.xz` from the MVTec AD site.
2. Extract each into `data/mvtec/` so you get `data/mvtec/bottle/` and
   `data/mvtec/metal_nut/` in the layout shown above. `data/mvtec/` is treated as
   **read-only** by every script here — nothing in this repo writes into it.
3. From `backend/`, with the venv active, build the calibration/evaluation split
   and train each product's PatchCore model (memory bank + calibrated
   thresholds + defect-type classifier, saved to `backend/models/<product_id>/`,
   also not committed):

   ```powershell
   python scripts/mvtec_split.py          # writes metrics/mvtec_split.json (fixed seed)
   python -m app.anomaly_train --product bottle
   python -m app.anomaly_train --product metal_nut
   ```

   Each product trains once; CPU-only, a few minutes per product. Once
   `backend/models/<product_id>/meta.json` exists, that product becomes active
   automatically (same mechanism as a label product gaining a `reference.png`).

### 2. Backend

```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Or just run `.\run_backend.ps1` from the repo root, which does the above and starts
the server.

### 3. Frontend

```powershell
cd frontend
npm install
```

Or run `.\run_frontend.ps1` from the repo root.

## Running

From the repo root, in two terminals:

```powershell
.\run_backend.ps1    # uvicorn app.main:app --reload --port 8000
.\run_frontend.ps1   # npm run dev, port 5173
```

- Frontend: http://localhost:5173
- Backend API docs: http://localhost:8000/docs
- The frontend's Vite dev server proxies `/api` and `/media` to the backend
  (`frontend/vite.config.ts`), so no CORS setup is needed in development.
- `frontend/.env` controls `VITE_USE_MOCK`: `true` runs the UI entirely on canned
  data from `mock/` (no backend needed); `false` (the default) talks to the real
  API above.

Inspection results (images, crops) are written to `backend/media/<inspection_id>/`
and served at `/media/...`; history is kept in `backend/visionqc.db` (SQLite), which
persists across backend restarts.

## Tests

Backend (pytest — core pipeline, eval, and API tests):

```powershell
cd backend
.\.venv\Scripts\Activate.ps1
pytest
```

Frontend (type-check):

```powershell
cd frontend
npx tsc -b
```

Validate the mock fixtures against the backend's Pydantic schema at any time:

```powershell
python scripts/validate_mocks.py
```

## Grading / evaluation

From `backend/`, with the venv active:

```powershell
python -m app.eval.grade_arduino              # full 20-board grading -> metrics/metrics.json
python -m app.eval.grade_arduino --held-out    # test_11..20 only (never tuned on)
python -m app.eval.grade_deeppcb               # skips cleanly if data/deeppcb is absent
python -m app.eval.robustness                  # rotation/brightness/blur/JPEG sweep
python -m app.eval.tune                        # grid search on test_01..10, writes config.yaml
python -m app.eval.grade_labels --unseen        # label-line grading on data/labels/
python -m app.eval.grade_objects                # object-line grading on data/mvtec/ (needs trained models)
python -m app.eval.report                      # renders eval_out/report.md + charts from metrics.json
```

`scripts/inspect_one.py <image>` runs the pipeline on a single image from the
command line without the API, for quick debugging.

---

## 👩‍💻 Author

**Hemalatha M**
*I build AI that people rely on, and the systems that keep it honest.*

[GitHub](https://github.com/hemalatha-0307) · [LinkedIn](https://www.linkedin.com/in/hemalatha-m07)
