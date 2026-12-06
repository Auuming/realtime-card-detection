# Handoff โครงโปรเจกต์ Yu-Gi-Oh! (Branch: `feat/yugioh-banlist-scaffold`) — พรีเซนต์ 9 ธ.ค.

> **Pull Request:** https://github.com/Auuming/realtime-card-detection/pull/1

## ภาพรวมการแบ่งงาน 4 คน (สถานะล่าสุด)

| คนที่ | หน้าที่หลัก | สถานะ |
|---|---|---|
| **คนที่ 1 (ART / `kaiartty`)** | ขึ้นโครงระบบทั้งหมด (`ygo_catalog.py`, `ygo_recognition.py`, `app.py` Auto-Scan/Banlist UI, `train.py --source ygo`, `evaluate.py`, `test_ygo.py`, `README.md`) + รวม `fix-image-loading-latency` และเปิด PR #1 | **✅ เสร็จแล้ว** |
| **คนที่ 2** | โหลด Catalog ยูกิ (เด็คเดโม + ~1,000 ใบ) + Build DINOv2/CLIP Embedding Index จริง + เช็ก `min_score` | ⏳ รอดำเนินการ |
| **คนที่ 3** | เตรียม dataset + เทรน YOLO Card Detector (`yolo11n`, 1 class: `card`) ให้ได้ `best.pt` | ⏳ รอดำเนินการ |
| **คนที่ 4** | เทสกล้องจริง (1 กล้อง = 1 สนาม) + รัน `evaluate.py` เก็บตัวเลข + อัดคลิปเดโมสำรอง + ทำสไลด์พรีเซนต์ 9 ธ.ค. | ⏳ รอดำเนินการ |

---

## สิ่งที่ ART (`kaiartty`) ขึ้นโครงเสร็จแล้วบน branch นี้ (Proof of Work)

- **`ygo_catalog.py`** — ดึงข้อมูลการ์ดจาก **YGOPRODeck API** (ชื่อ, รูป, เอฟเฟกต์, `ban_tcg` / `ban_ocg` / `ban_goat`) + local cache รองรับทั้ง `--names` (ดึงเฉพาะเด็คเดโม) และ `--download --limit 1000`
- **`ygo_recognition.py`** — ตัวสร้าง embedding index ด้วย **DINOv2 / CLIP** *(ไม่ต้องเทรน classifier ใหม่)* + fallback `color_hist` และทายการ์ดได้ทั้ง 0°/180° (`test_ygo.py` ผ่าน 5/5 เคส + live smoke test 3 ใบผ่านแล้ว)
- **`app.py` (TABLELENS)** — รองรับ `--game ygo` (1 กล้อง = 1 สนาม), เพิ่มปุ่ม **Auto-Scan ทั้งสนาม** + ตัวเลือก **Format (`TCG` / `OCG` / `GOAT`)**, ตีกรอบสีตามสถานะ (**แดง = Forbidden**, **ส้ม = Limited/Semi-Limited**, **เขียว = Unlimited**), และแสดง **Field Cards + รูป + ชื่อ + ป้าย Banlist + ATK/DEF + เอฟเฟกต์เต็ม** ด้านขวา
- **`train.py` & `evaluate.py`** — เพิ่ม `--source ygo` สำหรับสร้าง synthetic dataset + เทรน `yolo11n` (1 class: `card`) และสคริปต์วัดผล accuracy / banlist / latency พร้อมคู่มือใน `README.md`

---

## คำสั่งสำหรับเพื่อนอีก 3 คน (ลุยขนานกันได้เลย ไม่ชนกัน)

### คนที่ 2 — โหลด Catalog ยูกิ + Build DINOv2/CLIP Index จริง
```bash
pip install -r requirements-ygo.txt
pip install torch torchvision open-clip-torch
python ygo_catalog.py --names "รายชื่อการ์ดในเด็คเดโมคั่นด้วยคอมมา"
python ygo_catalog.py --download --limit 1000
python ygo_recognition.py --build-index --data-dir data/ygo --backbone dinov2
```
- เช็กว่า index ทายการ์ดยูกิในเด็คเดโมถูกไหม + ปรับ `min_score` ถ้าจำเป็น

### คนที่ 3 — เทรน YOLO Card Detector (`best.pt`)
```bash
python train.py generate --source ygo --count 2000 --backgrounds path/to/playmat-photos
python train.py train --data data/synthetic/dataset.yaml --device 0 --epochs 60 --batch 4 --imgsz 640
```
- เทรน `yolo11n` 1 class (`card`) ให้ได้ `runs/card_detector/weights/best.pt` แล้วลองเสียบ `--model best.pt` ใน `app.py`

### คนที่ 4 — เทสกล้องจริง + วัดผล Evaluation + สไลด์/คลิปเดโม
```bash
python app.py --game ygo --banlist-format tcg --backbone dinov2 --auto-scan --model runs/card_detector/weights/best.pt
python evaluate.py --csv data/ygo/test_labels.csv --backbone dinov2 --banlist-format tcg
```
- เทสกับกล้องและการ์ดยูกิจริง (1 กล้อง = 1 สนาม), เก็บตัวเลข evaluation (mAP / ID accuracy / banlist accuracy / latency), อัดคลิปสำรอง + ทำสไลด์พรีเซนต์ **9 ธ.ค.**
