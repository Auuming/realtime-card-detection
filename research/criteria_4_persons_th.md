# หลักฐานตามเกณฑ์กลุ่ม 4 คน

เอกสารนี้เทียบกับภาพ Criteria (Guideline) ที่ผู้ใช้ส่งมา ไม่ใช่คำยืนยันคะแนนจากผู้สอน

| เกณฑ์ | หลักฐานใน branch นี้ | ข้อจำกัดที่ต้องบอก |
| --- | --- | --- |
| Data collection / public dataset | `validation/demo_validation_labels.json`, source URLs/clip offsets, catalog setup, hashes และ clean query cases ในผล export | เป็นชุดเล็ก มีการ์ดและกล้องซ้ำ; source clips/weights ไม่อยู่ใน Git |
| Review 5 papers | `research/related_work_th.md`, `research/papers.json`, `research/references.bib` | สรุปต้นฉบับและเชื่อมกับงานจริง ไม่อ้างว่า reproduce ทั้ง 5 papers |
| Image processing 3 วิธี | `research/image_processing_th.md` และภาพใน `research/processing_figures` | Perspective warp, grayscale, Gaussian blur ใช้จริง แต่คนละ branch; ไม่อ้างว่าแยกวัดผลแต่ละวิธีแล้ว |
| Model understanding / pipeline / why | รายงาน preprocessing, related work, protocol การทดลอง และ `validation/DEMO_GUIDE.md` | ต้องอธิบายได้เอง; pretrained weights และสถาปัตยกรรมไม่ใช่งานที่กลุ่มคิดค้น |
| Baseline + 3 adjustments | `compare_baselines.py`, `experiments/baseline_comparison` และคำสั่งทำซ้ำ | Cumulative ablation 4 แบบบน inputs เดียวกัน ไม่ได้ฝึกโมเดลใหม่ 4 ตัว |
| Analysis: advantages + limitations | รายงานผลภาษาไทย, outcome/latency charts, paired changes และ shared-vocabulary subset | ไม่ใช่ blind cross-camera test; ยังไม่มี independent banlist labels หรือ mAP จากการทดลองนี้ |
| Peer review + Q&A | มีคำถาม–คำตอบเตรียมไว้ท้าย related-work review | ต้องรับ peer review และตอบคำถามจริงตอนนำเสนอ ยังถือว่าไม่ได้ทำขั้นนี้แทนคนในทีม |

งานที่ branch นี้ปิดให้คือการเปรียบเทียบที่ทำซ้ำได้ รีวิว paper 5 ฉบับ และหลักฐาน preprocessing ส่วนการซ้อมกับกล้องจริง สไลด์ คลิปพรีเซนต์สำรอง และ peer review หน้างาน ยังเป็นงานขั้นนำเสนอที่ต้องทำต่อ ไม่ควรบอกว่า rubric ทั้งหมดได้รับการรับรองแล้ว
