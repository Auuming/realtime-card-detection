# Image processing 3 วิธีที่ใช้จริง

ภาพด้านล่างสร้างจากการ์ด Blue-Eyes Alternative White Dragon ใน `theme-later` เฟรม 150 ของคลิปจริง เลือกภาพจากชุดที่มีเฉลยอยู่แล้วเพื่อแสดงการทำงาน ไม่เพิ่มภาพสังเคราะห์เข้าไปในคะแนน และไม่ได้อ้างว่าภาพก่อน–หลังเพียงภาพเดียวพิสูจน์ว่าความแม่นดีขึ้น รายละเอียดพารามิเตอร์และแหล่งที่มาอยู่ใน `processing_figures/provenance.json`

## 1. Perspective transformation / rectification

ใช้ตำแหน่งมุมสี่จุดคำนวณ homography แล้ว warp เป็นภาพ 252×352 ด้วย `vision.warp` ช่วยจัดแนวและขนาดของการ์ดที่เอียงก่อนส่งไปยังตัวระบุชื่อ ทั้ง neural branch และ classical branch ใช้ภาพที่แก้ perspective แล้ว หากมุมจาก detector ผิด การ warp ก็อาจทำให้ artwork ผิดรูปได้ จึงไม่ใช่ขั้นตอนที่รับประกันว่าช่วยทุกภาพ

![Perspective correction](processing_figures/perspective.png)

## 2. Grayscale conversion

หลัง crop บริเวณ artwork ของการ์ด ใช้ `cv2.cvtColor(..., COLOR_BGR2GRAY)` ใน `ygo_recognition.artwork_gradients` เพื่อสร้างภาพความเข้มก่อนคำนวณ gradients ลดการพึ่งพาสีและจำนวนช่องข้อมูล แต่ทิ้งข้อมูลสีที่อาจช่วยแยกการ์ดหน้าตาคล้ายกันด้วย ขั้นตอนนี้ใช้ใน artwork matcher ไม่ได้เปลี่ยน input ของ ViT เป็น grayscale

![Grayscale artwork](processing_figures/grayscale.png)

## 3. Gaussian smoothing / denoising

Classical branch resize artwork เป็น 48×48 แล้วใช้ Gaussian kernel 3×3, sigma 0 ก่อนหา Sobel gradients เพื่อลดรายละเอียดความถี่สูงและความแปรปรวนระดับพิกเซล Gaussian blur ไม่สามารถแก้ glare หรือการบังได้ และอาจลบรายละเอียดเล็กที่สำคัญ ภาพผลต่างด้านขวาขยายความต่าง 8 เท่าเพื่อให้มองเห็นเท่านั้น ไม่ส่งภาพที่ขยายผลต่างนี้เข้าโมเดล

![Gaussian smoothing](processing_figures/gaussian.png)

ไม่มีการเติม noise ในตัวอย่างนี้ การแสดงภาพเดิมที่สะท้อนแสงไม่ได้แปลว่าเรากำจัด glare สำเร็จแล้ว และการมี blur ในโค้ดไม่ได้ทำให้เรียกผลนี้เป็นการทดลอง denoising เชิงปริมาณได้

## ขั้น feature เพิ่มเติม: Sobel gradients

หลัง smoothing หาอนุพันธ์แนวนอนและแนวตั้ง แล้วต่อเป็น descriptor เพื่อเปรียบเทียบ artwork ภาพ magnitude ด้านล่างเป็นภาพประกอบให้เข้าใจ ส่วน feature ในโค้ดใช้การต่อค่า gx/gy ไม่ใช่ภาพ magnitude ที่เห็นนี้

![Sobel feature illustration](processing_figures/sobel.png)

## อยู่ตรงไหนของ pipeline

```mermaid
flowchart LR
    A[Video frame] --> B[Fixed oriented detector]
    B --> C[Perspective warp 252 x 352]
    C --> D[RGB resize 224 and normalization]
    D --> E[ViT classifier]
    C --> F[Artwork crop and grayscale]
    F --> G[Resize 48 x 48 and Gaussian blur]
    G --> H[Sobel x/y and reference similarity]
    C --> I[ORB geometry verification]
    E --> J[Acceptance or unknown]
    H --> J
    I --> J
    J --> K[Card ID to cached banlist metadata]
```

วิธี 1 ใช้กับทุก variant ส่วนวิธี 2–3 ใช้ใน classical component ที่เพิ่มใน B1–B3 ภาพนี้แสดงว่ามี image processing อย่างน้อย 3 วิธีในระบบ แต่การทดลองหลักเป็น component ablation ไม่ได้แยกวัดผลของ grayscale กับ Gaussian blur ทีละตัว จึงไม่ควรอ้าง causal gain ราย preprocessing step จากตารางหลัก

สร้างภาพซ้ำด้วย `python make_preprocessing_examples.py --videos-dir /path/to/clips --output-dir research/processing_figures` โดยใช้ manifest เดิม
