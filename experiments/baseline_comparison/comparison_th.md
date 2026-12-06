# ผลเปรียบเทียบ baseline + 3 adjustments

รายงานนี้สร้างจากการรันจริงบน input pixels ชุดเดียวกันทั้งหมด ไม่ได้รวมตัวเลขจากคนละชุดทดสอบ และไม่ได้เลือก threshold ใหม่จากผลตารางนี้

| รุ่น | ส่วนที่ใช้ | ถูก / เฉลยทั้งหมด | รับชื่อผิด | unknown/พลาด | median ms/crop | p95 ms/crop |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| B0 | B0: DRAW2 classifier | 26/48 (54.2%) | 0 | 22 | 142.3 | 146.3 |
| B1 | B1: B0 + artwork fallback/veto | 41/48 (85.4%) | 0 | 7 | 156.8 | 164.7 |
| B2 | B2: B1 + ORB geometry | 44/48 (91.7%) | 0 | 4 | 158.0 | 186.3 |
| B3 | B3: B2 + crop consensus | 47/48 (97.9%) | 0 | 1 | 169.8 | 445.0 |

![Correct / wrong / unknown](identity_outcomes.png)
![CPU latency](latency.png)

## สิ่งที่ควบคุมและหน่วยนับ

ใช้ 25 เฟรมจาก 4 recording (5 ช่วงคลิป), เฉลย ID 48 appearances จาก 11 IDs และ background 56 crops จำนวนนี้ไม่ใช่การ์ดคนละใบทั้งหมด เพราะมีเฟรมใกล้กันและการ์ดซ้ำ

ตรวจจับครั้งเดียวแล้ว freeze 102 detector crops รวมบริเวณที่ถูก ignore และใช้ oracle crops 48 ภาพกับ background crops เดิมให้ทุกวิธี clean pixels ของแต่ละ query มี SHA-256 ตรวจการแก้ไขระหว่างรัน ไม่ให้ annotation ปนเข้า input

YOLO OBB checkpoint, detector size 1920, confidence .25, area cap .15, catalog, reference gallery, classifier weights, ROI, warp และ thresholds ใช้ชุดเดิมทั้งหมด ความแม่นจากการหากรอบจึงเท่ากันทุกแถวและไม่ใช่ผลดีขึ้นจาก recognition adjustment

B0 ใช้ classifier + score/margin gate; B1 เพิ่ม artwork layout search/fallback และ veto เมื่อหลักฐานภาพอ้างอิงขัดกันอย่างชัดเจน; B2 เพิ่ม ORB geometry; B3 เพิ่ม crop consensus ในตำแหน่งเดิมของ pipeline production (consensus ก่อน geometry fallback) จึงเป็นการเพิ่มองค์ประกอบสะสม ไม่ใช่การฝึกโมเดลใหม่ 4 ตัว

B0 ใช้ conservative gate ที่สืบทอดจาก production (.5/.2) ไม่ได้ tune baseline แยกเพื่อหาค่าที่ดีที่สุด จึงสรุปได้เพียงผลของส่วนเพิ่มภายใต้ protocol นี้ ไม่ใช่ว่า hybrid เหนือกว่า classifier ที่ปรับ hyperparameters ดีที่สุดแล้ว

ไม่แสดง accepted precision เพียงอย่างเดียว เพราะการปฏิเสธหลายภาพอาจทำให้ precision สูงโดย coverage ต่ำ ค่าในตารางคือ correct ID / เป้าหมายที่มีเฉลยทั้งหมด จึงนับ unknown เป็นกรณีที่ยังตอบถูกไม่ได้

## แยกความแม่นออกจากขอบเขต vocabulary

ID ที่ไม่มีใน classifier vocabulary คือ [14965712] แต่มีใน reference gallery การเพิ่มส่วน classical จึงอาจเพิ่มทั้ง coverage และคุณภาพการตัดสินใจ ตารางต่อไปจำกัดเฉพาะ ID ที่ classifier รองรับร่วมกัน จึงไม่ให้ประโยชน์จาก coverage ที่เพิ่มมาปนกัน

| รุ่น | ทุกเป้าหมาย | เฉพาะ classifier-supported IDs | macro recall ราย ID (ทุก ID) |
| --- | ---: | ---: | ---: |
| B0 | 26/48 | 26/44 | 54.8% |
| B1 | 41/48 | 37/44 | 83.1% |
| B2 | 44/48 | 40/44 | 87.0% |
| B3 | 47/48 | 43/44 | 90.9% |

Macro recall เฉลี่ยอัตราตอบถูกของแต่ละ ID โดยให้น้ำหนักแต่ละ ID เท่ากัน จึงลดผลจากการ์ดที่ปรากฏซ้ำหลายเฟรม แต่ยังไม่แก้ปัญหา sample size เล็กหรือ domain overlap

## เปรียบเทียบแบบจับคู่ทีละ appearance

จาก classifier → artwork: เป้าหมายที่เปลี่ยนจากยังไม่ถูกเป็นถูก 15 ครั้ง และที่เคยถูกแล้วเสียไป 0 ครั้ง รายการเฟรมอยู่ใน paired_changes.json

จาก artwork → geometry: เป้าหมายที่เปลี่ยนจากยังไม่ถูกเป็นถูก 3 ครั้ง และที่เคยถูกแล้วเสียไป 0 ครั้ง รายการเฟรมอยู่ใน paired_changes.json

จาก geometry → full: เป้าหมายที่เปลี่ยนจากยังไม่ถูกเป็นถูก 3 ครั้ง และที่เคยถูกแล้วเสียไป 0 ครั้ง รายการเฟรมอยู่ใน paired_changes.json

![Same crops: baseline rejection vs full recognition](recovered_examples.png)

## Background, oracle และการแยกชุดข้อมูล

| รุ่น | Oracle crop ถูก/ทั้งหมด | Background false accepts | Development ถูก/ทั้งหมด | Temporal check ถูก/ทั้งหมด |
| --- | ---: | ---: | ---: | ---: |
| B0 | 23/48 | 0/56 | 22/40 | 4/8 |
| B1 | 47/48 | 0/56 | 34/40 | 7/8 |
| B2 | 47/48 | 0/56 | 37/40 | 7/8 |
| B3 | 47/48 | 0/56 | 39/40 | 8/8 |

มีเป้าหมาย ID ไม่ได้ยืนยัน 37 appearances ซึ่งถูกแยกออกจาก ID accuracy ไม่ถือว่า ID ที่ระบบตอบให้กลุ่มนี้ถูกโดยอัตโนมัติ Oracle crop ใช้ตำแหน่งเฉลย จึงเป็นการวัด recognition เมื่อไม่ต้องรับความผิดพลาดจากการหากรอบ ส่วนผลหลักใช้กรอบจาก detector

Oracle ไม่ใช่ mathematical upper bound: polygon ที่คนวาดกับกรอบ detector ให้ crop boundary ต่างกัน จึงอาจช่วยหรือทำให้ classifier ข้าม threshold คนละแบบได้ เช่น B0 ได้ oracle ถูก 23/48 แต่กรอบ detector ถูก 26/48 ภายใต้ชุดนี้ ไม่ควรตีความว่า oracle ต้องได้คะแนนสูงกว่าเสมอ

ข้อมูล development ถูกใช้พัฒนาระบบมาก่อนแล้ว ส่วน temporal check มีเพียง 2 เฟรมจากกล้องเดิมและอยู่ใกล้ช่วงพัฒนา มี annotation audit ที่บันทึกการแก้เฉลยไว้ จึงไม่ใช่ blind/cross-camera test การเทียบนี้อธิบายผลภายในชุดข้อมูลเดิม ไม่ใช่หลักฐาน generalization และไม่ใช้เลือก threshold รอบใหม่

## วิธีจับเวลาและความสามารถทำซ้ำ

รัน recognition ทุก query ซ้ำ 3 รอบ โดยเปลี่ยนลำดับ variants แบบหมุนและสุ่มลำดับ query ด้วย seed เดียวกันในแต่ละรอบ ใช้ session เดียวกัน มี warmup ก่อนจับเวลา แต่ไม่มีการ cache prediction เพื่อหลบ computation ตัวเลข accuracy ใช้ผลรอบแรกเท่านั้น ไม่เพิ่มจำนวนตัวอย่างเพราะรันซ้ำ

พบผลทำนายที่ต่างระหว่างรอบ 0 รายการ รายละเอียดอยู่ใน report.json Timing ใช้ CPU แบบ serial, PyTorch 7 threads, ONNX 2 threads ไม่รวม decode/render/GUI และไม่แปลงเป็นคำอ้าง FPS ของแอป

เวลา median/p95 อาจขึ้นกับอุณหภูมิและงานอื่นของเครื่อง การหมุน 3 รอบไม่ได้ทำให้ทุก variant อยู่ทุกลำดับครบทั้ง 4 ตำแหน่ง จึงใช้เป็นการวัดภายในเครื่องครั้งนี้ ไม่ใช่ benchmark ฮาร์ดแวร์อย่างเป็นทางการ ไม่มีการคำนวณช่วงความเชื่อมั่นแบบถือว่าเฟรมทั้งหมดเป็นตัวอย่างอิสระ

คำสั่งรันและข้อจำกัดเพิ่มเติมอยู่ใน README ของโฟลเดอร์ experiment ส่วน report.json มี hashes ของคลิป โมเดล catalog index labels และ implementation เพื่อเทียบ input ให้ตรงกัน CSV เก็บทั้งผลสรุปและคำทำนายทีละ query

## ข้อสรุปที่ใช้พูดได้

บนชุดนี้ B0 ตอบถูก 26/48 และ B3 ตอบถูก 47/48 โดย B3 มี wrong accepted ID 0 และ unknown/พลาด 1 การเลือกใช้งานต้องดู latency ที่เพิ่มขึ้นด้วย ไม่ใช่ดูเฉพาะจำนวนตอบถูก

ยังสรุปไม่ได้ว่าแต่ละโมดูลช่วยกับทุกกล้องหรือทุกการ์ด ไม่ได้วัด mAP จากตารางนี้ ไม่ได้วัด banlist accuracy ด้วยเฉลยอิสระ และ background rejection ไม่ใช่การประเมิน unknown card identities อย่างครบถ้วน ก่อนใช้งานกับกล้องจริงควรเก็บชุดที่มีคนอื่นตรวจเฉลยและไม่เคยใช้ปรับระบบเพิ่ม
