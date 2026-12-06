# ทบทวนงานวิจัย 5 ฉบับ: การระบุการ์ดยูกิจากภาพสนามจริง

## ขอบเขตและคำถามของโครงงาน

โจทย์คือระบุว่าแต่ละบริเวณภาพเป็นการ์ดใบใด แล้วใช้ ID ค้นรายละเอียดและสถานะ banlist การหากรอบเป็นขั้นเตรียมข้อมูล ส่วนการจำแนก/ค้นคืนภาพและการปฏิเสธผลที่ไม่มั่นใจเป็นประเด็นหลักที่ศึกษา บททบทวนนี้ครอบคลุมงาน deep learning สองแนว งาน local feature สองแนว และ open-set recognition หนึ่งแนว ไม่ถือว่า repository หรือ model card ของ DRAW2 เป็น paper ฉบับที่หก

เลือกงานจากความเกี่ยวข้องกับวิธีที่ใช้ ไม่ได้อ้างว่าทั้งห้าฉบับเป็นงานรู้จำการ์ดยูกิโดยตรง: ViT/DINOv2 ครอบคลุม classifier และ representation, SIFT/ORB ครอบคลุม instance matching, OpenMax ครอบคลุมการปฏิเสธภาพนอกคลาส

ตัวเลขในหัวข้อ “ผลต้นฉบับ” เป็นผลที่ผู้เขียน paper รายงาน ภายใต้ข้อมูลและเครื่องของเขา ไม่ใช่ผลการทดลองของกลุ่มเรา และไม่สามารถนำมาเทียบกับอัตราระบุการ์ดของเราโดยตรงได้ ความเห็นที่เชื่อมกับโครงงานเป็นการวิเคราะห์ของกลุ่มจากข้อจำกัดของระบบปัจจุบัน

## 1. Vision Transformer (ViT)

**อ้างอิง:** Alexey Dosovitskiy et al., *An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale*, ICLR 2021. [ต้นฉบับ](https://arxiv.org/abs/2010.11929) · [PDF: วิธีใน §3.1; ผลใน Table 2](https://arxiv.org/pdf/2010.11929#page=6)

**โจทย์และวิธี:** ศึกษาว่า Transformer สามารถจำแนกภาพได้โดยแบ่งภาพเป็น patches สร้าง patch/position embeddings แล้วส่งผ่าน self-attention และ classification head แทนโครงสร้าง convolution เป็นหลักได้หรือไม่

**ผลต้นฉบับ:** Table 2 รายงาน ImageNet top-1 ของ ViT-H/14 ที่ pretrain ด้วย JFT-300M เท่ากับ 88.55 ± 0.04% หลังการ fine-tune ตามเงื่อนไขใน paper ผลการทดลองยังแสดงว่าขนาดและข้อมูล pretraining มีผลมาก โมเดลที่ฝึกด้วยข้อมูลไม่เพียงพอไม่ได้เหนือกว่า CNN เสมอ

**ข้อจำกัดและความเกี่ยวข้อง:** เป็นหลักฐานสนับสนุนแนวคิดใช้ ViT pretrained เป็นตัวจำแนกภาพการ์ด แต่ไม่ได้รับรองความแม่นบนการ์ดเล็ก แสงสะท้อน หรือภาพเบลอ โมเดล DRAW2 ที่เราใช้อยู่เป็น ViT ที่ผู้เผยแพร่จัดเตรียมไว้ ไม่ใช่โมเดลที่เราฝึกซ้ำตาม paper นี้ จึงต้องวัดผลบนภาพสนามของเราเอง และไม่ควรนำ softmax score มาเรียกว่าเปอร์เซ็นต์ความถูกต้องของระบบ

## 2. DINOv2

**อ้างอิง:** Maxime Oquab et al., *DINOv2: Learning Robust Visual Features without Supervision*, TMLR 2024; เผยแพร่ preprint ปี 2023. [ต้นฉบับ](https://arxiv.org/abs/2304.07193) · [ฉบับ peer review](https://openreview.net/forum?id=a68SUt6zFt) · [PDF: Table 4](https://arxiv.org/pdf/2304.07193#page=12)

**โจทย์และวิธี:** สร้าง visual representation ที่นำไปใช้ได้หลายงานโดยไม่ต้องมีป้ายกำกับระหว่าง self-supervised pretraining ใช้ข้อมูลภาพที่ผ่านการคัดกรองขนาดใหญ่ พร้อมการฝึกและ distillation ไปยังโมเดลขนาดเล็ก

**ผลต้นฉบับ:** Table 4 รายงาน ViT-S/14 ได้ ImageNet-1k linear evaluation top-1 81.1% และ kNN 79.0% จาก frozen features ภายใต้ protocol ของ paper เป็นตัวอย่างว่าฟีเจอร์สามารถถ่ายโอนไปใช้ได้โดยไม่ต้อง fine-tune encoder ทั้งตัว

**ข้อจำกัดและความเกี่ยวข้อง:** ระบบเดิมของเราใช้ DINOv2 แปลงรูป catalog และภาพที่ครอปเป็น embeddings แล้วค้นด้วย similarity วิธีนี้เพิ่มรูปอ้างอิงได้โดยไม่จำเป็นต้องเพิ่ม classifier head ทุกครั้ง แต่ความสามารถทั่วไปไม่ได้รับรองการแยกการ์ดหน้าตาคล้ายกันหรือภาพคนละโดเมน ผลเดิมที่เคยวัดในโครงงานมีข้อมูลและเงื่อนไขต่างจากการทดลอง ablation ใหม่ จึงใช้เป็นประวัติการพัฒนา ไม่รวมเป็นแถวเปรียบเทียบหลักที่อ้างว่าแฟร์

## 3. SIFT

**อ้างอิง:** David G. Lowe, *Distinctive Image Features from Scale-Invariant Keypoints*, International Journal of Computer Vision 60(2), 91–110, 2004. [DOI](https://doi.org/10.1023/B:VISI.0000029664.99615.94) · [PDF ผู้เขียน: §3–6 และ §7.1](https://www.cs.ubc.ca/~lowe/papers/ijcv04.pdf#page=20)

**โจทย์และวิธี:** จับคู่วัตถุระหว่างภาพที่ขนาด มุม และแสงเปลี่ยน โดยหาจุดเด่นใน scale space กำหนด orientation แล้วสร้าง descriptor จาก local gradients ใช้ความแตกต่างระหว่างเพื่อนบ้านที่ใกล้ที่สุดสองตัวคัดคู่ที่กำกวม และตรวจความสอดคล้องทางเรขาคณิต

**ผลต้นฉบับ:** ในการทดลองที่อธิบายใน §7.1 การตัดคู่ที่มี distance ratio มากกว่า 0.8 กรอง false matches ได้ 90% ขณะที่เสีย correct matches น้อยกว่า 5% ภายใต้การแปลงภาพและฐาน keypoints ที่ระบุไว้

**ข้อจำกัดและความเกี่ยวข้อง:** ตัวเลขนี้ไม่ใช่อัตราจำแนกการ์ด และไม่ย้ายมาใช้รับรอง ORB ได้โดยตรง โครงงานใช้แนวคิดเปรียบเทียบคู่แข่งและตรวจ geometry แต่ไม่ได้รัน SIFT ในการทดลองหลัก ค่า ratio ของ ORB ในโค้ดคือ 0.75 ซึ่งเป็นเงื่อนไขของระบบเราเอง ส่วน artwork-gradient matcher เป็น descriptor ที่เราประกอบขึ้น ไม่ใช่ implementation ของ SIFT

## 4. ORB

**อ้างอิง:** Ethan Rublee, Vincent Rabaud, Kurt Konolige และ Gary Bradski, *ORB: An Efficient Alternative to SIFT or SURF*, ICCV 2011. [DOI](https://doi.org/10.1109/ICCV.2011.6126544) · [PDF: §3–4 และ §6.1](https://sites.cc.gatech.edu/computing/classes/AY2024/cs4475_summer/images/ORB_an_efficient_alternative_to_SIFT_or_SURF.pdf#page=8)

**โจทย์และวิธี:** ลดต้นทุนการหาและจับคู่ local features โดยใช้ oriented FAST กับ rotated BRIEF ซึ่งเป็น binary descriptor ทำให้ใช้ Hamming distance ในการจับคู่ได้

**ผลต้นฉบับ:** §6.1 รายงานเวลาเฉลี่ยต่อภาพ 640×480 จำนวน 24 ภาพจาก Pascal ที่ประมาณ 1,000 features และ 5 scales: ORB 15.3 ms, SURF 217.3 ms และ SIFT 5228.7 ms บน Intel i7 2.8 GHz แบบ single thread เป็นผลบน implementation และเครื่องของผู้เขียน ไม่ใช่ความเร็วของแอปเรา

**ข้อจำกัดและความเกี่ยวข้อง:** เราใช้ ORB ตรวจสมมติฐานชื่อการ์ดกับรูปอ้างอิงที่ cache ไว้ แล้วเช็ก homography/inliers และการกระจายจุดให้ครอบคลุมภาพ ไม่ใช้เพียงจำนวน matches ระบบจึงมีเงื่อนไข geometry เพิ่มจากตัว descriptor ใน paper การ์ดที่สะท้อนแสง เบลอ มีลวดลายน้อย หรือไม่มีรูปอ้างอิงอาจไม่ผ่านการตรวจ แม้ ID สมมติฐานจะถูกก็ตาม

## 5. Open-set recognition / OpenMax

**อ้างอิง:** Abhijit Bendale และ Terrance E. Boult, *Towards Open Set Deep Networks*, CVPR 2016, 1563–1572. [ต้นฉบับและรายการอ้างอิง](https://www.cv-foundation.org/openaccess/content_cvpr_2016/html/Bendale_Towards_Open_Set_CVPR_2016_paper.html) · [PDF: §2; Figure 3](https://www.cv-foundation.org/openaccess/content_cvpr_2016/papers/Bendale_Towards_Open_Set_CVPR_2016_paper.pdf#page=7)

**โจทย์และวิธี:** ระบบ closed-set ถูกบังคับให้เลือกคลาสที่รู้จัก แม้ภาพจะอยู่นอกคลาส OpenMax ใช้ activation patterns และโมเดลระยะห่างรายคลาสเพื่อปรับคะแนนและเพิ่มความเป็นไปได้ของ unknown

**ผลต้นฉบับ:** ประเมินบน ImageNet validation ร่วมกับ unknown และ fooling images โดย Figure 3 ใช้ทั้งหมด 80,000 ภาพ และรายงานผล OpenMax เหนือกว่า softmax ที่ใช้ threshold ภายใต้การทดลองนั้น งานนี้แสดงว่าการวัดเฉพาะ closed-set accuracy ไม่ครอบคลุมปัญหาภาพนอกคลาส

**ข้อจำกัดและความเกี่ยวข้อง:** โครงงานของเราไม่ได้ implement OpenMax และไม่มีหลักประกัน bounded open-space risk แบบที่ paper ศึกษา เราใช้ score/margin และหลักฐานภาพร่วมกันเพื่อตัดสินใจตอบ unknown บทเรียนที่นำมาใช้คือควรแยก “ถูก”, “ผิดแต่ยอมรับ”, “ปฏิเสธ” และ background false accept ในรายงาน การทดสอบ background จำนวนน้อยยังไม่เท่ากับทดสอบ unknown card identities อย่างครอบคลุม

## สังเคราะห์: งานเหล่านี้นำไปสู่การทดลองของเราอย่างไร

ViT เป็นพื้นฐานของ classifier ที่ใช้เป็น B0 ส่วน DINOv2 อธิบายแนวทาง embedding retrieval ที่ทีมเคยลองและเป็นอีกแนวทางในวรรณกรรม เราไม่อ้างว่า B0 คือการรัน DINOv2 เพราะ B0 ในการทดลองใหม่นี้คือ DRAW2 classifier ที่ freeze ไว้แล้ว

การเพิ่ม artwork matcher ใน B1 คือการให้หลักฐานจากภาพอ้างอิงนอกเหนือจาก neural score การเพิ่ม ORB geometry ใน B2 ทำให้ตรวจสอบความสอดคล้องเชิงตำแหน่งได้ ส่วน B3 เพิ่มฉันทามติจาก inner crops เพื่อรับมือกับขอบ sleeve/padding ที่กระทบ classifier แนวคิด local correspondence อธิบายได้ด้วย SIFT/ORB แต่ส่วนประกอบของเราไม่ใช่การทำซ้ำ paper ทั้งหมด ส่วน OpenMax ช่วยวางกรอบการประเมินการปฏิเสธ unknown โดยไม่อ้างว่าเราสร้าง OpenMax ขึ้นมาแล้ว

ข้อแตกต่างสำคัญที่ต้องรายงานคือ reference gallery อาจมีการ์ดที่ไม่อยู่ใน classifier vocabulary จึงต้องแสดงทั้งผลครบทุกเป้าหมาย และผลเฉพาะ ID ที่ classifier รองรับร่วมกันด้วย การเพิ่ม coverage ไม่ควรถูกเล่าว่าเป็นการปรับฟีเจอร์ให้แม่นขึ้นเพียงอย่างเดียว ผลจริงและ latency อยู่ในรายงาน baseline comparison ที่สร้างจากข้อมูลชุดเดียวกัน

## คำตอบสั้นสำหรับ Q&A

**เราคิดค้นโมเดลใหม่หรือไม่?** ไม่ได้คิดค้น ViT, DINOv2 หรือ ORB งานที่ทำคือเชื่อมระบบ เพิ่มการตรวจสอบ และวัดผลของแต่ละองค์ประกอบบนโจทย์การ์ด ขอบเขต contribution ต้องแยกจาก pretrained weights ที่ใช้

**ทำไมไม่เชื่อโมเดลตัวเดียว?** ภาพสนามมีเงื่อนไขที่ต่างจากรูป catalog จึงทดลองว่าการเพิ่มหลักฐานจากภาพอ้างอิงและ geometry ช่วยเพิ่ม correct coverage หรือลด wrong acceptance ได้หรือไม่ ไม่ตั้งสมมติฐานว่าทุกส่วนต้องช่วยเสมอ

**ทำไมไม่รายงานแค่ accuracy?** การตอบ unknown ทุกภาพอาจทำให้ไม่มี wrong accept แต่ใช้งานไม่ได้ จึงต้องรายงาน correct/total, wrong accepts, unknowns, background false accepts และ latency คู่กัน

**รีวิว 5 papers เท่ากับทดลอง 5 โมเดลหรือไม่?** ไม่ใช่ บททบทวนนี้ใช้ 5 งานอธิบายแนวคิดและข้อจำกัด ส่วนการทดลองหลักเป็น cumulative ablation 4 แบบตามเกณฑ์ baseline + 3 adjustments

**ยังต้องศึกษาอะไรต่อ?** ควรมีข้อมูลคนละกล้องและคนละการ์ดที่ไม่ใช้เลือก threshold, human-reviewed labels และการทดสอบ unknown card identities เพิ่มเติม เพื่อแยกผลจากการจำสภาพเดิมออกจากความสามารถทั่วไป

รายการอ้างอิงแบบ BibTeX อยู่ใน [references.bib](references.bib) และ metadata/จุดที่อ่านอยู่ใน [papers.json](papers.json) รีวิวนี้เป็นการสรุปและวิเคราะห์ต้นฉบับ ไม่ใช่การทดลองทำซ้ำผลของทั้งห้า papers
