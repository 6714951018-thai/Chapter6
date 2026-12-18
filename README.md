ชื่อ-นามสกุล : [นางสาวธัญรัตน์ พูนทอง] รหัสนักศึกษา : [6714951018]

ชื่อโมเดล AI ที่ใช้ : [Grounding DINO (IDEA-Research/grounding-dino-tiny)]
ที่มา: https://huggingface.co/IDEA-Research/grounding-dino-tiny

## รายละเอียดการทำงานของแอปพลิเคชัน : 
ต่อยอดจากแบบฝึกหัดที่ 3 (YOLOS-fashionpedia ซึ่งตรวจจับได้เพียง 46 หมวดแฟชั่นตายตัว) โดยเปลี่ยนมาใช้ Grounding DINO ที่ผู้ใช้ พิมพ์สิ่งที่อยากหาได้อิสระ ไม่ต้องเทรนโมเดลใหม่

## ขั้นตอนการทำงาน :

1.ผู้ใช้อัปโหลดภาพผ่านหน้าเว็บ
2.พิมพ์ prompt ภาษาอังกฤษ เช่น green beanie. gray cap. basketball.
3.เซิร์ฟเวอร์ Flask จัดรูปแบบ prompt (ตัวพิมพ์เล็ก คั่นด้วยจุด) แล้วส่งให้โมเดล
4.โมเดลคืนกรอบ ชื่อ และค่าความมั่นใจของแต่ละวัตถุ
5.แอปวาดกรอบสีลงบนภาพ แสดงตารางผลลัพธ์ และให้ดาวน์โหลดภาพได้

## วิธีติดตั้งและการรันโปรแกรม (Setup Instructions)

```bash
git clone https://github.com/6714951018-thai/Chapter6.git
cd Chapter6
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python app.py
```

จากนั้นเปิดเบราว์เซอร์ที่ http://127.0.0.1:5000

> ครั้งแรกโมเดลจะถูกดาวน์โหลดจาก Hugging Face อัตโนมัติ (ราว 700 MB) ต้องต่ออินเทอร์เน็ต

## รูปภาพผลการทำงาน (Screenshots / Demo) :
<img width="1917" height="957" alt="Screenshot 2026-12-18 124743" src="https://github.com/user-attachments/assets/f70f0e04-e3c3-42d1-b8fd-96bbd25c7085" />
<img width="423" height="316" alt="Screenshot 2026-12-18 124751" src="https://github.com/user-attachments/assets/3c416fc7-308e-404f-b64d-3ab7f8f35f13" />
<img width="1200" height="675" alt="result" src="https://github.com/user-attachments/assets/12e0a1ce-b9f7-4b62-a6e2-095bb7e990e4" />

