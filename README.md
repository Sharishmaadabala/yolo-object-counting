# 🚀 AI Object Detection & Counting

An AI-powered Object Detection and Counting web application built using **Flask**, **YOLO-World**, and **OpenAI CLIP**.

The application detects multiple objects in uploaded images, draws bounding boxes, labels detected objects, and counts the number of occurrences of each object.

---

## 📸 Features

- Upload single or multiple images
- Detect multiple objects
- Count detected objects
- Draw bounding boxes
- Display confidence scores
- CLIP-based label verification
- Download processed image
- Responsive UI
- Fast inference using YOLO-World

---

## 🛠 Technologies Used

- Python
- Flask
- YOLO-World
- OpenAI CLIP
- OpenCV
- PyTorch
- HTML
- CSS
- JavaScript
- jQuery

---

## 📂 Project Structure

```
YOLO-OBJECT-COUNTING
│
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── static
│   ├── style.css
│   ├── uploads
│   └── processed
│
├── templates
│   └── index.html
│
└── yolov8x-world.pt
```

---

## ⚙ Installation

Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/YOLO-OBJECT-COUNTING.git
```

Move into the project folder

```bash
cd YOLO-OBJECT-COUNTING
```

Create a virtual environment

```bash
python -m venv venv
```

Activate the virtual environment

### Windows

```bash
venv\Scripts\activate
```

Install dependencies

```bash
pip install -r requirements.txt
```

Run the application

```bash
python app.py
```

Open your browser

```
http://127.0.0.1:5000
```

---

## 🧠 Detection Pipeline

```
Image Upload
      │
      ▼
YOLO-World Detection
      │
      ▼
Bounding Boxes
      │
      ▼
CLIP Verification
      │
      ▼
Object Counting
      │
      ▼
Processed Image
```

---

## 📷 Screenshots

### Home Page

(Add screenshot here)

### Detection Result

(Add screenshot here)

---

## 🚀 Future Improvements

- Live webcam detection
- Video object detection
- Detection history
- PDF report generation
- CSV export
- Dark mode
- User authentication
- Object tracking
- Real-time analytics

---

## 👩‍💻 Author

**Sharishma Adabala**

GitHub: https://github.com/YOUR_USERNAME

LinkedIn: https://linkedin.com/in/YOUR_LINKEDIN

---

## ⭐ If you like this project

Give it a ⭐ on GitHub.