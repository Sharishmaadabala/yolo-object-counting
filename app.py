import os
import cv2
import torch
import clip
import numpy as np

from PIL import Image

from flask import (
    Flask,
    request,
    render_template,
    jsonify,
    send_from_directory,
    url_for
)

from werkzeug.utils import secure_filename
from ultralytics import YOLOWorld
# Initialize Flask App
app = Flask(__name__)

# Set Upload and Processed Image Directories
UPLOAD_FOLDER = 'static/uploads'
PROCESSED_FOLDER = 'static/processed'

VIDEO_FOLDER = 'static/videos'
PROCESSED_VIDEO_FOLDER = 'static/processed_videos'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(PROCESSED_FOLDER, exist_ok=True)
os.makedirs(VIDEO_FOLDER, exist_ok=True)
os.makedirs(PROCESSED_VIDEO_FOLDER, exist_ok=True)

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['PROCESSED_FOLDER'] = PROCESSED_FOLDER
app.config['VIDEO_FOLDER'] = VIDEO_FOLDER
app.config['PROCESSED_VIDEO_FOLDER'] = PROCESSED_VIDEO_FOLDER
# -----------------------------
# Device
# -----------------------------
device = "cuda" if torch.cuda.is_available() else "cpu"

# -----------------------------
# Load YOLO-World
# -----------------------------
model = YOLOWorld("yolov8s-world.pt")

# -----------------------------
# Classes
# -----------------------------
CLASS_NAMES = [

    # ---------------- People ----------------
    "person",

    # ---------------- Vehicles ----------------
    "car",
    "truck",
    "bus",
    "motorcycle",
    "bicycle",
    "train",
    "boat",
    "airplane",
    "helicopter",
    "taxi",
    "van",
    "ambulance",
    "fire truck",
    "tractor",

    # ---------------- Traffic ----------------
    "traffic light",
    "stop sign",
    "parking meter",
    "traffic cone",

    # ---------------- Animals ----------------
    "dog",
    "cat",
    "bird",
    "horse",
    "cow",
    "sheep",
    "goat",
    "elephant",
    "bear",
    "zebra",
    "giraffe",
    "lion",
    "tiger",
    "monkey",
    "deer",
    "camel",
    "rabbit",
    "mouse",

    # ---------------- Fruits ----------------
    "apple",
    "banana",
    "orange",
    "cherry",
    "grapes",
    "mango",
    "pineapple",
    "watermelon",
    "pear",
    "peach",
    "strawberry",
    "lemon",
    "coconut",
    "pomegranate",
    "papaya",
    "guava",
    "kiwi",

    # ---------------- Vegetables ----------------
    "tomato",
    "potato",
    "onion",
    "carrot",
    "broccoli",
    "cabbage",
    "cauliflower",
    "cucumber",
    "eggplant",
    "corn",
    "pumpkin",
    "chili",

    # ---------------- Kitchen ----------------
    "cup",
    "mug",
    "glass",
    "bottle",
    "plate",
    "bowl",
    "spoon",
    "fork",
    "knife",
    "whisk",
    "ladle",
    "spatula",
    "pan",
    "pot",
    "pressure cooker",
    "kettle",
    "microwave",
    "oven",
    "refrigerator",
    "toaster",
    "sink",

    # ---------------- Furniture ----------------
    "chair",
    "table",
    "desk",
    "bed",
    "sofa",
    "bench",
    "cabinet",
    "wardrobe",
    "bookshelf",
    "stool",

    # ---------------- Electronics ----------------
    "laptop",
    "computer",
    "monitor",
    "keyboard",
    "mouse",
    "cell phone",
    "tablet",
    "television",
    "printer",
    "camera",
    "speaker",
    "headphones",
    "router",
    "remote",

    # ---------------- School & Office ----------------
    "book",
    "notebook",
    "pen",
    "pencil",
    "eraser",
    "marker",
    "calculator",
    "bag",
    "backpack",
    "handbag",
    "briefcase",
    "scissors",
    "ruler",

    # ---------------- Household ----------------
    "clock",
    "fan",
    "lamp",
    "mirror",
    "curtain",
    "door",
    "window",
    "pillow",
    "blanket",
    "bucket",
    "basket",
    "broom",
    "mop",
    "dustbin",
    "vacuum cleaner",

    # ---------------- Sports ----------------
    "football",
    "basketball",
    "tennis racket",
    "baseball bat",
    "cricket bat",
    "volleyball",
    "badminton racket",
    "helmet",
    "skateboard",
    "bicycle helmet",

    # ---------------- Clothing ----------------
    "shirt",
    "t-shirt",
    "pant",
    "jeans",
    "shorts",
    "dress",
    "jacket",
    "shoe",
    "sandal",
    "boot",
    "cap",
    "hat",
    "tie",

    # ---------------- Misc ----------------
    "watch",
    "wallet",
    "sunglasses",
    "umbrella",
    "toy",
    "doll",
    "teddy bear",
    "flower",
    "plant",
    "tree",
    "cake",
    "pizza",
    "burger",
    "sandwich",
    "rice",
    "egg"
]

model.set_classes(CLASS_NAMES)

# -----------------------------
# Load CLIP
# -----------------------------
clip_model, preprocess = clip.load(
    "ViT-B/32",
    device=device
)

text_tokens = clip.tokenize(CLASS_NAMES).to(device)

with torch.no_grad():
    text_features = clip_model.encode_text(text_tokens)
    text_features /= text_features.norm(dim=-1, keepdim=True)
# Allowed Extensions
IMAGE_EXTENSIONS = {'png', 'jpg', 'jpeg'}
VIDEO_EXTENSIONS = {'mp4', 'avi', 'mov', 'mkv', 'webm'}
ALLOWED_EXTENSIONS = IMAGE_EXTENSIONS | VIDEO_EXTENSIONS


def allowed_file(filename):
    return (
        '.' in filename and
        filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS
    )


def is_image(filename):
    return (
        filename.rsplit('.', 1)[1].lower()
        in IMAGE_EXTENSIONS
    )


def is_video(filename):
    return (
        filename.rsplit('.', 1)[1].lower()
        in VIDEO_EXTENSIONS
    )


def verify_with_clip(crop):
    try:
        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(rgb)

        image_input = preprocess(pil_image).unsqueeze(0).to(device)

        with torch.no_grad():
            image_features = clip_model.encode_image(image_input)
            image_features /= image_features.norm(dim=-1, keepdim=True)

            similarity = (100 * image_features @ text_features.T).softmax(dim=-1)

            score, index = similarity[0].max(dim=0)

        # If CLIP is not confident, don't change the YOLO label
        if score.item() < 0.35:
            return "Unknown"

        return CLASS_NAMES[index.item()]

    except Exception as e:
        print(e)
        return "Unknown"

@app.route('/')
def index():
    return render_template('index.html')
def process_video(input_path, output_path):
    cap = cv2.VideoCapture(input_path)

    frame_count = 0

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    detected_objects = {}

    while True:
        ret, frame = cap.read()

        if not ret:
            break

        small_frame = cv2.resize(frame, (640, 360))

        frame_count += 1

        if frame_count % 5 != 0:
            out.write(frame)
            continue

        results = model(
    small_frame,
    conf=0.30,
    imgsz=416,
    verbose=False
)
        for result in results:
            for box in result.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])

                scale_x = frame.shape[1] / 640
                scale_y = frame.shape[0] / 360

                x1 = int(x1 * scale_x)
                y1 = int(y1 * scale_y)
                x2 = int(x2 * scale_x)
                y2 = int(y2 * scale_y)

                crop = frame[y1:y2, x1:x2]
                if crop.size == 0:
                    continue

                

                                # YOLO label
                class_id = int(box.cls[0])
                yolo_label = model.names[class_id]

                # YOLO confidence
                confidence = float(box.conf[0])

                # Run CLIP only for uncertain detections
                if confidence < 0.60:
                    clip_label = verify_with_clip(crop)
                else:
                    clip_label = "Unknown"

                # Final label
                if clip_label == "Unknown":
                    label = yolo_label
                else:
                    label = clip_label

                label_text = f"{label} {confidence:.2f}"

                confidence = float(box.conf[0])

                detected_objects[label] = detected_objects.get(label, 0) + 1

                cv2.rectangle(
                    frame,
                    (x1, y1),
                    (x2, y2),
                    (0,255,0),
                    2
                )

                cv2.putText(
                    frame,
                    f"{label} {confidence:.2f}",
                    (x1,y1-10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0,255,0),
                    2
                )

        out.write(frame)

    cap.release()
    out.release()

    return detected_objects
@app.route('/upload', methods=['POST'])
def upload_file():
    if 'files[]' not in request.files:
        return jsonify({"error": "No file part"})

    files = request.files.getlist('files[]')
    results = []

    for file in files:
        if not file or not allowed_file(file.filename):
            continue

        filename = secure_filename(file.filename)

        if is_image(filename):
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        else:
            filepath = os.path.join(app.config['VIDEO_FOLDER'], filename)

        file.save(filepath)

        if is_image(filename):
            image = cv2.imread(filepath)
            detections = model(image, conf=0.30, imgsz=416)

            detected_objects = {}
            bounding_boxes = []
            object_detected = False

            for detection in detections:
                for box in detection.boxes:
                    object_detected = True

                    x1, y1, x2, y2 = map(int, box.xyxy[0])

                    crop = image[y1:y2, x1:x2]
                    if crop.size == 0:
                        continue

                    class_id = int(box.cls[0])
                    yolo_label = model.names[class_id]

                    clip_label = verify_with_clip(crop)
                    if clip_label == "Unknown":
                        label = yolo_label
                    elif clip_label == yolo_label:
                        label = yolo_label
                    else:
                        label = yolo_label

                    confidence = float(box.conf[0])
                    label_text = f"{label} {confidence:.2f}"

                    detected_objects[label] = detected_objects.get(label, 0) + 1
                    bounding_boxes.append({
                        "x": x1,
                        "y": y1,
                        "width": x2 - x1,
                        "height": y2 - y1
                    })

                    cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(
                        image,
                        label_text,
                        (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 255, 0),
                        2
                    )

            if not object_detected:
                detected_objects["message"] = "No object detected in the image."
                print("No object detected in the image.")

            processed_path = os.path.join(PROCESSED_FOLDER, filename)
            cv2.imwrite(processed_path, image)

            results.append({
                "filename": filename,
                "detected_objects": detected_objects,
                "bounding_boxes": bounding_boxes,
                "processed_image": url_for('get_processed_image', filename=filename)
            })
        elif is_video(filename):
            output_video = os.path.join(app.config['PROCESSED_VIDEO_FOLDER'], filename)
            detected_objects = process_video(filepath, output_video)

            results.append({
                "filename": filename,
                "detected_objects": detected_objects,
                "processed_video": url_for('get_processed_video', filename=filename)
            })

    return jsonify(results)

@app.route('/processed/<filename>')
def get_processed_image(filename):
    return send_from_directory(PROCESSED_FOLDER, filename)

@app.route('/processed_video/<filename>')
def get_processed_video(filename):
    return send_from_directory(PROCESSED_VIDEO_FOLDER, filename)
if __name__ == '__main__':
    app.run(debug=True)
