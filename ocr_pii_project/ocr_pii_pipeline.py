import cv2
import numpy as np
import pytesseract
import re
import os
import json

def deskew(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    coords = np.column_stack(np.where(gray < 255))
    if coords.size == 0:
        return img
    angle = cv2.minAreaRect(coords)[-1]
    if angle < -45:
        angle = -(90 + angle)
    else:
        angle = -angle
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w//2, h//2), angle, 1.0)
    return cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)

def preprocess(img):
    img = deskew(img)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.bilateralFilter(gray, 9, 75, 75)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
    gray = clahe.apply(gray)
    _, th = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if np.mean(th) > 127:
        th = cv2.bitwise_not(th)
    return gray, th

RE_EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
RE_PHONE = re.compile(r"\b\d{10}\b")
RE_AADHAAR = re.compile(r"\b\d{4}\s?\d{4}\s?\d{4}\b")
RE_PAN = re.compile(r"\b[A-Z]{5}[0-9]{4}[A-Z]\b")
RE_DATE = re.compile(r"\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b")

def detect_pii(text):
    pii = []
    for pattern, label in [
        (RE_EMAIL, "EMAIL"),
        (RE_PHONE, "PHONE"),
        (RE_AADHAAR, "AADHAAR"),
        (RE_PAN, "PAN"),
        (RE_DATE, "DATE")
    ]:
        for m in pattern.findall(text):
            pii.append({"type": label, "match": m})
    return pii

def pipeline(image_path):
    img = cv2.imread(image_path)
    img = cv2.resize(img, None, fx=0.5, fy=0.5)
    gray, th = preprocess(img)
    text = pytesseract.image_to_string(th, config="--oem 3 --psm 6")
    text = "\n".join([line.strip() for line in text.splitlines() if line.strip()])
    pii_found = detect_pii(text)
    return {"text": text, "pii": pii_found}

folder_path = "samples"
results = []

for filename in os.listdir(folder_path):
    if filename.lower().endswith((".jpg", ".jpeg", ".png")):
        image_path = os.path.join(folder_path, filename)
        result = pipeline(image_path)
        result["file"] = filename
        results.append(result)

for r in results:
    print(f"\nFile: {r['file']}")
    print("Text:")
    print(r["text"])
    print("PII:")
    print(r["pii"])

with open("ocr_pii_results.json", "w") as f:
    json.dump(results, f, indent=4)

print("\nResults saved to ocr_pii_results.json")
