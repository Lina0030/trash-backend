import json
from pathlib import Path
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from ai_model import analyze_image

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

DATA_FILE = Path(__file__).parent / "data.json"

INITIAL_DATA = {
    "points": [
        {"id": 1, "latitude": 43.498543664809674, "longitude": 39.89343345281079, "status": "green"},
        {"id": 2, "latitude": 43.49695861812136, "longitude": 39.89352331755732, "status": "green"},
        {"id": 3, "latitude": 43.49858066292166, "longitude": 39.89241968704167, "status": "green"},
        {"id": 4, "latitude": 43.50009142313725, "longitude": 39.89084391801114, "status": "green"},
        {"id": 5, "latitude": 43.496638257087575, "longitude": 39.893837648147255, "status": "green"},
        {"id": 6, "latitude": 43.496716917179, "longitude": 39.8926747530687, "status": "green"}
    ]
}

def read_data():
    if not DATA_FILE.exists():
        write_data(INITIAL_DATA)
        return INITIAL_DATA.copy()
    try:
        text = DATA_FILE.read_text(encoding="utf-8-sig").strip()
        if not text:
            write_data(INITIAL_DATA)
            return INITIAL_DATA.copy()
        return json.loads(text)
    except Exception:
        write_data(INITIAL_DATA)
        return INITIAL_DATA.copy()

def write_data(data):
    DATA_FILE.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

@app.get("/health")
def health():
    return {"ok": True}

@app.get("/points")
def get_points():
    return read_data()["points"]

@app.post("/points/{point_id}/report")
async def report_point(
    point_id: int,
    photo: UploadFile = File(...)
):
    data = read_data()
    point = next((p for p in data["points"] if p["id"] == point_id), None)
    
    if not point:
        raise HTTPException(404, "Точка не найдена")
    
    try:
        image_bytes = await photo.read()
        ai_result = analyze_image(image_bytes)
    except Exception as e:
        print(f"Ошибка сервера: {e}")
        return {"message": "Ошибка обработки фото", "success": False}

    # Если на фото нет бака
    if ai_result["status"] == "invalid":
        return {
            "message": ai_result["message"],
            "success": False,
            "error": "invalid_object"
        }

    # Если бак переполнен
    if ai_result["status"] == "overflow":
        point["status"] = "red"
        write_data(data)
        return {
            "message": ai_result["message"],
            "point": point,
            "success": True,
        }
    
    # Если бак пустой
    if ai_result["status"] == "clean":
        point["status"] = "green"
        write_data(data)
        return {
            "message": ai_result["message"],
            "point": point,
            "success": True,
        }