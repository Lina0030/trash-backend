import torch
from transformers import CLIPProcessor, CLIPModel
from PIL import Image
import io

# Используем модель CLIP для Zero-Shot классификации
model_name = "openai/clip-vit-base-patch32"
model = CLIPModel.from_pretrained(model_name)
processor = CLIPProcessor.from_pretrained(model_name)

def analyze_image(image_bytes: bytes) -> dict:
    try:
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")

        # 3 варианта того, что может быть на фото
        texts = [
            "a clean empty garbage bin",              # 0: Пустой бак
            "an overflowing garbage bin with trash",  # 1: Переполненный бак
            "a person, a cat, a wall, or a tree"      # 2: Нет бака
        ]

        inputs = processor(text=texts, images=image, return_tensors="pt", padding=True)

        with torch.no_grad():
            outputs = model(**inputs)
            logits_per_image = outputs.logits_per_image
            probs = logits_per_image.softmax(dim=1)

        # Получаем вероятности (в процентах)
        probs = probs[0].tolist()
        score_empty = probs[0]
        score_overflow = probs[1]
        score_invalid = probs[2]

        print(f"ML Результат: Пустой: {score_empty:.2f}, Мусор: {score_overflow:.2f}, Не бак: {score_invalid:.2f}")

        # Если больше 50% уверенности, что на фото НЕТ бака
        if score_invalid > 0.5:
            return {
                "status": "invalid",
                "message": "На фото нет мусорного бака. Наведите камеру на бак."
            }

        # Если модель уверена, что бак переполнен
        if score_overflow > score_empty and score_overflow > 0.4:
            return {
                "status": "overflow",
                "message": "Мусорка ПЕРЕПОЛНЕНА. Статус изменен на КРАСНЫЙ."
            }
        
        # Если модель уверена, что бак пустой
        elif score_empty > score_overflow and score_empty > 0.4:
            return {
                "status": "clean",
                "message": "Мусорка ПУСТАЯ. Статус изменен на ЗЕЛЕНЫЙ."
            }
        
        # Если модель не уверена ни в чем
        else:
            return {
                "status": "invalid",
                "message": "Не удалось четко распознать. Сделайте фото бака ближе."
            }

    except Exception as e:
        print(f"Ошибка ML: {e}")
        return {"status": "invalid", "message": "Ошибка обработки фото"}