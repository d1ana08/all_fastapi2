from fastapi import FastAPI, UploadFile, File, HTTPException, APIRouter
import io
import uvicorn
import torch
from torchvision import transforms
import torch.nn as nn
from PIL import Image
from pathlib import Path

flowers_app  = APIRouter(prefix='/flower_predict', tags=['Flowers'])


BASE_DIR = Path(__file__).resolve().parent.parent
model_path = BASE_DIR / "models" / "model4.pth"


class_name = ['daisy', 'dandelion', 'rose', 'sunflower', 'tulip']

class CheckFlowers(nn.Module):
  def __init__(self):
    super().__init__()

    self.first = nn.Sequential(
        nn.Conv2d(3, 64, kernel_size=3),
        nn.ReLU(),
        nn.Conv2d(64, 64, kernel_size=3),
        nn.ReLU(),
        nn.MaxPool2d(2),

        nn.Conv2d(64, 128, kernel_size=3),
        nn.ReLU(),
        nn.Conv2d(128, 128, kernel_size=3),
        nn.ReLU(),
        nn.MaxPool2d(2),

        nn.Conv2d(128, 256, kernel_size=3),
        nn.ReLU(),
        nn.Conv2d(256, 256, kernel_size=3),
        nn.ReLU(),
        nn.Conv2d(256, 256, kernel_size=3),
        nn.ReLU(),
        nn.MaxPool2d(2),

        nn.Conv2d(256, 512, kernel_size=3),
        nn.ReLU(),
        nn.Conv2d(512, 512, kernel_size=3),
        nn.ReLU(),
        nn.Conv2d(512, 512, kernel_size=3),
        nn.ReLU(),
        nn.MaxPool2d(2),

        nn.Conv2d(512, 512, kernel_size=3),
        nn.ReLU(),
        nn.Conv2d(512, 512, kernel_size=3),
        nn.ReLU(),
        nn.Conv2d(512, 512, kernel_size=3),
        nn.ReLU(),
        nn.MaxPool2d(2),


    )

    self.second = nn.Sequential(
        nn.Flatten(),
        nn.Linear(512 * 2 * 2, 512),
        nn.ReLU(),
        nn.Dropout(0.5),
        nn.Linear(512, 5)
    )



  def forward(self, flower):
    flower = self.first(flower)
    flower = self.second(flower)
    return flower


transform_data = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor(),
])


device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = CheckFlowers()
model.load_state_dict(torch.load(model_path, map_location=device))
model.to(device)
model.eval()

@flowers_app.post('/Flower')
async def check_flower(file: UploadFile = File(...)):
    try:
        image_data = await file.read()

        if not image_data:
            raise HTTPException(status_code=400, detail='Файл не добавлен')

        img = Image.open(io.BytesIO(image_data)).convert('RGB')
        img_tensor = transform_data(img).unsqueeze(0).to(device)

        with torch.no_grad():
            y_pred = model(img_tensor)
            pred = y_pred.argmax(dim=1).item()

        return {'Answer': class_name[pred]}

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
