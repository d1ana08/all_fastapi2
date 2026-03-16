from fastapi import FastAPI
import uvicorn
from mysite.api import MNIST, FashionMnist, CIFAR, Flower

all_project_app = FastAPI()

all_project_app.include_router(MNIST.mnist_image)
all_project_app.include_router(FashionMnist.fashion_image)
all_project_app.include_router(CIFAR.cifar_image_app)
all_project_app.include_router(Flower.flowers_app)


if __name__ == '__main__':
    uvicorn.run(all_project_app, host='127.0.0.1', port=8007)