from fastapi import FastAPI

app = FastAPI(
    title="Генерация черновиков",
    description="API для генерации черновиков объявлений по микрокатегориям",
    version="1.0.0",
)


@app.get("/")
async def index():
    return {"message": "Hello world!"}
