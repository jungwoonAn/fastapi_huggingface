from fastapi import FastAPI, UploadFile, File
from fastapi.responses import HTMLResponse, PlainTextResponse

# Hugging Face BLIP 모델
from transformers import (
    BlipProcessor,
    BlipForConditionalGeneration
)

from contextlib import asynccontextmanager
from typing import Annotated

from PIL import Image
from io import BytesIO

import torch

# -------------------------------
# 전역 딕셔너리: ML 모델 저장용
# -------------------------------
ml_model = {}

# -------------------------------
# lifespan 이벤트 핸들러
# 서버 시작 시 이미지 캡셔닝 모델 로드
# 서버 종료 시 메모리 정리
# -------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    # 1) 이미지 캡셔닝 모델 로드
    model_name = "Salesforce/blip-image-captioning-large"
    # 이미지 전처리기 로드
    ml_model["processor"] = BlipProcessor.from_pretrained(
        model_name
    )
    # 사전학습 모델 로드
    ml_model["imagetotext"] = (
        BlipForConditionalGeneration.from_pretrained(
            model_name
        )
    )
    # CPU/GPU 자동 선택
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    ml_model["device"] = device
    ml_model["imagetotext"].to(device)

    # 추론 모드 설정
    ml_model["imagetotext"].eval()
    print(f"모델 실행 장치: {device}")

    yield

    # 2) 서버 종료 시 모델 메모리 정리
    ml_model.clear()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

# -------------------------------
# FastAPI 앱 객체 생성
# -------------------------------
app = FastAPI(lifespan=lifespan)

# -------------------------------
# POST /imagetotext
# - 업로드된 이미지 파일 읽기
# - PIL 이미지 객체로 변환
# - BLIP 모델로 이미지 설명 생성
# - 생성된 설명문 반환
# -------------------------------
@app.post(
    "/imagetotext",
    response_class=PlainTextResponse
)
async def imagetotext(
    file: Annotated[UploadFile, File()]
):
    # 1) 업로드된 이미지 파일 읽기
    content = await file.read()
    # 2) 메모리에서 이미지 객체로 변환
    img_content = Image.open(
        BytesIO(content)
    ).convert("RGB")
    # 3) 이미지 전처리
    processor = ml_model["processor"]
    inputs = processor(
        images=img_content,
        return_tensors="pt"
    )

    # 입력 데이터를 모델 실행 장치로 이동
    device = ml_model["device"]
    inputs = {
        key: value.to(device)
        for key, value in inputs.items()
    }

    # 4) 이미지 설명문 생성
    with torch.inference_mode():
        output = ml_model["imagetotext"].generate(
            **inputs,
            max_new_tokens=100
        )

    # 5) 생성된 토큰 ID를 문자열로 변환
    result = processor.decode(
        output[0],
        skip_special_tokens=True
    )
    print("이미지 설명:", result)

    return f"이미지에 대한 설명글 : {result}"

# -------------------------------
# GET /
# HTML 이미지 업로드 폼 제공
# -------------------------------
@app.get("/")
async def main():
    content = """
    <!DOCTYPE html>
    <html>
      <head>
        <meta charset="UTF-8">
        <title>Image Captioning</title>
      </head>
      <body>
        <h2>이미지에 대한 설명글을 작성하려는
            이미지 파일을 업로드하세요.</h2>
        <hr>
        <form action="/imagetotext"
              enctype="multipart/form-data"
              method="post">
          <input name="file"
                 type="file"
                 accept="image/*">
          <input type="submit" value="이미지 분석">
        </form>
      </body>
    </html>
    """

    return HTMLResponse(content=content)
