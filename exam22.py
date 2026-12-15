
from fastapi.responses import HTMLResponse
from fastapi import FastAPI, Form

# Hugging Face 모델 및 토크나이저
from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    AutoModelForSequenceClassification
)

from contextlib import asynccontextmanager
from fastapi.staticfiles import StaticFiles
from typing import Annotated

import torch


# -------------------------------
# 전역 딕셔너리: ML 모델 보관용
# -------------------------------
ml_model = {}

# -------------------------------
# lifespan 이벤트 핸들러
# 서버 시작 시 모델 로드
# 서버 종료 시 모델 리소스 정리
# -------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    # 1) 한국어 → 영어 번역 모델 로드
    translation_name = "Helsinki-NLP/opus-mt-ko-en"
    ml_model["translation_tokenizer"] = (
        AutoTokenizer.from_pretrained(translation_name)
    )
    ml_model["translation"] = (
        AutoModelForSeq2SeqLM.from_pretrained(translation_name)
    )

    # 2) 감성 분석 모델 로드
    classifier_name = (
        "distilbert/distilbert-base-uncased-finetuned-sst-2-english"
    )
    ml_model["classifier_tokenizer"] = (
        AutoTokenizer.from_pretrained(classifier_name)
    )
    ml_model["classifier"] = (
        AutoModelForSequenceClassification.from_pretrained(
            classifier_name
        )
    )

    # CPU/GPU 자동 선택
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    ml_model["device"] = device

    ml_model["translation"].to(device)
    ml_model["classifier"].to(device)

    # 추론 모드 설정
    ml_model["translation"].eval()
    ml_model["classifier"].eval()

    print(f"모델 실행 장치: {device}")

    yield

    # 3) 서버 종료 시 모델 메모리 해제
    ml_model.clear()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

# -------------------------------
# FastAPI 앱 객체 생성
# -------------------------------
app = FastAPI(lifespan=lifespan)

# -------------------------------
# 정적 파일 연결
# -------------------------------
app.mount(
    "/static",
    StaticFiles(directory="static"),
    name="static"
)

# -------------------------------
# POST /predict
# 한국어 → 영어 번역 → 감성 분석
# -------------------------------
@app.post("/predict", response_class=HTMLResponse)
def predict(content: Annotated[str, Form()]):
    print(content)
    device = ml_model["device"]

    # 1) 한국어 → 영어 번역
    translation_tokenizer = ml_model["translation_tokenizer"]
    translation_inputs = translation_tokenizer(
        content,
        return_tensors="pt",
        truncation=True
    )

    # 입력 데이터를 모델 실행 장치로 이동
    translation_inputs = {
        key: value.to(device)
        for key, value in translation_inputs.items()
    }
    with torch.inference_mode():
        translated_ids = ml_model["translation"].generate(
            **translation_inputs,
            max_new_tokens=128
        )

    # 토큰 ID를 영어 문장으로 변환
    eng_content = translation_tokenizer.decode(
        translated_ids[0],
        skip_special_tokens=True
    )

    print("번역 결과:", eng_content)

    # 2) 영어 문장 감성 분석
    classifier_tokenizer = ml_model["classifier_tokenizer"]
    classifier_inputs = classifier_tokenizer(
        eng_content,
        return_tensors="pt",
        truncation=True
    )

    classifier_inputs = {
        key: value.to(device)
        for key, value in classifier_inputs.items()
    }

    with torch.inference_mode():
        outputs = ml_model["classifier"](
            **classifier_inputs
        )

    # 가장 높은 점수의 클래스 선택
    probabilities = torch.softmax(
        outputs.logits,
        dim=-1
    )

    predicted_id = probabilities.argmax(dim=-1).item()
    score = probabilities[0][predicted_id].item()
    label = ml_model["classifier"].config.id2label[
        predicted_id
    ]

    # 3) 결과 HTML 반환
    sentiment = "긍정" if label == "POSITIVE" else "부정"

    return f"""
        <h3>번역 결과: {eng_content}</h3>
        <hr>
        <h3>{score * 100:.3f}% 확률로 {sentiment}입니다.</h3>
        <a href="/">돌아가기</a>
    """

# -------------------------------
# GET /
# 테스트용 HTML 페이지 제공
# -------------------------------
@app.get("/")
async def main():
    content = """
    <!DOCTYPE html>
    <html>
      <head>
        <meta charset="UTF-8">
        <title>HTML학습</title>
      </head>
      <body>
        <h1>Hugging Face AI Model 활용</h1>
        <img src="/static/images/hf1.png" width="100">
        <hr>
        <h3>긍정과 부정을 판별할 문장을 한국어로 입력하세요.</h3>
        <form action="/predict" method="post">
          <textarea name="content" rows="5" cols="50"></textarea>
          <br>
          <input type="submit" value="요청">
        </form>
      </body>
    </html>
    """

    return HTMLResponse(content=content)
