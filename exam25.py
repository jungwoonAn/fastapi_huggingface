from fastapi import FastAPI, UploadFile, File
from fastapi.responses import HTMLResponse
from starlette.requests import Request
from starlette.staticfiles import StaticFiles
from starlette.templating import Jinja2Templates

# Hugging Face 모델 및 토크나이저
from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM
)

from contextlib import asynccontextmanager
from typing import Annotated

import torch

# -------------------------------
# 전역 딕셔너리: ML 모델 보관용
# -------------------------------
ml_model = {}

# -------------------------------
# lifespan 이벤트 핸들러
# 서버 시작 시 요약 모델 로드
# 서버 종료 시 모델 리소스 정리
# -------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    # 1) 텍스트 요약 모델 로드
    model_name = "sshleifer/distilbart-cnn-12-6"
    # 토크나이저 로드
    ml_model["tokenizer"] = AutoTokenizer.from_pretrained(
        model_name
    )
    # 사전학습 요약 모델 로드
    ml_model["summarizer"] = AutoModelForSeq2SeqLM.from_pretrained(
        model_name
    )
    # CPU/GPU 자동 선택
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    ml_model["device"] = device
    ml_model["summarizer"].to(device)

    # 추론 모드 설정
    ml_model["summarizer"].eval()
    print(f"모델 실행 장치: {device}")

    yield

    # 2) 서버 종료 시 모델 메모리 해제
    ml_model.clear()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

# -------------------------------
# FastAPI 앱 객체 생성
# -------------------------------
app = FastAPI(lifespan=lifespan)

# -------------------------------
# Jinja2 템플릿 디렉토리 설정
# templates/ 폴더 안의 HTML을 사용
# -------------------------------
templates = Jinja2Templates(directory="templates")

# -------------------------------
# /static → static 폴더 연결
# 예: /static/style.css → static/style.css
# -------------------------------

app.mount("/static", StaticFiles(directory="static"), name="static")

# -------------------------------
# GET /
# - templates/exam25_v1.html 렌더링
# - 업로드 폼 화면 제공
# -------------------------------
@app.get("/", response_class=HTMLResponse)
def read_root(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="exam25_v1.html"
    )
# -------------------------------
# POST /summarize
# - 업로드된 텍스트 파일 읽기
# - 토크나이저로 텍스트 변환
# - 요약 모델로 요약 결과 생성
# - 결과 문자열 반환
# -------------------------------
@app.post("/summarize", response_class=HTMLResponse)
async def summary(request: Request, file: Annotated[UploadFile, File()]):
    # 1) 업로드된 파일 읽기
    content = await file.read()
    # 바이트 데이터를 문자열로 변환
    content = content.decode("utf-8")
    # 줄바꿈 및 공백 정리
    content = content.replace("\r\n", " ")
    content = content.replace("\n", " ")
    print("원본 텍스트:", content)

    # 2) 토크나이저로 텍스트 변환
    tokenizer = ml_model["tokenizer"]
    inputs = tokenizer(
        content,
        return_tensors="pt",
        max_length=1024,
        truncation=True
    )

    # 입력 데이터를 모델 실행 장치로 이동
    device = ml_model["device"]
    inputs = {
        key: value.to(device)
        for key, value in inputs.items()
    }

    # 3) 요약 모델 실행
    with torch.inference_mode():
        summary_ids = ml_model["summarizer"].generate(
            **inputs,
            max_new_tokens=150,
            min_new_tokens=30,
            num_beams=4,
            do_sample=False
        )

    # 4) 토큰 ID를 문자열로 변환
    result = tokenizer.decode(
        summary_ids[0],
        skip_special_tokens=True
    )
    print("요약 결과:", result)

    # 5) 요약 결과를 템플릿에 전달
    return templates.TemplateResponse(
        request=request,
        name="exam25_v2.html",
        context={"summary": result}
    )
