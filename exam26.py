from pathlib import Path                                # 파일/폴더 경로를 OS에 맞게 다루는 모듈, (BASE_DIR / "templates") → templates 하위 폴더 경로

import torch
from fastapi import FastAPI, Request                   # FastAPI: 웹 서버 생성, Request: 요청 정보 접근
from fastapi.templating import Jinja2Templates         # Jinja2 템플릿 렌더링 (HTML 파일 → 응답)
from fastapi.middleware.cors import CORSMiddleware     # CORS 허용 설정 (다른 도메인에서 API 접근 가능)
from pydantic import BaseModel                         # 데이터 검증/스키마 정의 (요청·응답 JSON 구조 지정)
from contextlib import asynccontextmanager             # lifespan (서버 시작/종료 이벤트 관리)

# Hugging Face 모델 및 토크나이저
from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    AutoModelForSequenceClassification
)

# -------------------------------
# 1) lifespan (서버 실행 주기 관리)
# - 서버 시작 시: 번역 모델 로드
# - 서버 종료 시: 모델 메모리 정리
# -------------------------------
translator = {}

@asynccontextmanager
async def lifespan(app: FastAPI):
    # 한국어 → 영어 번역 모델 로드
    translation_name = "Helsinki-NLP/opus-mt-ko-en"
    translator["translation_tokenizer"] = (
        AutoTokenizer.from_pretrained(translation_name)
    )
    translator["translation"] = (
        AutoModelForSeq2SeqLM.from_pretrained(translation_name)
    )

    # CPU/GPU 자동 선택
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    translator["device"] = device
    translator["translation"].to(device)

    # 추론 모드 설정
    translator["translation"].eval()

    print(f"모델 실행 장치: {device}")

    yield

    # 3) 서버 종료 시 모델 메모리 해제
    translator.clear()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

# -------------------------------
# 2) FastAPI 앱 객체 생성
# - Swagger UI: /documentation
# - ReDoc 비활성화
# - lifespan 이벤트 핸들러 적용
# -------------------------------
app = FastAPI(
    docs_url="/documentation",
    redoc_url=None,
    lifespan=lifespan
)

# -------------------------------
# 3) Jinja2 템플릿 경로 설정
# - templates/ 폴더 안 HTML을 렌더링 가능
# -------------------------------
BASE_DIR = Path(__file__).resolve().parent
templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))

# -------------------------------
# 4) CORS 설정
# - 다른 도메인/포트에서도 API 접근 허용
# - 개발 중 fetch 요청 시 유용
# -------------------------------
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],          # 모든 도메인 허용 (* → 실제 서비스에서는 제한 필요)
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# -------------------------------
# 5) 데이터 모델 정의 (Pydantic)
# - 요청: 한국어 문장 (TranslationRequest)
# - 응답: 번역된 문장 (TranslationResponse)
# -------------------------------
class TranslationRequest(BaseModel):
    text: str

class TranslationResponse(BaseModel):
    translation_text: str

# -------------------------------
# 6) 번역 API
# - POST /translate
# - 요청: {"text": "..."}
# - 응답: {"translation_text": "..."}
# -------------------------------
@app.post("/translate", response_model=TranslationResponse)
async def translate_text(request: TranslationRequest):
    print(request)
    device = translator["device"]

    # 1) 한국어 → 영어 번역
    translation_tokenizer = translator["translation_tokenizer"]
    translation_inputs = translation_tokenizer(
        request.text,
        return_tensors="pt",
        truncation=True
    )

    # 입력 데이터를 모델 실행 장치로 이동
    translation_inputs = {
        key: value.to(device)
        for key, value in translation_inputs.items()
    }
    with torch.inference_mode():
        translated_ids = translator["translation"].generate(
            **translation_inputs,
            max_new_tokens=128
        )

    # 토큰 ID를 영어 문장으로 변환
    eng_content = translation_tokenizer.decode(
        translated_ids[0],
        skip_special_tokens=True
    )
    print("번역 결과:", eng_content)

    return {"translation_text": eng_content}

# -------------------------------
# 7) HTML 뷰
# - GET /
# - templates/exam26_v.html 렌더링
# -------------------------------
@app.get("/")
async def home(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="exam26_v.html"
    )
