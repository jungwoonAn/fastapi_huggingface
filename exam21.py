from typing import Dict, Annotated
from fastapi import FastAPI, Form
from transformers import pipeline             # 허깅페이스 Transformers의 사전 학습 모델 파이프라인
from contextlib import asynccontextmanager    # lifespan 이벤트 핸들러 관리
from fastapi.responses import HTMLResponse    # HTML 문자열을 브라우저 응답으로 반환

# -------------------------------
# 전역 변수 선언 (허깅페이스 파이프라인)
# -------------------------------
classifier = None

# -------------------------------
# lifespan 이벤트 핸들러
# - 서버 시작 시 실행되는 초기화 코드
# - sentiment-analysis 파이프라인 로드
# -------------------------------
@asynccontextmanager
async def startup(app: FastAPI):
  global classifier
  classifier = pipeline("sentiment-analysis")  # 허깅페이스 사전학습된 감성 분석 모델 로드
  print(classifier)                            # 서버 시작 시 콘솔에 출력 (디버깅용)
  yield                                        # 여기 이후 서버 요청 처리 단계로 넘어감
  #   yield  (이일드: 양보, 산출) Python에서: return 대신 쓰여서 중간중간 값을 내보내고, 함수를 이어서 실행 가능하게 하는 키워드

# -------------------------------
# FastAPI 앱 생성 + lifespan 적용
# -------------------------------
app = FastAPI(lifespan=startup)

# -------------------------------
# POST /predict
# - 입력 텍스트(Form 데이터)를 받아서 감성 분석 수행
# - Hugging Face pipeline 실행 후 결과 반환
# response_model=Dict → JSON 딕셔너리 응답
# -------------------------------
@app.post("/predict", response_model = Dict)
def predict(content: Annotated[str, Form()]):      # HTML form의 "content" 필드값 받기
  result = classifier(content)                     # 감성 분석 수행 (예: 긍정/부정)
  return result[0]                                 # 첫 번째 결과(JSON) 반환

# -------------------------------
# GET /
# - 테스트용 HTML 페이지 제공
# - 텍스트 입력 후 /predict 로 POST 요청
# -------------------------------
@app.get("/")
async def main():
  content = """
  <!DOCTYPE html> 
  <html>
    <head>
    <meta charset="UTF-8">
    <title>FastAPI+HuggingFace</title>
  </head>
  <body>
    <h1>허깅페이스 모델을 활용한 sentiment-analysis 테스트</h1><hr>
    <form action="/predict" method="post">
    <input name="content" type="text" size="50" placeholder="분석을 원하는 글을 입력하세요"><br>
    <input type="submit" value="요청">
    </form>
  </body>
    """

  return HTMLResponse(content=content)

# 서버 시작 시 pipeline("sentiment-analysis") 로 허깅페이스 감성 분석 모델을 메모리에 로드
# / → 입력폼 있는 HTML 반환
# /predict → 입력된 문장을 감성 분석해서 JSON 반환 (예: { "label": "POSITIVE", "score": 0.98 })