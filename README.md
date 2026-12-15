# FastAPI + Hugging Face

Hugging Face 의 사전 학습 모델을 FastAPI 서버에 연결하는 학습 교안과 예제 코드다. FastAPI Basic 다음 과정이다.

- 교안 PDF: [docs/fastAPI_hf_학습교안.pdf](docs/fastAPI_hf_학습교안.pdf)

## 폴더 구성

```
fastAPI_hf
├─ README.md
├─ docs
│  ├─ img/                   연습용 이미지
│  ├─ *.txt                  연습용 뉴스 글 
│  └─ fastAPI_hf_학습교안.pdf
├─ exam21.py ~ exam26.py     예제 코드
├─ templates/
├─ static/                 
└─ requirements.txt

```

## 준비

- Python 3.10 이상(3.12 이상 권장)
- FastAPI Basic 에서 `D:\fastapi` 에 만든 가상환경(`.venv`)
- 인터넷 연결, 여유 디스크 공간 10GB 이상 권장

GPU 는 없어도 된다.

## 설치

`hf_edu` 폴더를 `D:\fastapi\hf_edu` 에 복사한 뒤 실행한다. 아래는 명령 프롬프트(cmd) 기준이다.

```
cd /d D:\fastapi
.venv\Scripts\activate
cd hf_edu
pip install -r requirements.txt
```

PowerShell 에서는 첫 줄을 `cd D:\fastapi` 로 바꾼다. 가상환경이 없으면 `D:\fastapi` 에서 `python -m venv .venv` 로 먼저 만든다. macOS, Linux 에서는 `source .venv/bin/activate` 로 활성화한다.

## 실행

`hf_edu` 폴더에서 예제 하나를 실행한다.

```
uvicorn exam21:app --reload
```

터미널에 `Application startup complete.` 가 나오면 http://127.0.0.1:8000 에 접속한다. 서버는 `Ctrl + C` 로 끈다.

처음 실행할 때는 모델을 내려받으므로 시간이 걸린다. `--reload` 는 코드를 저장할 때마다 모델을 다시 올리므로, 코드를 고치지 않을 때는 빼고 실행한다.

## 예제 목록

| 파일 | 내용 | 모델 | 가중치 크기 |
|---|---|---|---|
| exam21.py | 영어 감성 분석 | distilbert-base-uncased-finetuned-sst-2-english | 268MB |
| exam22.py | 한국어 감성 분석(번역 후 분석) | opus-mt-ko-en, 위 감성 분석 모델 | 312MB + 268MB |
| exam23.py | 영어 뉴스 요약 | distilbart-cnn-12-6 | 1.22GB |
| exam24.py | 이미지 설명 생성 | blip-image-captioning-large | 1.88GB |
| exam25.py | 뉴스 요약 + 템플릿 | distilbart-cnn-12-6 | 1.22GB |
| exam26.py | 한영 번역 API + 화면 | opus-mt-ko-en | 312MB |

같은 모델을 쓰는 예제는 한 번 받은 것을 다시 쓴다. exam26 의 API 문서 주소는 http://127.0.0.1:8000/documentation 이다.

## 참고

- 예제의 동작은 `transformers` 5.27.1 에서 같은 구조의 초소형 모델로 확인했다(Linux).

