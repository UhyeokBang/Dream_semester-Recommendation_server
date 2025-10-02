# main.py
from fastapi import FastAPI, HTTPException
from contextlib import asynccontextmanager
from routers import place # [수정] place 라우터만 import
import recommendation_engine

# FastAPI 애플리케이션의 생명주기(lifespan) 관리자
@asynccontextmanager
async def lifespan(app: FastAPI):
    # 애플리케이션 시작 시 실행될 코드
    print("FastAPI 애플리케이션 시작 - 데이터 및 모델 로딩을 시도합니다...")
    recommendation_engine.load_data_and_model()
    
    if not recommendation_engine.data_loaded_successfully:
        print("경고: 데이터 또는 모델 로드에 실패했습니다. API가 정상적으로 작동하지 않을 수 있습니다.")
    else:
        print("데이터 및 모델 로딩 완료. 추천 시스템이 준비되었습니다.")
    
    yield # 이 지점에서 애플리케이션이 실행됨

    print("FastAPI 애플리케이션 종료.")

app = FastAPI(lifespan=lifespan)

# [수정] place.router를 등록합니다.
app.include_router(place.router)

# 루트 경로 핸들러
@app.get("/")
async def read_root():
    return {"message": "안녕하세요! 개인화 장소 추천 시스템 API입니다."}

# 상태 확인(health check) 엔드포인트
@app.get("/health")
async def health_check():
    if recommendation_engine.data_loaded_successfully:
        return {"status": "healthy", "message": "추천 시스템이 정상적으로 로드되었으며 준비되었습니다."}
    else:
        raise HTTPException(status_code=503, detail="추천 시스템 초기화 실패.")