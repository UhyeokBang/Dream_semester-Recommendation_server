# routers/place.py
from fastapi import APIRouter, HTTPException, Depends, Query # Query 추가
from typing import List
import traceback
import recommendation_engine as engine
from models import (
    RecommendRequest, RecommendResponse,
    TrainRequest, MessageResponse
)

router = APIRouter(
    prefix="/place",
    tags=["Place Recommendation & Training"]
)

# 의존성 함수: 추천 엔진이 준비되었는지 확인
async def check_engine_ready():
    if not engine.data_loaded_successfully:
        raise HTTPException(
            status_code=503, 
            detail="추천 시스템이 아직 준비되지 않았습니다. 잠시 후 다시 시도해주세요."
        )

@router.post("/recommend", response_model=RecommendResponse, response_model_exclude_unset=True)
async def recommend_places(
    request: RecommendRequest,
    # [수정] debug 쿼리 파라미터 추가 (기본값 False)
    debug: bool = Query(False, description="True로 설정하면 응답에 상세 점수를 포함합니다."),
    engine_ready: bool = Depends(check_engine_ready)
):
    """
    사용자 정보와 방문 기록을 받아 개인화된 장소를 추천합니다.
    """
    try:
        history_list = [item.dict() for item in request.history]

        recommendations = engine.get_recommendations_logic_api(
            user_id=request.userId,
            user_latitude=request.latitude,
            user_longitude=request.longitude,
            purpose=request.purpose,
            history=history_list,
            # [수정] debug 값을 추천 로직 함수로 전달
            debug=debug
        )
        
        return RecommendResponse(
            code=200,
            message="추천을 완료했습니다.",
            result=recommendations
        )
    except Exception as e:
        print(f"추천 생성 중 예외 발생: {e}")
        traceback.print_exc()
        raise HTTPException(
            status_code=500,
            detail=f"추천 생성 중 서버 오류 발생: {str(e)}"
        )


@router.post("/train", response_model=MessageResponse)
async def train_model(
    request: TrainRequest, 
    engine_ready: bool = Depends(check_engine_ready)
):
    """
    새로운 방문 기록 데이터 전체를 받아 추천 모델을 재학습합니다.
    """
    try:
        history_list = [item.dict() for item in request.history]
        success, message = engine.retrain_model_logic_api(history_list)
        
        if success:
            return MessageResponse(code=200, message=message)
        else:
            raise HTTPException(
                status_code=500,
                detail=message
            )
    except Exception as e:
        print(f"모델 학습 중 예외 발생: {e}")
        traceback.print_exc()
        raise HTTPException(
            status_code=500,
            detail=f"모델 학습 중 서버 오류 발생: {str(e)}"
        )