# models.py
from pydantic import BaseModel, Field
from typing import List, Optional

# --- API 공통 모델 ---

class HistoryItem(BaseModel):
    """/recommend 및 /train API 요청에 포함될 개별 방문 기록"""
    placeId: int  # placeId는 정수형으로 정의
    userId: str
    placeRating: float = Field(..., ge=0.5, le=5.0)

class MessageResponse(BaseModel):
    """단순 성공/실패 메시지 응답 모델"""
    code: int
    message: str

# --- /place/recommend API 모델 ---

class RecommendRequest(BaseModel):
    """/place/recommend API의 요청 본문 모델"""
    userId: str
    latitude: float
    longitude: float
    purpose: str  # '데이트', '가족 식사' 등
    history: List[HistoryItem]

class PlaceResponse(BaseModel):
    """/place/recommend API의 응답 결과에 포함될 개별 장소 정보"""
    placeId: str
    placeName: str
    placeAddress: Optional[str] = None
    placeInfo: Optional[str] = None # placeInfo는 null일 수 있으므로 Optional
    
        # [추가] 점수 필드들 (테스트용)
    totalScore: Optional[float] = None      # 최종 총점
    initialScore: Optional[float] = None    # SVD 모델의 초기 예측 점수 (est)
    distanceScore: Optional[float] = None   # 거리 점수
    categoryScore: Optional[float] = None   # 카테고리/해시태그 점수
    visitScore: Optional[float] = None      # 재방문 점수

class RecommendResponse(BaseModel):
    """/place/recommend API의 최종 응답 모델"""
    code: int
    message: str
    result: List[PlaceResponse]


# --- /place/train API 모델 ---

class TrainRequest(BaseModel):
    """/place/train API의 요청 본문 모델"""
    history: List[HistoryItem]