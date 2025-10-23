# recommendation_engine.py
import pandas as pd
from surprise import Reader, Dataset, SVD, dump
import os
from collections import Counter # [수정] Counter import 확인 (이미 있음)
from geopy.distance import geodesic
import math # [수정] math import 확인 (이미 있음)
import traceback
from typing import List, Dict

# DB 연동 및 환경 변수 라이브러리
from dotenv import load_dotenv
from sqlalchemy import create_engine

# --- 0. 설정값 ---
MODEL_SAVE_PATH = 'trained_svd_model.pkl'

# 최종 점수 계산 시 각 요소 점수의 스케일 조정 인자
SCALE_DISTANCE = 2.0
SCORE_CATEGORY_MATCH = 2.0
SCALE_VISIT = 0.5
DISTANCE_DECAY_KM = 0.1

# --- 전역 변수 ---
df_location = None
algo = None
all_items_global = None
data_loaded_successfully = False

# .env 파일에서 환경 변수 로드
load_dotenv()


def load_data_and_model():
    """
    서버 시작 시 장소 메타데이터(MySQL)와 SVD 모델을 로드합니다.
    """
    global df_location, algo, all_items_global, data_loaded_successfully
    print("--- 데이터 로드 및 모델 준비 시작 ---")

    try:
        # 1. 환경 변수에서 DB 접속 정보 가져오기
        db_host = os.getenv("DB_HOST")
        db_port = int(os.getenv("DB_PORT", 3306))
        db_user = os.getenv("DB_USERNAME")
        db_password = os.getenv("DB_PASSWORD")
        db_name = os.getenv("DB_NAME")
        
        if not all([db_host, db_user, db_password, db_name]):
            raise ValueError("데이터베이스 연결 정보가 .env 파일에 올바르게 설정되지 않았습니다.")

        # 2. 데이터베이스 연결 엔진 생성
        db_connection_str = f'mysql+pymysql://{db_user}:{db_password}@{db_host}:{db_port}/{db_name}'
        engine = create_engine(db_connection_str)
        
        # 3. SQL 쿼리로 데이터 불러오기
        query = "SELECT place_board_id, place_name, place_addr, categories, hashtags, x, y FROM place_board"
        df_location_raw = pd.read_sql(query, con=engine)
        print(f"MySQL '{db_name}' 데이터베이스에서 {len(df_location_raw)}개의 장소 데이터를 성공적으로 불러왔습니다.")

        # 4. 기존 코드와 호환되도록 컬럼 이름 변경
        df_location = df_location_raw.rename(columns={
            'place_board_id': 'place_id',
            'place_name': 'Name',
            'place_addr': 'Address',
            'categories': 'Category',
            'hashtags': 'Hashtags',
            'x': 'lon',
            'y': 'lat'
        })

        # 데이터 후처리
        df_location['Hashtags'] = df_location['Hashtags'].fillna('').astype(str)
        df_location['Category'] = df_location['Category'].fillna('').astype(str)

        # SVD 모델 로드
        if os.path.exists(MODEL_SAVE_PATH):
            print(f"'{MODEL_SAVE_PATH}'에서 학습된 모델을 로드합니다.")
            _, algo = dump.load(MODEL_SAVE_PATH)
        else:
            print(f"경고: 저장된 모델 파일('{MODEL_SAVE_PATH}')을 찾을 수 없습니다.")
            algo = None
        
        all_items_global = df_location['place_id'].unique().tolist()
        data_loaded_successfully = True
        print("데이터 로드 및 모델 준비 완료.")

    except Exception as e:
        data_loaded_successfully = False
        print(f"데이터 로드 중 심각한 오류 발생: {e}")
        traceback.print_exc()


def get_recommendations_logic_api(
    user_id: str,
    user_latitude: float,
    user_longitude: float,
    purpose: str,
    history: List[Dict],
    top_n: int = 10,
    debug: bool = False
):
    """
    API 요청에 대한 추천 로직을 수행합니다.
    """
    if not data_loaded_successfully or algo is None:
        return {"error": "추천 시스템이 준비되지 않았습니다."}
    
    # --- [수정 1] 방문 횟수를 세는 Counter 추가 (former_engine.py 로직 복원) ---
    user_visits = Counter(item['placeId'] for item in history)
    
    # --- [수정 2] 'not_visited_items' 대신 'all_items_global' 사용 (former_engine.py 로직 복원) ---
    # visited_items = {item['placeId'] for item in history} # <- 삭제
    # not_visited_items = [item_id for item_id in all_items_global if item_id not in visited_items] # <- 삭제
    
    # 모든 아이템에 대해 예측을 수행합니다.
    predictions = [algo.predict(user_id, item_id) for item_id in all_items_global]
    # --------------------------------------------------------------------

    recommendation_data = []
    for pred in predictions:
        item_id = pred.iid
        item_info_series = df_location[df_location['place_id'] == item_id]
        if item_info_series.empty:
            continue
        item_info = item_info_series.iloc[0]

        # 1. 거리 점수 계산
        item_coords = (item_info['lat'], item_info['lon'])
        user_coords = (user_latitude, user_longitude)
        distance = geodesic(user_coords, item_coords).kilometers
        distance_score = math.exp(-distance * DISTANCE_DECAY_KM) * SCALE_DISTANCE

        # 2. 카테고리/해시태그 점수 계산
        category_score = 0
        item_tags = set(item_info['Category'].split(',') + item_info['Hashtags'].split(','))
        if purpose in item_tags:
            category_score = SCORE_CATEGORY_MATCH

        # --- [수정 3] 'visit_score' 계산 로직 복원 (former_engine.py 로직) ---
        # 3. 방문 기록 점수 계산
        # visit_score = 0 # <- 삭제
        
        visit_count = user_visits.get(item_id, 0)
        # log1p(x)는 log(1+x)와 같으며, 방문 횟수가 0일 때 log(1)=0을 반환합니다.
        visit_score = SCALE_VISIT * math.log1p(visit_count)
        # ------------------------------------------------------------------

        # 4. 최종 점수 계산
        total_score = pred.est + distance_score + category_score + visit_score
        
        # --- [버그 수정] ---
        # rec_item 딕셔너리를 생성합니다.
        # 'totalScore'는 정렬을 위해 항상 포함시킵니다.
        rec_item = {
            'placeId': str(item_id),
            'placeName': item_info['Name'],
            'placeAddress': item_info['Address'],
            'placeInfo': f"카테고리: {item_info['Category']}",
            'totalScore': total_score 
        }
        
        # 디버그 모드일 경우에만 나머지 상세 점수를 추가합니다.
        if debug:
            rec_item.update({
                'initialScore': pred.est,
                'distanceScore': distance_score,
                'categoryScore': category_score,
                'visitScore': visit_score
            })
        # --------------------
        
        recommendation_data.append(rec_item)

    # 최종 점수('totalScore')가 높은 순으로 정렬
    final_recommendations = sorted(recommendation_data, key=lambda x: x['totalScore'], reverse=True)
    
    # 디버그 모드가 아닐 경우, 응답에서 점수 관련 필드들을 모두 삭제
    if not debug:
        score_keys = ['totalScore', 'initialScore', 'distanceScore', 'categoryScore', 'visitScore']
        for rec in final_recommendations:
            for key in score_keys:
                # key가 rec 딕셔너리에 존재할 경우에만 삭제
                if key in rec:
                    del rec[key]
        
    return final_recommendations[:top_n]


def retrain_model_logic_api(history: List[Dict]):
    """
    API로 받은 전체 history 데이터로 SVD 모델을 새로 학습하고 저장하는 로직.
    """
    global algo
    try:
        print("--- 모델 재학습 시작 ---")
        if not history:
            return False, "학습 데이터가 비어있습니다."

        df_new_history = pd.DataFrame(history)
        df_new_history = df_new_history.rename(columns={'userId': 'uid', 'placeId': 'iid', 'placeRating': 'rating'})
        
        reader = Reader(rating_scale=(0.5, 5.0))
        data = Dataset.load_from_df(df_new_history[['uid', 'iid', 'rating']], reader)
        trainset = data.build_full_trainset()
        
        new_algo = SVD(random_state=42)
        new_algo.fit(trainset)
        print("새로운 모델 학습 완료.")

        print(f"학습된 모델을 '{MODEL_SAVE_PATH}'에 저장 중...")
        dump.dump(MODEL_SAVE_PATH, algo=new_algo)
        
        algo = new_algo
        print("모델 재학습 및 교체 완료.")
        return True, "모델 재학습에 성공했습니다."

    except Exception as e:
        print(f"모델 재학습 중 오류 발생: {e}")
        traceback.print_exc()
        return False, f"모델 재학습 중 오류 발생: {e}"