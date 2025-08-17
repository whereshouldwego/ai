import os
import numpy as np
import asyncpg
from typing import List, Optional, Dict
from pydantic import BaseModel, ValidationError
from sentence_transformers import SentenceTransformer
from fastapi import FastAPI, HTTPException
import asyncio
import httpx
import re
import json
from datetime import datetime
import urllib.parse

# 환경변수 로드
from dotenv import load_dotenv
load_dotenv()

# ---
# 1. FastAPI 앱, 모델, DB 설정
# ---

app = FastAPI(title="벡터 검색 추천 API", version="1.0.0")

# 오픈소스 임베딩 모델 로드 (한국어 지원)
model = SentenceTransformer('jhgan/ko-sroberta-multitask')

# DB 연결 설정을 환경변수에서 가져옵니다.
DB_HOST = os.getenv("DB_HOST")
DB_NAME = os.getenv("DB_NAME")
DB_USER = os.getenv("DB_USER")
DB_PASSWORD = os.getenv("DB_PASSWORD")
DB_PORT = os.getenv("DB_PORT", 5432) # 기본값 5432
KAKAO_API_KEY = os.getenv("KAKAO_API_KEY") # 카카오 API 키 환경 변수 추가

# DB 연결 URL 생성
DATABASE_URL = f"postgresql://{DB_USER}:{DB_PASSWORD}@{DB_HOST}:{DB_PORT}/{DB_NAME}"

TOP_K = 10

# DB 연결 풀 관리
db_pool = None

# asyncpg가 pgvector 타입을 이해하도록 해주는 함수를 정의합니다.
async def init_connection(conn):
    """DB 연결 시 pgvector 타입 코덱을 등록합니다."""
    await conn.set_type_codec(
        'vector',
        encoder=lambda l: f"[{','.join(map(str, l))}]",
        decoder=lambda s: list(map(float, s[1:-1].split(','))),
        format='text'
    )
    # PostGIS 지리 정보 타입 코덱 등록 (거리 계산용)
    await conn.set_type_codec(
        'geography',
        encoder=lambda l: f"POINT({l[1]} {l[0]})",
        decoder=lambda s: s,
        format='text'
    )

@app.on_event("startup")
async def startup_db_pool():
    """애플리케이션 시작 시 DB 연결 풀을 생성합니다."""
    global db_pool
    if not KAKAO_API_KEY:
        print("경고: KAKAO_API_KEY 환경 변수가 설정되지 않았습니다. 위치 기반 검색이 제한됩니다.")
    try:
        db_pool = await asyncpg.create_pool(
            DATABASE_URL,
            min_size=1,  # 최소 연결 수
            max_size=10, # 최대 연결 수
            init=init_connection
        )
        print("DB 연결 풀이 성공적으로 생성되었습니다.")
    except Exception as e:
        print(f"DB 연결 실패: {e}")
        raise HTTPException(status_code=500, detail=f"DB 연결 실패: {e}")

@app.on_event("shutdown")
async def shutdown_db_pool():
    """애플리케이션 종료 시 DB 연결 풀을 닫습니다."""
    if db_pool:
        await db_pool.close()
        print("DB 연결 풀이 정상적으로 종료되었습니다.")

# ---
# 2. API 요청/응답 모델
# ---

# 추천 요청을 위한 Pydantic 모델
class RecommendRequest(BaseModel):
    query: str

# 추천 아이템의 상세 정보를 위한 Pydantic 모델
class RecommendationItem(BaseModel):
    id: int
    name: str
    category: str
    address: Optional[str]
    road_address: Optional[str]
    menu: Optional[List[str]]
    mood: Optional[List[str]]
    feature: Optional[List[str]]
    purpose: Optional[List[str]]
    x: float
    y: float 
    similarity_score: float
    final_score: Optional[float]
    match_count: Optional[int]
    distance_km: Optional[float] # 거리 정보 추가

# 최종 응답 모델에서 response_message를 content로 변경합니다.
class RecommendResponse(BaseModel):
    places: List[RecommendationItem]
    content: str

# ---
# 3. 헬퍼 함수
# ---

# 카카오 로컬 API를 사용합니다.
async def get_coords_from_kakao_api(location_name: str) -> Optional[Dict]:
    """
    카카오 로컬 API를 호출하여 장소명의 위도, 경도 좌표를 가져옵니다.
    """
    if not KAKAO_API_KEY:
        print("카카오 API 키가 없어 위치 검색을 건너뜁니다.")
        return None

    api_url = "https://dapi.kakao.com/v2/local/search/keyword.json"
    headers = {"Authorization": f"KakaoAK {KAKAO_API_KEY}"}
    params = {"query": location_name}

    try:
        async with httpx.AsyncClient() as client:
            response = await client.get(api_url, params=params, headers=headers)
            response.raise_for_status() # 2xx 응답이 아니면 예외 발생
            data = response.json()
            
            if data and data['documents']:
                location = data['documents'][0]
                print(f"카카오 API: '{location_name}'에 대한 좌표를 찾았습니다.")
                # 카카오 API는 lon(경도), lat(위도) 순서로 반환합니다.
                return {"lat": float(location["y"]), "lon": float(location["x"])}
            else:
                print(f"카카오 API: '{location_name}'에 대한 좌표를 찾을 수 없습니다.")
                return None
    except httpx.HTTPStatusError as e:
        print(f"카카오 API HTTP 오류: {e.response.status_code}")
        return None
    except httpx.RequestError as e:
        print(f"카카오 API 요청 오류: {e}")
        return None
    except Exception as e:
        print(f"카카오 API 처리 중 예외 발생: {e}")
        return None

def get_user_message_embedding(message: str) -> List[float]:
    """사용자 메시지를 임베딩 벡터로 변환 (동기 함수)"""
    try:
        embedding = model.encode(message, convert_to_tensor=False)
        return embedding.tolist()
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"임베딩 생성 실패: {str(e)}")

async def search_similar_items(
    conn,
    user_embedding: List[float],
    top_k: int,
    latitude: Optional[float] = None,
    longitude: Optional[float] = None
) -> Dict[str, List[Dict]]:
    """
    pgvector와 PostGIS를 사용해서 유사도 및 위치 기반 검색을 수행합니다.
    """
    results = {}
    embedding_columns = [
        'embedding_menu',
        'embedding_mood',
        'embedding_feature',
        'embedding_purpose',
        'embedding_category'
    ]
    
    # JSON 문자열을 파이썬 리스트로 변환하는 헬퍼 함수
    def parse_json_list(value: Optional[str]) -> Optional[List[str]]:
        if value:
            try:
                # json.loads는 문자열을 파이썬 객체로 변환합니다.
                return json.loads(value)
            except (json.JSONDecodeError, TypeError):
                # JSON 형식이 잘못되었거나 예상치 못한 타입일 경우 None 반환
                print(f"경고: JSON 파싱 오류 발생 - 값: {value}")
                return None
        return None

    try:
        # DB 연결 풀에서 연결 가져오기 (컨텍스트 매니저 사용)
        async with db_pool.acquire() as conn:
            for column in embedding_columns:
                select_clause = f"""
                    SELECT id, name, category_detail, x, y, address, road_address, menu, mood, feature, purpose, 1 - ({column} <=> $1) as similarity_score
                """
                from_clause = "FROM places"
                
                # 위치 정보가 있으면 거리 필터와 계산을 추가합니다.
                if latitude is not None and longitude is not None:
                    select_clause += ", ST_Distance(geo, ST_SetSRID(ST_MakePoint($2, $3), 4326)) / 1000 AS distance_km"
                    where_clause = "WHERE geo IS NOT NULL AND ST_DWithin(geo, ST_SetSRID(ST_MakePoint($2, $3), 4326), 3000)" # 3000m = 3km 반경
                    order_by_clause = f"ORDER BY {column} <=> $1, distance_km"
                    limit_clause = "LIMIT $4"
                    
                    query = f"{select_clause} {from_clause} {where_clause} {order_by_clause} {limit_clause}"
                    rows = await conn.fetch(query, user_embedding, longitude, latitude, top_k)
                else:
                    # 위치 정보가 없으면 유사도만으로 검색
                    where_clause = f"WHERE {column} IS NOT NULL"
                    order_by_clause = f"ORDER BY {column} <=> $1"
                    limit_clause = "LIMIT $2"
                    
                    query = f"{select_clause} {from_clause} {where_clause} {order_by_clause} {limit_clause}"
                    rows = await conn.fetch(query, user_embedding, top_k)

                results[column] = [
                    {
                        "id": row["id"],
                        "name": row["name"],
                        "category": row["category_detail"],
                        "address": row.get("address"),
                        "road_address": row.get("road_address"),
                        "menu": parse_json_list(row.get("menu")),
                        "mood": parse_json_list(row.get("mood")),
                        "feature": parse_json_list(row.get("feature")),
                        "purpose": parse_json_list(row.get("purpose")),
                        "x":row["x"],
                        "y": row["y"],
                        "similarity_score": float(row["similarity_score"]),
                        "distance_km": float(row.get("distance_km")) if "distance_km" in row else None
                    }
                    for row in rows
                ]

            return results

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"벡터 검색 실패: {str(e)}")


def combine_recommendations(search_results: Dict[str, List[Dict]], top_k: int) -> List[RecommendationItem]:
    """
    각 임베딩 컬럼별 검색 결과를 종합해서 최종 추천 리스트를 생성합니다.
    """
    # 가중치 설정 (원래 코드로 되돌립니다)
    weights = {
        'embedding_menu': 0.35, # 메뉴에 대한 중요도 상승
        'embedding_category': 0.25, # 카테고리에 대한 중요도 상승
        'embedding_mood': 0.2,
        'embedding_feature': 0.1,
        'embedding_purpose': 0.1,
        'distance': 0.2 # 거리에 대한 가중치 추가
    }
    
    # 모든 아이템의 점수를 집계
    item_scores = {}
    
    for column, items in search_results.items():
        weight = weights.get(column, 0.2)
        
        for item in items:
            item_id = item["id"]
            
            score = item["similarity_score"] * weight
            
            if item_id not in item_scores:
                item_scores[item_id] = {
                    "item": item,
                    "total_score": 0.0,
                    "match_count": 0
                }
            
            item_scores[item_id]["total_score"] += score
            item_scores[item_id]["match_count"] += 1
    
    # 거리 점수를 추가
    for item_data in item_scores.values():
        item = item_data["item"]
        distance_km = item.get("distance_km")
        
        if distance_km is not None:
            # 거리가 가까울수록 높은 점수를 부여하는 로직
            if distance_km <= 1.0:
                distance_score = 1.0
            else:
                distance_score = 1.0 - ((distance_km - 1.0) / 2.0) # 3km일 때 0점
                
            item_data["total_score"] += distance_score * weights['distance']
            
    # 점수 순으로 정렬해서 상위 k개 반환
    sorted_items = sorted(
        item_scores.values(), 
        key=lambda x: x["total_score"], 
        reverse=True
    )
    
    
    places = []
    for item_data in sorted_items[:top_k]:
        try:
            recommendation_item = RecommendationItem(
                id=item_data["item"]["id"],
                name=item_data["item"]["name"],
                category=item_data["item"]["category"],
                address=item_data["item"].get("address"),
                road_address=item_data["item"].get("road_address"),
                menu=item_data["item"].get("menu"),
                mood=item_data["item"].get("mood"),
                feature=item_data["item"].get("feature"),
                purpose=item_data["item"].get("purpose"),
                x = item_data["item"]["x"],
                y = item_data["item"]["y"],
                similarity_score=item_data["item"]["similarity_score"],
                final_score=round(item_data["total_score"], 4),
                match_count=item_data["match_count"],
                distance_km=item_data["item"].get("distance_km")
            )
            places.append(recommendation_item)
        except ValidationError as e:
            # Pydantic 유효성 검사 오류가 발생하면 건너뛰고 오류 로깅
            print(f"Pydantic 유효성 검사 오류: {e}")
            continue # 다음 아이템으로 계속 진행
    
    return places


# 새로운 LLM 응답 생성 함수
async def get_llm_response(query: str):
    """
    사용자 쿼리를 기반으로 Gemini API를 호출하여 일반 답변을 생성합니다.
    """
    
    prompt = f"사용자의 질문에 대해 자연스럽고 친절하게 답변해주세요. 사용자의 질문은 다음과 같습니다: \"{query}\""
    
    # Gemini API 호출을 위한 설정
    chatHistory = []
    chatHistory.append({"role": "user", "parts": [{"text": prompt}]})
    payload = {"contents": chatHistory}
    apiKey = ""
    apiUrl = "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash-preview-05-20:generateContent?key={apiKey}"
    
    try:
        async with httpx.AsyncClient() as client:
            response = await client.post(apiUrl.format(apiKey=apiKey), json=payload, timeout=60)
            response.raise_for_status()
            result = response.json()
            
            # 응답에서 텍스트 추출
            if result.get("candidates") and result["candidates"][0].get("content") and result["candidates"][0]["content"].get("parts"):
                return result["candidates"][0]["content"]["parts"][0]["text"]
            else:
                return "답변을 생성하는 데 실패했습니다. 다시 시도해주세요."
    except httpx.HTTPStatusError as e:
        print(f"LLM API HTTP 오류: {e.response.status_code}, {e.response.text}")
        return "죄송합니다. 서버 문제로 답변을 제공할 수 없습니다."
    except Exception as e:
        print(f"LLM API 호출 중 예외 발생: {e}")
        return "죄송합니다. 예상치 못한 오류로 답변을 제공할 수 없습니다."


# ---
# 4. API 엔드포인트
# ---

@app.post("/api/recommend", response_model=RecommendResponse)
async def get_recommendations(request: RecommendRequest):
    """
    사용자 메시지에서 지역을 인식하고 벡터 검색으로 추천 리스트 반환
    """
    if "추천해줘" in request.query:
        # '추천해줘' 문구가 포함된 경우, 기존 추천 시스템 로직 실행
        if not db_pool:
            raise HTTPException(status_code=500, detail="DB 연결이 준비되지 않았습니다.")

        try:
            lat = None
            lon = None
            
            # Geocoding API를 사용하여 위치 정보를 가져옵니다.
            query_tokens = request.query.split()
            location_query=""
            if len(query_tokens) >=2 and query_tokens[0] in ["대전", "서울", "부산", "대구", "인천", "광주", "울산", "세종", "경기", "강원", "충북", "충남", "전북", "전남", "경북", "경남", "제주"]:
                if not re.search(r'(일식집|맛집|카페|식당|병원|근처)', query_tokens[1]):
                    location_query=f"{query_tokens[0]} {query_tokens[1]}"
                else:
                    location_query=query_tokens[0]
            elif query_tokens:
                location_query = query_tokens[0]

            location_query = re.sub(r'근처에|근처|근방|주변', '', location_query).strip()
            if location_query:
                location_data = await get_coords_from_kakao_api(location_query)

                if location_data:
                    lat = location_data["lat"]
                    lon = location_data["lon"]

            user_embedding = await asyncio.to_thread(get_user_message_embedding, request.query)
            
            async with db_pool.acquire() as conn:
                search_results = await search_similar_items(
                    conn, 
                    user_embedding, 
                    TOP_K, 
                    latitude=lat, 
                    longitude=lon
                )
            
            recommendations = combine_recommendations(search_results, TOP_K)
            
            if recommendations:
                response_message = f"'{request.query}' 요청에 맞는 {len(recommendations)}개의 추천을 찾았습니다!"
            else:
                response_message = "죄송합니다. 적합한 추천을 찾지 못했습니다."
            
            return RecommendResponse(
                places=recommendations,
                content=response_message
            )
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"예기치 않은 오류 발생: {str(e)}")

    else:
        # '추천해줘' 문구가 없는 경우, LLM으로 답변 생성
        llm_answer = await get_llm_response(request.query)
        
        # 추천 안내 문구 추가
        recommendation_guide = (
            "만약 추천을 원하신다면 가시고자 하는 동네와 원하시는 식당 카테고리(예: 한식 중식 일식 양식 등)와 분위기, 목적 등을 말씀하신 뒤 끝에 '추천해줘'라는 문구를 덧붙이시면 됩니다."
        )
        
        final_content = f"{llm_answer}\n\n{recommendation_guide}"
        
        return RecommendResponse(
            places=[],
            content=final_content
        )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)