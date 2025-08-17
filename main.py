import os
import numpy as np
import asyncpg
from typing import List, Optional, Dict
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer
from fastapi import FastAPI, HTTPException
import asyncio
import httpx 
import re
import json
import time

# 환경변수 로드
from dotenv import load_dotenv
load_dotenv()

# ---
# 1. FastAPI 앱, 모델, DB 설정
# ---

app = FastAPI(title="벡터 검색 추천 API", version="1.0.0")

# DB에 저장된 768차원 벡터와 호환되는 모델로 다시 변경했습니다.
model = SentenceTransformer('jhgan/ko-sroberta-multitask')

# DB 연결 설정을 환경변수에서 가져옵니다.
DB_HOST = os.getenv("DB_HOST")
DB_NAME = os.getenv("DB_NAME") 
DB_USER = os.getenv("DB_USER")
DB_PASSWORD = os.getenv("DB_PASSWORD")
DB_PORT = os.getenv("DB_PORT", 5432)
KAKAO_API_KEY = os.getenv("KAKAO_API_KEY")

# DB 연결 URL 생성
DATABASE_URL = f"postgresql://{DB_USER}:{DB_PASSWORD}@{DB_HOST}:{DB_PORT}/{DB_NAME}"

# DB 연결 풀 관리
db_pool = None

# 추천 개수를 10개로 고정
TOP_K_COUNT = 10

async def init_connection(conn):
    """DB 연결 시 pgvector 타입 코덱을 등록합니다."""
    await conn.set_type_codec(
        'vector',
        encoder=lambda l: f"[{','.join(map(str, l))}]",
        decoder=lambda s: list(map(float, s[1:-1].split(','))),
        format='text'
    )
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
            min_size=1,
            max_size=10,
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

class RecommendRequest(BaseModel):
    query: str

class RecommendationItem(BaseModel):
    id: int
    name: str
    category: str
    address: Optional[str]
    road_address: Optional[str]
    x: Optional[float]
    y: Optional[float]
    menu: Optional[List[str]]
    mood: Optional[List[str]]
    feature: Optional[List[str]]
    purpose: Optional[List[str]]
    similarity_score: float
    final_score: Optional[float]
    match_count: Optional[int]
    distance_km: Optional[float]

class RecommendResponse(BaseModel):
    recommendations: List[RecommendationItem]
    response_message: str
    query_embedding_info: Dict

# ---
# 3. 헬퍼 함수
# ---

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
            response.raise_for_status()
            data = response.json()
            
            if data and data['documents']:
                location = data['documents'][0]
                print(f"카카오 API: '{location_name}'에 대한 좌표를 찾았습니다.")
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

def parse_json_list(json_string: Optional[str]) -> List[str]:
    """JSON 문자열을 안전하게 리스트로 변환합니다."""
    if not json_string:
        return []
    try:
        return json.loads(json_string)
    except (json.JSONDecodeError, TypeError):
        return []

def get_weighted_embedding_columns(query: str) -> List[str]:
    """
    사용자 질의에서 핵심 키워드를 파악하고 해당 임베딩 컬럼의 중요도를 높여줍니다.
    """
    query = query.lower()
    menu_keywords = ['고기', '삼겹살', '소고기', '돼지고기', '파스타', '스테이크', '피자', '스시', '초밥', '덮밥', '냉면', '칼국수', '커피', '케이크', '샌드위치', '샐러드', '중식', '한식', '양식', '일식', '중식집', '한식집', '양식집', '일식집', '고깃집']
    category_keywords = ['식당', '맛집', '카페', '술집', '병원']
    default_order = ['embedding_menu', 'embedding_category', 'embedding_mood', 'embedding_feature', 'embedding_purpose']
    
    matched_columns = []
    
    for keyword in menu_keywords:
        if keyword in query:
            matched_columns.append('embedding_menu')
            break
            
    for keyword in category_keywords:
        if keyword in query:
            matched_columns.append('embedding_category')
            break
            
    for col in reversed(matched_columns):
        if col in default_order:
            default_order.remove(col)
            default_order.insert(0, col)
            
    return default_order
    
async def search_similar_items(
    conn, 
    user_embedding: List[float], 
    top_k: int,
    latitude: Optional[float] = None,
    longitude: Optional[float] = None,
    embedding_columns: List[str] = []
) -> Dict[str, List[Dict]]:
    """
    pgvector와 PostGIS를 사용해서 유사도 및 위치 기반 검색을 수행합니다.
    """
    results = {}
    
    try:
        async with db_pool.acquire() as conn:
            for column in embedding_columns:
                select_clause = f"""
                    SELECT id, name, category_detail, x, y, address, road_address, menu, mood, feature, purpose, 1 - ({column} <=> $1) as similarity_score
                """
                from_clause = "FROM places"
                
                if latitude is not None and longitude is not None:
                    select_clause += ", ST_Distance(geo, ST_SetSRID(ST_MakePoint($2, $3), 4326)) / 1000 AS distance_km"
                    # 검색 반경을 3km에서 1.5km로 축소 (1500m)
                    where_clause = "WHERE geo IS NOT NULL AND ST_DWithin(geo, ST_SetSRID(ST_MakePoint($2, $3), 4326), 1500)" 
                    order_by_clause = f"ORDER BY {column} <=> $1, distance_km"
                    limit_clause = "LIMIT $4"
                    
                    query = f"{select_clause} {from_clause} {where_clause} {order_by_clause} {limit_clause}"
                    rows = await conn.fetch(query, user_embedding, longitude, latitude, top_k)
                else:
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
                        "x": row["x"],
                        "y": row["y"],
                        "address": row.get("address"),
                        "road_address": row.get("road_address"),
                        "menu": parse_json_list(row.get("menu")),
                        "mood": parse_json_list(row.get("mood")),
                        "feature": parse_json_list(row.get("feature")),
                        "purpose": parse_json_list(row.get("purpose")),
                        "similarity_score": float(row["similarity_score"]),
                        "distance_km": float(row.get("distance_km")) if row.get("distance_km") is not None else None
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
    weights = {
        'embedding_menu': 0.35,
        'embedding_category': 0.25,
        'embedding_mood': 0.15, 
        'embedding_feature': 0.10,
        'embedding_purpose': 0.05,
        'distance': 0.10
    }
    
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
    
    for item_data in item_scores.values():
        item = item_data["item"]
        distance_km = item.get("distance_km")
        
        if distance_km is not None:
            # 1.5km 이내에 점수를 집중적으로 부여하도록 수정
            if distance_km <= 1.5:
                # 0km에서 1.5km까지 선형적으로 감소하는 점수
                distance_score = max(0, 1.0 - (distance_km / 1.5))
            else:
                # 1.5km를 넘어가면 점수가 0이 되도록 설정
                distance_score = 0.0
                
            item_data["total_score"] += distance_score * weights['distance']
            
    sorted_items = sorted(
        item_scores.values(), 
        key=lambda x: x["total_score"], 
        reverse=True
    )
    
    recommendations = []
    for item_data in sorted_items[:top_k]:
        recommendation_item = RecommendationItem(
            id=item_data["item"]["id"],
            name=item_data["item"]["name"],
            category=item_data["item"]["category"],
            address=item_data["item"]["address"],
            road_address=item_data["item"]["road_address"],
            x=item_data["item"]["x"],
            y=item_data["item"]["y"],
            menu=item_data["item"]["menu"],
            mood=item_data["item"]["mood"],
            feature=item_data["item"]["feature"],
            purpose=item_data["item"]["purpose"],
            similarity_score=item_data["item"]["similarity_score"],
            final_score=round(item_data["total_score"], 4),
            match_count=item_data["match_count"],
            distance_km=item_data["item"].get("distance_km")
        )
        recommendations.append(recommendation_item)
    
    return recommendations

# ---
# 4. API 엔드포인트
# ---

@app.post("/api/recommend", response_model=RecommendResponse)
async def get_recommendations(request: RecommendRequest):
    """
    사용자 메시지에서 지역을 인식하고 벡터 검색으로 추천 리스트 반환
    """
    if not db_pool:
        raise HTTPException(status_code=500, detail="DB 연결이 준비되지 않았습니다.")

    try:
        lat = None
        lon = None
        location_query = ""
        is_location_search = False

        # 위치 관련 키워드 목록을 더 상세하게 정의합니다.
        location_keywords = ["근처", "주변", "근방", "근처에", "에서"]
        prepositions = ["에서", "까지", "으로"]
        
        # 도시/구/동/역 이름 목록을 추가합니다. (예시)
        city_districts = ["서울", "대전", "부산", "대구", "인천", "광주", "울산", "세종", "강남", "종로", "서초", "유성", "둔산동", "역삼동", "을지로", "잠실", "신사", "가로수길", "홍대", "명동", "종로"]

        # 쿼리를 단어 단위로 분리하여 분석
        query_tokens = request.query.split()
        
        # 쿼리에 위치 관련 키워드가 포함되어 있는지 확인
        is_location_query = any(keyword in request.query for keyword in location_keywords)
        
        # 명확한 도시/구/동/역 이름이 포함되어 있는지 확인
        is_explicit_location = any(token in city_districts for token in query_tokens)
        
        # 위치 검색을 시도할지 판단합니다.
        if is_location_query or is_explicit_location:
            is_location_search = True
            location_query_tokens = []
            
            # 명확한 장소명을 추출합니다.
            for i, token in enumerate(query_tokens):
                # 도시/구/동/역 이름이 있으면 위치로 간주
                if token in city_districts:
                    location_query_tokens.append(token)
                # '맛집'이나 '카페' 등의 일반 명사 전에 위치가 오는 경우
                elif len(query_tokens) > 1 and i > 0 and query_tokens[i-1] in city_districts:
                    # 두 번째 토큰이 명사(맛집, 카페)가 아니라면 합쳐서 검색 (예: 대전 유성구)
                    if not re.search(r'(일식집|맛집|카페|식당|병원|근처)', token):
                        location_query_tokens.append(token)
                # 'XX 근처'와 같은 패턴을 찾습니다.
                elif token in location_keywords and i > 0:
                    location_query_tokens.append(query_tokens[i-1])

            if location_query_tokens:
                location_query = " ".join(location_query_tokens)

        # 위치 정보가 없으면 정상 응답으로 메시지 반환
        if not is_location_search:
             return RecommendResponse(
                recommendations=[],
                response_message="위치에 대한 정보가 없어 추천이 어렵습니다. '강남역 맛집'과 같이 위치를 포함하여 다시 검색해 주세요.",
                query_embedding_info={
                    "query": request.query,
                    "embedding_dimension": 0,
                    "search_columns": []
                }
            )
             
        # 불필요한 접미사 제거
        location_query = re.sub(r'근처에|근처|근방|주변|맛집|식당|카페', '', location_query).strip()
        print(f"위치 검색을 위해 추출된 키워드: '{location_query}'")

        if location_query:
            location_data = await get_coords_from_kakao_api(location_query)
            if location_data:
                lat = location_data["lat"]
                lon = location_data["lon"]
                print(f"사용자 위치(좌표)를 찾았습니다: LAT={lat}, LON={lon}")
            else:
                print("추출된 위치 키워드로 좌표를 찾을 수 없습니다. 위치 기반 검색을 건너뜁니다.")

        user_embedding = await asyncio.to_thread(get_user_message_embedding, request.query)
        weighted_columns = get_weighted_embedding_columns(request.query)
        
        search_results = await search_similar_items(
            db_pool,
            user_embedding, 
            TOP_K_COUNT,
            latitude=lat, 
            longitude=lon,
            embedding_columns=weighted_columns
        )
        
        recommendations = combine_recommendations(search_results, TOP_K_COUNT)
        
        if recommendations:
            response_message = f"'{request.query}' 요청에 맞는 {len(recommendations)}개의 추천을 찾았습니다!"
        else:
            response_message = "죄송합니다. 적합한 추천을 찾지 못했습니다."
        
        response_data = RecommendResponse(
            recommendations=recommendations,
            response_message=response_message,
            query_embedding_info={
                "query": request.query,
                "embedding_dimension": len(user_embedding),
                "search_columns": list(search_results.keys())
            }
        )
            
        return response_data
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"예기치 않은 오류 발생: {str(e)}")

@app.get("/")
async def root():
    return {"message": "벡터 검색 추천 API 서버가 실행중입니다"}

@app.get("/health")
async def health_check():
    """모델과 DB 연결 상태 확인"""
    try:
        test_embedding = model.encode("테스트")
        if not db_pool:
            return {"status": "unhealthy", "error": "DB Pool is not ready"}
        async with db_pool.acquire() as conn:
            await conn.fetchval("SELECT 1")
        
        return {
            "status": "healthy",
            "model": "jhgan/ko-sroberta-multitask",
            "embedding_dim": len(test_embedding),
            "database": "connected"
        }
    except Exception as e:
        return {"status": "unhealthy", "error": str(e)}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
