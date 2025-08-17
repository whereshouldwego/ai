import os
import re
import json
import time
import asyncio
from typing import List, Optional, Dict

import asyncpg
import httpx
import numpy as np
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer

load_dotenv()

DB_HOST = os.getenv("DB_HOST")
DB_NAME = os.getenv("DB_NAME")
DB_USER = os.getenv("DB_USER")
DB_PASSWORD = os.getenv("DB_PASSWORD")
DB_PORT = int(os.getenv("DB_PORT", 5432))
KAKAO_API_KEY = os.getenv("KAKAO_API_KEY")

DATABASE_URL = f"postgresql://{DB_USER}:{DB_PASSWORD}@{DB_HOST}:{DB_PORT}/{DB_NAME}"

TOP_K_COUNT = 10
SEARCH_RADIUS_M = 1500  # 1.5km


app = FastAPI(title="벡터 검색 추천 API", version="1.0.0")
model = SentenceTransformer("jhgan/ko-sroberta-multitask")
db_pool: Optional[asyncpg.Pool] = None


class RecommendRequest(BaseModel):
    query: str

class RecommendationItem(BaseModel):
    id: int
    name: str
    category: Optional[str]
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


async def init_connection(conn: asyncpg.Connection):
    """pgvector text codec 등록 (vector 타입을 text로 주고받음)"""
    await conn.set_type_codec(
        "vector",
        encoder=lambda l: f"[{','.join(map(str, l))}]",
        decoder=lambda s: list(map(float, s[1:-1].split(","))) if s else [],
        format="text",
    )
 
    try:
        await conn.set_type_codec(
            "geography",
            encoder=lambda l: f"POINT({l[1]} {l[0]})",
            decoder=lambda s: s,
            format="text",
        )
    except Exception:
        pass  

@app.on_event("startup")
async def startup_db_pool():
    global db_pool
    if not KAKAO_API_KEY:
        print("⚠️  KAKAO_API_KEY 미설정: 지오코딩이 제한됩니다.")
    try:
        db_pool = await asyncpg.create_pool(
            DATABASE_URL, min_size=1, max_size=10, init=init_connection
        )
        print("✅ DB 연결 풀 생성 완료")
    except Exception as e:
        print(f"❌ DB 연결 실패: {e}")
        raise HTTPException(status_code=500, detail=f"DB 연결 실패: {e}")

@app.on_event("shutdown")
async def shutdown_db_pool():
    if db_pool:
        await db_pool.close()
        print("🛑 DB 연결 풀 종료")


def parse_json_list(json_string: Optional[str]) -> List[str]:
    if not json_string:
        return []
    try:
        return json.loads(json_string)
    except (json.JSONDecodeError, TypeError):
        return []

def get_user_message_embedding(message: str) -> List[float]:
    try:
        embedding = model.encode(message, convert_to_tensor=False)
        return embedding.tolist()
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"임베딩 생성 실패: {str(e)}")


LOCATION_SUFFIXES = r"(역|동|구|군|시|읍|면|리|로|길|가|대로|광장|터미널|대학|캠퍼스|시장|사거리|IC|항|공항|해변|해수욕장)"
STOPWORDS_PATTERN = r"(근처에|근처|근방|주변|맛집|식당|카페|술집|추천해줘|추천|어디|좀|으로|로|에서)"

def normalize_for_location(text: str) -> str:
    t = re.sub(STOPWORDS_PATTERN, "", text)
    t = re.sub(r"\s+", " ", t).strip()
    # "신촌 역" → "신촌역" (접미사 앞 공백 제거)
    t = re.sub(rf"([가-힣A-Za-z0-9])\s+(?={LOCATION_SUFFIXES})", r"\1", t)
    return t

def extract_location_query(text: str) -> Optional[str]:
    """
    예: '신촌역', '신촌 역', '서초구', '유성구', '잠실동' 등 폭넓게 매칭
    1) 접미사 포함 패턴 우선
    2) 행정구역/동 단위
    3) 마지막 폴백: 짧은 토큰
    """
    t = normalize_for_location(text)

    m = re.search(rf"([가-힣A-Za-z0-9]+{LOCATION_SUFFIXES})", t)
    if m:
        return m.group(1)

    m2 = re.search(r"([가-힣A-Za-z0-9]+(구|군|시|동|읍|면|리))", t)
    if m2:
        return m2.group(1)

    toks = [tok for tok in t.split() if 1 < len(tok) <= 6]
    return toks[0] if toks else None

async def get_coords_from_kakao_api(location_name: str) -> Optional[Dict]:
    if not KAKAO_API_KEY:
        print("ℹ️  KAKAO_API_KEY 없음 → 지오코딩 건너뜀")
        return None

    api_url = "https://dapi.kakao.com/v2/local/search/keyword.json"
    headers = {"Authorization": f"KakaoAK {KAKAO_API_KEY}"}

    # 지명 그대로 + 역/동 키워드 제거 
    candidates = [location_name]
    # "신촌"처럼 접미사 없는 보조 시도
    stripped = re.sub(LOCATION_SUFFIXES + "$", "", location_name)
    if stripped and stripped not in candidates:
        candidates.append(stripped)

    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            for q in candidates:
                params = {"query": q}
                resp = await client.get(api_url, params=params, headers=headers)
                resp.raise_for_status()
                data = resp.json()
                if data and data.get("documents"):
                    loc = data["documents"][0]
                    print(f"📍 Kakao: '{q}' → lat={loc['y']}, lon={loc['x']}")
                    return {"lat": float(loc["y"]), "lon": float(loc["x"])}
    except httpx.HTTPStatusError as e:
        print(f"❌ Kakao API HTTP 오류: {e.response.status_code}")
    except httpx.RequestError as e:
        print(f"❌ Kakao API 요청 오류: {e}")
    except Exception as e:
        print(f"❌ Kakao API 예외: {e}")

    print(f"⚠️ Kakao: '{location_name}' 좌표 실패")
    return None

def get_weighted_embedding_columns(query: str) -> List[str]:
    query = query.lower()
    menu_keywords = [
        "고기", "삼겹살", "소고기", "돼지고기", "파스타", "스테이크", "피자",
        "스시", "초밥", "덮밥", "라멘", "라면", "냉면", "칼국수", "커피",
        "케이크", "샌드위치", "샐러드", "중식", "한식", "양식", "일식",
        "중식집", "한식집", "양식집", "일식집", "고깃집"
    ]
    category_keywords = ["식당", "맛집", "카페", "술집", "병원"]

    default_order = [
        "embedding_menu",
        "embedding_category",
        "embedding_mood",
        "embedding_feature",
        "embedding_purpose",
    ]

    matched = []
    if any(k in query for k in menu_keywords):
        matched.append("embedding_menu")
    if any(k in query for k in category_keywords):
        matched.append("embedding_category")


    for col in reversed(matched):
        if col in default_order:
            default_order.remove(col)
            default_order.insert(0, col)

    return default_order

async def search_similar_items(
    user_embedding: List[float],
    top_k: int,
    latitude: Optional[float] = None,
    longitude: Optional[float] = None,
    embedding_columns: List[str] = [],
) -> Dict[str, List[Dict]]:
    
    # pgvector + PostGIS (ST_DWithin/Distance) 기반 검색.
 
    if not db_pool:
        raise HTTPException(status_code=500, detail="DB 연결이 준비되지 않았습니다.")

    results: Dict[str, List[Dict]] = {}

    try:
        async with db_pool.acquire() as conn:
            for column in embedding_columns:
                select_clause = (
                    "SELECT id, name, category_detail, x, y, address, road_address, "
                    "menu, mood, feature, purpose, 1 - (" + column + " <=> $1) AS similarity_score"
                )
                from_clause = " FROM places "
                params = [user_embedding]

                if latitude is not None and longitude is not None:
                    select_clause += ", ST_Distance(geo, ST_SetSRID(ST_MakePoint($2, $3), 4326)) / 1000 AS distance_km"
                    where_clause = " WHERE geo IS NOT NULL AND ST_DWithin(geo, ST_SetSRID(ST_MakePoint($2, $3), 4326), $4) AND " + column + " IS NOT NULL "
                    order_by_clause = f" ORDER BY {column} <=> $1, distance_km "
                    limit_clause = " LIMIT $5 "
                    query = select_clause + from_clause + where_clause + order_by_clause + limit_clause
                    params += [longitude, latitude, SEARCH_RADIUS_M, top_k]
                else:
                    where_clause = f" WHERE {column} IS NOT NULL "
                    order_by_clause = f" ORDER BY {column} <=> $1 "
                    limit_clause = " LIMIT $2 "
                    query = select_clause + from_clause + where_clause + order_by_clause + limit_clause
                    params += [top_k]

                rows = await conn.fetch(query, *params)

                # 안전하게 dict로 변환해서 .get 사용
                items: List[Dict] = []
                for row in rows:
                    r = dict(row)
                    items.append(
                        {
                            "id": r["id"],
                            "name": r["name"],
                            "category": r.get("category_detail"),
                            "x": r.get("x"),
                            "y": r.get("y"),
                            "address": r.get("address"),
                            "road_address": r.get("road_address"),
                            "menu": parse_json_list(r.get("menu")),
                            "mood": parse_json_list(r.get("mood")),
                            "feature": parse_json_list(r.get("feature")),
                            "purpose": parse_json_list(r.get("purpose")),
                            "similarity_score": float(r["similarity_score"]),
                            "distance_km": float(r["distance_km"]) if r.get("distance_km") is not None else None,
                        }
                    )

                results[column] = items

        return results

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"벡터 검색 실패: {str(e)}")

def combine_recommendations(search_results: Dict[str, List[Dict]], top_k: int) -> List[RecommendationItem]:
  
    weights = {
        "embedding_menu": 0.35,
        "embedding_category": 0.25,
        "embedding_mood": 0.15,
        "embedding_feature": 0.10,
        "embedding_purpose": 0.05,
        "distance": 0.10,
    }

    item_scores: Dict[int, Dict] = {}

    for column, items in search_results.items():
        col_weight = weights.get(column, 0.2)
        for item in items:
            item_id = item["id"]
            score_component = item["similarity_score"] * col_weight

            if item_id not in item_scores:
                item_scores[item_id] = {
                    "item": item,
                    "total_score": 0.0,
                    "match_count": 0,
                }

            item_scores[item_id]["total_score"] += score_component
            item_scores[item_id]["match_count"] += 1

    # 거리 보정
    for item_data in item_scores.values():
        item = item_data["item"]
        distance_km = item.get("distance_km")
        if distance_km is not None:
            if distance_km <= SEARCH_RADIUS_M / 1000.0:
                distance_score = max(0.0, 1.0 - (distance_km / (SEARCH_RADIUS_M / 1000.0)))
            else:
                distance_score = 0.0
            item_data["total_score"] += distance_score * weights["distance"]

    # 정렬
    sorted_items = sorted(item_scores.values(), key=lambda x: x["total_score"], reverse=True)
    recommendations: List[RecommendationItem] = []
    for item_data in sorted_items[:top_k]:
        it = item_data["item"]
        recommendations.append(
            RecommendationItem(
                id=it["id"],
                name=it["name"],
                category=it.get("category"),
                address=it.get("address"),
                road_address=it.get("road_address"),
                x=it.get("x"),
                y=it.get("y"),
                menu=it.get("menu"),
                mood=it.get("mood"),
                feature=it.get("feature"),
                purpose=it.get("purpose"),
                similarity_score=float(it["similarity_score"]),
                final_score=round(float(item_data["total_score"]), 4),
                match_count=int(item_data["match_count"]),
                distance_km=it.get("distance_km"),
            )
        )
    return recommendations


@app.post("/api/recommend", response_model=RecommendResponse)
async def get_recommendations(payload: RecommendRequest, req: Request):
    try:
        raw = (await req.body()).decode("utf-8")
        print(f"📨 Raw body: {raw}")
    except Exception:
        print("📨 Raw body bytes (decode 실패)")

    print(f"🔎 Query: '{payload.query}'")

    if not db_pool:
        raise HTTPException(status_code=500, detail="DB 연결이 준비되지 않았습니다.")

    try:
        # 1) 지명 추출 → 좌표
        lat = lon = None
        loc_hint = extract_location_query(payload.query)
        print(f"[loc_hint] {loc_hint}")

        if loc_hint:
            loc = await get_coords_from_kakao_api(loc_hint)
            if loc:
                lat, lon = loc["lat"], loc["lon"]
                print(f"[geocode] {loc_hint} → lat={lat}, lon={lon}")
            else:
                print("[geocode] 좌표 획득 실패 → 위치 필터 없이 진행")

        # 2) 임베딩 & 컬럼 가중
        user_embedding = await asyncio.to_thread(get_user_message_embedding, payload.query)
        weighted_columns = get_weighted_embedding_columns(payload.query)

        # 3) 검색
        search_results = await search_similar_items(
            user_embedding=user_embedding,
            top_k=TOP_K_COUNT,
            latitude=lat,
            longitude=lon,
            embedding_columns=weighted_columns,
        )

        # 4) 추천 조합
        recommendations = combine_recommendations(search_results, TOP_K_COUNT)

        # 5) 응답 메시지
        if recommendations:
            if lat is not None and lon is not None:
                msg = f"‘{payload.query}’ 근처(반경 {SEARCH_RADIUS_M/1000:.1f}km)에서 {len(recommendations)}곳을 추천했어요."
            else:
                msg = (
                    f"정확한 위치가 없어 전국 기준으로 {len(recommendations)}곳을 추천했어요. "
                    f"‘신촌역 일식집’처럼 위치를 함께 적어주면 더 정확해집니다."
                )
        else:
            msg = "죄송합니다. 적합한 추천을 찾지 못했습니다."

        return RecommendResponse(
            recommendations=recommendations,
            response_message=msg,
            query_embedding_info={
                "query": payload.query,
                "embedding_dimension": len(user_embedding),
                "search_columns": list(search_results.keys()),
            },
        )

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"예기치 않은 오류 발생: {str(e)}")

@app.get("/")
async def root():
    return {"message": "벡터 검색 추천 API 서버가 실행중입니다"}

@app.get("/health")
async def health_check():
    try:
        test_embedding = model.encode("테스트")
        if not db_pool:
            return {"status": "unhealthy", "error": "DB Pool is not ready"}
        async with db_pool.acquire() as conn:
            await conn.fetchval("SELECT 1")
        return {
            "status": "healthy",
            "model": "jhgan/ko-sroberta-multitask",
            "embedding_dim": int(len(test_embedding)),
            "database": "connected",
        }
    except Exception as e:
        return {"status": "unhealthy", "error": str(e)}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8001)