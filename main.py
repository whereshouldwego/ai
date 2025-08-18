import os
import numpy as np
import asyncpg
from typing import List, Optional, Dict
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware  # CORS 미들웨어 import 추가
import asyncio
import httpx
import re
import json
import time

from dotenv import load_dotenv
load_dotenv()

app = FastAPI(title="벡터 검색 추천 API", version="1.0.1")
origins = [
    "https://whereshouldwego.kr",
    "https://localhost:5173",
]

# CORS 미들웨어를 app에 추가하여 활성화합니다.
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

model = SentenceTransformer('jhgan/ko-sroberta-multitask')

DB_HOST = os.getenv("DB_HOST")
DB_NAME = os.getenv("DB_NAME")
DB_USER = os.getenv("DB_USER")
DB_PASSWORD = os.getenv("DB_PASSWORD")
DB_PORT = os.getenv("DB_PORT", 5432)
KAKAO_API_KEY = os.getenv("KAKAO_API_KEY")

DATABASE_URL = f"postgresql://{DB_USER}:{DB_PASSWORD}@{DB_HOST}:{DB_PORT}/{DB_NAME}"

db_pool = None

# 캐싱을 위한 딕셔너리와 TTL(초)을 정의합니다.
query_cache = {}
CACHE_TTL_SECONDS = 3600
TOP_K_COUNT = 10

# ===== 한글/지명 처리 유틸 =====
HANGUL_SYLLABLE = r"[가-힣]"
LOCATION_SUFFIXES = r"(역|동|구|군|시|읍|면|리|로|길|가|대로|광장|터미널|대학|캠퍼스|시장|사거리|IC|항|공항|해변|해수욕장)"
STOPWORDS_PATTERN = r"(근처에|근처|근방|주변|맛집|식당|카페|술집|병원|에서|으로|까지|추천|추천해줘)"

def strip_noise(text: str) -> str:
    # 한글/영문/숫자/공백 외 제거 
    return re.sub(rf"[^\sA-Za-z0-9{HANGUL_SYLLABLE}]", "", text)

def collapse_hangul_spaces(text: str) -> str:
    # 한글-공백-한글 사이 공백 제거
    return re.sub(rf"(?<={HANGUL_SYLLABLE})\s+(?={HANGUL_SYLLABLE})", "", text)

def normalize_korean(text: str) -> str:
    t = strip_noise(text)
    t = collapse_hangul_spaces(t)
    t = re.sub(r"\s+", " ", t).strip()
    return t

def generate_location_candidates(text: str) -> List[str]:

    t_raw = text
    t = normalize_korean(t_raw)
    t = re.sub(STOPWORDS_PATTERN, "", t)
    t = re.sub(r"\s+", " ", t).strip()

    cands: List[str] = []
    meta: Dict[str, Dict[str, int]] = {}
    order = 0

    def add(c: Optional[str], p: int):
        nonlocal order
        if not c:
            return
        if c not in meta:
            meta[c] = {"p": p, "i": order}
            cands.append(c)
            order += 1
        else:
            meta[c]["p"] = max(meta[c]["p"], p)

    tokens = [tok for tok in t.split() if tok]

    # 3) 'X Y역' -> 'XY역'
    for m in re.finditer(rf"({HANGUL_SYLLABLE}{{1,6}})\s+({HANGUL_SYLLABLE}+{LOCATION_SUFFIXES})", t):
        left, right = m.group(1), m.group(2)
        add(left + right, 3)

    # 2) 완성형: '...역', '...동', ...
    for m in re.finditer(rf"({HANGUL_SYLLABLE}+{LOCATION_SUFFIXES})", t):
        add(m.group(1), 2)

    # 문장에 'X' 와 'Y역'이 모두 있으면 'XY역' 합성
    plain_tokens = [tok for tok in tokens if not re.search(LOCATION_SUFFIXES + r"$", tok)]
    suffix_tokens = [tok for tok in tokens if re.search(LOCATION_SUFFIXES + r"$", tok)]
    for a in plain_tokens:
        if len(a) <= 6:
            for b in suffix_tokens:
                add(a + b, 3)

    # 1) 접미사 제거형
    for x in list(cands):
        stripped = re.sub(LOCATION_SUFFIXES + r"$", "", x)
        if stripped != x:
            add(stripped, 1)

    # 1) 압축형 (공백 제거 후 '...역' 추출)
    compressed = re.sub(r"\s+", "", t)
    m = re.search(rf"({HANGUL_SYLLABLE}+역)", compressed)
    if m:
        add(m.group(1), 1)

    # 추가: 원문에서 공백 제거 후도 한 번 더
    raw_comp = re.sub(r"\s+", "", strip_noise(t_raw))
    m2 = re.search(rf"({HANGUL_SYLLABLE}+역)", raw_comp)
    if m2:
        add(m2.group(1), 1)

    cands.sort(key=lambda s: (meta[s]["p"], len(s), -meta[s]["i"]), reverse=True)
    return cands

async def init_connection(conn):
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
    if db_pool:
        await db_pool.close()
    print("DB 연결 풀이 정상적으로 종료되었습니다.")

# ===== 요청/응답 모델 =====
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

# ===== 카카오 지오코딩 (멀티 후보 + 유사분석) =====
async def get_coords_from_kakao_api_multi(candidates: List[str], prefer_terms: List[str]) -> Optional[Dict]:
    if not KAKAO_API_KEY:
        print("카카오 API 키가 없어 위치 검색을 건너뜁니다.")
        return None

    api_url = "https://dapi.kakao.com/v2/local/search/keyword.json"
    headers = {"Authorization": f"KakaoAK {KAKAO_API_KEY}"}

    async with httpx.AsyncClient(timeout=5.0) as client:
        for q in candidates:
            variants = []
            comp1 = collapse_hangul_spaces(q)
            comp2 = re.sub(r"\s+", "", q)
            for v in [q, comp1, comp2]:
                if v and v not in variants:
                    variants.append(v)

            for v in variants:
                try:
                    params = {"query": v, "analyze_type": "similar", "page": 1, "size": 5}
                    resp = await client.get(api_url, params=params, headers=headers)
                    if resp.status_code != 200:
                        continue
                    data = resp.json()
                    docs = data.get("documents", []) or []
                    if not docs:
                        continue

                    def score(doc):
                        txt = " ".join([
                            doc.get("place_name", "") or "",
                            doc.get("road_address_name", "") or "",
                            doc.get("address_name", "") or ""
                        ])
                        s = 0
                        for t in prefer_terms:
                            if t and t in txt:
                                s += 1
                        if '역' in doc.get("place_name", ""):
                            s += 1
                        return s

                    best = max(docs, key=score)
                    lat = float(best["y"])
                    lon = float(best["x"])
                    print(f"카카오 API: '{v}' -> '{best.get('place_name')}' ({lat},{lon})  score={score(best)}")
                    return {"lat": lat, "lon": lon}
                except Exception:
                    continue

    return None

def get_user_message_embedding(message: str) -> List[float]:
    try:
        embedding = model.encode(message, convert_to_tensor=False)
        return embedding.tolist()
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"임베딩 생성 실패: {str(e)}")

def parse_json_list(json_string: Optional[str]) -> List[str]:
    if not json_string:
        return []
    try:
        return json.loads(json_string)
    except (json.JSONDecodeError, TypeError):
        return []

def get_weighted_embedding_columns(query: str) -> List[str]:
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

# 함수 시그니처를 변경하여 db_pool을 인자로 받도록 수정하고,
# 연결 획득을 루프 밖으로 이동시켰습니다.
async def search_similar_items(
    db_pool,
    user_embedding: List[float],
    top_k: int,
    latitude: Optional[float] = None,
    longitude: Optional[float] = None,
    embedding_columns: List[str] = []
) -> Dict[str, List[Dict]]:
    results = {}
    try:
        async with db_pool.acquire() as conn: # 루프에 상관 없이 단 한 번만 연결을 획득합니다.
            for column in embedding_columns:
                select_clause = f"""
                    SELECT id, name, category_detail, x, y, address, road_address, menu, mood, feature, purpose,
                           1 - ({column} <=> $1) as similarity_score
                """
                from_clause = "FROM places"
                if latitude is not None and longitude is not None:
                    select_clause += ", ST_Distance(geo, ST_SetSRID(ST_MakePoint($2, $3), 4326)) / 1000 AS distance_km"
                    where_clause = "WHERE geo IS NOT NULL AND ST_DWithin(geo, ST_SetSRID(ST_MakePoint($2, $3), 4326), 3000)"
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
                item_scores[item_id] = {"item": item, "total_score": 0.0, "match_count": 0}
            item_scores[item_id]["total_score"] += score
            item_scores[item_id]["match_count"] += 1

    for item_data in item_scores.values():
        item = item_data["item"]
        distance_km = item.get("distance_km")
        if distance_km is not None:
            if distance_km <= 1.0:
                distance_score = 1.0
            else:
                distance_score = max(0, 1.0 - ((distance_km - 1.0) / 2.0))
            item_data["total_score"] += distance_score * weights['distance']

    sorted_items = sorted(item_scores.values(), key=lambda x: x["total_score"], reverse=True)
    recommendations = []
    for item_data in sorted_items[:top_k]:
        it = item_data["item"]
        recommendations.append(
            RecommendationItem(
                id=it["id"],
                name=it["name"],
                category=it["category"],
                address=it.get("address"),
                road_address=it.get("road_address"),
                x=it.get("x"),
                y=it.get("y"),
                menu=it.get("menu"),
                mood=it.get("mood"),
                feature=it.get("feature"),
                purpose=it.get("purpose"),
                similarity_score=it["similarity_score"],
                final_score=round(item_data["total_score"], 4),
                match_count=item_data["match_count"],
                distance_km=it.get("distance_km")
            )
        )
    return recommendations

# ===== 라우트 =====
@app.post("/api/recommend", response_model=RecommendResponse)
async def get_recommendations(request: RecommendRequest):
    if not db_pool:
        raise HTTPException(status_code=500, detail="DB 연결이 준비되지 않았습니다.")

    # 1. 쿼리 캐시에서 결과를 확인하고, 유효하면 바로 반환합니다.
    cache_key = request.query
    cached_result = query_cache.get(cache_key)
    if cached_result and cached_result["timestamp"] + CACHE_TTL_SECONDS > time.time():
        print(f"'{cache_key}'에 대한 캐시된 결과를 반환합니다.")
        return RecommendResponse(**cached_result["data"])
    
    try:
        lat = None
        lon = None

        # 지명 후보 만들고 (강 남 역, 유성 온천역 등 모두 커버)
        loc_candidates = generate_location_candidates(request.query)
        print(f"[loc_candidates] {loc_candidates}")

        # 원문에서 선호 토큰 추출 (지오코딩 결과 랭킹에 사용)
        prefer_terms = [tok for tok in re.findall(rf"{HANGUL_SYLLABLE}+", strip_noise(request.query)) if len(tok) >= 2]

        # 후보들로 Kakao 지오코딩 (띄어쓰기/오타 보정: analyze_type=similar)
        if loc_candidates:
            geo = await get_coords_from_kakao_api_multi(loc_candidates, prefer_terms)
            if geo:
                lat, lon = geo["lat"], geo["lon"]
                print(f"[geocode] {lat}, {lon}")
            else:
                print("[geocode] 실패 → 위치 필터 없이 진행")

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
            if lat is not None and lon is not None:
                response_message = f"'{request.query}' 근처에서 {len(recommendations)}개를 추천했습니다."
            else:
                response_message = f"정확한 위치를 파악하지 못해 전국 기준으로 {len(recommendations)}개를 추천했습니다. (예: '신촌역 일식집')처럼 위치와 함께 검색하면 더 정확해요."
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
        
        # 2. 새로운 결과를 캐시에 저장합니다.
        query_cache[cache_key] = {
            "data": response_data.dict(),
            "timestamp": time.time()
        }
        
        return response_data
        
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
            "embedding_dim": len(test_embedding),
            "database": "connected"
        }
    except Exception as e:
        return {"status": "unhealthy", "error": str(e)}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8001)