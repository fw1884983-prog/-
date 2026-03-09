from __future__ import annotations

import os
import time
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import json

from openai import OpenAI


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

try:
    from dotenv import load_dotenv  # type: ignore

    load_dotenv(BASE_DIR / ".env")
except Exception:
    # 允许在未安装 python-dotenv 时继续运行（但将要求系统环境变量中有 OPENAI_API_KEY）
    pass


class EmotionInfo(BaseModel):
    id: str
    label_zh: str
    description_zh: str


class AnalyzeEmotionResponse(BaseModel):
    emotion: EmotionInfo
    confidence: float


class RecommendPlaceRequest(BaseModel):
    emotion_id: str
    city: Optional[str] = None
    count: int = 1


class Place(BaseModel):
    id: str
    name: str
    city: str
    distance_km: float
    tags: List[str]
    emotion_tags: List[str]
    image_url: str
    description: str


class RecommendPlaceResponse(BaseModel):
    emotion: EmotionInfo
    places: List[Place]


EMOTIONS: List[EmotionInfo] = [
    EmotionInfo(
        id="happy",
        label_zh="愉悦 · 活力",
        description_zh="音乐节奏感强、能量高，适合热闹商圈、夜市、运动等场景。",
    ),
    EmotionInfo(
        id="relaxed",
        label_zh="放松 · 小清新",
        description_zh="旋律舒缓、音色柔和，适合咖啡馆、书店、河畔步道等安静场所。",
    ),
    EmotionInfo(
        id="melancholy",
        label_zh="略丧 · 文艺",
        description_zh="情绪偏淡或略丧，适合夜景、江边长椅、安静咖啡馆等自我消化情绪的地方。",
    ),
    EmotionInfo(
        id="energetic",
        label_zh="紧张 · 兴奋",
        description_zh="情绪张力大、节奏紧凑，适合 KTV、剧本杀、密室逃脱等释放压力的活动。",
    ),
]

EMOTION_INDEX = {e.id: e for e in EMOTIONS}


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def _extract_features_assumed(data: bytes) -> Dict[str, object]:
    """
    Demo 版本：按你的要求“先假设已提取 BPM 和音调”。
    这里提供一个轻量可复现的特征估计，避免完全固定导致情绪永远不变。
    后续你接入真正的 BPM/音高提取时，直接替换这个函数的返回即可。
    """
    if not data:
        return {"bpm": 110, "pitch_hint": "中等偏低", "energy": 0.35, "brightness": 0.4}

    # 0..1 的“能量/明亮度”粗略估计（不做哈希映射到情绪，只做特征摘要）
    sample = data[: 64 * 1024]
    mean = sum(sample) / len(sample)
    mad = sum(abs(b - mean) for b in sample) / len(sample)
    energy = _clamp(mad / 70.0, 0.0, 1.0)
    bright_ratio = _clamp(sum(1 for b in sample if b > 180) / len(sample), 0.0, 1.0)
    brightness = bright_ratio

    bpm = int(round(_clamp(70 + energy * 100 + brightness * 20, 70, 170)))
    pitch_hint = "偏高" if brightness > 0.55 else ("偏低" if brightness < 0.35 else "中等")
    return {"bpm": bpm, "pitch_hint": pitch_hint, "energy": round(energy, 3), "brightness": round(brightness, 3)}


@lru_cache(maxsize=1)
def _openai_client() -> OpenAI:
    # OpenAI 官方 Python SDK 默认读取环境变量 OPENAI_API_KEY
    # 不在代码里写死 key，避免泄漏
    return OpenAI()


def _ensure_openai_key_present() -> None:
    if not os.getenv("OPENAI_API_KEY"):
        raise HTTPException(
            status_code=500,
            detail="未检测到 OPENAI_API_KEY 环境变量，无法调用 GPT-4o。",
        )


def _gpt_pick_emotion(features: Dict[str, object]) -> Tuple[EmotionInfo, float]:
    """
    调用 GPT-4o，根据音乐特征选择一个 EmotionInfo（限制在既定集合里）。
    """
    _ensure_openai_key_present()
    client = _openai_client()

    emotions_payload = [
        {"id": e.id, "label_zh": e.label_zh, "description_zh": e.description_zh}
        for e in EMOTIONS
    ]

    messages = [
        {
            "role": "system",
            "content": (
                "你是车载音乐情绪识别助手。"
                "你必须只从给定的情绪候选集合中选择一个主导情绪，并返回严格 JSON。"
                "不要输出多余文字。"
            ),
        },
        {
            "role": "user",
            "content": json.dumps(
                {
                    "task": "根据音乐特征判断主导情绪",
                    "features": features,
                    "allowed_emotions": emotions_payload,
                    "output_schema": {
                        "id": "必须是 allowed_emotions 里的 id 之一",
                        "label_zh": "使用该 id 对应的 label_zh（可以原样）",
                        "description_zh": "用更有意境的中文短句描述此情绪（1-2 句）",
                        "confidence": "0~1 的浮点数，表示你对此判断的信心",
                    },
                },
                ensure_ascii=False,
            ),
        },
    ]

    resp = client.chat.completions.create(
        model="gpt-4o",
        messages=messages,
        temperature=0.35,
        response_format={"type": "json_object"},
        timeout=25,
    )

    content = (resp.choices[0].message.content or "").strip()
    try:
        obj = json.loads(content)
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"GPT 返回无法解析为 JSON: {e}")

    emotion_id = obj.get("id")
    if emotion_id not in EMOTION_INDEX:
        raise HTTPException(status_code=502, detail="GPT 返回的情绪 id 不在允许集合内")

    # label_zh/description_zh 允许 GPT 重新措辞，但 id 必须受控
    picked = EmotionInfo(
        id=emotion_id,
        label_zh=str(obj.get("label_zh") or EMOTION_INDEX[emotion_id].label_zh),
        description_zh=str(
            obj.get("description_zh") or EMOTION_INDEX[emotion_id].description_zh
        ),
    )
    conf_raw = obj.get("confidence", 0.7)
    try:
        conf = float(conf_raw)
    except Exception:
        conf = 0.7
    conf = _clamp(conf, 0.0, 1.0)
    return picked, conf


def _gpt_pick_places_with_copy(
    emotion: EmotionInfo, city: Optional[str], count: int, places: List[Place]
) -> List[Place]:
    """
    让 GPT 从 demo_places 中挑选地点，并写联觉感推荐语（覆盖 Place.description）。
    """
    _ensure_openai_key_present()
    client = _openai_client()

    # 给 GPT 一个“候选库”（尽量小，避免 token 浪费）
    candidates = [
        {
            "id": p.id,
            "name": p.name,
            "city": p.city,
            "distance_km": p.distance_km,
            "tags": p.tags,
            "emotion_tags": p.emotion_tags,
            "image_url": p.image_url,
        }
        for p in places
        if emotion.id in p.emotion_tags and (city is None or p.city == city)
    ]
    if not candidates:
        # 若城市过滤后为空，放宽城市限制
        candidates = [
            {
                "id": p.id,
                "name": p.name,
                "city": p.city,
                "distance_km": p.distance_km,
                "tags": p.tags,
                "emotion_tags": p.emotion_tags,
                "image_url": p.image_url,
            }
            for p in places
            if emotion.id in p.emotion_tags
        ]

    if not candidates:
        return []

    messages = [
        {
            "role": "system",
            "content": (
                "你是车载氛围推荐文案师。"
                "你必须从给定候选地点里挑选最多 N 个地点，并为每个地点写一段中文推荐语。"
                "推荐语要感性、有联觉（可用光线/气味/触感/声音隐喻），但不要矫情堆砌。"
                "输出必须是严格 JSON，不要输出多余文字。"
            ),
        },
        {
            "role": "user",
            "content": json.dumps(
                {
                    "task": "根据情绪挑选地点并生成联觉推荐语",
                    "emotion": {
                        "id": emotion.id,
                        "label_zh": emotion.label_zh,
                        "description_zh": emotion.description_zh,
                    },
                    "preferred_city": city,
                    "N": max(1, int(count)),
                    "candidates": candidates,
                    "constraints": [
                        "只能返回 candidates 里出现过的 id",
                        "每条推荐语 40~90 字左右，1 段即可",
                        "允许轻微提及距离/城市，但不要出现硬广告或夸张承诺",
                    ],
                    "output_schema": {
                        "places": [
                            {
                                "id": "候选地点 id",
                                "recommendation_zh": "联觉感推荐语（覆盖原描述）",
                            }
                        ]
                    },
                },
                ensure_ascii=False,
            ),
        },
    ]

    resp = client.chat.completions.create(
        model="gpt-4o",
        messages=messages,
        temperature=0.7,
        response_format={"type": "json_object"},
        timeout=35,
    )

    content = (resp.choices[0].message.content or "").strip()
    try:
        obj = json.loads(content)
    except Exception:
        obj = {}

    result = []
    id_to_place = {p.id: p for p in places}
    used = set()

    for item in (obj.get("places") or [])[: max(1, int(count))]:
        pid = item.get("id")
        if not pid or pid in used:
            continue
        base = id_to_place.get(pid)
        if not base:
            continue
        # 仍然确保情绪匹配（防止 GPT 越界）
        if emotion.id not in base.emotion_tags:
            continue
        if city is not None and base.city != city:
            # 城市偏好不强制，但优先；这里不拦截，让 GPT 选全国也能演示
            pass
        rec = str(item.get("recommendation_zh") or "").strip()
        if not rec:
            continue
        used.add(pid)
        # pydantic v1: 使用 copy(update=...)
        result.append(base.copy(update={"description": rec}))

    # 兜底：如果 GPT 没返回足够地点，补齐候选并给一段简易感性文案，保证演示不断
    if len(result) < max(1, int(count)):
        fallback_pool = [
            p
            for p in places
            if emotion.id in p.emotion_tags and p.id not in used and (city is None or p.city == city)
        ]
        for p in fallback_pool[: (max(1, int(count)) - len(result))]:
            rec = f"把音乐里那点{emotion.label_zh}留在路上：去{p.name}，让灯光和空气把你的心情慢慢调到合适的频率。"
            result.append(p.copy(update={"description": rec}))

    return result[: max(1, int(count))]


@lru_cache(maxsize=1)
def load_demo_places() -> List[Place]:
    json_path = DATA_DIR / "demo_places.json"
    if not json_path.exists():
        raise RuntimeError(f"demo_places.json not found at {json_path}")
    with json_path.open("r", encoding="utf-8") as f:
        raw = json.load(f)
    places = [Place(**item) for item in raw]
    return places


def filter_places(
    emotion_id: str, city: Optional[str], count: int
) -> List[Place]:
    all_places = load_demo_places()
    candidates = [
        p
        for p in all_places
        if emotion_id in p.emotion_tags
        and (city is None or p.city == city)
    ]
    if not candidates:
        # 如果城市过滤后为空，则忽略城市再试一次
        candidates = [
            p for p in all_places if emotion_id in p.emotion_tags
        ]
    if not candidates:
        return []
    # 为了演示稳定性，用伪随机但可复现的方式选取
    # 这里仅仅从前 count 个取，后续可以根据距离等排序
    return candidates[: max(1, count)]


app = FastAPI(title="Music Emotion to Place Demo API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/emotions", response_model=List[EmotionInfo])
async def list_emotions() -> List[EmotionInfo]:
    """前端可调用该接口获得所有支持的情绪标签与文案。"""
    return EMOTIONS


@app.post("/analyze_emotion", response_model=AnalyzeEmotionResponse)
async def analyze_emotion(file: UploadFile = File(...)) -> AnalyzeEmotionResponse:
    """
    接收一个短音频片段（5～10 秒），输出一个主导情绪标签。
    当前版本：调用 GPT-4o，根据（假设已提取的）BPM/音调等特征输出情绪标签。
    """
    try:
        data = await file.read()
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"无法读取音频: {e}")

    features = _extract_features_assumed(data)
    started = time.time()
    emotion, confidence = _gpt_pick_emotion(features)
    # 给一点点服务端侧“响应耗时”影响的轻微修正，但仍保持 0..1
    elapsed = time.time() - started
    confidence = _clamp(confidence - _clamp(elapsed / 60.0, 0.0, 0.08), 0.0, 1.0)

    return AnalyzeEmotionResponse(emotion=emotion, confidence=confidence)


@app.post("/recommend_place", response_model=RecommendPlaceResponse)
async def recommend_place(
    req: RecommendPlaceRequest,
) -> RecommendPlaceResponse:
    if req.emotion_id not in EMOTION_INDEX:
        raise HTTPException(status_code=400, detail="未知的情绪标签")

    # 先按规则拿到候选，再让 GPT 写“联觉感”推荐语并做最终挑选
    base_candidates = filter_places(req.emotion_id, req.city, max(3, req.count * 3))
    if not base_candidates:
        raise HTTPException(status_code=404, detail="当前情绪暂无可用地点推荐")

    emotion = EMOTION_INDEX[req.emotion_id]
    places = _gpt_pick_places_with_copy(emotion, req.city, req.count, load_demo_places())
    if not places:
        # GPT 或候选异常时兜底回规则候选
        places = base_candidates[: max(1, req.count)]

    return RecommendPlaceResponse(
        emotion=emotion, places=places
    )


@app.get("/")
async def health_check() -> dict:
    return {"status": "ok", "message": "music-emotion-to-location backend running"}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
    )

