from __future__ import annotations

import hashlib
from functools import lru_cache
from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import numpy as np
import json


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"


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


def _choose_emotion_from_bytes(data: bytes) -> EmotionInfo:
    """
    极简“模型”：对音频字节做哈希，根据结果在情绪集合中做一个稳定映射。
    这样同一段音频每次都会得到相同情绪，便于 Demo 演示。
    """
    if not data:
        # 默认给一个中性的放松场景
        return EMOTION_INDEX["relaxed"]
    digest = hashlib.sha256(data[:4096]).digest()
    value = int.from_bytes(digest[:4], "big")
    idx = value % len(EMOTIONS)
    return EMOTIONS[idx]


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
    Demo 版本使用字节哈希做稳定映射，后续可替换为真正的预训练模型。
    """
    try:
        data = await file.read()
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"无法读取音频: {e}")

    emotion = _choose_emotion_from_bytes(data)
    # Demo 中给一个固定置信度；若接入真实模型，可返回模型概率
    confidence = float(np.clip(0.75 + len(data) / (1024 * 1024 * 10), 0.5, 0.98))

    return AnalyzeEmotionResponse(emotion=emotion, confidence=confidence)


@app.post("/recommend_place", response_model=RecommendPlaceResponse)
async def recommend_place(
    req: RecommendPlaceRequest,
) -> RecommendPlaceResponse:
    if req.emotion_id not in EMOTION_INDEX:
        raise HTTPException(status_code=400, detail="未知的情绪标签")

    places = filter_places(req.emotion_id, req.city, req.count)
    if not places:
        raise HTTPException(status_code=404, detail="当前情绪暂无可用地点推荐")

    return RecommendPlaceResponse(
        emotion=EMOTION_INDEX[req.emotion_id], places=places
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

