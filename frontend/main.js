const BACKEND_BASE = "http://localhost:8000";
const CITY = "上海";
const SAMPLE_INTERVAL_MS = 8000;

const backendStatusDot = document.getElementById("backend-status-dot");
const backendStatusText = document.getElementById("backend-status-text");
const recordingLabel = document.getElementById("recording-label");
const emotionLabel = document.getElementById("emotion-label");
const emotionDesc = document.getElementById("emotion-desc");
const toggleRecordBtn = document.getElementById("toggle-record-btn");
const audioVisualizer = document.getElementById("audio-visualizer");
const mockEmotionSelect = document.getElementById("mock-emotion-select");
const triggerMockRecommendBtn = document.getElementById(
  "trigger-mock-recommend"
);
const placeCard = document.getElementById("place-card");
const btnLike = document.getElementById("btn-like");
const btnNext = document.getElementById("btn-next");
const btnLater = document.getElementById("btn-later");
const navPanel = document.getElementById("nav-panel");
const navDestination = document.getElementById("nav-destination");
const navMeta = document.getElementById("nav-meta");
const footerLog = document.getElementById("footer-log");

let mediaStream = null;
let mediaRecorder = null;
let recording = false;
let currentEmotion = null;
let currentPlaceIndex = 0;
let currentEmotionPlaces = [];
let emotionsMap = {};

function logToFooter(message) {
  const span = document.createElement("span");
  span.className = "footer-log-item";
  span.innerHTML = `<span class="footer-log-dot"></span><span>${message}</span>`;
  footerLog.textContent = "";
  footerLog.appendChild(span);
}

async function checkBackend() {
  try {
    const res = await fetch(`${BACKEND_BASE}/`);
    if (!res.ok) throw new Error("bad status");
    backendStatusDot.classList.add("status-dot--ok");
    backendStatusText.textContent = "后端连接正常";
    logToFooter("后端已连接");
    await loadEmotions();
  } catch (e) {
    backendStatusDot.classList.add("status-dot--error");
    backendStatusText.textContent = "后端不可用，请确认已启动 FastAPI";
    logToFooter("后端连接失败");
  }
}

async function loadEmotions() {
  try {
    const res = await fetch(`${BACKEND_BASE}/emotions`);
    const data = await res.json();
    emotionsMap = {};
    mockEmotionSelect.innerHTML =
      '<option value="">跟随真实音频</option>';
    data.forEach((e) => {
      emotionsMap[e.id] = e;
      const opt = document.createElement("option");
      opt.value = e.id;
      opt.textContent = e.label_zh;
      mockEmotionSelect.appendChild(opt);
    });
  } catch (e) {
    console.error("加载情绪标签失败", e);
  }
}

async function startRecording() {
  if (recording) return;
  try {
    mediaStream = await navigator.mediaDevices.getUserMedia({ audio: true });
    mediaRecorder = new MediaRecorder(mediaStream, {
      mimeType: "audio/webm",
    });
  } catch (e) {
    alert("无法获取麦克风权限，请检查浏览器设置。");
    return;
  }

  recording = true;
  recordingLabel.textContent = "正在聆听你的音乐…";
  toggleRecordBtn.textContent = "停止感知";
  audioVisualizer.classList.add("listening");
  logToFooter("开始录音采样");

  mediaRecorder.addEventListener("dataavailable", async (event) => {
    if (!recording) return;
    const blob = event.data;
    if (blob && blob.size > 0) {
      await handleAudioChunk(blob);
    }
  });

  mediaRecorder.start();

  const intervalId = setInterval(() => {
    if (!recording || !mediaRecorder) {
      clearInterval(intervalId);
      return;
    }
    if (mediaRecorder.state === "recording") {
      mediaRecorder.requestData();
    }
  }, SAMPLE_INTERVAL_MS);
}

function stopRecording() {
  if (!recording) return;
  recording = false;
  toggleRecordBtn.textContent = "开始感知音乐";
  recordingLabel.textContent = "音乐感知已暂停";
  audioVisualizer.classList.remove("listening");
  logToFooter("已停止录音采样");

  if (mediaRecorder) {
    mediaRecorder.stop();
    mediaRecorder = null;
  }
  if (mediaStream) {
    mediaStream.getTracks().forEach((t) => t.stop());
    mediaStream = null;
  }
}

async function handleAudioChunk(blob) {
  const formData = new FormData();
  formData.append("file", blob, "chunk.webm");
  try {
    const res = await fetch(`${BACKEND_BASE}/analyze_emotion`, {
      method: "POST",
      body: formData,
    });
    if (!res.ok) throw new Error("analyze failed");
    const data = await res.json();
    currentEmotion = data.emotion;
    updateEmotionUI(data);
    await fetchPlaceRecommendation(data.emotion.id);
  } catch (e) {
    console.error("分析情绪失败", e);
    backendStatusDot.classList.add("status-dot--error");
    backendStatusText.textContent = "情绪分析失败，请检查后端日志";
    logToFooter("情绪分析失败");
  }
}

function updateEmotionUI(analyzeResult) {
  const { emotion, confidence } = analyzeResult;
  const pct = Math.round(confidence * 100);
  emotionLabel.textContent = `当前氛围：${emotion.label_zh}`;
  emotionDesc.textContent = `${emotion.description_zh}（置信度约 ${pct}%）`;
  logToFooter(`检测到情绪：${emotion.label_zh}`);
}

async function fetchPlaceRecommendation(emotionId) {
  try {
    const res = await fetch(`${BACKEND_BASE}/recommend_place`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
      },
      body: JSON.stringify({
        emotion_id: emotionId,
        city: CITY,
        count: 3,
      }),
    });
    if (!res.ok) throw new Error("recommend failed");
    const data = await res.json();
    currentEmotionPlaces = data.places || [];
    currentPlaceIndex = 0;
    if (currentEmotionPlaces.length > 0) {
      showPlace(currentEmotionPlaces[0], data.emotion);
    }
  } catch (e) {
    console.error("获取推荐地点失败", e);
    logToFooter("获取推荐地点失败");
  }
}

function showPlace(place, emotion) {
  placeCard.classList.remove("place-card--empty");
  placeCard.innerHTML = "";

  const imageDiv = document.createElement("div");
  imageDiv.className = "place-card__image";
  imageDiv.style.backgroundImage = `url('${place.image_url}')`;

  const badge = document.createElement("div");
  badge.className = "place-card__image-badge";
  badge.textContent = "为当前音乐氛围挑选";

  const emoBadge = document.createElement("div");
  emoBadge.className = "place-card__image-emotion";
  emoBadge.textContent = emotion.label_zh;

  imageDiv.appendChild(badge);
  imageDiv.appendChild(emoBadge);

  const metaDiv = document.createElement("div");
  metaDiv.className = "place-card__meta";
  const title = document.createElement("div");
  title.className = "place-card__title";
  title.textContent = place.name;

  const city = document.createElement("div");
  city.className = "place-card__city";
  city.textContent = `${place.city}`;

  const distance = document.createElement("div");
  distance.className = "place-card__distance";
  distance.textContent = `距你约 ${place.distance_km.toFixed(1)} 公里`;

  const desc = document.createElement("div");
  desc.className = "place-card__desc";
  desc.textContent = place.description;

  const tagsDiv = document.createElement("div");
  tagsDiv.className = "place-card__tags";
  place.tags.forEach((tag) => {
    const span = document.createElement("span");
    span.className = "tag";
    span.textContent = tag;
    tagsDiv.appendChild(span);
  });

  metaDiv.appendChild(title);
  metaDiv.appendChild(city);
  metaDiv.appendChild(distance);
  metaDiv.appendChild(desc);
  metaDiv.appendChild(tagsDiv);

  placeCard.appendChild(imageDiv);
  placeCard.appendChild(metaDiv);

  btnLike.disabled = false;
  btnNext.disabled = currentEmotionPlaces.length <= 1;
  btnLater.disabled = false;
  navPanel.classList.add("hidden");

  navDestination.textContent = place.name;
  navMeta.textContent = `预计车程约 ${Math.max(
    8,
    Math.round(place.distance_km * 10)
  )} 分钟 · 当前城市 ${place.city}`;

  logToFooter(`已为情绪推荐地点：${place.name}`);
}

function showNextPlace() {
  if (!currentEmotionPlaces.length) return;
  currentPlaceIndex = (currentPlaceIndex + 1) % currentEmotionPlaces.length;
  showPlace(currentEmotionPlaces[currentPlaceIndex], currentEmotion);
}

function handleWantToGo() {
  if (!currentEmotionPlaces.length) return;
  navPanel.classList.remove("hidden");
  logToFooter("模拟导航已开启");
}

function handleLater() {
  navPanel.classList.add("hidden");
  logToFooter("已收起当前推荐");
}

async function triggerMockRecommend() {
  const selected = mockEmotionSelect.value;
  if (!selected) {
    if (!currentEmotion) {
      alert("请先让系统根据真实音乐感知一次情绪，或从下拉框中选择一个模拟情绪。");
      return;
    }
    await fetchPlaceRecommendation(currentEmotion.id);
    return;
  }
  const emo = emotionsMap[selected];
  if (emo) {
    currentEmotion = emo;
    updateEmotionUI({ emotion: emo, confidence: 0.9 });
    await fetchPlaceRecommendation(emo.id);
  }
}

toggleRecordBtn.addEventListener("click", () => {
  if (recording) {
    stopRecording();
  } else {
    startRecording();
  }
});

btnLike.addEventListener("click", handleWantToGo);
btnNext.addEventListener("click", showNextPlace);
btnLater.addEventListener("click", handleLater);
triggerMockRecommendBtn.addEventListener("click", triggerMockRecommend);

checkBackend();

