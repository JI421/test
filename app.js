const MODEL_PATH = "best.onnx";
const MODEL_SIZE = 640;
const CONF_THRESHOLD = 0.75; // 可依實測調整信心度（若還是誤測可調高到 0.80）
const TRIGGER_FRAMES = 10;    // 必須「連續 5 幀」都偵測到手勢才觸發
const COOLDOWN_MS = 3000;    // 錄完/存完後冷卻 3 秒

let hitFrames = 0;           // 目前連續偵測到的幀數
let lastFinishTime = 0;      // 上次完成的時間

const video = document.getElementById("video");
const overlay = document.getElementById("overlay");
const ctx = overlay.getContext("2d");
const statusEl = document.getElementById("status");
const countdownEl = document.getElementById("countdown");
const startBtn = document.getElementById("startBtn");
const switchCamBtn = document.getElementById("switchCamBtn");
const resultBox = document.getElementById("resultBox");
const gifPreview = document.getElementById("gifPreview");
const downloadLink = document.getElementById("downloadLink");

let session = null;
let stream = null;
let facingMode = "user"; // user=前鏡頭, environment=後鏡頭
let isRunning = false;

// 狀態機：IDLE | COUNTDOWN | RECORDING | GENERATING
let appState = "IDLE";
let countdownEnd = 0;
let recordEnd = 0;
let lastFrameTime = 0;
let gif = null;

// 隱藏用的畫布，用來縮放影像給 YOLO 推論
const procCanvas = document.createElement("canvas");
procCanvas.width = MODEL_SIZE;
procCanvas.height = MODEL_SIZE;
const procCtx = procCanvas.getContext("2d", { willReadFrequently: true });

// 1. 載入 ONNX 模型
async function loadModel() {
  try {
    session = await ort.InferenceSession.create(MODEL_PATH, {
      executionProviders: ["wasm"],
    });
    statusEl.textContent = "✅ 模型載入成功！請點擊啟動攝影機";
    startBtn.disabled = false;
  } catch (err) {
    statusEl.textContent = "❌ 模型載入失敗：" + err.message;
  }
}

// 2. 開啟手機相機
async function startCamera() {
  if (stream) {
    stream.getTracks().forEach((t) => t.stop());
  }
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: facingMode },
      audio: false,
    });
    video.srcObject = stream;
    await video.play();
    overlay.width = video.videoWidth;
    overlay.height = video.videoHeight;
    switchCamBtn.style.display = "inline-block";
    startBtn.style.display = "none";
    statusEl.textContent = "等待手勢中，請比出 start 手勢";
    if (!isRunning) {
      isRunning = true;
      requestAnimationFrame(loop);
    }
  } catch (err) {
    statusEl.textContent = "❌ 無法開啟攝影機：" + err.message;
  }
}

// 3. 影像前處理（轉成 [1, 3, 640, 640] Tensor）
function preprocess() {
  procCtx.drawImage(video, 0, 0, MODEL_SIZE, MODEL_SIZE);
  const imageData = procCtx.getImageData(0, 0, MODEL_SIZE, MODEL_SIZE).data;
  const float32Data = new Float32Array(3 * MODEL_SIZE * MODEL_SIZE);
  const area = MODEL_SIZE * MODEL_SIZE;

  for (let i = 0; i < area; i++) {
    float32Data[i] = imageData[i * 4] / 255.0;               // R
    float32Data[area + i] = imageData[i * 4 + 1] / 255.0;    // G
    float32Data[2 * area + i] = imageData[i * 4 + 2] / 255.0; // B
  }
  return new ort.Tensor("float32", float32Data, [1, 3, MODEL_SIZE, MODEL_SIZE]);
}

// 4. YOLOv8 偵測邏輯
async function detectStartGesture() {
  const tensor = preprocess();
  const feeds = { [session.inputNames[0]]: tensor };
  const results = await session.run(feeds);
  const output = results[session.outputNames[0]];
  const data = output.data;
  const dims = output.dims; // 通常為 [1, 4 + num_classes, 8400]

  const numAnchors = dims[2];
  const numRows = dims[1];
  let bestScore = 0;
  let bestBox = null;

  for (let i = 0; i < numAnchors; i++) {
    for (let c = 4; c < numRows; c++) {
      const score = data[c * numAnchors + i];
      if (score > bestScore) {
        bestScore = score;
        const cx = data[0 * numAnchors + i];
        const cy = data[1 * numAnchors + i];
        const w = data[2 * numAnchors + i];
        const h = data[3 * numAnchors + i];
        bestBox = { cx, cy, w, h, score };
      }
    }
  }

  ctx.clearRect(0, 0, overlay.width, overlay.height);

  const wRatio = bestBox ? bestBox.w / MODEL_SIZE : 0;
  const hRatio = bestBox ? bestBox.h / MODEL_SIZE : 0;
  const isValidSize = wRatio >= 0.12 && wRatio <= 0.75 && hRatio >= 0.12 && hRatio <= 0.75;

  if (bestBox && bestBox.score >= CONF_THRESHOLD && isValidSize) {
    // 畫出偵測框
    const scaleX = overlay.width / MODEL_SIZE;
    const scaleY = overlay.height / MODEL_SIZE;
    const x = (bestBox.cx - bestBox.w / 2) * scaleX;
    const y = (bestBox.cy - bestBox.h / 2) * scaleY;
    const w = bestBox.w * scaleX;
    const h = bestBox.h * scaleY;

    ctx.strokeStyle = "#00ff00";
    ctx.lineWidth = 4;
    ctx.strokeRect(x, y, w, h);
    ctx.fillStyle = "#00ff00";
    ctx.font = "bold 20px sans-serif";
    ctx.fillText(`start (${bestBox.score.toFixed(2)})`, x, Math.max(y - 8, 20));
    return true;
  }
  return false;
}

// 5. 初始化 gif.js（使用 Blob Worker 避免跨域錯誤）
async function createGifInstance() {
  const workerRes = await fetch("https://cdn.jsdelivr.net/npm/gif.js@0.2.0/dist/gif.worker.js");
  const workerBlob = await workerRes.blob();
  const workerUrl = URL.createObjectURL(workerBlob);

  return new GIF({
    workers: 2,
    quality: 10,
    width: 320,
    height: Math.round((320 * video.videoHeight) / video.videoWidth),
    workerScript: workerUrl,
  });
}

// 6. 主迴圈
async function loop(now) {
  if (!isRunning) return;

  if (appState === "IDLE") {
    // 檢查是否在冷卻時間內
    const elapsed = Date.now() - lastFinishTime;
    if (lastFinishTime > 0 && elapsed < COOLDOWN_MS) {
      ctx.clearRect(0, 0, overlay.width, overlay.height);
      hitFrames = 0;
      const remainCooldown = Math.ceil((COOLDOWN_MS - elapsed) / 1000);
      statusEl.textContent = `✅ 完成！冷卻中 (${remainCooldown}s)... 可先下載 GIF`;
    } else {
      const detected = await detectStartGesture();
      if (detected) {
        hitFrames++;
        statusEl.textContent = `偵測到手勢... (${hitFrames}/${TRIGGER_FRAMES})`;
        if (hitFrames >= TRIGGER_FRAMES) {
          hitFrames = 0;
          appState = "COUNTDOWN";
          countdownEnd = now + 2000; // 倒數 2 秒
          statusEl.textContent = "偵測到 start 手勢！準備倒數...";
          resultBox.style.display = "none";
        }
      } else {
        hitFrames = 0; // 中間沒偵測到就歸零，防止誤觸
        if (lastFinishTime > 0) {
          statusEl.textContent = "等待手勢中，可再次比出 start 手勢重拍";
        } else {
          statusEl.textContent = "等待手勢中，請比出 start 手勢";
        }
      }
    }
  } else if (appState === "COUNTDOWN") {
    ctx.clearRect(0, 0, overlay.width, overlay.height);
    const remain = (countdownEnd - now) / 1000;
    if (remain > 0) {
      countdownEl.textContent = remain.toFixed(1);
    } else {
      countdownEl.textContent = "REC";
      appState = "RECORDING";
      recordEnd = now + 3000; // 錄影 3 秒
      lastFrameTime = 0;
      statusEl.textContent = "🔴 錄影中...";
      gif = await createGifInstance();
    }
  } else if (appState === "RECORDING") {
    const remain = (recordEnd - now) / 1000;
    if (remain > 0) {
      countdownEl.textContent = `REC ${remain.toFixed(1)}s`;
      // 每 150ms 擷取一幀
      if (now - lastFrameTime >= 150) {
        lastFrameTime = now;
        const frameCanvas = document.createElement("canvas");
        frameCanvas.width = 320;
        frameCanvas.height = Math.round((320 * video.videoHeight) / video.videoWidth);
        frameCanvas.getContext("2d").drawImage(video, 0, 0, frameCanvas.width, frameCanvas.height);
        gif.addFrame(frameCanvas, { delay: 150, copy: true });
      }
    } else {
      countdownEl.textContent = "";
      appState = "GENERATING"; // 🔒 鎖定：合成 GIF 期間停止偵測
      hitFrames = 0;
      ctx.clearRect(0, 0, overlay.width, overlay.height);
      statusEl.textContent = "⏳ 正在合成 GIF，暫停手勢偵測...";
      gif.on("finished", (blob) => {
        const url = URL.createObjectURL(blob);
        gifPreview.src = url;
        downloadLink.href = url;
        resultBox.style.display = "block";
        lastFinishTime = Date.now(); // 🔓 開始計算 3 秒冷卻
        appState = "IDLE";
      });
      gif.render();
    }
  } else if (appState === "GENERATING") {
    // 合成與儲存期間什麼都不做，確保完全不跑模型
    ctx.clearRect(0, 0, overlay.width, overlay.height);
  }

  requestAnimationFrame(loop);
}

startBtn.addEventListener("click", startCamera);
switchCamBtn.addEventListener("click", () => {
  facingMode = facingMode === "user" ? "environment" : "user";
  startCamera();
});

loadModel();
