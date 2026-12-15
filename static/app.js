import {
  FilesetResolver,
  HandLandmarker,
} from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/vision_bundle.mjs";

const HAND_CONNECTIONS = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16],
  [13, 17], [17, 18], [18, 19], [19, 20],
  [0, 17],
];

const els = {
  webcam: document.getElementById("webcam"),
  overlay: document.getElementById("overlayCanvas"),
  cropCanvas: document.getElementById("cropCanvas"),
  toggleCameraBtn: document.getElementById("toggleCameraBtn"),
  testImageBtn: document.getElementById("testImageBtn"),
  testImageInput: document.getElementById("testImageInput"),
  mirrorPreview: document.getElementById("mirrorPreview"),
  mirrorCrop: document.getElementById("mirrorCrop"),
  manualBoxMode: document.getElementById("manualBoxMode"),
  handBadge: document.getElementById("handBadge"),
  wsStatus: document.getElementById("wsStatus"),
  backendStatus: document.getElementById("backendStatus"),
  latencyStatus: document.getElementById("latencyStatus"),
  statusDot: document.getElementById("statusDot"),
  alertBanner: document.getElementById("alertBanner"),
  predictedLetter: document.getElementById("predictedLetter"),
  confidenceText: document.getElementById("confidenceText"),
  confidenceBar: document.getElementById("confidenceBar"),
  dwellText: document.getElementById("dwellText"),
  dwellBar: document.getElementById("dwellBar"),
  top3List: document.getElementById("top3List"),
  sentenceBox: document.getElementById("sentenceBox"),
  spaceBtn: document.getElementById("spaceBtn"),
  backspaceBtn: document.getElementById("backspaceBtn"),
  clearBtn: document.getElementById("clearBtn"),
  copyBtn: document.getElementById("copyBtn"),
  speakBtn: document.getElementById("speakBtn"),
  padSlider: document.getElementById("padSlider"),
  confSlider: document.getElementById("confSlider"),
  dwellSlider: document.getElementById("dwellSlider"),
  fpsSlider: document.getElementById("fpsSlider"),
  padValue: document.getElementById("padValue"),
  confValue: document.getElementById("confValue"),
  dwellValue: document.getElementById("dwellValue"),
  fpsValue: document.getElementById("fpsValue"),
};

const overlayCtx = els.overlay.getContext("2d");
const cropCtx = els.cropCanvas.getContext("2d");

let handLandmarker = null;
let mediaStream = null;
let socket = null;
let running = false;
let rafId = null;
let lastSentAt = 0;
let inFlight = false;
let lastVideoTime = -1;
let wasHandPresent = false;

function showAlert(msg) {
  if (!msg) {
    els.alertBanner.classList.add("hidden");
    els.alertBanner.textContent = "";
    return;
  }
  els.alertBanner.textContent = msg;
  els.alertBanner.classList.remove("hidden");
}

function updateMirrorClasses() {
  const mirrored = els.mirrorPreview.checked;
  els.webcam.classList.toggle("mirrored", mirrored);
  els.overlay.classList.toggle("mirrored", mirrored);
}

async function checkHealth() {
  try {
    const res = await fetch("/api/health");
    const data = await res.json();
    if (data.ready) {
      els.backendStatus.textContent = `Model: ${data.backend.toUpperCase()}`;
      els.backendStatus.className = "pill ok";
      els.statusDot.classList.add("online");
      showAlert("");
    } else {
      els.backendStatus.textContent = "Model: Missing weights";
      els.backendStatus.className = "pill err";
      showAlert(data.error || "Place best_eff.pt inside models/ and restart.");
    }
  } catch (err) {
    els.backendStatus.textContent = "Model: Offline";
    els.backendStatus.className = "pill err";
    showAlert("Cannot reach FastAPI server.");
  }
}

async function initMediaPipe() {
  if (handLandmarker) return handLandmarker;

  els.handBadge.textContent = "Loading Hand Tracker…";
  const vision = await FilesetResolver.forVisionTasks(
    "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm"
  );

  handLandmarker = await HandLandmarker.createFromOptions(vision, {
    baseOptions: {
      modelAssetPath:
        "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
      delegate: "GPU",
    },
    runningMode: "VIDEO",
    numHands: 2,
    minHandDetectionConfidence: 0.45,
    minHandPresenceConfidence: 0.45,
    minTrackingConfidence: 0.45,
  });

  return handLandmarker;
}

function connectWebSocket() {
  if (socket && socket.readyState === WebSocket.OPEN) return;

  const proto = window.location.protocol === "https:" ? "wss" : "ws";
  socket = new WebSocket(`${proto}://${window.location.host}/ws/predict`);
  socket.binaryType = "arraybuffer";

  socket.onopen = () => {
    els.wsStatus.textContent = "WS: Connected";
    els.wsStatus.className = "pill ok";
    sendConfig();
  };

  socket.onclose = () => {
    els.wsStatus.textContent = "WS: Disconnected";
    els.wsStatus.className = "pill err";
    inFlight = false;
  };

  socket.onerror = () => {
    els.wsStatus.textContent = "WS: Error";
    els.wsStatus.className = "pill err";
    inFlight = false;
  };

  socket.onmessage = (event) => {
    inFlight = false;
    const msg = JSON.parse(event.data);

    if (msg.type === "error") {
      showAlert(msg.message);
      return;
    }

    if (msg.type === "idle") {
      resetPredictionUI();
      return;
    }

    if (msg.type === "prediction") {
      renderPrediction(msg);
    }
  };
}

function sendConfig() {
  if (!socket || socket.readyState !== WebSocket.OPEN) return;
  socket.send(
    JSON.stringify({
      type: "config",
      confidence_threshold: Number(els.confSlider.value) / 100,
      dwell_frames: Number(els.dwellSlider.value),
    })
  );
}

function resetPredictionUI() {
  els.predictedLetter.textContent = "—";
  els.confidenceText.textContent = "0%";
  els.confidenceBar.style.width = "0%";
  els.dwellText.textContent = "0%";
  els.dwellBar.style.width = "0%";
  els.top3List.innerHTML = `<span class="top3-empty">Show your hand to the camera…</span>`;
}

function renderPrediction(msg) {
  const displayLabel = msg.smoothed_label || `${msg.raw_label}?`;
  const confPct = Math.round((msg.smoothed_label ? msg.smoothed_confidence : msg.raw_confidence) * 100);
  const dwellPct = Math.round(msg.dwell_progress * 100);

  els.predictedLetter.textContent = displayLabel;
  els.confidenceText.textContent = `${confPct}%`;
  els.confidenceBar.style.width = `${confPct}%`;
  els.dwellText.textContent = `${dwellPct}%`;
  els.dwellBar.style.width = `${dwellPct}%`;
  els.latencyStatus.textContent = `Latency: ${msg.latency_ms} ms`;

  els.top3List.innerHTML = msg.top3
    .map(
      (item) =>
        `<span class="top3-chip">${item.label}: ${Math.round(item.confidence * 100)}%</span>`
    )
    .join("");

  if (msg.committed_letter) {
    els.sentenceBox.value += msg.committed_letter;
  }
}

function drawLandmarksAndComputeSquareBox(allHandLandmarks, vw, vh) {
  let minX = 1;
  let minY = 1;
  let maxX = 0;
  let maxY = 0;

  for (const landmarks of allHandLandmarks) {
    for (const lm of landmarks) {
      if (lm.x < minX) minX = lm.x;
      if (lm.y < minY) minY = lm.y;
      if (lm.x > maxX) maxX = lm.x;
      if (lm.y > maxY) maxY = lm.y;
    }

    // Draw hand skeleton
    overlayCtx.lineWidth = 2.5;
    overlayCtx.strokeStyle = "#4f8cff";
    for (const [startIdx, endIdx] of HAND_CONNECTIONS) {
      const a = landmarks[startIdx];
      const b = landmarks[endIdx];
      overlayCtx.beginPath();
      overlayCtx.moveTo(a.x * vw, a.y * vh);
      overlayCtx.lineTo(b.x * vw, b.y * vh);
      overlayCtx.stroke();
    }

    overlayCtx.fillStyle = "#22c55e";
    for (const lm of landmarks) {
      overlayCtx.beginPath();
      overlayCtx.arc(lm.x * vw, lm.y * vh, 4, 0, Math.PI * 2);
      overlayCtx.fill();
    }
  }

  const boxW = (maxX - minX) * vw;
  const boxH = (maxY - minY) * vh;
  const padRatio = Number(els.padSlider.value) / 100;
  const side = Math.max(boxW, boxH) * (1 + padRatio * 2);
  const clampedSide = Math.min(side, vw, vh);

  const cx = ((minX + maxX) / 2) * vw;
  const cy = ((minY + maxY) / 2) * vh;

  const sx = Math.max(0, Math.min(vw - clampedSide, cx - clampedSide / 2));
  const sy = Math.max(0, Math.min(vh - clampedSide, cy - clampedSide / 2));

  overlayCtx.lineWidth = 3;
  overlayCtx.strokeStyle = "#22c55e";
  overlayCtx.strokeRect(sx, sy, clampedSide, clampedSide);

  return { sx, sy, side: clampedSide };
}

function getManualCenterBox(vw, vh) {
  const side = Math.min(vw, vh) * 0.82;
  const sx = (vw - side) / 2;
  const sy = (vh - side) / 2;

  overlayCtx.lineWidth = 3;
  overlayCtx.setLineDash([8, 6]);
  overlayCtx.strokeStyle = "#f59e0b";
  overlayCtx.strokeRect(sx, sy, side, side);
  overlayCtx.setLineDash([]);

  return { sx, sy, side };
}

function cropAndSendFrame(box) {
  const now = performance.now();
  const minInterval = 1000 / Number(els.fpsSlider.value);

  if (now - lastSentAt < minInterval || inFlight) return;
  if (!socket || socket.readyState !== WebSocket.OPEN) return;

  cropCtx.save();
  cropCtx.clearRect(0, 0, 224, 224);
  if (els.mirrorCrop.checked) {
    cropCtx.translate(224, 0);
    cropCtx.scale(-1, 1);
  }
  cropCtx.drawImage(
    els.webcam,
    box.sx,
    box.sy,
    box.side,
    box.side,
    0,
    0,
    224,
    224
  );
  cropCtx.restore();

  lastSentAt = now;
  inFlight = true;

  els.cropCanvas.toBlob(
    (blob) => {
      if (!blob || !socket || socket.readyState !== WebSocket.OPEN) {
        inFlight = false;
        return;
      }
      blob.arrayBuffer().then((buf) => {
        if (socket && socket.readyState === WebSocket.OPEN) {
          socket.send(buf);
        } else {
          inFlight = false;
        }
      });
    },
    "image/jpeg",
    0.8
  );
}

function loop() {
  if (!running) return;

  const video = els.webcam;
  if (video.readyState >= 2 && video.currentTime !== lastVideoTime) {
    lastVideoTime = video.currentTime;
    const vw = video.videoWidth;
    const vh = video.videoHeight;

    if (els.overlay.width !== vw || els.overlay.height !== vh) {
      els.overlay.width = vw;
      els.overlay.height = vh;
    }

    overlayCtx.clearRect(0, 0, vw, vh);

    let cropBox = null;
    if (els.manualBoxMode.checked || !handLandmarker) {
      els.handBadge.textContent = "Center Box Mode";
      cropBox = getManualCenterBox(vw, vh);
    } else {
      const results = handLandmarker.detectForVideo(video, performance.now());
      if (results.landmarks && results.landmarks.length > 0) {
        wasHandPresent = true;
        const count = results.landmarks.length;
        els.handBadge.textContent = count === 2 ? "2 Hands Detected" : "1 Hand Detected";
        cropBox = drawLandmarksAndComputeSquareBox(results.landmarks, vw, vh);
      } else {
        els.handBadge.textContent = "No Hand Detected";
        if (wasHandPresent) {
          wasHandPresent = false;
          if (socket && socket.readyState === WebSocket.OPEN) {
            socket.send(JSON.stringify({ type: "no_hand" }));
          }
          resetPredictionUI();
        }
      }
    }

    if (cropBox) {
      cropAndSendFrame(cropBox);
    }
  }

  rafId = requestAnimationFrame(loop);
}

async function startCamera() {
  try {
    mediaStream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: "user" },
      audio: false,
    });
    els.webcam.srcObject = mediaStream;
    await els.webcam.play();

    connectWebSocket();

    if (!els.manualBoxMode.checked) {
      try {
        await initMediaPipe();
      } catch (mpErr) {
        console.warn("MediaPipe init failed, switching to Center Box mode:", mpErr);
        els.manualBoxMode.checked = true;
        showAlert("MediaPipe hand tracker failed to load (offline?). Using Center Box fallback.");
      }
    }

    running = true;
    els.toggleCameraBtn.textContent = "Stop Camera";
    els.handBadge.textContent = "Running";
    loop();
  } catch (err) {
    showAlert(`Camera error: ${err.message}`);
  }
}

function stopCamera() {
  running = false;
  if (rafId) cancelAnimationFrame(rafId);
  if (mediaStream) {
    mediaStream.getTracks().forEach((t) => t.stop());
    mediaStream = null;
  }
  els.webcam.srcObject = null;
  overlayCtx.clearRect(0, 0, els.overlay.width, els.overlay.height);
  els.toggleCameraBtn.textContent = "Start Camera";
  els.handBadge.textContent = "Camera Off";
  resetPredictionUI();
}

// Event Listeners
els.toggleCameraBtn.addEventListener("click", () => {
  if (running) stopCamera();
  else startCamera();
});

els.testImageBtn.addEventListener("click", () => {
  els.testImageInput.click();
});

els.testImageInput.addEventListener("change", async (event) => {
  const file = event.target.files?.[0];
  if (!file) return;

  if (running) stopCamera();

  const imgUrl = URL.createObjectURL(file);
  const img = new Image();
  img.onload = async () => {
    cropCtx.save();
    cropCtx.clearRect(0, 0, 224, 224);
    if (els.mirrorCrop.checked) {
      cropCtx.translate(224, 0);
      cropCtx.scale(-1, 1);
    }
    cropCtx.drawImage(img, 0, 0, 224, 224);
    cropCtx.restore();
    URL.revokeObjectURL(imgUrl);

    els.cropCanvas.toBlob(
      async (blob) => {
        if (!blob) return;
        const res = await fetch("/api/predict-image", {
          method: "POST",
          body: blob,
        });
        const data = await res.json();
        if (data.error) {
          showAlert(data.error);
        } else {
          showAlert("");
          renderPrediction(data);
        }
      },
      "image/jpeg",
      0.95
    );
  };
  img.src = imgUrl;
  els.testImageInput.value = "";
});

els.mirrorPreview.addEventListener("change", updateMirrorClasses);

els.padSlider.addEventListener("input", () => {
  els.padValue.textContent = `${els.padSlider.value}%`;
});

els.confSlider.addEventListener("input", () => {
  els.confValue.textContent = `${els.confSlider.value}%`;
  sendConfig();
});

els.dwellSlider.addEventListener("input", () => {
  els.dwellValue.textContent = els.dwellSlider.value;
  sendConfig();
});

els.fpsSlider.addEventListener("input", () => {
  els.fpsValue.textContent = els.fpsSlider.value;
});

els.spaceBtn.addEventListener("click", () => {
  els.sentenceBox.value += " ";
});

els.backspaceBtn.addEventListener("click", () => {
  els.sentenceBox.value = els.sentenceBox.value.slice(0, -1);
});

els.clearBtn.addEventListener("click", () => {
  els.sentenceBox.value = "";
});

els.copyBtn.addEventListener("click", async () => {
  if (!els.sentenceBox.value) return;
  await navigator.clipboard.writeText(els.sentenceBox.value);
});

els.speakBtn.addEventListener("click", () => {
  const text = els.sentenceBox.value.trim();
  if (!text || !("speechSynthesis" in window)) return;
  window.speechSynthesis.cancel();
  window.speechSynthesis.speak(new SpeechSynthesisUtterance(text));
});

updateMirrorClasses();
checkHealth();
