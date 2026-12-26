const byId = id => document.getElementById(id);
const all = selector => [...document.querySelectorAll(selector)];
const root = document.documentElement;
const message = byId("message");
const everyInput = byId("every");

let cameraStream = null;
let cameraRunning = false;
let cameraBusy = false;
let cameraFrame = 0;
let cameraAnimation = 0;
let videoTimeline = [];

// Keep jQuery available as an optional enhancement without making the interface depend on its CDN.
window.addEventListener("load", () => {
  if (window.jQuery) root.dataset.jquery = "ready";
});

function showMessage(text, kind = "error") {
  message.textContent = text || "";
  message.hidden = !text;
  message.classList.toggle("success", kind === "success");
}

function setMode(mode) {
  all(".mode-button").forEach(button => {
    const active = button.dataset.view === mode;
    button.classList.toggle("active", active);
    button.setAttribute("aria-selected", String(active));
  });

  all(".mode-panel").forEach(panel => {
    panel.hidden = panel.id !== `${mode}-panel`;
  });

  if (mode !== "webcam") stopCamera();
  showMessage("");
}

all(".mode-button").forEach(button => {
  button.addEventListener("click", () => setMode(button.dataset.view));
});

byId("theme").addEventListener("click", () => {
  const dark = root.dataset.theme !== "dark";
  root.dataset.theme = dark ? "dark" : "light";
  byId("theme").textContent = dark ? "Light mode" : "Dark mode";
  byId("theme").setAttribute("aria-label", dark ? "Switch to light mode" : "Switch to dark mode");
  try { localStorage.setItem("pehchaan-theme", root.dataset.theme); } catch {}
});

try {
  const savedTheme = localStorage.getItem("pehchaan-theme");
  if (savedTheme === "dark") {
    root.dataset.theme = "dark";
    byId("theme").textContent = "Light mode";
    byId("theme").setAttribute("aria-label", "Switch to light mode");
  }
} catch {}

everyInput.addEventListener("input", () => {
  byId("everyText").textContent = everyInput.value;
});

async function readResponse(response) {
  let data = {};
  try { data = await response.json(); } catch {}
  if (!response.ok) {
    const detail = Array.isArray(data.detail)
      ? data.detail.map(item => item.msg).join("; ")
      : data.detail;
    throw new Error(detail || `Request failed (${response.status}).`);
  }
  return data;
}

async function postFile(url, file, fields = {}) {
  const form = new FormData();
  form.append("file", file, file.name || "webcam.jpg");
  Object.entries(fields).forEach(([key, value]) => form.append(key, value));
  const response = await fetch(url, { method: "POST", body: form });
  return readResponse(response);
}

function updateFound(faces) {
  const list = byId("found");
  list.replaceChildren();

  if (!faces.length) {
    const empty = document.createElement("li");
    empty.className = "empty-result";
    empty.textContent = "No faces detected in this frame.";
    list.append(empty);
    return;
  }

  faces.forEach(face => {
    const row = document.createElement("li");
    row.className = "found-row";

    const info = document.createElement("span");
    info.className = "found-info";
    const name = document.createElement("strong");
    name.textContent = face.name;
    const distance = document.createElement("small");
    distance.textContent = face.distance === null ? "No gallery match" : `Distance ${face.distance}`;
    info.append(name, distance);

    const badge = document.createElement("span");
    badge.className = face.name === "Unknown" ? "unknown-badge" : "recognized-badge";
    badge.textContent = face.name === "Unknown" ? "UNKNOWN" : "MATCH";
    row.append(info, badge);
    list.append(row);
  });
}

function setFaces(stage, faces) {
  const canvas = stage.querySelector("canvas");
  canvas.targetFaces = faces;
  updateFound(faces);
}

function paintStage(stage) {
  const media = stage.querySelector("img, video");
  const canvas = stage.querySelector("canvas");
  const width = media instanceof HTMLVideoElement ? media.videoWidth : media.naturalWidth;
  const height = media instanceof HTMLVideoElement ? media.videoHeight : media.naturalHeight;
  if (!width || !height) return;

  if (canvas.width !== width || canvas.height !== height) {
    canvas.width = width;
    canvas.height = height;
  }

  const context = canvas.getContext("2d");
  const targets = canvas.targetFaces || [];
  const oldFaces = canvas.shownFaces || [];
  const faces = targets.map((face, index) => {
    const prior = oldFaces[index]?.box || face.box;
    const box = {};
    for (const key of ["x", "y", "width", "height"]) {
      box[key] = prior[key] + (face.box[key] - prior[key]) * 0.32;
    }
    return { ...face, box };
  });
  canvas.shownFaces = faces;

  context.clearRect(0, 0, width, height);
  const colors = getComputedStyle(root);
  const known = colors.getPropertyValue("--rose").trim();
  const unknown = colors.getPropertyValue("--gold").trim();
  const ink = colors.getPropertyValue("--ink").trim();
  const fontSize = Math.max(14, width / 42);
  context.font = `700 ${fontSize}px Figtree, Segoe UI, sans-serif`;
  context.lineWidth = Math.max(2, width / 280);

  faces.forEach(({ box, name }) => {
    const color = name === "Unknown" ? unknown : known;
    const labelHeight = fontSize * 1.55;
    const labelY = Math.max(labelHeight, box.y);
    context.strokeStyle = color;
    context.fillStyle = color;
    context.strokeRect(box.x, box.y, box.width, box.height);
    context.fillRect(box.x, labelY - labelHeight, context.measureText(name).width + fontSize, labelHeight);
    context.fillStyle = name === "Unknown" ? ink : "#ffffff";
    context.fillText(name, box.x + fontSize / 2, labelY - fontSize * 0.38);
  });
}

function renderStages() {
  all(".stage").forEach(paintStage);
  requestAnimationFrame(renderStages);
}
renderStages();

function updateSpeed(text) {
  byId("speed").textContent = text;
}

byId("imageFile").addEventListener("change", async event => {
  const file = event.target.files?.[0];
  event.target.value = "";
  if (!file) return;

  const stage = byId("image-stage");
  const photo = byId("photo");
  if (photo.previewUrl) URL.revokeObjectURL(photo.previewUrl);
  photo.previewUrl = URL.createObjectURL(file);
  photo.src = photo.previewUrl;
  stage.classList.add("has-media");
  setFaces(stage, []);
  updateSpeed("Analysing photo…");
  showMessage("");

  try {
    const result = await postFile("/predict/image", file);
    setFaces(stage, result.faces);
    updateSpeed(`${Math.round(result.latency_ms)} ms · ${result.fps} FPS`);
    if (!result.faces.length) showMessage("No face found. Try a clear, front-facing photo.");
  } catch (error) {
    updateSpeed("Waiting for input");
    showMessage(error.message);
  }
});

byId("videoFile").addEventListener("change", async event => {
  const file = event.target.files?.[0];
  event.target.value = "";
  if (!file) return;

  const stage = byId("video-stage");
  const video = byId("clip");
  if (video.previewUrl) URL.revokeObjectURL(video.previewUrl);
  video.previewUrl = URL.createObjectURL(file);
  video.src = video.previewUrl;
  stage.classList.add("has-media");
  videoTimeline = [];
  setFaces(stage, []);
  updateSpeed("Processing sampled video frames…");
  showMessage("");

  try {
    const result = await postFile(`/predict/video?every=${everyInput.value}`, file);
    videoTimeline = result.frames;
    updateSpeed(`${result.processing_fps} processing FPS · every ${result.frame_skip} frames`);
    if (!videoTimeline.length) showMessage("No readable frames were found in this video.");
  } catch (error) {
    updateSpeed("Waiting for input");
    showMessage(error.message);
  }
});

byId("clip").addEventListener("timeupdate", event => {
  if (!videoTimeline.length) return;
  const time = event.currentTarget.currentTime;
  let frame = videoTimeline[0];
  for (const candidate of videoTimeline) {
    if (candidate.time > time + 0.08) break;
    frame = candidate;
  }
  setFaces(byId("video-stage"), frame.faces);
});
byId("clip").addEventListener("seeked", event => event.currentTarget.dispatchEvent(new Event("timeupdate")));

async function openCamera() {
  if (cameraStream) return true;
  if (!navigator.mediaDevices?.getUserMedia) {
    showMessage("This browser cannot access a camera here. Open the app on localhost in a recent browser.");
    return false;
  }

  try {
    cameraStream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: "user" },
      audio: false,
    });
    const video = byId("cam");
    video.srcObject = cameraStream;
    await video.play();
    if (!video.videoWidth) {
      await new Promise(resolve => video.addEventListener("loadeddata", resolve, { once: true }));
    }
    byId("webcam-stage").classList.add("has-media");
    return true;
  } catch {
    cameraStream?.getTracks().forEach(track => track.stop());
    cameraStream = null;
    showMessage("Camera access failed. Allow camera permission in the browser and close other apps using the camera.");
    return false;
  }
}

function captureCameraFrame() {
  const video = byId("cam");
  const canvas = document.createElement("canvas");
  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;
  canvas.getContext("2d").drawImage(video, 0, 0, canvas.width, canvas.height);

  return new Promise((resolve, reject) => {
    canvas.toBlob(blob => blob ? resolve(blob) : reject(new Error("Could not capture a webcam frame.")), "image/jpeg", 0.86);
  });
}

function stopCamera() {
  cameraRunning = false;
  if (cameraAnimation) cancelAnimationFrame(cameraAnimation);
  cameraStream?.getTracks().forEach(track => track.stop());
  cameraStream = null;
  byId("cam").srcObject = null;
  byId("webcam-stage").classList.remove("has-media");
  setFaces(byId("webcam-stage"), []);
  byId("start").disabled = false;
  byId("stop").disabled = true;
}

function cameraLoop() {
  if (!cameraRunning) return;

  cameraFrame += 1;
  if (cameraFrame % Number(everyInput.value) === 0 && !cameraBusy && byId("cam").videoWidth) {
    cameraBusy = true;
    captureCameraFrame()
      .then(blob => postFile("/predict/image", blob))
      .then(result => {
        setFaces(byId("webcam-stage"), result.faces);
        updateSpeed(`${Math.round(result.latency_ms)} ms · ${result.fps} FPS`);
      })
      .catch(error => {
        showMessage(error.message);
        stopCamera();
      })
      .finally(() => { cameraBusy = false; });
  }

  cameraAnimation = requestAnimationFrame(cameraLoop);
}

byId("start").addEventListener("click", async () => {
  byId("start").disabled = true;
  showMessage("");
  if (!await openCamera()) {
    byId("start").disabled = false;
    return;
  }

  cameraFrame = 0;
  cameraRunning = true;
  byId("stop").disabled = false;
  updateSpeed(`Analysing every ${everyInput.value} frames…`);
  cameraLoop();
});
byId("stop").addEventListener("click", stopCamera);

async function refreshGallery() {
  try {
    const response = await fetch("/gallery");
    const people = await readResponse(response);
    const list = byId("list");
    list.replaceChildren();
    const totalSamples = people.reduce((sum, person) => sum + person.samples, 0);
    byId("gallery-count").textContent = `${people.length} people · ${totalSamples} photos`;

    if (!people.length) {
      const empty = document.createElement("li");
      empty.className = "empty-result";
      empty.textContent = "No one enrolled yet. Add a person above.";
      list.append(empty);
      return;
    }

    people.forEach(person => {
      const row = document.createElement("li");
      row.className = "people-row";
      const info = document.createElement("span");
      info.className = "person-info";
      const name = document.createElement("strong");
      name.textContent = person.name;
      const samples = document.createElement("small");
      samples.textContent = `${person.samples} saved photos`;
      info.append(name, samples);

      const remove = document.createElement("button");
      remove.type = "button";
      remove.className = "remove-button";
      remove.textContent = "Remove";
      remove.addEventListener("click", async () => {
        if (!window.confirm(`Remove ${person.name} and all of their saved face samples?`)) return;
        try {
          const response = await fetch(`/gallery/${encodeURIComponent(person.name)}`, { method: "DELETE" });
          await readResponse(response);
          showMessage(`${person.name} was removed from the gallery.`, "success");
          await refreshGallery();
        } catch (error) {
          showMessage(error.message);
        }
      });

      row.append(info, remove);
      list.append(row);
    });
  } catch (error) {
    byId("gallery-count").textContent = "Gallery unavailable";
    showMessage(error.message);
  }
}

async function enrollPhoto(file, name) {
  return postFile("/enroll/image", file, { name });
}

byId("enrol").addEventListener("submit", async event => {
  event.preventDefault();
  const name = byId("name").value.trim();
  const files = [...byId("photos").files];
  if (!name) return showMessage("Enter a name before enrolling photos.");
  if (!files.length) return showMessage("Choose at least one face photo.");

  const submit = event.currentTarget.querySelector('[type="submit"]');
  submit.disabled = true;
  let saved = 0;
  const errors = [];

  for (const file of files) {
    try {
      await enrollPhoto(file, name);
      saved += 1;
    } catch (error) {
      errors.push(`${file.name}: ${error.message}`);
    }
  }

  submit.disabled = false;
  byId("photos").value = "";
  if (saved) {
    showMessage(`Saved ${saved} photo${saved === 1 ? "" : "s"} for ${name}.`, "success");
    await refreshGallery();
  }
  if (errors.length) showMessage(errors[0]);
});

byId("snap").addEventListener("click", async () => {
  const name = byId("name").value.trim();
  if (!name) return showMessage("Enter the person's name first.");
  if (!await openCamera()) return;

  try {
    await new Promise(resolve => setTimeout(resolve, 450));
    const blob = await captureCameraFrame();
    const result = await enrollPhoto(blob, name);
    showMessage(`Saved a webcam photo for ${result.name}. ${result.samples_for_person} photos total.`, "success");
    await refreshGallery();
  } catch (error) {
    showMessage(error.message);
  } finally {
    stopCamera();
  }
});

async function checkServer() {
  try {
    const response = await fetch("/health");
    const health = await readResponse(response);
    byId("status").textContent = "Connected";
    byId("status").classList.remove("offline");
    byId("status").classList.add("online");
    byId("speed").textContent = `${health.people_in_gallery} people in gallery · ${health.device.toUpperCase()}`;
    await refreshGallery();
  } catch {
    byId("status").textContent = "Offline";
    byId("status").classList.remove("online");
    byId("status").classList.add("offline");
    byId("speed").textContent = "API is not responding";
    showMessage("The recognition server is not responding. Start it and reload this page.");
  }
}

// Draw a small animated face using the brand colours.
const head = byId("head");
const pen = head.getContext("2d");
const points = [];
const bump = (dx, dy, sx, sy) => Math.exp(-(dx * dx * sx + dy * dy * sy));

function addPoint(x, y, strong = false) {
  const width = 0.82 * (y > 0 ? 1 - 0.38 * y ** 3 : 1 - 0.08 * y * y);
  if (x * x + y * y / 1.25 > 1) return;
  const z = 0.75 * Math.sqrt(Math.max(0, 1 - x * x - y * y / 1.25))
    + 0.34 * bump(x, y - 0.12, 90, 12)
    - 0.2 * bump(Math.abs(x) - 0.36, y + 0.2, 40, 60);
  points.push([x * width, y * 1.02, z, strong]);
}

for (let y = -1.1; y <= 1.1; y += 0.085) {
  for (let x = -1; x <= 1; x += 0.085) addPoint(x, y);
}
for (let angle = 0; angle < Math.PI * 2; angle += 0.25) {
  for (const side of [-0.36, 0.36]) addPoint(side + 0.17 * Math.cos(angle), -0.2 + 0.07 * Math.sin(angle), true);
  addPoint(0.3 * Math.cos(angle), 0.5 + 0.08 * Math.sin(angle), true);
}
for (let x = 0.16; x <= 0.58; x += 0.06) {
  for (const side of [-x, x]) addPoint(side, -0.38 - 0.05 * bump(x - 0.36, 0, 30, 0), true);
}

let pointer = 0;
let headWidth = 0;
let headHeight = 0;
let pixelRatio = 1;
const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
head.parentElement.addEventListener("pointermove", event => {
  const bounds = head.parentElement.getBoundingClientRect();
  pointer = (event.clientX - bounds.left) / bounds.width - 0.5;
});

function animateHead(time) {
  const width = head.clientWidth;
  const height = head.clientHeight;
  if (width && height) {
    const ratio = Math.min(window.devicePixelRatio || 1, 2);
    if (width !== headWidth || height !== headHeight || ratio !== pixelRatio) {
      headWidth = width;
      headHeight = height;
      pixelRatio = ratio;
      head.width = Math.round(width * ratio);
      head.height = Math.round(height * ratio);
      pen.setTransform(ratio, 0, 0, ratio, 0, 0);
    }

    pen.clearRect(0, 0, width, height);
    const turn = (reducedMotion ? 0.35 : Math.sin(time / 1800) * 0.48) + pointer * 0.48;
    const scan = reducedMotion ? 0 : Math.sin(time / 900) * 1.1;
    const colors = getComputedStyle(root);
    const accent = colors.getPropertyValue("--rose").trim();
    const ink = colors.getPropertyValue("--ink").trim();

    points.forEach(([x, y, z, strong]) => {
      const rotatedX = x * Math.cos(turn) + z * Math.sin(turn);
      const rotatedZ = z * Math.cos(turn) - x * Math.sin(turn);
      const depth = 3 / (3 - rotatedZ);
      const lit = Math.abs(y - scan) < 0.07;
      pen.globalAlpha = strong ? 1 : 0.2 + Math.max(0, rotatedZ) * 0.62;
      pen.fillStyle = lit ? accent : ink;
      pen.beginPath();
      pen.arc(
        width / 2 + rotatedX * depth * height * 0.36,
        height / 2 + y * depth * height * 0.36,
        (lit ? 3 : strong ? 2.7 : 1.5) * depth,
        0,
        Math.PI * 2,
      );
      pen.fill();
    });
    pen.globalAlpha = 1;
  }
  requestAnimationFrame(animateHead);
}

checkServer();
requestAnimationFrame(animateHead);
