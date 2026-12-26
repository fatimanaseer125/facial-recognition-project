const every = () => Number($('#every').val());
const say = text => $('#message').text(text || '').prop('hidden', !text);
const fail = x => say(x.responseJSON?.detail || 'The server is not running. Start it, then try again.');
let stream, webcamRunning = false, webcamBusy = false, webcamFrame = 0;
let webcamAnimation, timeline = [];

// Theme
$('#theme').on('click', function () {
  const dark = document.documentElement.dataset.theme !== 'dark';
  document.documentElement.dataset.theme = dark ? 'dark' : 'light';
  $(this).text(dark ? 'Light mode' : 'Dark mode');
});
$('#every').on('input', () => $('#everyText').text(every()));
$.get('/health').done(() => $('#status').text('Ready').addClass('online')).fail(() => { $('#status').text('Offline').addClass('offline'); say('The server is not running. Start it, then reload.'); });

// Boxes and names. Boxes glide towards the latest result so skipped frames stay smooth.
const target = new Map(), shown = new Map();
function setFaces(canvas, faces) {
  target.set(canvas, faces);
  $('#found').html(faces.length ? '' : '<li>No face found.</li>');
  faces.forEach(f => $('#found').append($('<li>').append($('<b>').text(f.name), $('<span>').text(f.distance === null ? '' : 'distance ' + f.distance))));
}
function draw() {
  $('.stage').each(function () {
    const media = $(this).children().first()[0], canvas = $(this).find('canvas')[0];
    const w = media.videoWidth || media.naturalWidth, h = media.videoHeight || media.naturalHeight;
    if (!w) return;
    if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
    const g = canvas.getContext('2d'), old = shown.get(canvas) || [];
    const colors = getComputedStyle(document.documentElement);
    const knownColor = colors.getPropertyValue('--accent').trim();
    const unknownColor = colors.getPropertyValue('--pop').trim();
    const textColor = colors.getPropertyValue('--ink').trim();
    const now = (target.get(canvas) || []).map((f, i) => {
      const box = { ...(old[i]?.box || f.box) };
      for (const k in box) box[k] += (f.box[k] - box[k]) * 0.3;
      return { ...f, box };
    });
    shown.set(canvas, now);
    g.clearRect(0, 0, w, h);
    const size = Math.max(14, w / 40);
    g.font = `600 ${size}px Figtree, sans-serif`;
    g.lineWidth = Math.max(2, w / 250);
    now.forEach(({ box, name }) => {
      const colour = name === 'Unknown' ? unknownColor : knownColor;
      g.strokeStyle = g.fillStyle = colour;
      g.strokeRect(box.x, box.y, box.width, box.height);
      g.fillRect(box.x, box.y - size * 1.5, g.measureText(name).width + size, size * 1.5);
      g.fillStyle = name === 'Unknown' ? textColor : '#fff';
      g.fillText(name, box.x + size / 2, box.y - size * 0.4);
    });
  });
  requestAnimationFrame(draw);
}
draw();

// Send a file to the API
function send(url, file, extra = {}) {
  const data = new FormData();
  data.append('file', file);
  for (const k in extra) data.append(k, extra[k]);
  say('');
  return $.ajax({ url, method: 'POST', data, processData: false, contentType: false }).fail(fail);
}

// Photo
$('#imageFile').on('change', function () {
  const file = this.files[0], canvas = $('#image canvas')[0];
  if (!file) return;
  target.set(canvas, []);
  $('#photo').attr('src', URL.createObjectURL(file));
  send('/predict/image', file).done(r => {
    setFaces(canvas, r.faces);
    $('#speed').text(`Took ${Math.round(r.latency_ms)} ms`);
    if (!r.faces.length) say('No face found. Try a clear, front facing photo.');
  });
});

// Video
$('#videoFile').on('change', function () {
  const file = this.files[0];
  if (!file) return;
  timeline = [];
  $('#clip').attr('src', URL.createObjectURL(file));
  $('#speed').text('Reading the video. This can take a while.');
  send('/predict/video?every=' + every(), file).done(r => {
    timeline = r.frames;
    $('#speed').text(`Processed at ${r.processing_fps} FPS. Press play.`);
  });
});
$('#clip').on('timeupdate seeked', function () {
  const frame = timeline.filter(f => f.time <= this.currentTime + 0.1).pop();
  if (frame) setFaces($('#video canvas')[0], frame.faces);
});

// Webcam
async function openCamera() {
  if (stream) return true;
  try {
    stream = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480 } });
    const video = $('#cam')[0];
    video.srcObject = stream;
    await video.play();
    return true;
  } catch {
    say('Camera is blocked or busy. Allow camera access in the browser and try again.');
    return false;
  }
}
function grab() {
  const video = $('#cam')[0], c = document.createElement('canvas');
  c.width = video.videoWidth; c.height = video.videoHeight;
  c.getContext('2d').drawImage(video, 0, 0);
  return new Promise(done => c.toBlob(done, 'image/jpeg', 0.8));
}
function stop() {
  webcamRunning = false;
  if (webcamAnimation) cancelAnimationFrame(webcamAnimation);
  stream?.getTracks().forEach(t => t.stop());
  stream = null;
  setFaces($('#webcam canvas')[0], []);
}
$('#stop').on('click', stop);
async function cameraLoop() {
  if (!webcamRunning) return;

  webcamFrame += 1;
  if (webcamFrame % every() === 0 && !webcamBusy && $('#cam')[0].videoWidth) {
    webcamBusy = true;

    try {
      const blob = await grab();
      const frame = new File([blob], 'webcam.jpg', { type: 'image/jpeg' });
      const result = await send('/predict/image', frame);
      setFaces($('#webcam canvas')[0], result.faces);
      $('#speed').text(`Model ${Math.round(result.latency_ms)} ms · ${result.fps} FPS`);
    } catch {
      stop();
    } finally {
      webcamBusy = false;
    }
  }

  if (webcamRunning) webcamAnimation = requestAnimationFrame(cameraLoop);
}
$('#start').on('click', async () => {
  stop();
  if (!await openCamera()) return;
  webcamFrame = 0;
  webcamRunning = true;
  cameraLoop();
});

// People
function loadPeople() {
  $.get('/gallery').done(people => {
    $('#list').html(people.length ? '' : '<li>No one added yet. Add yourself first.</li>');
    people.forEach(p => {
      const remove = $('<button class="ghost">').text('Remove').on('click', () =>
        {
          if (!confirm(`Remove ${p.name} and their saved face samples?`)) return;
          $.ajax({ url: '/gallery/' + encodeURIComponent(p.name), method: 'DELETE' }).done(loadPeople).fail(fail);
        });
      $('#list').append($('<li>').append($('<span>').text(`${p.name}, ${p.samples} photos`), remove));
    });
  });
}
function enrol(file) {
  const name = $('#name').val().trim();
  if (!name) return say('Type a name first.');
  return send('/enroll/image', file, { name }).done(r => { say(`Added ${r.name}. ${r.samples_for_person} photos saved.`); loadPeople(); });
}
$('#enrol').on('submit', async e => {
  e.preventDefault();
  const files = [...$('#photos')[0].files];
  if (!files.length) return say('Choose at least one photo.');
  for (const file of files) { try { await enrol(file); } catch {} }
});
$('#snap').on('click', async () => {
  if (await openCamera()) { await new Promise(r => setTimeout(r, 700)); enrol(await grab()); }
});
loadPeople();

// Hero: a 3D head drawn from points, turning with the mouse
const head = $('#head')[0], pen = head.getContext('2d'), points = [];
// A face mask: only the front of the head, with a nose, eye sockets and a narrow chin
const bump = (dx, dy, sx, sy) => Math.exp(-(dx * dx * sx + dy * dy * sy));
function addPoint(x, y, strong) {
  const wide = 0.82 * (y > 0 ? 1 - 0.38 * y ** 3 : 1 - 0.08 * y * y);
  if (x * x + y * y / 1.25 > 1) return;
  const z = 0.75 * Math.sqrt(Math.max(0, 1 - x * x - y * y / 1.25))
    + 0.34 * bump(x, y - 0.12, 90, 12) - 0.2 * bump(Math.abs(x) - 0.36, y + 0.2, 40, 60);
  points.push([x * wide, y * 1.02, z, strong]);
}
for (let y = -1.1; y <= 1.1; y += 0.085) for (let x = -1; x <= 1; x += 0.085) addPoint(x, y);
for (let t = 0; t < 6.28; t += 0.25) {
  for (const side of [-0.36, 0.36]) addPoint(side + 0.17 * Math.cos(t), -0.2 + 0.07 * Math.sin(t), true);
  addPoint(0.3 * Math.cos(t), 0.5 + 0.08 * Math.sin(t), true);
}
for (let x = 0.16; x <= 0.58; x += 0.06) for (const side of [-x, x]) addPoint(side, -0.38 - 0.05 * bump(x - 0.36, 0, 30, 0), true);
let pointer = 0;
$(document).on('mousemove', e => pointer = e.clientX / innerWidth - 0.5);
const calm = matchMedia('(prefers-reduced-motion: reduce)').matches;
function spin(time) {
  const w = head.width = head.clientWidth, h = head.height = head.clientHeight;
  const turn = (calm ? 0.4 : Math.sin(time / 1800) * 0.5) + pointer * 0.6, scan = calm ? 0 : Math.sin(time / 900) * 1.1;
  const css = getComputedStyle(document.documentElement);
  points.forEach(([x, y, z, strong]) => {
    const rx = x * Math.cos(turn) + z * Math.sin(turn), rz = z * Math.cos(turn) - x * Math.sin(turn);
    const depth = 3 / (3 - rz), lit = Math.abs(y - scan) < 0.07;
    pen.globalAlpha = strong ? 1 : 0.2 + Math.max(0, rz) * 0.6;
    pen.fillStyle = css.getPropertyValue(lit ? '--accent' : '--ink');
    pen.beginPath();
    pen.arc(w / 2 + rx * depth * h * 0.36, h / 2 + y * depth * h * 0.36, (lit ? 3.2 : strong ? 3 : 1.6) * depth, 0, 7);
    pen.fill();
  });
  requestAnimationFrame(spin);
}
requestAnimationFrame(spin);
