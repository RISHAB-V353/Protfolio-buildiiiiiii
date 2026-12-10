/* ==============================================================
   Sign Language Bridge - app.js
   Part A: Sign -> text/speech  (camera, MediaPipe, classifier)
   Part B: Speech -> text + visual cues (microphone, keyword cues)
   ============================================================== */

import {
  HandLandmarker,
  FilesetResolver
} from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/vision_bundle.mjs";

const $ = (id) => document.getElementById(id);   // short helper


/* ==============================================================
   1. VOCABULARY
   p = finger pattern as 5 digits: Thumb, Index, Middle, Ring, Pinky
       (1 = finger extended, 0 = finger folded)
   ============================================================== */
const WORDS = [
  { k: 'hello',     e: '👋', p: '11111', d: 'Open palm, all fingers spread',             en: 'Hello',     hi: 'नमस्ते',     kn: 'ನಮಸ್ಕಾರ' },
  { k: 'yes',       e: '✊', p: '00000', d: 'Closed fist',                                en: 'Yes',       hi: 'हाँ',        kn: 'ಹೌದು' },
  { k: 'no',        e: '✌️', p: '01100', d: 'Index and middle finger up',                 en: 'No',        hi: 'नहीं',       kn: 'ಇಲ್ಲ' },
  { k: 'help',      e: '👍', p: '10000', d: 'Thumb up, other fingers closed',             en: 'Help',      hi: 'मदद',        kn: 'ಸಹಾಯ' },
  { k: 'water',     e: '💧', p: '01110', d: 'Three fingers up (index, middle, ring)',     en: 'Water',     hi: 'पानी',       kn: 'ನೀರು' },
  { k: 'please',    e: '☝️', p: '01000', d: 'Index finger only',                          en: 'Please',    hi: 'कृपया',      kn: 'ದಯವಿಟ್ಟು' },
  { k: 'wait',      e: '🤚', p: '11000', d: 'Thumb and index out (L shape)',              en: 'Wait',      hi: 'रुकिए',      kn: 'ಕಾಯಿರಿ' },
  { k: 'i love you',e: '🤟', p: '11001', d: 'Thumb, index and little finger',             en: 'I love you',hi: 'मैं आपसे प्यार करता हूँ', kn: 'ನಾನು ನಿಮ್ಮನ್ನು ಪ್ರೀತಿಸುತ್ತೇನೆ' },
  { k: 'call',      e: '🤙', p: '10001', d: 'Thumb and little finger (phone)',            en: 'Call',      hi: 'फ़ोन करें',  kn: 'ಕರೆ ಮಾಡಿ' }
];

const BY = {};        // lookup by key:     BY['water']  -> word object
const PATTERN = {};   // lookup by pattern: PATTERN['01110'] -> 'water'
WORDS.forEach((w) => {
  BY[w.k] = w;
  PATTERN[w.p] = w.k;
});

// Fill the gesture guide cards and the training dropdown
$('guide').innerHTML = WORDS
  .map((w) => `<div class="gc" data-k="${w.k}"><b>${w.e} ${w.en}</b><small>${w.d}</small></div>`)
  .join('');

$('trainWord').innerHTML = WORDS
  .map((w) => `<option value="${w.k}">${w.e} ${w.en}</option>`)
  .join('');


/* ==============================================================
   2. TABS
   ============================================================== */
document.querySelectorAll('[data-tab]').forEach((btn) => {
  btn.onclick = () => {
    document.querySelectorAll('[data-tab]').forEach((b) => b.classList.toggle('on', b === btn));
    ['sign', 'speech', 'about'].forEach((t) => {
      $('tab-' + t).classList.toggle('hide', t !== btn.dataset.tab);
    });
  };
});


/* ==============================================================
   3. HAND GEOMETRY AND FEATURES
   MediaPipe gives 21 landmarks per hand (index 0 = wrist,
   4 = thumb tip, 8 = index tip, 12 = middle tip, 16 = ring tip,
   20 = pinky tip; 5/9/13/17 = knuckles at the base of each finger).
   ============================================================== */

// Distance between two landmarks in 3-D
const dist = (a, b) =>
  Math.hypot(a.x - b.x, a.y - b.y, (a.z || 0) - (b.z || 0));

/**
 * Which fingers are extended? Returns a string like "01110"
 * (Thumb, Index, Middle, Ring, Pinky).
 */
function fingerStates(L) {
  const palm = dist(L[0], L[9]) || 1e-6;   // wrist -> middle knuckle = palm size
  const s = [];

  // Thumb: extended if its tip is far from the index knuckle
  // AND farther from the pinky knuckle than the thumb's middle joint is.
  const thumbOut = dist(L[4], L[5]) > 0.6 * palm && dist(L[4], L[17]) > dist(L[3], L[17]);
  s.push(thumbOut ? 1 : 0);

  // Other four fingers: extended if the tip is farther from the wrist
  // than the middle joint (PIP) is. A folded finger curls back toward the palm.
  [[8, 6], [12, 10], [16, 14], [20, 18]].forEach(([tip, pip]) => {
    s.push(dist(L[tip], L[0]) > dist(L[pip], L[0]) * 1.1 ? 1 : 0);
  });

  return s.join('');
}

/**
 * Feature vector for the k-NN model (63 numbers = 21 landmarks x 3).
 * - subtract the wrist  -> position independent
 * - divide by palm size -> distance-from-camera independent
 * - flip x for left hand -> left and right hands look the same
 */
function features(L, hand) {
  const wrist = L[0];
  const scale = dist(L[0], L[9]) || 1e-6;
  const flip = hand === 'Left' ? -1 : 1;
  const f = [];
  L.forEach((p) => {
    f.push(
      flip * (p.x - wrist.x) / scale,
      (p.y - wrist.y) / scale,
      (p.z - wrist.z) / scale
    );
  });
  return f;
}


/* ==============================================================
   4. k-NN MODEL (trainable part)
   Samples are saved in the browser's localStorage.
   ============================================================== */
let samples = [];
try {
  samples = JSON.parse(localStorage.getItem('slb_samples') || '[]').filter((s) => s && BY[s.l]);
} catch (e) { /* ignore: storage may be blocked */ }

const saveSamples = () => {
  try {
    localStorage.setItem('slb_samples', JSON.stringify(samples));
  } catch (e) { /* ignore */ }
};

// Update the "samples per gesture" text and the mode badge
function updateCounts() {
  const c = {};
  samples.forEach((s) => { c[s.l] = (c[s.l] || 0) + 1; });

  $('counts').textContent = samples.length
    ? WORDS.map((w) => w.en + ': ' + (c[w.k] || 0)).join(' · ')
    : 'No samples yet.';

  $('mode').textContent = samples.length >= 10 ? 'Mode: k-NN (your samples)' : 'Mode: rules';
}
updateCounts();

/**
 * k-nearest-neighbours: find the k closest saved samples to this frame
 * and let them vote (closer samples get more weight).
 */
function knn(f, k = 5) {
  const nearest = samples
    .map((s) => {
      let sum = 0;
      for (let i = 0; i < f.length; i++) {
        const diff = f[i] - s.v[i];
        sum += diff * diff;
      }
      return { l: s.l, d: Math.sqrt(sum) };   // Euclidean distance
    })
    .sort((a, b) => a.d - b.d)
    .slice(0, k);

  // Too far from every sample -> "unknown"
  if (!nearest.length || nearest[0].d > 3) return { label: null, conf: 0 };

  const votes = {};
  nearest.forEach((x) => {
    votes[x.l] = (votes[x.l] || 0) + 1 / (x.d + 0.05);
  });
  const total = Object.values(votes).reduce((a, b) => a + b, 0);
  const [label, score] = Object.entries(votes).sort((a, b) => b[1] - a[1])[0];

  return { label, conf: score / total };
}

/**
 * Classify one frame.
 * Uses k-NN if the user has trained (10+ samples), otherwise the finger rules.
 */
function classify(L, hand) {
  const st = fingerStates(L);
  const f = features(L, hand);

  if (samples.length >= 10) {
    return { ...knn(f), st, f };
  }
  const label = PATTERN[st] || null;
  return { label, conf: label ? 0.9 : 0, st, f };
}


/* ==============================================================
   5. CAMERA + MEDIAPIPE + MAIN LOOP
   ============================================================== */
let landmarker = null;    // MediaPipe model (loaded once)
let stream = null;        // webcam stream
let running = false;
let lastTime = -1;        // last processed video frame time

const video = $('video');
const canvas = $('overlay');
const ctx = canvas.getContext('2d');

// Pairs of landmark indexes that are joined by a line (hand skeleton)
const BONES = [
  [0, 1], [1, 2], [2, 3], [3, 4],          // thumb
  [0, 5], [5, 6], [6, 7], [7, 8],          // index
  [5, 9], [9, 10], [10, 11], [11, 12],     // middle
  [9, 13], [13, 14], [14, 15], [15, 16],   // ring
  [13, 17], [17, 18], [18, 19], [19, 20],  // pinky
  [0, 17]                                  // palm edge
];

const buffer = [];          // last 12 predictions (for voting)
let lastCommit = null;      // last word added (prevents repeats)
let recording = false;      // true while "Hold to record" is pressed
let sentence = [];          // list of word keys, e.g. ['hello','water']

$('camBtn').onclick = async () => {
  if (running) { stopCamera(); return; }

  try {
    $('status').textContent = 'Loading AI model…';

    // Load the MediaPipe model once
    if (!landmarker) {
      const fileset = await FilesetResolver.forVisionTasks(
        "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm"
      );
      landmarker = await HandLandmarker.createFromOptions(fileset, {
        baseOptions: {
          modelAssetPath:
            "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
        },
        runningMode: "VIDEO",
        numHands: 1
      });
    }

    // Open the webcam
    stream = await navigator.mediaDevices.getUserMedia({
      video: { width: 640, height: 480, facingMode: 'user' },
      audio: false
    });
    video.srcObject = stream;
    await video.play();

    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;

    running = true;
    $('camBtn').textContent = 'Stop camera';
    $('status').textContent = 'Camera on';
    loop();

  } catch (e) {
    $('status').textContent = 'Error';
    $('status').className = 'badge err';
    $('status').title = String(e);
    alert(
      'Could not start. Open this page through http://localhost (not by double-click), ' +
      'allow camera access, and check your internet connection for the model download.\n\n' + e
    );
  }
};

function stopCamera() {
  running = false;
  if (stream) stream.getTracks().forEach((t) => t.stop());
  $('camBtn').textContent = 'Start camera';
  $('status').textContent = 'Camera off';
  ctx.clearRect(0, 0, canvas.width, canvas.height);
}

/** Runs once per video frame: detect hand -> classify -> vote. */
function loop() {
  if (!running) return;

  if (video.currentTime !== lastTime) {          // only process new frames
    lastTime = video.currentTime;

    const result = landmarker.detectForVideo(video, performance.now());
    ctx.clearRect(0, 0, canvas.width, canvas.height);

    if (result.landmarks && result.landmarks.length) {
      const L = result.landmarks[0];                                   // 21 points
      const hand = result.handednesses?.[0]?.[0]?.categoryName || 'Right';

      drawHand(L);
      const r = classify(L, hand);

      $('fingers').textContent = 'Fingers (T I M R P): ' + r.st.split('').join(' ');

      // Training: save this frame's features under the chosen gesture
      if (recording) {
        samples.push({ l: $('trainWord').value, v: r.f.map((x) => +x.toFixed(4)) });
        updateCounts();
      }
      vote(r.label, r.conf);

    } else {
      $('fingers').textContent = 'No hand detected';
      vote(null, 0);
    }
  }
  requestAnimationFrame(loop);
}

function drawHand(L) {
  const W = canvas.width, H = canvas.height;

  ctx.lineWidth = 3;
  ctx.strokeStyle = '#ffc933';
  BONES.forEach(([a, b]) => {
    ctx.beginPath();
    ctx.moveTo(L[a].x * W, L[a].y * H);
    ctx.lineTo(L[b].x * W, L[b].y * H);
    ctx.stroke();
  });

  ctx.fillStyle = '#1d4ed8';
  L.forEach((p) => {
    ctx.beginPath();
    ctx.arc(p.x * W, p.y * H, 4, 0, 7);
    ctx.fill();
  });
}

/**
 * Stabilisation: keep the last 12 predictions. A word is accepted only if
 * at least 9 of the 12 agree. This removes flicker between frames.
 */
function vote(label, conf) {
  buffer.push(label);
  if (buffer.length > 12) buffer.shift();

  // Count votes ('_' stands for "no gesture / no hand")
  const counts = {};
  buffer.forEach((l) => {
    const key = l || '_';
    counts[key] = (counts[key] || 0) + 1;
  });
  const [top, n] = Object.entries(counts).sort((a, b) => b[1] - a[1])[0];
  const stable = buffer.length === 12 && n >= 9 ? top : null;

  // Hand lowered / no gesture for a while -> allow the same word again
  if ((counts['_'] || 0) >= 9) lastCommit = null;

  // Live display
  $('now').textContent = label && BY[label] ? BY[label].e + ' ' + BY[label].en : '–';
  $('conf').style.width = Math.round((label ? conf : 0) * 100) + '%';
  document.querySelectorAll('#guide .gc').forEach((g) => {
    g.classList.toggle('hit', g.dataset.k === label);
  });

  // New stable gesture -> add the word to the sentence
  if (stable && stable !== '_' && stable !== lastCommit && !recording) {
    lastCommit = stable;
    commitWord(stable);
  }
}


/* ==============================================================
   6. SENTENCE + SPEECH OUTPUT
   ============================================================== */
const wordText = (k) => BY[k][$('outLang').value];   // translated word

function renderSentence() {
  $('sentence').textContent = sentence.map(wordText).join(' ');
}

function commitWord(k) {
  sentence.push(k);
  renderSentence();
  if ($('auto').checked) speak(wordText(k));
}

function speak(text) {
  $('ttsNote').classList.add('hide');

  if (!('speechSynthesis' in window)) {
    $('ttsNote').textContent = 'This browser cannot speak text aloud; captions only.';
    $('ttsNote').classList.remove('hide');
    return;
  }

  const lang = { en: 'en-IN', hi: 'hi-IN', kn: 'kn-IN' }[$('outLang').value];
  const utter = new SpeechSynthesisUtterance(text);
  utter.lang = lang;

  const voice = speechSynthesis.getVoices()
    .find((v) => v.lang.replace('_', '-').startsWith(lang.slice(0, 2)));

  if (!voice && lang !== 'en-IN') {
    $('ttsNote').textContent =
      'No voice for this language is installed on this device; the text caption is still shown.';
    $('ttsNote').classList.remove('hide');
  }

  speechSynthesis.cancel();
  speechSynthesis.speak(utter);
}

$('speakBtn').onclick = () => {
  if (sentence.length) speak(sentence.map(wordText).join(', '));
};
$('undoBtn').onclick = () => { sentence.pop(); renderSentence(); };
$('clearBtn').onclick = () => { sentence = []; renderSentence(); };
$('outLang').onchange = renderSentence;


/* ==============================================================
   7. TRAINING CONTROLS (record / delete / export / import)
   ============================================================== */
const recBtn = $('recBtn');

const startRecording = (e) => {
  e.preventDefault();
  if (!running) { alert('Start the camera first.'); return; }
  recording = true;
  recBtn.classList.add('rec');
  recBtn.textContent = '● Recording…';
};

const stopRecording = () => {
  recording = false;
  recBtn.classList.remove('rec');
  recBtn.textContent = '⏺ Hold to record';
  saveSamples();
  updateCounts();
};

recBtn.addEventListener('mousedown', startRecording);
recBtn.addEventListener('touchstart', startRecording, { passive: false });
['mouseup', 'mouseleave', 'touchend', 'touchcancel'].forEach((ev) => {
  recBtn.addEventListener(ev, stopRecording);
});

$('clearData').onclick = () => {
  if (confirm('Delete all saved samples?')) {
    samples = [];
    saveSamples();
    updateCounts();
  }
};

$('exportData').onclick = () => {
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([JSON.stringify(samples)], { type: 'application/json' }));
  a.download = 'sign-samples.json';
  a.click();
};

$('importData').onchange = async (e) => {
  try {
    const json = JSON.parse(await e.target.files[0].text());
    if (Array.isArray(json)) {
      samples = samples.concat(json.filter((s) => s && BY[s.l]));
      saveSamples();
      updateCounts();
    }
  } catch (err) {
    alert('Invalid file');
  }
};


/* ==============================================================
   8. SPEECH -> TEXT WITH VISUAL CUES
   ============================================================== */

// Does the text contain any of the words? (Latin words use word boundaries;
// Hindi/Kannada words use simple substring search.)
const hasAny = (text, words) =>
  words.some((w) =>
    /^[a-z ]+$/i.test(w)
      ? new RegExp('\\b' + w + '\\b', 'i').test(text)
      : text.includes(w)
  );

const URGENT = [
  'help', 'emergency', 'urgent', 'pain', 'fire', 'bleeding',
  'मदद', 'आपातकाल', 'दर्द', 'आग',
  'ಸಹಾಯ', 'ತುರ್ತು', 'ನೋವು', 'ಬೆಂಕಿ'
];

const QUESTION = [
  'who', 'what', 'where', 'when', 'why', 'how', 'can you', 'do you', 'is it', 'are you',
  'क्या', 'कहाँ', 'कौन', 'कब', 'कैसे', 'क्यों',
  'ಏನು', 'ಎಲ್ಲಿ', 'ಯಾರು', 'ಯಾವಾಗ', 'ಹೇಗೆ', 'ಏಕೆ'
];

// [icon, keywords in English / Hindi / Kannada]
const ICONS = [
  ['💧', ['water', 'पानी', 'ನೀರು']],
  ['💊', ['medicine', 'tablet', 'pharmacy', 'दवा', 'दवाई', 'ಔಷಧ']],
  ['🩺', ['doctor', 'clinic', 'डॉक्टर', 'ಡಾಕ್ಟರ್', 'ವೈದ್ಯ']],
  ['🏦', ['money', 'bank', 'account', 'पैसे', 'बैंक', 'खाता', 'ಹಣ', 'ಬ್ಯಾಂಕ್']],
  ['🎫', ['ticket', 'train', 'platform', 'टिकट', 'ट्रेन', 'ಟಿಕೆಟ್', 'ರೈಲು']],
  ['📄', ['form', 'document', 'फॉर्म', 'दस्तावेज़', 'ಫಾರ್ಮ್', 'ದಾಖಲೆ']],
  ['🕒', ['wait', 'time', 'token', 'रुकिए', 'इंतज़ार', 'ಕಾಯಿರಿ', 'ಟೋಕನ್']],
  ['📞', ['call', 'phone', 'फोन', 'फ़ोन', 'ಕರೆ', 'ಫೋನ್']]
];

/** Add visual cues (flags, icons, gesture cards) for a piece of text. */
function analyse(text) {
  $('flags').innerHTML = '';

  const addFlag = (label, colour) => {
    const s = document.createElement('span');
    s.className = 'flag';
    s.style.background = colour;
    s.textContent = label;
    $('flags').append(s);
  };

  if (hasAny(text, URGENT)) addFlag('🚨 Urgent', '#b91c1c');
  if (/[?？]\s*$/.test(text) || hasAny(text, QUESTION)) addFlag('❓ Question', '#1d4ed8');

  $('icons').textContent = ICONS
    .filter(([, words]) => hasAny(text, words))
    .map(([icon]) => icon)
    .join(' ');

  // Show the hand sign for any of the 9 known words found in the text
  const hits = WORDS.filter((w) => hasAny(text, [w.k, w.hi, w.kn]));
  $('matchCards').innerHTML = hits.length
    ? hits.map((w) => `<div class="gc hit"><b>${w.e} ${w.en}</b><small>${w.d}</small></div>`).join('')
    : '<span class="note">No words from the 9-gesture list in this message.</span>';
}

function showText(text) {
  $('cap').textContent = text;
  analyse(text);
}

// Browser speech recognition (Chrome / Edge)
const SpeechRec = window.SpeechRecognition || window.webkitSpeechRecognition;
let recognizer = null;
let listening = false;
let finalText = '';

if (!SpeechRec) {
  $('micNote').textContent =
    'Speech recognition is not supported in this browser. Use Chrome or Edge, or type your message below.';
  $('micNote').classList.remove('hide');
  $('micBtn').disabled = true;
}

$('micBtn').onclick = () => {
  // Second click = stop
  if (listening) {
    listening = false;
    recognizer.stop();
    return;
  }

  recognizer = new SpeechRec();
  recognizer.lang = $('inLang').value;
  recognizer.continuous = true;        // keep listening
  recognizer.interimResults = true;    // show words while still speaking
  finalText = '';

  recognizer.onresult = (e) => {
    let interim = '';
    for (let i = e.resultIndex; i < e.results.length; i++) {
      const res = e.results[i];
      if (res.isFinal) finalText += res[0].transcript + ' ';
      else interim += res[0].transcript;
    }
    showText((finalText + interim).trim());
  };

  recognizer.onstart = () => {
    $('micStatus').textContent = 'Listening…';
    $('micBtn').textContent = '⏹ Stop';
  };

  recognizer.onend = () => {
    if (listening) {
      try { recognizer.start(); } catch (e) { /* already restarting */ }   // browsers stop after silence
    } else {
      $('micStatus').textContent = 'Idle';
      $('micBtn').textContent = '🎤 Start listening';
    }
  };

  recognizer.onerror = (e) => {
    $('micNote').textContent =
      'Microphone error: ' + e.error + (e.error === 'not-allowed' ? ' (allow microphone access)' : '');
    $('micNote').classList.remove('hide');
  };

  listening = true;
  $('micNote').classList.add('hide');
  recognizer.start();
};

$('micClear').onclick = () => { finalText = ''; showText(''); };
$('typedBtn').onclick = () => showText($('typed').value.trim());
$('typed').onkeydown = (e) => { if (e.key === 'Enter') showText($('typed').value.trim()); };

// Theme toggle (light / dark glassmorphism)
if ($('themeBtn')) {
  const setTheme = (t) => {
    document.documentElement.dataset.theme = t;
    try { localStorage.setItem('slb_theme', t); } catch (e) { /* ignore */ }
    if ($('themeLabel')) $('themeLabel').textContent = t === 'dark' ? 'Light mode' : 'Dark mode';
    $('themeBtn').setAttribute('aria-pressed', String(t === 'dark'));
  };
  setTheme(document.documentElement.dataset.theme || 'light');
  $('themeBtn').onclick = () =>
    setTheme(document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark');
}

// Some browsers load voice lists lazily; ask once so they are ready
if ('speechSynthesis' in window) speechSynthesis.getVoices();