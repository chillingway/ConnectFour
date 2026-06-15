const ROWS = 6;
const COLS = 7;
const EMPTY = 0;
const HUMAN = 1;
const AI = 2;

const WIN_REWARD = 1;
const LOSS_REWARD = -1;
const DRAW_REWARD = 0.15;
const STEP_REWARD = -0.01;
const AI_THINK_DELAY = 45;
const AUTO_RESTART_DELAY = 4000;

const boardEl = document.querySelector("#board");
const starLayerEl = document.querySelector("#starLayer");
const statusEl = document.querySelector("#status");
const resultBannerEl = document.querySelector("#resultBanner");
const humanWinsEl = document.querySelector("#humanWins");
const aiWinsEl = document.querySelector("#aiWins");
const drawsEl = document.querySelector("#draws");
const trainingGamesEl = document.querySelector("#trainingGames");
const knownStatesEl = document.querySelector("#knownStates");
const epsilonEl = document.querySelector("#epsilon");
const recentRateEl = document.querySelector("#recentRate");
const memoryStatusEl = document.querySelector("#memoryStatus");
const policyStatusEl = document.querySelector("#policyStatus");
const trainCountEl = document.querySelector("#trainCount");
const trainBtn = document.querySelector("#trainBtn");
const saveBrainBtn = document.querySelector("#saveBrainBtn");
const childModeBtn = document.querySelector("#childModeBtn");
const tacticsModeBtn = document.querySelector("#tacticsModeBtn");
const newGameBtn = document.querySelector("#newGameBtn");
const resetBrainBtn = document.querySelector("#resetBrainBtn");

const DB_NAME = "connect4-q-learning-brain";
const DB_VERSION = 1;
const STORE_NAME = "brain";
const BRAIN_ID = "default";
const START_EPSILON = 1;
const ALL_WINDOWS = createWindows();

let board = createBoard();
let gameOver = false;
let childMode = true;
let scores = { human: 0, ai: 0, draws: 0 };
let trainingGames = 0;
let recentAiWins = [];
let humanAiHistory = [];
let memoryStatus = "Loading";
let pureLearningMode = true;
let dbPromise = null;
let saveTimer = null;
let autoRestartTimer = null;
let lastMove = null;
let winningLine = [];
let audioContext = null;
let audioUnlocked = false;

const learner = {
  q: new Map(),
  weights: freshWeights(),
  alpha: 0.18,
  featureAlpha: 0.025,
  gamma: 0.92,
  epsilon: START_EPSILON,
  minEpsilon: 0.08,
  epsilonDecay: 0.99975,
};

function openBrainDb() {
  if (!("indexedDB" in window)) {
    return Promise.reject(new Error("IndexedDB is not available in this browser."));
  }

  if (dbPromise) return dbPromise;

  dbPromise = new Promise((resolve, reject) => {
    const request = indexedDB.open(DB_NAME, DB_VERSION);

    request.onupgradeneeded = () => {
      const db = request.result;
      if (!db.objectStoreNames.contains(STORE_NAME)) {
        db.createObjectStore(STORE_NAME, { keyPath: "id" });
      }
    };

    request.onsuccess = () => resolve(request.result);
    request.onerror = () => reject(request.error);
  });

  return dbPromise;
}

async function readBrain() {
  const db = await openBrainDb();
  return new Promise((resolve, reject) => {
    const transaction = db.transaction(STORE_NAME, "readonly");
    const request = transaction.objectStore(STORE_NAME).get(BRAIN_ID);
    request.onsuccess = () => resolve(request.result || null);
    request.onerror = () => reject(request.error);
  });
}

async function writeBrain() {
  const db = await openBrainDb();
  const brain = {
    id: BRAIN_ID,
    savedAt: new Date().toISOString(),
    q: learner.q,
    weights: learner.weights,
    epsilon: learner.epsilon,
    trainingGames,
    recentAiWins,
  };

  return new Promise((resolve, reject) => {
    const transaction = db.transaction(STORE_NAME, "readwrite");
    const request = transaction.objectStore(STORE_NAME).put(brain);
    request.onsuccess = () => resolve();
    request.onerror = () => reject(request.error);
  });
}

async function deleteBrain() {
  const db = await openBrainDb();
  return new Promise((resolve, reject) => {
    const transaction = db.transaction(STORE_NAME, "readwrite");
    const request = transaction.objectStore(STORE_NAME).delete(BRAIN_ID);
    request.onsuccess = () => resolve();
    request.onerror = () => reject(request.error);
  });
}

function formatSavedAt(value) {
  if (!value) return "Saved";
  return new Intl.DateTimeFormat(undefined, {
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
  }).format(new Date(value));
}

async function loadBrain() {
  setControlsEnabled(false);
  memoryStatus = "Loading";
  updateMetrics();

  try {
    const saved = await readBrain();
    if (saved) {
      learner.q = saved.q instanceof Map ? saved.q : new Map(saved.q || []);
      learner.weights = { ...learner.weights, ...(saved.weights || {}) };
      learner.epsilon = typeof saved.epsilon === "number" ? saved.epsilon : learner.epsilon;
      trainingGames = Number.isInteger(saved.trainingGames) ? saved.trainingGames : 0;
      recentAiWins = Array.isArray(saved.recentAiWins) ? saved.recentAiWins.slice(-300) : [];
      memoryStatus = formatSavedAt(saved.savedAt);
      setStatus(`Loaded permanent AI brain with ${learner.q.size.toLocaleString()} known states.`);
    } else {
      memoryStatus = "Empty";
      setStatus("No saved AI brain yet. Train self-play to create permanent memory.");
    }
  } catch (error) {
    memoryStatus = "Unavailable";
    setStatus(`Permanent memory failed: ${error.message}`);
  } finally {
    setControlsEnabled(true);
    renderBoard();
    updateMetrics();
  }
}

async function saveBrainNow(showMessage = true) {
  memoryStatus = "Saving";
  updateMetrics();

  try {
    await writeBrain();
    memoryStatus = formatSavedAt(new Date().toISOString());
    if (showMessage) {
      setStatus(`Saved AI brain with ${learner.q.size.toLocaleString()} known states.`);
    }
  } catch (error) {
    memoryStatus = "Save failed";
    setStatus(`Could not save AI brain: ${error.message}`);
  } finally {
    updateMetrics();
  }
}

function scheduleBrainSave() {
  window.clearTimeout(saveTimer);
  saveTimer = window.setTimeout(saveBrainNow, 500);
}

function setControlsEnabled(enabled) {
  trainBtn.disabled = !enabled;
  saveBrainBtn.disabled = !enabled;
  resetBrainBtn.disabled = !enabled;
  newGameBtn.disabled = !enabled;
  childModeBtn.disabled = !enabled;
  tacticsModeBtn.disabled = !enabled;
}

function getAudioContext() {
  const AudioContextClass = window.AudioContext || window.webkitAudioContext;
  if (!AudioContextClass) return null;

  audioContext ||= new AudioContextClass();
  if (audioContext.state === "suspended") {
    audioContext.resume().catch(() => {});
  }
  return audioContext;
}

function unlockAudio() {
  const context = getAudioContext();
  if (!context || audioUnlocked) return;

  audioUnlocked = true;
  const now = context.currentTime;
  const silent = context.createOscillator();
  const gain = context.createGain();

  gain.gain.setValueAtTime(0.0001, now);
  gain.gain.exponentialRampToValueAtTime(0.00001, now + 0.03);
  silent.connect(gain);
  gain.connect(context.destination);
  silent.start(now);
  silent.stop(now + 0.04);
}

function playKling() {
  const context = getAudioContext();
  if (!context) return;

  const now = context.currentTime;
  const main = context.createOscillator();
  const chime = context.createOscillator();
  const gain = context.createGain();

  main.type = "sine";
  chime.type = "triangle";
  main.frequency.setValueAtTime(880, now);
  main.frequency.exponentialRampToValueAtTime(1320, now + 0.08);
  chime.frequency.setValueAtTime(1760, now);
  chime.frequency.exponentialRampToValueAtTime(1180, now + 0.12);

  gain.gain.setValueAtTime(0.0001, now);
  gain.gain.exponentialRampToValueAtTime(0.18, now + 0.012);
  gain.gain.exponentialRampToValueAtTime(0.0001, now + 0.22);

  main.connect(gain);
  chime.connect(gain);
  gain.connect(context.destination);
  main.start(now);
  chime.start(now + 0.015);
  main.stop(now + 0.24);
  chime.stop(now + 0.18);
}

function playFanfare() {
  const context = getAudioContext();
  if (!context) return;

  const now = context.currentTime;
  const master = context.createGain();
  const filter = context.createBiquadFilter();
  const compressor = context.createDynamicsCompressor();

  master.gain.setValueAtTime(0.72, now);
  filter.type = "bandpass";
  filter.frequency.setValueAtTime(1050, now);
  filter.Q.setValueAtTime(0.9, now);
  compressor.threshold.setValueAtTime(-18, now);
  compressor.ratio.setValueAtTime(5, now);
  master.connect(filter);
  filter.connect(compressor);
  compressor.connect(context.destination);

  const phrase = [
    { at: 0, note: 523.25, length: 0.18 },
    { at: 0.2, note: 659.25, length: 0.18 },
    { at: 0.4, note: 783.99, length: 0.2 },
    { at: 0.66, note: 1046.5, length: 0.44 },
    { at: 0.72, note: 783.99, length: 0.28, harmony: true },
    { at: 1.14, note: 987.77, length: 0.18 },
    { at: 1.34, note: 1174.66, length: 0.18 },
    { at: 1.54, note: 1318.51, length: 0.62 },
    { at: 1.6, note: 1046.5, length: 0.52, harmony: true },
  ];

  const playBrassNote = (frequency, start, length, gainLevel, detune = 0) => {
    const noteGain = context.createGain();
    const vibrato = context.createOscillator();
    const vibratoGain = context.createGain();
    const main = context.createOscillator();
    const bright = context.createOscillator();
    const buzz = context.createOscillator();

    vibrato.type = "sine";
    vibrato.frequency.setValueAtTime(5.8, start);
    vibratoGain.gain.setValueAtTime(4.5, start);

    main.type = "sawtooth";
    bright.type = "square";
    buzz.type = "triangle";
    main.frequency.setValueAtTime(frequency, start);
    bright.frequency.setValueAtTime(frequency * 2, start);
    buzz.frequency.setValueAtTime(frequency * 0.5, start);
    main.detune.setValueAtTime(detune, start);
    bright.detune.setValueAtTime(detune + 3, start);
    buzz.detune.setValueAtTime(detune - 4, start);

    vibrato.connect(vibratoGain);
    vibratoGain.connect(main.detune);
    vibratoGain.connect(bright.detune);

    noteGain.gain.setValueAtTime(0.0001, start);
    noteGain.gain.exponentialRampToValueAtTime(gainLevel, start + 0.025);
    noteGain.gain.setValueAtTime(gainLevel * 0.86, start + length * 0.58);
    noteGain.gain.exponentialRampToValueAtTime(0.0001, start + length);

    main.connect(noteGain);
    bright.connect(noteGain);
    buzz.connect(noteGain);
    noteGain.connect(master);

    vibrato.start(start);
    main.start(start);
    bright.start(start);
    buzz.start(start);
    vibrato.stop(start + length);
    main.stop(start + length);
    bright.stop(start + length);
    buzz.stop(start + length);
  };

  phrase.forEach(({ at, note, length, harmony }) => {
    const start = now + at;
    playBrassNote(note, start, length, harmony ? 0.055 : 0.095, 0);
    playBrassNote(note * 1.005, start + 0.012, length * 0.96, harmony ? 0.035 : 0.065, 7);
  });

  playBrassNote(261.63, now + 0.66, 0.48, 0.05, -5);
  playBrassNote(329.63, now + 1.54, 0.7, 0.055, -5);
}

function createBoard() {
  return Array.from({ length: ROWS }, () => Array(COLS).fill(EMPTY));
}

function createWindows() {
  const directions = [
    [0, 1],
    [1, 0],
    [1, 1],
    [1, -1],
  ];
  const windows = [];

  for (let row = 0; row < ROWS; row += 1) {
    for (let col = 0; col < COLS; col += 1) {
      for (const [dr, dc] of directions) {
        const cells = [];
        for (let step = 0; step < 4; step += 1) {
          const nr = row + dr * step;
          const nc = col + dc * step;
          if (nr < 0 || nr >= ROWS || nc < 0 || nc >= COLS) break;
          cells.push([nr, nc]);
        }
        if (cells.length === 4) windows.push(cells);
      }
    }
  }

  return windows;
}

function cloneBoard(source) {
  return source.map((row) => [...row]);
}

function boardKey(position, player) {
  return `${player}|${position.map((row) => row.join("")).join("")}`;
}

function qValues(key) {
  if (!learner.q.has(key)) {
    learner.q.set(key, Array(COLS).fill(0));
  }
  return learner.q.get(key);
}

function freshWeights() {
  return {
    bias: 0,
    center: 0,
    winNow: 0,
    blockWin: 0,
    ownTwos: 0,
    ownThrees: 0,
    oppTwos: 0,
    oppThrees: 0,
    givesOpponentWin: 0,
  };
}

function legalMoves(position) {
  const moves = [];
  for (let col = 0; col < COLS; col += 1) {
    if (position[0][col] === EMPTY) moves.push(col);
  }
  return moves;
}

function dropDisc(position, col, player) {
  for (let row = ROWS - 1; row >= 0; row -= 1) {
    if (position[row][col] === EMPTY) {
      position[row][col] = player;
      return row;
    }
  }
  return -1;
}

function findWinningLine(position, player) {
  const directions = [
    [0, 1],
    [1, 0],
    [1, 1],
    [1, -1],
  ];

  for (let row = 0; row < ROWS; row += 1) {
    for (let col = 0; col < COLS; col += 1) {
      if (position[row][col] !== player) continue;
      for (const [dr, dc] of directions) {
        const cells = [{ row, col }];
        for (let step = 1; step < 4; step += 1) {
          const nr = row + dr * step;
          const nc = col + dc * step;
          if (
            nr < 0 ||
            nr >= ROWS ||
            nc < 0 ||
            nc >= COLS ||
            position[nr][nc] !== player
          ) {
            break;
          }
          cells.push({ row: nr, col: nc });
        }
        if (cells.length === 4) return cells;
      }
    }
  }
  return [];
}

function hasWinner(position, player) {
  return findWinningLine(position, player).length > 0;
}

function countOpenWindows(position, player, size) {
  const opponent = opponentOf(player);
  let count = 0;

  for (const cells of ALL_WINDOWS) {
    let own = 0;
    let blocked = false;
    for (const [row, col] of cells) {
      if (position[row][col] === opponent) {
        blocked = true;
        break;
      }
      if (position[row][col] === player) own += 1;
    }
    if (!blocked && own === size) count += 1;
  }

  return count;
}

function countWindowFeatures(position, player) {
  const opponent = opponentOf(player);
  const counts = {
    ownTwos: 0,
    ownThrees: 0,
    oppTwos: 0,
    oppThrees: 0,
  };

  for (const cells of ALL_WINDOWS) {
    let own = 0;
    let opp = 0;
    for (const [row, col] of cells) {
      if (position[row][col] === player) own += 1;
      else if (position[row][col] === opponent) opp += 1;
    }

    if (opp === 0 && own === 2) counts.ownTwos += 1;
    if (opp === 0 && own === 3) counts.ownThrees += 1;
    if (own === 0 && opp === 2) counts.oppTwos += 1;
    if (own === 0 && opp === 3) counts.oppThrees += 1;
  }

  return counts;
}

function isWinningCell(row, col) {
  return winningLine.some((cell) => cell.row === row && cell.col === col);
}

function markWinningLine(winner) {
  winningLine = winner === null ? [] : findWinningLine(board, winner);
  if (winningLine.length > 0) {
    playFanfare();
    launchWinStars();
  }
}

function launchWinStars() {
  starLayerEl.innerHTML = "";
  const center = winningLine.reduce(
    (point, cell) => ({
      row: point.row + cell.row / winningLine.length,
      col: point.col + cell.col / winningLine.length,
    }),
    { row: 0, col: 0 }
  );
  const startX = ((center.col + 0.5) / COLS) * 100;
  const startY = ((center.row + 0.5) / ROWS) * 100;
  const colors = ["#fff36d", "#ffffff", "#ffcc33", "#9ff7ff", "#ffd1f0"];

  for (let index = 0; index < 28; index += 1) {
    const star = document.createElement("span");
    const angle = (Math.PI * 2 * index) / 28 + (Math.random() - 0.5) * 0.38;
    const distance = 95 + Math.random() * 150;
    const size = 12 + Math.random() * 18;
    star.className = "win-star";
    star.style.left = `${startX}%`;
    star.style.top = `${startY}%`;
    star.style.setProperty("--star-x", `${Math.cos(angle) * distance}px`);
    star.style.setProperty("--star-y", `${Math.sin(angle) * distance}px`);
    star.style.setProperty("--star-size", `${size}px`);
    star.style.setProperty("--star-color", colors[index % colors.length]);
    star.style.setProperty("--star-rotate", `${360 + Math.random() * 540}deg`);
    star.style.setProperty("--star-duration", `${900 + Math.random() * 650}ms`);
    starLayerEl.append(star);
  }

  window.setTimeout(() => {
    starLayerEl.innerHTML = "";
  }, 1800);
}

function isDraw(position) {
  return legalMoves(position).length === 0;
}

function randomChoice(items) {
  return items[Math.floor(Math.random() * items.length)];
}

function opponentOf(player) {
  return player === AI ? HUMAN : AI;
}

function winningMove(position, player) {
  const moves = legalMoves(position);
  for (const move of moves) {
    const testBoard = cloneBoard(position);
    dropDisc(testBoard, move, player);
    if (hasWinner(testBoard, player)) return move;
  }
  return null;
}

function tacticalMove(position, player) {
  const winNow = winningMove(position, player);
  if (winNow !== null) return winNow;

  const blockNow = winningMove(position, opponentOf(player));
  if (blockNow !== null) return blockNow;

  return null;
}

function moveFeatures(position, player, action) {
  const opponent = opponentOf(player);
  const after = cloneBoard(position);
  dropDisc(after, action, player);
  const opponentWinningMove = winningMove(position, opponent);
  const givesOpponentWin = legalMoves(after).some((move) => {
    const testBoard = cloneBoard(after);
    dropDisc(testBoard, move, opponent);
    return hasWinner(testBoard, opponent);
  });
  const windowCounts = countWindowFeatures(after, player);

  return {
    bias: 1,
    center: 1 - Math.abs(action - 3) / 3,
    winNow: hasWinner(after, player) ? 1 : 0,
    blockWin: opponentWinningMove === action ? 1 : 0,
    ownTwos: windowCounts.ownTwos / 20,
    ownThrees: windowCounts.ownThrees / 10,
    oppTwos: windowCounts.oppTwos / 20,
    oppThrees: windowCounts.oppThrees / 10,
    givesOpponentWin: givesOpponentWin ? 1 : 0,
  };
}

function featureValue(features) {
  return Object.entries(features).reduce(
    (total, [name, value]) => total + (learner.weights[name] || 0) * value,
    0
  );
}

function moveValue(position, player, action) {
  const tableValue = qValues(boardKey(position, player))[action];
  return tableValue + featureValue(moveFeatures(position, player, action));
}

function bestMove(position, player, exploration = learner.epsilon, useTactics = true) {
  const moves = legalMoves(position);
  if (moves.length === 0) return null;

  if (useTactics) {
    const forcedMove = tacticalMove(position, player);
    if (forcedMove !== null) return forcedMove;
  }

  if (Math.random() < exploration) {
    return randomChoice(moves);
  }

  let bestScore = -Infinity;
  let choices = [];

  for (const move of moves) {
    const score = moveValue(position, player, move);
    if (score > bestScore) {
      bestScore = score;
      choices = [move];
    } else if (score === bestScore) {
      choices.push(move);
    }
  }

  return randomChoice(choices);
}

function updateQ(before, player, action, reward, after, done) {
  const currentValues = qValues(boardKey(before, player));
  const oldValue = currentValues[action];
  const features = moveFeatures(before, player, action);
  const oldCombinedValue = oldValue + featureValue(features);
  const future = done ? 0 : Math.max(...legalMoves(after).map((move) => moveValue(after, player, move)));
  const target = reward + learner.gamma * future;
  const error = target - oldCombinedValue;

  currentValues[action] = oldValue + learner.alpha * error;
  for (const [name, value] of Object.entries(features)) {
    learner.weights[name] = (learner.weights[name] || 0) + learner.featureAlpha * error * value;
  }
}

function renderBoard() {
  boardEl.innerHTML = "";
  for (let row = 0; row < ROWS; row += 1) {
    for (let col = 0; col < COLS; col += 1) {
      const cell = document.createElement("button");
      cell.className = "cell";
      cell.type = "button";
      cell.setAttribute("aria-label", `Column ${col + 1}, row ${row + 1}`);
      cell.dataset.col = String(col);
      if (board[row][col] === HUMAN) cell.classList.add("human");
      if (board[row][col] === AI) cell.classList.add("ai");
      if (lastMove && lastMove.row === row && lastMove.col === col) {
        cell.classList.add("dropping");
        cell.style.setProperty("--fall-rows", String(row + 1));
      }
      if (isWinningCell(row, col)) {
        cell.classList.add("winning");
      }
      cell.disabled = gameOver || board[0][col] !== EMPTY;
      boardEl.append(cell);
    }
  }
}

function updateMetrics() {
  humanWinsEl.textContent = scores.human;
  aiWinsEl.textContent = scores.ai;
  drawsEl.textContent = scores.draws;
  trainingGamesEl.textContent = trainingGames.toLocaleString();
  knownStatesEl.textContent = learner.q.size.toLocaleString();
  epsilonEl.textContent = `${Math.round(learner.epsilon * 100)}%`;
  memoryStatusEl.textContent = memoryStatus;
  policyStatusEl.textContent = pureLearningMode ? "Pure Q" : "Hybrid";
  const rate = recentAiWins.length
    ? Math.round((recentAiWins.filter(Boolean).length / recentAiWins.length) * 100)
    : 0;
  recentRateEl.textContent = `${rate}%`;
  childModeBtn.textContent = childMode ? "Child mode on" : "Best move mode";
  childModeBtn.setAttribute("aria-pressed", String(childMode));
  tacticsModeBtn.textContent = pureLearningMode ? "Pure learning on" : "Pure learning off";
  tacticsModeBtn.setAttribute("aria-pressed", String(pureLearningMode));
}

function setStatus(message) {
  statusEl.textContent = message;
}

function setResult(message, type) {
  resultBannerEl.textContent = message;
  resultBannerEl.className = `result-banner ${type || ""}`.trim();
}

function clearResult() {
  setResult("", "");
}

function clearAutoRestart() {
  window.clearTimeout(autoRestartTimer);
  autoRestartTimer = null;
}

function scheduleAutoRestart() {
  clearAutoRestart();
  autoRestartTimer = window.setTimeout(resetGame, AUTO_RESTART_DELAY);
}

function finishGame(winner) {
  gameOver = true;
  markWinningLine(winner);
  if (winner === HUMAN) {
    scores.human += 1;
    setResult("Human won", "human");
    setStatus("Human won. New game starts in 4 seconds.");
    learnFromHumanGame(LOSS_REWARD, true);
  } else if (winner === AI) {
    scores.ai += 1;
    setResult("AI won", "ai");
    setStatus("AI won. New game starts in 4 seconds.");
    learnFromHumanGame(WIN_REWARD, true);
  } else {
    scores.draws += 1;
    setResult("Draw", "draw");
    setStatus("Draw. New game starts in 4 seconds.");
    learnFromHumanGame(DRAW_REWARD, true);
  }
  updateMetrics();
  renderBoard();
  scheduleBrainSave();
  scheduleAutoRestart();
}

function learnFromHumanGame(finalReward, done) {
  if (humanAiHistory.length === 0) return;
  const last = humanAiHistory[humanAiHistory.length - 1];
  updateQ(last.before, AI, last.action, finalReward, board, done);
  for (let i = humanAiHistory.length - 2; i >= 0; i -= 1) {
    const item = humanAiHistory[i];
    updateQ(item.before, AI, item.action, STEP_REWARD, item.after, false);
  }
}

function aiTurn() {
  if (gameOver) return;
  const before = cloneBoard(board);
  const move = bestMove(board, AI, childMode ? learner.epsilon : 0, !pureLearningMode);
  if (move === null) {
    finishGame(null);
    return;
  }

  const row = dropDisc(board, move, AI);
  lastMove = { row, col: move, player: AI };
  humanAiHistory.push({ before, action: move, after: cloneBoard(board) });
  playKling();

  if (hasWinner(board, AI)) {
    finishGame(AI);
    return;
  }
  if (isDraw(board)) {
    finishGame(null);
    return;
  }

  learnFromHumanGame(STEP_REWARD, false);
  setStatus("Your turn. Drop a red disc.");
  renderBoard();
  updateMetrics();
}

function humanTurn(col) {
  if (gameOver || board[0][col] !== EMPTY) return;
  const row = dropDisc(board, col, HUMAN);
  lastMove = { row, col, player: HUMAN };
  playKling();
  if (hasWinner(board, HUMAN)) {
    finishGame(HUMAN);
    return;
  }
  if (isDraw(board)) {
    finishGame(null);
    return;
  }

  setStatus("AI is thinking...");
  renderBoard();
  window.setTimeout(aiTurn, AI_THINK_DELAY);
}

function resetGame() {
  clearAutoRestart();
  board = createBoard();
  gameOver = false;
  humanAiHistory = [];
  lastMove = null;
  winningLine = [];
  starLayerEl.innerHTML = "";
  clearResult();
  setStatus("Your turn. Drop a red disc.");
  renderBoard();
  updateMetrics();
}

function trainOneSelfPlayGame() {
  const trainingBoard = createBoard();
  const histories = {
    [HUMAN]: [],
    [AI]: [],
  };
  let player = Math.random() < 0.5 ? HUMAN : AI;
  let winner = null;

  while (true) {
    const before = cloneBoard(trainingBoard);
    const move = bestMove(trainingBoard, player, learner.epsilon, !pureLearningMode);
    if (move === null) break;
    dropDisc(trainingBoard, move, player);
    const after = cloneBoard(trainingBoard);
    histories[player].push({ before, action: move, after });

    if (hasWinner(trainingBoard, player)) {
      winner = player;
      break;
    }
    if (isDraw(trainingBoard)) break;

    const opponent = player === AI ? HUMAN : AI;
    updateQ(before, player, move, STEP_REWARD, after, false);
    player = opponent;
  }

  for (const playerId of [HUMAN, AI]) {
    const history = histories[playerId];
    for (let i = history.length - 1; i >= 0; i -= 1) {
      const item = history[i];
      let reward = STEP_REWARD;
      const done = i === history.length - 1;
      if (done) {
        if (winner === playerId) reward = WIN_REWARD;
        else if (winner === null) reward = DRAW_REWARD;
        else reward = LOSS_REWARD;
      }
      updateQ(item.before, playerId, item.action, reward, item.after, done);
    }
  }

  learner.epsilon = Math.max(learner.minEpsilon, learner.epsilon * learner.epsilonDecay);
  trainingGames += 1;
  recentAiWins.push(winner === AI);
  if (recentAiWins.length > 300) recentAiWins.shift();
}

function trainBatch() {
  const requested = Number.parseInt(trainCountEl.value, 10);
  const games = Number.isFinite(requested) ? Math.min(Math.max(requested, 1), 100000) : 10000;
  trainBtn.disabled = true;
  trainBtn.textContent = "Training...";

  let played = 0;
  function runChunk() {
    const chunkEnd = Math.min(played + 500, games);
    while (played < chunkEnd) {
      trainOneSelfPlayGame();
      played += 1;
    }
    updateMetrics();

    if (played < games) {
      window.setTimeout(runChunk, 0);
      return;
    }

    trainBtn.disabled = false;
    trainBtn.textContent = "Train self-play";
    setResult("Learning finished", "draw");
    setStatus(`Learning finished. Played ${games.toLocaleString()} training games.`);
    saveBrainNow(false);
  }

  runChunk();
}

async function resetBrain() {
  learner.q.clear();
  learner.weights = freshWeights();
  learner.epsilon = START_EPSILON;
  childMode = true;
  pureLearningMode = true;
  trainingGames = 0;
  recentAiWins = [];
  memoryStatus = "Empty";
  resetGame();
  try {
    await deleteBrain();
    setStatus("AI brain reset. Pure child mode is on and all learned memory has been cleared.");
  } catch (error) {
    setStatus(`Brain reset, but stored memory could not be cleared: ${error.message}`);
  }
  updateMetrics();
  updateDiagnostics();
}

document.addEventListener("pointerdown", unlockAudio, { once: true, capture: true });
document.addEventListener("keydown", unlockAudio, { once: true, capture: true });

boardEl.addEventListener("click", (event) => {
  const cell = event.target.closest(".cell");
  if (!cell) return;
  humanTurn(Number.parseInt(cell.dataset.col, 10));
});

newGameBtn.addEventListener("click", resetGame);
resetBrainBtn.addEventListener("click", resetBrain);
trainBtn.addEventListener("click", trainBatch);
saveBrainBtn.addEventListener("click", saveBrainNow);
childModeBtn.addEventListener("click", () => {
  childMode = !childMode;
  updateMetrics();
});
tacticsModeBtn.addEventListener("click", () => {
  pureLearningMode = !pureLearningMode;
  resetGame();
  setStatus(
    pureLearningMode
      ? "Pure learning mode: fixed win/block tactics are off."
      : "Hybrid mode: fixed immediate win/block tactics are on."
  );
  updateDiagnostics();
});

function testBlockThreeInRow() {
  const testBoard = createBoard();
  dropDisc(testBoard, 0, HUMAN);
  dropDisc(testBoard, 1, HUMAN);
  dropDisc(testBoard, 2, HUMAN);
  return tacticalMove(testBoard, AI) === 3;
}

function updateDiagnostics() {
  document.documentElement.dataset.tacticalBlockThreeTest = String(testBlockThreeInRow());
  document.documentElement.dataset.pureLearningMode = String(pureLearningMode);
}

renderBoard();
updateMetrics();
updateDiagnostics();
loadBrain();
