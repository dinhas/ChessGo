import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import type { CSSProperties } from 'react';
import { Chessboard } from 'react-chessboard';
import type { ChessboardOptions } from 'react-chessboard';
import { Chess } from 'chess.js';
import {
  ArrowUpDown,
  Bot,
  Copy,
  Crown,
  Flag,
  Pause,
  Play,
  RefreshCw,
  Sparkles,
  Square,
  Swords,
  Timer,
  Trophy,
  Undo2,
  User,
  Volume2,
  VolumeX,
} from 'lucide-react';
import { api, connectEvents, MATERIAL, MCTS_ONLY, modelPayload } from './api';
import type { GameState, MatchJob } from './api';

// ---------------------------------------------------------------------------
// Display-only helpers. Legality, FEN and game status always come from the
// C++ engine through the backend; chess.js here only renders SAN/captures.
// ---------------------------------------------------------------------------

const START_FEN = 'rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1';

const THEMES: Record<string, { light: string; dark: string; label: string }> = {
  brown: { light: '#f0d9b5', dark: '#b58863', label: 'Classic brown' },
  green: { light: '#eeeed2', dark: '#769656', label: 'Tournament green' },
  blue: { light: '#dee3e6', dark: '#8ca2ad', label: 'Ice blue' },
  midnight: { light: '#c9cbe8', dark: '#5b5fa6', label: 'Midnight violet' },
};

const PIECE_GLYPH: Record<string, string> = {
  K: '♚', Q: '♛', R: '♜', B: '♝', N: '♞', P: '♟',
};
const PIECE_VALUE: Record<string, number> = { p: 1, n: 3, b: 3, r: 5, q: 9 };

type VerboseMove = {
  san: string;
  color: string;
  captured?: string;
  promotion?: string;
};

function mirrorGame(state: GameState | null): { san: string[]; verbose: VerboseMove[] } {
  if (!state) return { san: [], verbose: [] };
  try {
    const chess = new Chess(state.start_fen ?? undefined);
    const verbose: VerboseMove[] = [];
    for (const uci of state.history_uci) {
      const move = chess.move({
        from: uci.slice(0, 2),
        to: uci.slice(2, 4),
        promotion: uci.length > 4 ? uci[4] : undefined,
      });
      verbose.push({
        san: move.san,
        color: move.color,
        captured: move.captured,
        promotion: move.promotion,
      });
    }
    return { san: verbose.map((m) => m.san), verbose };
  } catch {
    return { san: state.history_uci, verbose: [] };
  }
}

function parseFenBoard(fen: string): Map<string, string> {
  const map = new Map<string, string>();
  const rows = (fen.split(' ')[0] ?? '').split('/');
  rows.forEach((row, rowIndex) => {
    let file = 0;
    for (const ch of row) {
      if (/\d/.test(ch)) {
        file += Number(ch);
      } else {
        map.set(`${'abcdefgh'[file]}${8 - rowIndex}`, ch);
        file += 1;
      }
    }
  });
  return map;
}

function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

// Tiny WebAudio synth — move/capture/check/end clicks without audio assets.
let audioCtx: AudioContext | null = null;
function tone(freq: number, duration: number, type: OscillatorType, gain: number, delay = 0) {
  try {
    audioCtx = audioCtx ?? new AudioContext();
    const start = audioCtx.currentTime + delay;
    const osc = audioCtx.createOscillator();
    const env = audioCtx.createGain();
    osc.type = type;
    osc.frequency.value = freq;
    env.gain.setValueAtTime(gain, start);
    env.gain.exponentialRampToValueAtTime(0.0001, start + duration);
    osc.connect(env).connect(audioCtx.destination);
    osc.start(start);
    osc.stop(start + duration);
  } catch {
    /* audio unavailable — ignore */
  }
}
function playSound(kind: 'move' | 'capture' | 'check' | 'end', enabled: boolean) {
  if (!enabled) return;
  if (kind === 'move') tone(520, 0.07, 'triangle', 0.12);
  else if (kind === 'capture') {
    tone(210, 0.1, 'triangle', 0.18);
    tone(140, 0.12, 'sine', 0.14, 0.02);
  } else if (kind === 'check') {
    tone(880, 0.09, 'sine', 0.14);
    tone(1174, 0.12, 'sine', 0.12, 0.08);
  } else {
    tone(659, 0.12, 'sine', 0.12);
    tone(523, 0.12, 'sine', 0.12, 0.1);
    tone(392, 0.2, 'sine', 0.12, 0.2);
  }
}

function cpToWhitePercent(cpWhite: number | null): number {
  if (cpWhite === null) return 50;
  const clamped = Math.max(-1200, Math.min(1200, cpWhite));
  return 50 + 50 * (2 / (1 + Math.exp(-0.00368208 * clamped)) - 1);
}

function formatEval(cpWhite: number | null): string {
  if (cpWhite === null) return '—';
  const pawns = cpWhite / 100;
  return `${pawns >= 0 ? '+' : ''}${pawns.toFixed(1)}`;
}

// ---------------------------------------------------------------------------

interface Settings {
  theme: string;
  sound: boolean;
}

function loadSettings(): Settings {
  try {
    const raw = localStorage.getItem('chessgo-ui-settings');
    if (raw) {
      const parsed = JSON.parse(raw) as Partial<Settings>;
      return { theme: parsed.theme && THEMES[parsed.theme] ? parsed.theme : 'green', sound: parsed.sound !== false };
    }
  } catch {
    /* corrupted settings — fall back to defaults */
  }
  return { theme: 'green', sound: true };
}

export default function App() {
  const [game, setGame] = useState<GameState | null>(null);
  const [engineFound, setEngineFound] = useState<boolean | null>(null);
  const [matchBinaryFound, setMatchBinaryFound] = useState(false);
  const [checkpoints, setCheckpoints] = useState<
    {
      path: string;
      label: string;
      input_planes?: number | null;
      featureset?: string | null;
      zero_planes?: number[] | null;
    }[]
  >([]);
  const [error, setError] = useState<string | null>(null);
  const [tab, setTab] = useState<'play' | 'bots' | 'match'>('play');
  const [settings, setSettings] = useState<Settings>(loadSettings);

  // New-game form state
  const [humanColor, setHumanColor] = useState<'white' | 'black'>('white');
  const [botModel, setBotModel] = useState<string>(MCTS_ONLY);
  const [whiteModel, setWhiteModel] = useState<string>(MCTS_ONLY);
  const [blackModel, setBlackModel] = useState<string>(MCTS_ONLY);
  const [visits, setVisits] = useState(200);
  const [visitsWhite, setVisitsWhite] = useState(200);
  const [visitsBlack, setVisitsBlack] = useState(200);
  const [speedMs, setSpeedMs] = useState(800);
  const [fenInput, setFenInput] = useState('');
  const [busy, setBusy] = useState(false);

  // Board interaction state
  const [selected, setSelected] = useState<string | null>(null);
  const [pendingPromo, setPendingPromo] = useState<{ from: string; to: string; options: string[] } | null>(null);
  const [flipOverride, setFlipOverride] = useState<'white' | 'black' | null>(null);

  // Batch match state
  const [matchJob, setMatchJob] = useState<MatchJob | null>(null);
  const [matchGames, setMatchGames] = useState(20);
  const [matchVisitsA, setMatchVisitsA] = useState(32);
  const [matchVisitsB, setMatchVisitsB] = useState(32);
  const [matchSeed, setMatchSeed] = useState(1);

  // Thinking timer
  const [thinkSecs, setThinkSecs] = useState(0);
  const thinkingSince = useRef<number | null>(null);
  const prevHistoryLen = useRef(0);

  useEffect(() => {
    localStorage.setItem('chessgo-ui-settings', JSON.stringify(settings));
  }, [settings]);

  const refreshAll = useCallback(async () => {
    try {
      const [health, models, state] = await Promise.all([api.health(), api.models(), api.state()]);
      setEngineFound(health.engine.found);
      setMatchBinaryFound(health.match.found);
      setCheckpoints(models.checkpoints);
      setGame(state);
      setMatchJob(await api.match().catch(() => null));
    } catch (e) {
      setError(errorMessage(e));
    }
  }, []);

  useEffect(() => {
    void refreshAll();
    const disconnect = connectEvents((event) => {
      if (event.type === 'state' || event.type === 'thinking') setGame(event.state);
      else if (event.type === 'error') {
        setError(event.message);
        if (event.state) setGame(event.state);
      } else if (event.type === 'match') setMatchJob(event.match);
    });
    return disconnect;
  }, [refreshAll]);

  // Default model selections once checkpoints are known. Runs only when the
  // checkpoint list arrives, so re-picking "MCTS only" afterwards sticks.
  useEffect(() => {
    if (checkpoints.length === 0) return;
    const isNoModel = (v: string) => v === MATERIAL || v === MCTS_ONLY;
    const first = checkpoints[0].path;
    setBotModel((v) => (isNoModel(v) ? first : v));
    setWhiteModel((v) => (isNoModel(v) ? first : v));
    setBlackModel((v) => (isNoModel(v) ? checkpoints[1]?.path ?? first : v));
  }, [checkpoints]);

  // Poll batch-match progress (the match binary reports only at the end, so
  // this is an elapsed-time heartbeat rather than per-game progress).
  useEffect(() => {
    if (!matchJob?.running) return;
    const timer = setInterval(() => {
      api.match().then(setMatchJob).catch(() => undefined);
    }, 1500);
    return () => clearInterval(timer);
  }, [matchJob?.running]);

  const mirror = useMemo(() => mirrorGame(game), [game]);
  const boardPieces = useMemo(() => (game ? parseFenBoard(game.fen) : new Map<string, string>()), [game]);

  const orientation: 'white' | 'black' =
    flipOverride ?? (game?.mode === 'human' ? (game.human_color as 'white' | 'black') : 'white');
  const topColor = orientation === 'white' ? 'black' : 'white';
  const bottomColor = orientation;

  // Sounds + thinking timer when the game state changes.
  const historyKey = game?.history_uci.join(' ') ?? '';
  const resultKey = game?.result?.title ?? '';
  useEffect(() => {
    const len = game?.history_uci.length ?? 0;
    if (game && len > prevHistoryLen.current) {
      const last = mirror.verbose[mirror.verbose.length - 1];
      const san = mirror.san[mirror.san.length - 1] ?? '';
      if (san.includes('#') || san.includes('+')) playSound('check', settings.sound);
      else if (last?.captured) playSound('capture', settings.sound);
      else playSound('move', settings.sound);
    }
    prevHistoryLen.current = len;
    if (game?.result) playSound('end', settings.sound);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [historyKey, resultKey]);

  useEffect(() => {
    if (game?.thinking_color) {
      thinkingSince.current = Date.now();
      setThinkSecs(0);
      const timer = setInterval(() => {
        if (thinkingSince.current) setThinkSecs((Date.now() - thinkingSince.current) / 1000);
      }, 100);
      return () => clearInterval(timer);
    }
    thinkingSince.current = null;
    setThinkSecs(0);
  }, [game?.thinking_color]);

  useEffect(() => {
    setSelected(null);
    setPendingPromo(null);
  }, [game?.fen]);

  const attemptMove = useCallback(
    async (uci: string) => {
      setSelected(null);
      setPendingPromo(null);
      try {
        const state = await api.move(uci);
        setGame(state);
      } catch (e) {
        setError(errorMessage(e));
        api.state().then(setGame).catch(() => undefined);
      }
    },
    [],
  );

  const squareStyles = useMemo(() => {
    const styles: Record<string, CSSProperties> = {};
    if (!game?.started) return styles;
    const shadows: Record<string, string[]> = {};
    const addShadow = (square: string, shadow: string) => {
      (shadows[square] = shadows[square] ?? []).push(shadow);
    };
    const last = game.history_uci[game.history_uci.length - 1];
    if (last) {
      addShadow(last.slice(0, 2), 'inset 0 0 0 999px rgba(246, 196, 69, 0.38)');
      addShadow(last.slice(2, 4), 'inset 0 0 0 999px rgba(246, 196, 69, 0.38)');
    }
    if (selected) {
      addShadow(selected, 'inset 0 0 0 3px rgba(20, 20, 20, 0.55)');
      const epSquare = game.fen.split(' ')[3];
      for (const move of game.legals) {
        if (!move.startsWith(selected)) continue;
        const to = move.slice(2, 4);
        const isCapture = boardPieces.has(to) || to === epSquare;
        styles[to] = {
          ...(styles[to] ?? {}),
          backgroundImage: isCapture
            ? 'radial-gradient(circle, transparent 0%, transparent 62%, rgba(15,15,15,0.38) 64%, rgba(15,15,15,0.38) 80%, transparent 83%)'
            : 'radial-gradient(circle, rgba(15,15,15,0.32) 0%, rgba(15,15,15,0.32) 17%, transparent 20%)',
        };
      }
    }
    if (game.status === 'check' || game.status === 'checkmate') {
      const king = game.side_to_move === 'white' ? 'K' : 'k';
      for (const [square, piece] of boardPieces) {
        if (piece === king) addShadow(square, 'inset 0 0 0 999px rgba(220, 38, 38, 0.45)');
      }
    }
    for (const [square, list] of Object.entries(shadows)) {
      styles[square] = { ...(styles[square] ?? {}), boxShadow: list.join(', ') };
    }
    return styles;
  }, [game, selected, boardPieces]);

  const boardOptions: ChessboardOptions = useMemo(() => {
    const theme = THEMES[settings.theme] ?? THEMES.green;
    const canMove = Boolean(game?.can_human_move);
    return {
      position: game?.fen ?? START_FEN,
      boardOrientation: orientation,
      darkSquareStyle: { backgroundColor: theme.dark },
      lightSquareStyle: { backgroundColor: theme.light },
      squareStyles,
      animationDurationInMs: 180,
      allowDrawingArrows: true,
      clearArrowsOnClick: false,
      canDragPiece: ({ square }) =>
        canMove && square !== null && (game?.legals.some((m) => m.startsWith(square)) ?? false),
      onPieceDrop: ({ sourceSquare, targetSquare }) => {
        if (!game || !targetSquare || !canMove) return false;
        const exact = game.legals.filter((m) => m.startsWith(`${sourceSquare}${targetSquare}`));
        if (exact.length === 0) return false;
        if (exact.length > 1) {
          setPendingPromo({ from: sourceSquare, to: targetSquare, options: exact });
          setSelected(sourceSquare);
          return false;
        }
        void attemptMove(exact[0]);
        return true;
      },
      onSquareClick: ({ square }) => {
        if (!game || !canMove) return;
        if (pendingPromo) {
          setPendingPromo(null);
          return;
        }
        if (selected) {
          const exact = game.legals.filter((m) => m.startsWith(`${selected}${square}`));
          if (exact.length === 1) {
            void attemptMove(exact[0]);
            return;
          }
          if (exact.length > 1) {
            setPendingPromo({ from: selected, to: square, options: exact });
            return;
          }
        }
        const ownPiece = boardPieces.get(square);
        const isOwn = ownPiece !== undefined && (game.side_to_move === 'white' ? ownPiece === ownPiece.toUpperCase() : ownPiece === ownPiece.toLowerCase());
        if (isOwn && game.legals.some((m) => m.startsWith(square))) {
          setSelected(square === selected ? null : square);
        } else {
          setSelected(null);
        }
      },
    };
  }, [game, orientation, settings.theme, squareStyles, selected, pendingPromo, boardPieces, attemptMove]);

  const runAction = useCallback(async (action: () => Promise<GameState>) => {
    setBusy(true);
    setError(null);
    try {
      setGame(await action());
    } catch (e) {
      setError(errorMessage(e));
    } finally {
      setBusy(false);
    }
  }, []);

  const startHumanGame = (startFen?: string) =>
    runAction(() =>
      api.newGame({
        mode: 'human',
        human_color: humanColor,
        white_model: humanColor === 'white' ? null : modelPayload(botModel),
        black_model: humanColor === 'black' ? null : modelPayload(botModel),
        visits_white: visits,
        visits_black: visits,
        start_fen: startFen ?? null,
      }),
    );

  const startBotGame = () =>
    runAction(() =>
      api.newGame({
        mode: 'bot-vs-bot',
        human_color: 'white',
        white_model: modelPayload(whiteModel),
        black_model: modelPayload(blackModel),
        visits_white: visitsWhite,
        visits_black: visitsBlack,
        speed_ms: speedMs,
      }),
    );

  // Head-to-head preset: White/candidate plays MCTS only (material
  // evaluator, no inference), Black/opponent plays the current neural pick.
  const applyMctsOnlyVsModel = () => {
    const isNoModel = (v: string) => v === MATERIAL || v === MCTS_ONLY;
    const neuralPick =
      [blackModel, whiteModel, botModel].find((v) => !isNoModel(v)) ?? checkpoints[0]?.path ?? MCTS_ONLY;
    setWhiteModel(MCTS_ONLY);
    setBlackModel(neuralPick);
  };

  const startMatch = async () => {
    setError(null);
    try {
      const job = await api.startMatch({
        candidate_model: modelPayload(whiteModel),
        opponent_model: modelPayload(blackModel),
        candidate_visits: matchVisitsA,
        opponent_visits: matchVisitsB,
        games: matchGames,
        seed: matchSeed,
        swap_colors: true,
      });
      setMatchJob(job);
    } catch (e) {
      setError(errorMessage(e));
    }
  };

  const copyPgn = async () => {
    const moves = mirror.san;
    const pairs: string[] = [];
    for (let i = 0; i < moves.length; i += 2) {
      pairs.push(`${i / 2 + 1}. ${moves[i]}${moves[i + 1] ? ` ${moves[i + 1]}` : ''}`);
    }
    try {
      await navigator.clipboard.writeText(pairs.join(' '));
    } catch {
      setError('Clipboard unavailable in this browser context.');
    }
  };

  const modelOptions = (value: string, onChange: (v: string) => void, label: string) => (
    <label className="field">
      <span>{label}</span>
      <select value={value} onChange={(e) => onChange(e.target.value)}>
        <option value={MCTS_ONLY}>MCTS only — material evaluator, no neural net (weak toy)</option>
        {checkpoints.map((c) => (
          <option key={c.path} value={c.path}>
            {c.label}
            {c.input_planes === 20 || c.featureset === 'nohistory20'
              ? ' · 20-plane (new)'
              : c.input_planes === 56 || c.featureset === 'history56'
                ? ' · 56-plane history (old)'
                : ''}
            {c.zero_planes && c.zero_planes.length > 0
              ? ` · planes ${c.zero_planes.join(', ')} masked to training values (0)`
              : ''}
          </option>
        ))}
      </select>
    </label>
  );

  const capturedBy = (color: 'white' | 'black') =>
    mirror.verbose
      .filter((m) => m.captured && (color === 'white' ? m.color === 'w' : m.color === 'b'))
      .map((m) => m.captured as string);

  const materialDiff = (() => {
    let diff = 0;
    for (const piece of capturedBy('white')) diff += PIECE_VALUE[piece] ?? 0;
    for (const piece of capturedBy('black')) diff -= PIECE_VALUE[piece] ?? 0;
    return diff;
  })();

  const playerRow = (color: 'white' | 'black') => {
    const isHuman = game?.mode === 'human' && game.human_color === color;
    const name = isHuman ? 'You' : (game?.models[color] ?? '—');
    const captured = capturedBy(color);
    const glyphColor = color === 'white' ? 'black' : 'white';
    const diffHere = color === 'white' ? materialDiff : -materialDiff;
    return (
      <div className="player-row">
        <span className="player-name">
          {isHuman ? <User size={15} /> : <Bot size={15} />}
          {name} ({color})
          {game?.thinking_color === color && (
            <span className="thinking">
              <span className="pulse-dot" /> thinking {thinkSecs.toFixed(1)}s
            </span>
          )}
        </span>
        <span className="captured" aria-label="captured pieces">
          {captured.map((piece, i) => (
            <span key={i} className={glyphColor === 'white' ? 'glyph-white' : 'glyph-black'}>
              {PIECE_GLYPH[glyphColor === 'white' ? piece.toUpperCase() : piece.toLowerCase()]}
            </span>
          ))}
          {diffHere > 0 && <span className="material-diff">+{diffHere}</span>}
        </span>
      </div>
    );
  };

  const statusText = (() => {
    if (!game?.started) return 'Set up a game to begin.';
    if (game.result) return game.result.title;
    if (game.status === 'check') return `Check — ${game.side_to_move} to move`;
    return `${game.side_to_move === 'white' ? 'White' : 'Black'} to move`;
  })();

  const matchResult = matchJob?.result ?? null;
  const ci = (matchResult?.score_ci95 as [number, number] | undefined) ?? [0, 1];

  return (
    <div className="app">
      <header className="header">
        <div className="logo">
          <Crown size={26} />
          <div>
            <h1>Chessgo</h1>
            <p>your neural bot, live in the browser</p>
          </div>
        </div>
        <div className="header-controls">
          <span className={`pill ${engineFound ? 'ok' : 'bad'}`}>
            engine {engineFound === null ? '…' : engineFound ? 'ready' : 'not found'}
          </span>
          <label className="field inline">
            <span>Board</span>
            <select
              value={settings.theme}
              onChange={(e) => setSettings((s) => ({ ...s, theme: e.target.value }))}
            >
              {Object.entries(THEMES).map(([key, theme]) => (
                <option key={key} value={key}>
                  {theme.label}
                </option>
              ))}
            </select>
          </label>
          <button
            className="icon-btn"
            title={settings.sound ? 'Mute sounds' : 'Unmute sounds'}
            onClick={() => setSettings((s) => ({ ...s, sound: !s.sound }))}
          >
            {settings.sound ? <Volume2 size={17} /> : <VolumeX size={17} />}
          </button>
        </div>
      </header>

      {engineFound === false && (
        <div className="banner danger">
          <strong>chessgo-uci not found.</strong> Build the C++ binaries (see <code>docs/ui.md</code>) or
          relaunch with <code>--uci-bin</code> / <code>CHESSGO_UCI</code>. The UI itself is running; moves need the
          engine. Checkpoint-less play is impossible until then — training is also not run from here.
        </div>
      )}
      {error && (
        <div className="banner danger" role="alert">
          <span>{error}</span>
          <button className="icon-btn" onClick={() => setError(null)} aria-label="Dismiss">
            ✕
          </button>
        </div>
      )}

      <main className="layout">
        <section className="board-col">
          {playerRow(topColor)}
          <div className="board-row">
            <EvalBar cpWhite={game?.eval_cp_white ?? null} orientation={orientation} />
            <div className="board-wrap">
              <Chessboard options={boardOptions} />
              {pendingPromo && (
                <div className="promo-overlay">
                  <p>Promote to</p>
                  <div className="promo-row">
                    {pendingPromo.options.map((uci) => {
                      const piece = uci[4].toUpperCase();
                      const glyph = PIECE_GLYPH[game?.side_to_move === 'white' ? piece : piece.toLowerCase()];
                      return (
                        <button
                          key={uci}
                          className="promo-btn"
                          onClick={() => void attemptMove(uci)}
                          aria-label={`Promote to ${piece}`}
                        >
                          {glyph}
                        </button>
                      );
                    })}
                  </div>
                  <button className="btn ghost" onClick={() => setPendingPromo(null)}>
                    Cancel
                  </button>
                </div>
              )}
              {game?.result && (
                <div className="result-overlay">
                  <Trophy size={30} />
                  <h2>{game.result.title}</h2>
                  <button className="btn primary" onClick={() => void (tab === 'bots' ? startBotGame() : startHumanGame())}>
                    <RefreshCw size={15} /> Rematch
                  </button>
                </div>
              )}
            </div>
          </div>
          {playerRow(bottomColor)}
          <div className="status-line">
            <span className={game?.thinking_color ? 'thinking-text' : ''}>{statusText}</span>
            {game?.thinking_color && (
              <button className="btn small danger-outline" onClick={() => void runAction(() => api.stopSearch())}>
                <Square size={13} /> Stop search
              </button>
            )}
          </div>
        </section>

        <aside className="side-col">
          <nav className="tabs" role="tablist">
            <button className={tab === 'play' ? 'tab active' : 'tab'} onClick={() => setTab('play')}>
              <User size={15} /> Play the bot
            </button>
            <button className={tab === 'bots' ? 'tab active' : 'tab'} onClick={() => setTab('bots')}>
              <Swords size={15} /> Bot vs bot
            </button>
            <button className={tab === 'match' ? 'tab active' : 'tab'} onClick={() => setTab('match')}>
              <Trophy size={15} /> Batch match
            </button>
          </nav>

          {tab === 'play' && (
            <div className="panel">
              <h3>Play your trained bot</h3>
              <div className="row">
                <label className="field">
                  <span>Play as</span>
                  <select value={humanColor} onChange={(e) => setHumanColor(e.target.value as 'white' | 'black')}>
                    <option value="white">White</option>
                    <option value="black">Black</option>
                  </select>
                </label>
                {modelOptions(botModel, setBotModel, 'Bot checkpoint')}
              </div>
              <label className="field">
                <span>
                  Search visits per move: <strong>{visits}</strong> <small>(more = stronger, slower)</small>
                </span>
                <input
                  type="range"
                  min={16}
                  max={2000}
                  step={8}
                  value={visits}
                  onChange={(e) => setVisits(Number(e.target.value))}
                />
              </label>
              <div className="btn-row">
                <button className="btn primary" disabled={busy} onClick={() => void startHumanGame()}>
                  <Play size={15} /> New game
                </button>
                <button className="btn" disabled={busy || !game?.started} onClick={() => void runAction(() => api.undo())}>
                  <Undo2 size={15} /> Take back
                </button>
                <button className="btn danger-outline" disabled={busy || !game?.started} onClick={() => void runAction(() => api.resign())}>
                  <Flag size={15} /> Resign
                </button>
                <button className="btn" onClick={() => setFlipOverride(orientation === 'white' ? 'black' : 'white')}>
                  <ArrowUpDown size={15} /> Flip
                </button>
              </div>
              <label className="field">
                <span>Or start from a FEN</span>
                <textarea
                  rows={2}
                  value={fenInput}
                  placeholder="rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
                  onChange={(e) => setFenInput(e.target.value)}
                />
              </label>
              <button className="btn" disabled={busy || !fenInput.trim()} onClick={() => void startHumanGame(fenInput.trim())}>
                Load FEN &amp; play
              </button>
              {checkpoints.length === 0 && (
                <p className="hint">
                  No checkpoints found under <code>runs/</code>, <code>state/</code>, <code>checkpoints/</code>, <code>models/</code> or <code>outputs/</code> yet.
                  Train one (e.g. <code>train_sl.py</code>) or relaunch with <code>--model-a path/to/best.pt</code> —
                  until then the bot uses MCTS only (material evaluator).
                </p>
              )}
              <p className="hint">Click a piece or drag it — the dots/rings are the legal moves your C++ engine reports.</p>
            </div>
          )}

          {tab === 'bots' && (
            <div className="panel">
              <h3>Watch two models fight</h3>
              {modelOptions(whiteModel, setWhiteModel, 'White model')}
              {modelOptions(blackModel, setBlackModel, 'Black model')}
              <button className="btn" onClick={applyMctsOnlyVsModel}>
                Preset: White = MCTS only, Black = model + MCTS
              </button>
              <div className="row">
                <label className="field">
                  <span>White visits: {visitsWhite}</span>
                  <input type="range" min={16} max={2000} step={8} value={visitsWhite} onChange={(e) => setVisitsWhite(Number(e.target.value))} />
                </label>
                <label className="field">
                  <span>Black visits: {visitsBlack}</span>
                  <input type="range" min={16} max={2000} step={8} value={visitsBlack} onChange={(e) => setVisitsBlack(Number(e.target.value))} />
                </label>
              </div>
              <label className="field">
                <span>Pace between moves</span>
                <select value={speedMs} onChange={(e) => setSpeedMs(Number(e.target.value))}>
                  <option value={0}>Instant</option>
                  <option value={500}>0.5s</option>
                  <option value={1200}>1.2s</option>
                  <option value={2500}>2.5s</option>
                </select>
              </label>
              <div className="btn-row">
                <button className="btn primary" disabled={busy} onClick={() => void startBotGame()}>
                  <Sparkles size={15} /> Start duel
                </button>
                {game?.bot_paused ? (
                  <button className="btn" disabled={!game.started} onClick={() => void runAction(() => api.botControl('resume'))}>
                    <Play size={15} /> Resume
                  </button>
                ) : (
                  <button className="btn" disabled={!game?.bot_loop_running} onClick={() => void runAction(() => api.botControl('pause'))}>
                    <Pause size={15} /> Pause
                  </button>
                )}
                <button className="btn danger-outline" disabled={!game?.started} onClick={() => void runAction(() => api.botControl('stop'))}>
                  <Square size={15} /> Stop
                </button>
                <button className="btn" onClick={() => setFlipOverride(orientation === 'white' ? 'black' : 'white')}>
                  <ArrowUpDown size={15} /> Flip
                </button>
              </div>
              <p className="hint">
                Both bots run live through your UCI engines — the eval bar and graph update after every move. Same
                checkpoint on both sides is allowed: search-vs-search chaos.
              </p>
            </div>
          )}

          {tab === 'match' && (
            <div className="panel">
              <h3>Batch match — statistics, not a show</h3>
              {!matchBinaryFound && (
                <p className="hint danger-text">chessgo-match binary not found — this panel needs it built (docs/ui.md).</p>
              )}
              {modelOptions(whiteModel, setWhiteModel, 'Candidate (White in odd games)')}
              {modelOptions(blackModel, setBlackModel, 'Opponent')}
              <button className="btn" onClick={applyMctsOnlyVsModel}>
                Preset: candidate = MCTS only, opponent = model + MCTS
              </button>
              <div className="row">
                <label className="field">
                  <span>Games</span>
                  <input type="number" min={2} max={400} step={2} value={matchGames} onChange={(e) => setMatchGames(Number(e.target.value))} />
                </label>
                <label className="field">
                  <span>Seed</span>
                  <input type="number" value={matchSeed} onChange={(e) => setMatchSeed(Number(e.target.value))} />
                </label>
              </div>
              <div className="row">
                <label className="field">
                  <span>Candidate visits</span>
                  <input type="number" min={4} max={5000} step={4} value={matchVisitsA} onChange={(e) => setMatchVisitsA(Number(e.target.value))} />
                </label>
                <label className="field">
                  <span>Opponent visits</span>
                  <input type="number" min={4} max={5000} step={4} value={matchVisitsB} onChange={(e) => setMatchVisitsB(Number(e.target.value))} />
                </label>
              </div>
              <button className="btn primary" disabled={matchJob?.running} onClick={() => void startMatch()}>
                <Play size={15} /> Run match
              </button>
              {matchJob?.running && (
                <p className="hint">
                  <Timer size={14} /> Running headless in chessgo-match… {matchJob.elapsedSeconds?.toFixed(0) ?? 0}s elapsed.
                  The binary reports only when done — no per-game progress exists yet.
                </p>
              )}
              {matchJob?.error && <p className="hint danger-text">{matchJob.error}</p>}
              {matchResult && (
                <div className="match-result">
                  <div className="match-score">
                    <span>
                      <strong>{matchResult.wins ?? 0}W</strong> · {matchResult.draws ?? 0}D · {matchResult.losses ?? 0}L
                    </span>
                    <span>{matchResult.games ?? 0} games</span>
                  </div>
                  <div className="ci-bar" title={`score ${(matchResult.score ?? 0).toFixed(3)}, 95% CI [${ci[0].toFixed(2)}, ${ci[1].toFixed(2)}]`}>
                    <div className="ci-range" style={{ left: `${ci[0] * 100}%`, width: `${Math.max(1, (ci[1] - ci[0]) * 100)}%` }} />
                    <div className="ci-marker" style={{ left: `${(matchResult.score ?? 0.5) * 100}%` }} />
                    <div className="ci-fifty" />
                  </div>
                  <div className="match-stats">
                    <span>Score {((matchResult.score ?? 0) * 100).toFixed(1)}%</span>
                    <span>95% CI [{ci[0].toFixed(2)}, {ci[1].toFixed(2)}]</span>
                    <span>Elo diff {matchResult.elo_diff == null ? '—' : matchResult.elo_diff.toFixed(0)}</span>
                    <span>{(matchResult.gamesPerSecond ?? 0).toFixed(2)} games/s</span>
                  </div>
                  <p className="hint">Colour-swapped pairs with shared openings (chessgo-match). Results only — the match binary does not record move lists to replay yet.</p>
                </div>
              )}
            </div>
          )}

          <div className="panel moves-panel">
            <div className="moves-head">
              <h3>Moves</h3>
              <button className="btn small" disabled={mirror.san.length === 0} onClick={() => void copyPgn()}>
                <Copy size={13} /> Copy PGN
              </button>
            </div>
            {mirror.san.length === 0 ? (
              <p className="hint">No moves yet — start a game.</p>
            ) : (
              <ol className="move-list">
                {Array.from({ length: Math.ceil(mirror.san.length / 2) }, (_, i) => (
                  <li key={i}>
                    <span className="move-no">{i + 1}.</span>
                    <span className={i * 2 === mirror.san.length - 1 ? 'move current' : 'move'}>{mirror.san[i * 2]}</span>
                    <span className="move">{mirror.san[i * 2 + 1] ?? ''}</span>
                  </li>
                ))}
              </ol>
            )}
            <EvalGraph history={game?.eval_history ?? []} />
          </div>
        </aside>
      </main>

      <footer className="footer">
        Legal moves · FEN · game-end come from your C++ engine (authoritative). SAN and captured pieces in this page
        are a display mirror only and never decide a move.
      </footer>
    </div>
  );
}

function EvalBar({ cpWhite, orientation }: { cpWhite: number | null; orientation: 'white' | 'black' }) {
  const whitePct = cpToWhitePercent(cpWhite);
  // White's share grows upward when White is at the bottom.
  const whiteHeight = orientation === 'white' ? whitePct : 100 - whitePct;
  return (
    <div className="eval-bar-wrap" title={`Engine eval (White perspective): ${formatEval(cpWhite)}`}>
      <div className="eval-bar">
        <div className="eval-black" />
        <div className="eval-white" style={{ height: `${whiteHeight}%` }} />
        <div className="eval-mid" />
      </div>
      <span className="eval-num">{formatEval(cpWhite)}</span>
    </div>
  );
}

function EvalGraph({ history }: { history: { ply: number; cp: number }[] }) {
  if (history.length === 0) return null;
  const points = history
    .map((entry, i) => {
      const x = history.length === 1 ? 50 : (i / (history.length - 1)) * 100;
      const clamped = Math.max(-400, Math.min(400, entry.cp));
      const y = 18 - (clamped / 400) * 16;
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(' ');
  return (
    <div className="eval-graph">
      <span className="graph-label">Eval swing (White perspective)</span>
      <svg viewBox="0 0 100 36" preserveAspectRatio="none" className="sparkline" aria-hidden="true">
        <line x1="0" y1="18" x2="100" y2="18" />
        <polyline points={points} />
      </svg>
    </div>
  );
}
