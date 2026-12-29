// Thin REST/WS client for the Chessgo UI backend (python/chessgo/ui_server.py).
// The server (C++ engine via the backend) is authoritative for legality, FEN
// and game status; this client only transports moves and snapshots.

export interface GameState {
  started: boolean;
  mode: 'human' | 'bot-vs-bot';
  human_color: string;
  fen: string;
  status: string;
  side_to_move: string;
  legals: string[];
  history_uci: string[];
  start_fen: string | null;
  thinking_color: string | null;
  can_human_move: boolean;
  eval_cp_white: number | null;
  eval_history: { ply: number; cp: number }[];
  result: { winner: string; reason: string; title: string } | null;
  models: { white: string; black: string };
  visits: { white: number; black: number };
  bot_paused: boolean;
  bot_loop_running: boolean;
}

export interface CheckpointInfo {
  path: string;
  label: string;
  size_mb: number | null;
  modified: string | null;
  /** 20 = current no-history featureset, 56 = legacy history featureset. */
  input_planes: number | null;
  featureset: string | null;
  code_version: string | null;
}

export interface Health {
  ok: boolean;
  engine: { found: boolean; path: string | null };
  match: { found: boolean; path: string | null };
  registered_models: { model_id: number; label: string; input_planes: number | null; featureset: string | null }[];
  game_started: boolean;
}

export interface MatchJob {
  running: boolean;
  result: (Record<string, unknown> & {
    wins?: number;
    draws?: number;
    losses?: number;
    games?: number;
    score?: number;
    score_ci95?: [number, number];
    elo_diff?: number | null;
    gamesPerSecond?: number;
  }) | null;
  error: string | null;
  params: Record<string, unknown>;
  startedAt: string | null;
  elapsedSeconds: number | null;
}

export interface NewGameConfig {
  mode: 'human' | 'bot-vs-bot';
  human_color: string;
  white_model: string | null;
  black_model: string | null;
  visits_white: number;
  visits_black: number;
  start_fen?: string | null;
  speed_ms?: number;
}

/** Sentinel select value for the MCTS-only (material evaluator, no neural net) side. */
export const MCTS_ONLY = 'mcts_only';
/** Legacy spelling of the no-model sentinel; the backend accepts both. */
export const MATERIAL = 'material';

export function modelPayload(value: string): string | null {
  return value === MCTS_ONLY || value === MATERIAL || value === '' ? null : value;
}

async function request<T>(path: string, body?: unknown): Promise<T> {
  const response = await fetch(path, {
    method: body === undefined ? 'GET' : 'POST',
    headers: body === undefined ? undefined : { 'Content-Type': 'application/json' },
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  const text = await response.text();
  let data: unknown = null;
  try {
    data = text ? JSON.parse(text) : null;
  } catch {
    data = text;
  }
  if (!response.ok) {
    const detail =
      data !== null && typeof data === 'object' && 'detail' in data
        ? String((data as { detail: unknown }).detail)
        : `request failed (${response.status})`;
    throw new Error(detail);
  }
  return data as T;
}

export const api = {
  health: () => request<Health>('/api/health'),
  models: () => request<{ checkpoints: CheckpointInfo[]; registered: Health['registered_models'] }>('/api/models'),
  state: () => request<GameState>('/api/state'),
  newGame: (config: NewGameConfig) => request<GameState>('/api/new-game', config),
  move: (uci: string) => request<GameState>('/api/move', { uci }),
  undo: () => request<GameState>('/api/undo', {}),
  resign: () => request<GameState>('/api/resign', {}),
  stopSearch: () => request<GameState>('/api/stop-search', {}),
  botControl: (action: 'pause' | 'resume' | 'stop') => request<GameState>('/api/bot-control', { action }),
  startMatch: (params: Record<string, unknown>) => request<MatchJob>('/api/match', params),
  match: () => request<MatchJob>('/api/match'),
};

export type ServerEvent =
  | { type: 'state' | 'thinking'; state: GameState }
  | { type: 'error'; message: string; state?: GameState }
  | { type: 'match'; match: MatchJob };

export function connectEvents(onEvent: (event: ServerEvent) => void): () => void {
  let closed = false;
  let socket: WebSocket | null = null;
  let retry: ReturnType<typeof setTimeout> | null = null;

  const open = () => {
    const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
    socket = new WebSocket(`${protocol}//${window.location.host}/ws`);
    socket.onmessage = (message) => {
      try {
        onEvent(JSON.parse(message.data) as ServerEvent);
      } catch {
        /* ignore malformed frames */
      }
    };
    socket.onclose = () => {
      if (!closed) retry = setTimeout(open, 2000);
    };
    socket.onerror = () => socket?.close();
  };
  open();

  return () => {
    closed = true;
    if (retry) clearTimeout(retry);
    socket?.close();
  };
}
