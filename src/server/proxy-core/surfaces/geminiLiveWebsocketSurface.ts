import type { IncomingMessage } from 'node:http';
import { and, asc, eq } from 'drizzle-orm';
import { ProxyAgent, WebSocket as UndiciWebSocket } from 'undici';
import { config } from '../../config.js';
import { db, schema } from '../../db/index.js';

type RawDataLike = Buffer | ArrayBuffer | Buffer[];

interface ClientWebSocketLike {
  readonly OPEN: number;
  readonly CONNECTING: number;
  readonly readyState: number;
  on(event: 'message', listener: (data: RawDataLike, isBinary: boolean) => void): unknown;
  on(event: 'close', listener: (code: number, reason: Buffer) => void): unknown;
  on(event: 'error', listener: (error: Error) => void): unknown;
  send(data: string | Buffer, options?: { binary?: boolean }): void;
  ping(): void;
  close(code?: number, reason?: string): void;
  terminate(): void;
}

const UPSTREAM_WS_BASE =
  'wss://generativelanguage.googleapis.com/ws/google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent';
const KEY_CACHE_TTL_MS = 60_000;
const MAX_KEY_ATTEMPTS = 3;
const PING_INTERVAL_MS = 25_000;
const MAX_BUFFERED_FRAMES = 32;

let cachedKeys: string[] = [];
let cachedAt = 0;
let rrIndex = 0;
let cachedProxyUrl = '';
let cachedProxyAgent: ProxyAgent | undefined;

function getProxyAgent(): ProxyAgent | undefined {
  const proxyUrl = (config.systemProxyUrl || process.env.SYSTEM_PROXY_URL || '').trim();
  if (!proxyUrl) return undefined;
  if (!cachedProxyAgent || cachedProxyUrl !== proxyUrl) {
    cachedProxyUrl = proxyUrl;
    cachedProxyAgent = new ProxyAgent({
      uri: proxyUrl,
      headersTimeout: config.undiciTimeoutMs,
      bodyTimeout: config.undiciTimeoutMs,
    });
  }
  return cachedProxyAgent;
}

async function getGeminiApiKeys(forceRefresh = false): Promise<string[]> {
  const now = Date.now();
  if (!forceRefresh && cachedKeys.length > 0 && now - cachedAt < KEY_CACHE_TTL_MS) {
    return cachedKeys;
  }
  const rows = await db
    .select({
      siteUrl: schema.sites.url,
      apiToken: schema.accounts.apiToken,
      accessToken: schema.accounts.accessToken,
    })
    .from(schema.accounts)
    .innerJoin(schema.sites, eq(schema.accounts.siteId, schema.sites.id))
    .where(
      and(
        eq(schema.sites.platform, 'gemini'),
        eq(schema.sites.status, 'active'),
        eq(schema.accounts.status, 'active'),
      ),
    )
    .orderBy(asc(schema.accounts.id));

  const seen = new Set<string>();
  const keys: string[] = [];
  for (const row of rows) {
    if (!row.siteUrl || !row.siteUrl.includes('generativelanguage.googleapis.com')) {
      continue;
    }
    const key = (row.apiToken?.trim() || row.accessToken?.trim() || '');
    if (!key || seen.has(key)) continue;
    seen.add(key);
    keys.push(key);
  }
  if (keys.length > 0) {
    cachedKeys = keys;
    cachedAt = now;
  }
  return keys;
}

function pickCandidateKeys(keys: string[], limit: number): string[] {
  if (keys.length === 0) return [];
  const count = Math.min(limit, keys.length);
  const start = rrIndex % keys.length;
  rrIndex = (rrIndex + 1) % keys.length;
  const chosen: string[] = [];
  for (let i = 0; i < count; i += 1) {
    chosen.push(keys[(start + i) % keys.length]);
  }
  return chosen;
}

export function sanitizeCloseCode(code: unknown): number {
  if (typeof code !== 'number' || !Number.isInteger(code)) return 1000;
  if (code === 1005 || code === 1006 || code === 1015) return 1000;
  if (code === 1000) return 1000;
  if (code >= 3000 && code <= 4999) return code;
  if (code >= 1001 && code <= 1014) return code;
  return 1000;
}

function safeCloseClient(socket: ClientWebSocketLike, code: unknown, reason: unknown): void {
  try {
    if (socket.readyState === socket.OPEN || socket.readyState === socket.CONNECTING) {
      const safeCode = sanitizeCloseCode(code);
      const safeReason = typeof reason === 'string' ? reason.slice(0, 120) : '';
      socket.close(safeCode, safeReason);
    }
  } catch {
    try {
      socket.terminate();
    } catch {
      // ignore
    }
  }
}

function safeCloseUpstream(socket: UndiciWebSocket | null, code: unknown, reason: unknown): void {
  try {
    if (socket && (socket.readyState === UndiciWebSocket.OPEN || socket.readyState === UndiciWebSocket.CONNECTING)) {
      const safeCode = sanitizeCloseCode(code);
      const safeReason = typeof reason === 'string' ? reason.slice(0, 120) : '';
      socket.close(safeCode, safeReason);
    }
  } catch {
    // ignore
  }
}

function rawDataToBuffer(data: RawDataLike): Buffer {
  if (Buffer.isBuffer(data)) return data;
  if (Array.isArray(data)) return Buffer.concat(data);
  return Buffer.from(data);
}

async function normalizeUpstreamMessage(data: unknown): Promise<{ payload: string | Buffer; binary: boolean }> {
  if (typeof data === 'string') return { payload: data, binary: false };
  if (Buffer.isBuffer(data)) return { payload: data, binary: true };
  if (data instanceof ArrayBuffer) return { payload: Buffer.from(data), binary: true };
  if (ArrayBuffer.isView(data)) {
    return { payload: Buffer.from(data.buffer, data.byteOffset, data.byteLength), binary: true };
  }
  if (data && typeof (data as { arrayBuffer?: () => Promise<ArrayBuffer> }).arrayBuffer === 'function') {
    const ab = await (data as { arrayBuffer: () => Promise<ArrayBuffer> }).arrayBuffer();
    return { payload: Buffer.from(ab), binary: true };
  }
  return { payload: String(data), binary: false };
}

function connectUpstreamOnce(apiKey: string, timeoutMs = 15_000): Promise<UndiciWebSocket> {
  return new Promise((resolve, reject) => {
    const wsUrl = `${UPSTREAM_WS_BASE}?key=${encodeURIComponent(apiKey)}`;
    const dispatcher = getProxyAgent();
    const ws = new UndiciWebSocket(
      wsUrl,
      dispatcher ? ({ dispatcher } as unknown as string[]) : undefined,
    );
    let settled = false;

    const timer = setTimeout(() => {
      if (settled) return;
      settled = true;
      safeCloseUpstream(ws, 1011, 'upstream open timeout');
      reject(new Error('Upstream Gemini Live WebSocket open timeout'));
    }, timeoutMs);

    const onOpen = () => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      ws.removeEventListener('error', onError);
      ws.removeEventListener('close', onClose);
      resolve(ws);
    };
    const onError = (ev: Event & { error?: unknown; message?: string }) => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      ws.removeEventListener('open', onOpen);
      ws.removeEventListener('close', onClose);
      const err = ev?.error instanceof Error
        ? ev.error
        : new Error(ev?.message || 'Upstream Gemini Live WebSocket error');
      reject(err);
    };
    const onClose = (ev: CloseEvent) => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      ws.removeEventListener('open', onOpen);
      ws.removeEventListener('error', onError);
      reject(new Error(`Upstream closed before open (code=${ev?.code ?? 0}, reason=${ev?.reason ?? ''})`));
    };

    ws.addEventListener('open', onOpen);
    ws.addEventListener('error', onError);
    ws.addEventListener('close', onClose);
  });
}

export async function handleGeminiLiveWebsocket(
  clientSocket: ClientWebSocketLike,
  _request: IncomingMessage,
  _url: URL,
): Promise<void> {
  const bufferedFrames: Array<string | Buffer> = [];
  let clientClosed = false;
  let upstream: UndiciWebSocket | null = null;
  let pingTimer: ReturnType<typeof setInterval> | null = null;
  let closing = false;

  const stopPing = () => {
    if (pingTimer) {
      clearInterval(pingTimer);
      pingTimer = null;
    }
  };

  const cleanup = () => {
    if (closing) return;
    closing = true;
    stopPing();
  };

  const onClientMessage = (data: RawDataLike, isBinary: boolean) => {
    if (closing || clientClosed) return;
    const payload = isBinary ? rawDataToBuffer(data) : rawDataToBuffer(data).toString('utf8');
    if (upstream && upstream.readyState === UndiciWebSocket.OPEN) {
      try {
        upstream.send(payload);
      } catch (err) {
        console.warn('[proxy/gemini-live] failed to forward client message:', (err as Error)?.message || err);
      }
    } else if (bufferedFrames.length < MAX_BUFFERED_FRAMES) {
      bufferedFrames.push(payload);
    }
  };

  const onClientClose = (code: number, reasonBuf: Buffer) => {
    clientClosed = true;
    cleanup();
    const reason = Buffer.isBuffer(reasonBuf) ? reasonBuf.toString('utf8') : String(reasonBuf || '');
    safeCloseUpstream(upstream, code, reason);
  };

  const onClientError = () => {
    clientClosed = true;
    cleanup();
    safeCloseUpstream(upstream, 1011, 'client socket error');
  };

  clientSocket.on('message', onClientMessage);
  clientSocket.on('close', onClientClose);
  clientSocket.on('error', onClientError);

  pingTimer = setInterval(() => {
    try {
      if (clientSocket.readyState === clientSocket.OPEN) {
        clientSocket.ping();
      }
    } catch {
      // ignore
    }
  }, PING_INTERVAL_MS);

  let keys: string[];
  try {
    keys = await getGeminiApiKeys(false);
    if (keys.length === 0) {
      keys = await getGeminiApiKeys(true);
    }
  } catch (err) {
    console.error('[proxy/gemini-live] failed to load Gemini API keys:', (err as Error)?.message || err);
    cleanup();
    safeCloseClient(clientSocket, 1011, 'failed to load Gemini API keys');
    return;
  }

  if (keys.length === 0) {
    cleanup();
    safeCloseClient(clientSocket, 1011, 'no active Gemini API keys available');
    return;
  }

  const candidates = pickCandidateKeys(keys, MAX_KEY_ATTEMPTS);
  let lastErr: unknown = null;
  for (const apiKey of candidates) {
    if (clientClosed) {
      cleanup();
      return;
    }
    try {
      upstream = await connectUpstreamOnce(apiKey);
      lastErr = null;
      break;
    } catch (err) {
      lastErr = err;
      console.warn('[proxy/gemini-live] upstream connect failed, trying next key:', (err as Error)?.message || err);
    }
  }

  if (!upstream) {
    cleanup();
    safeCloseClient(
      clientSocket,
      1011,
      (lastErr as Error)?.message || 'all upstream Gemini Live attempts failed',
    );
    return;
  }

  if (clientClosed) {
    cleanup();
    safeCloseUpstream(upstream, 1000, 'client disconnected');
    return;
  }

  let sendChain = Promise.resolve();
  upstream.addEventListener('message', (ev) => {
    if (clientClosed || closing) return;
    sendChain = sendChain
      .then(async () => {
        if (clientClosed || closing || clientSocket.readyState !== clientSocket.OPEN) return;
        const { payload, binary } = await normalizeUpstreamMessage(ev.data);
        clientSocket.send(payload, { binary });
      })
      .catch((err) => {
        console.warn('[proxy/gemini-live] failed to forward upstream message:', (err as Error)?.message || err);
      });
  });

  upstream.addEventListener('close', (ev: CloseEvent) => {
    cleanup();
    const code = sanitizeCloseCode(ev?.code);
    const reason = typeof ev?.reason === 'string' ? ev.reason : '';
    void sendChain.finally(() => {
      safeCloseClient(clientSocket, code, reason);
    });
  });

  upstream.addEventListener('error', (ev: Event & { error?: unknown; message?: string }) => {
    console.warn(
      '[proxy/gemini-live] upstream error:',
      ev?.message || (ev?.error as Error | undefined)?.message || 'unknown',
    );
    cleanup();
    safeCloseClient(clientSocket, 1011, 'upstream websocket error');
  });

  // Flush frames sent by the client while upstream was connecting.
  while (bufferedFrames.length > 0 && upstream.readyState === UndiciWebSocket.OPEN) {
    const frame = bufferedFrames.shift()!;
    try {
      upstream.send(frame);
    } catch (err) {
      console.warn('[proxy/gemini-live] failed to flush buffered frame:', (err as Error)?.message || err);
      break;
    }
  }
}
