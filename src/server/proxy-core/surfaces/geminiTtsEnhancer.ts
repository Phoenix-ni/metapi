import type { FastifyRequest } from 'fastify';
import { config } from '../../config.js';
import { headerValueToString } from '../../shared/headers.js';
import { isRecord } from '../../shared/values.js';

const DEFAULT_STYLE =
  'Unscripted casual smartphone voice note sent to a close friend in natural everyday Mandarin. ' +
  'Relaxed, warm young woman with subtle vocal smile, slight breathiness, and variable conversational pacing. ' +
  'Zero radio-host performance, no news anchor or broadcast announcer cadence, no audiobook narration.';

const TAG_STRIP_RE = /<\s*(?:short\s+pause|long\s+pause|sigh|breath|laugh|chuckle|gasp|cough|throat-clearing)\s*>/gi;

const SYSTEM_PROMPT = [
  'You are a Chinese voice-note script adapter for Gemini 3.8 TTS.',
  'Convert the user\'s single Chinese chat reply into a natural spoken script plus a concise English delivery style.',
  'Return strictly pure JSON only (no markdown fences): {"text": "...", "style": "..."}',
  'Hard rules:',
  '1. NEVER change the meaning, NEVER add/delete facts, NEVER answer or continue the chat, NEVER add parenthetical stage directions like (笑).',
  '2. Only insert 1-2 natural breathing/hesitation cues where genuinely appropriate: <short pause>, <sigh>, or \'...\'. Very short replies may use 0 tags.',
  '3. Keep Chinese wording verbatim or almost verbatim; do not translate or explain.',
  '4. \'style\' must be English, tailored to the reply\'s emotion (e.g. warm, teasing, tired, happy, casual), and MUST include: \'Unscripted casual smartphone voice note in everyday Mandarin, zero radio-host performance, no news anchor cadence\'.',
].join('\n');

function extractAuthKey(request: FastifyRequest): string {
  const headers = request?.headers || {};
  const goog = headerValueToString(headers['x-goog-api-key']);
  if (goog) return goog;
  const auth = headerValueToString(headers.authorization);
  if (auth) return auth.replace(/^Bearer\s+/i, '').trim();
  const rawUrl = String(request?.raw?.url || request?.url || '');
  try {
    const parsed = new URL(rawUrl, 'http://127.0.0.1');
    const queryKey = (parsed.searchParams.get('key') || '').trim();
    if (queryKey) return queryKey;
  } catch {
    // Ignore malformed request URLs.
  }
  return '';
}

function stripJsonFence(raw: string): string {
  const trimmed = raw.trim();
  const matched = trimmed.match(/^```(?:json)?\s*([\s\S]*?)\s*```$/i);
  return matched ? matched[1].trim() : trimmed;
}

export function extractPcmFromWav(wavBuf: Buffer): Buffer | null {
  if (!Buffer.isBuffer(wavBuf) || wavBuf.length < 44) return null;
  if (wavBuf.toString('ascii', 0, 4) !== 'RIFF' || wavBuf.toString('ascii', 8, 12) !== 'WAVE') {
    return null;
  }
  let offset = 12;
  while (offset + 8 <= wavBuf.length) {
    const chunkId = wavBuf.toString('ascii', offset, offset + 4);
    const chunkSize = wavBuf.readUInt32LE(offset + 4);
    const dataStart = offset + 8;
    if (chunkId === 'data') {
      const dataEnd = chunkSize > 0 ? Math.min(wavBuf.length, dataStart + chunkSize) : wavBuf.length;
      if (dataEnd > dataStart) {
        return wavBuf.subarray(dataStart, dataEnd);
      }
      return null;
    }
    if (chunkSize === 0 && offset === 12) return null;
    const padded = chunkSize + (chunkSize % 2);
    offset = dataStart + padded;
  }
  return null;
}

export async function enhanceGeminiTtsRequest(
  normalizedBody: unknown,
  actualModel: string,
  request: FastifyRequest,
): Promise<void> {
  if (!config.geminiTtsEnhancerEnabled) return;
  if (!isRecord(normalizedBody)) return;

  const t0 = Date.now();
  const model = String(actualModel || '').toLowerCase();
  if (!model.includes('gemini-3.8') || !model.includes('-tts')) return;

  const generationConfig = isRecord(normalizedBody.generationConfig)
    ? normalizedBody.generationConfig
    : null;
  const mods = generationConfig?.responseModalities;
  if (!Array.isArray(mods) || !mods.some((m) => String(m).toUpperCase() === 'AUDIO')) {
    return;
  }

  const contents = Array.isArray(normalizedBody.contents) ? normalizedBody.contents : null;
  const firstContent = contents && isRecord(contents[0]) ? contents[0] : null;
  const parts = Array.isArray(firstContent?.parts) ? firstContent.parts : null;
  if (!parts) return;

  const targetPart = parts.find(
    (p): p is Record<string, unknown> => isRecord(p) && typeof p.text === 'string' && p.text.trim().length > 0,
  );
  if (!targetPart) return;
  if (targetPart.speechMetadata !== undefined) return;

  const origText = (targetPart.text as string).trim();
  if (origText.length > 600) {
    targetPart.speechMetadata = { style: DEFAULT_STYLE };
    return;
  }

  let enhanced = false;
  let newText = origText;
  let newStyle = DEFAULT_STYLE;

  const apiKey = extractAuthKey(request);
  if (origText.length >= 6 && apiKey) {
    try {
      const resp = await fetch(`http://127.0.0.1:${config.port}/v1/chat/completions`, {
        method: 'POST',
        headers: {
          Authorization: `Bearer ${apiKey}`,
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({
          model: 'gemini-flash-lite-latest',
          temperature: 0.4,
          max_tokens: 300,
          messages: [
            { role: 'system', content: SYSTEM_PROMPT },
            { role: 'user', content: origText },
          ],
        }),
        signal: AbortSignal.timeout(4500),
      });
      if (resp.ok) {
        const data = (await resp.json()) as {
          choices?: Array<{ message?: { content?: unknown } }>;
        };
        const rawContent = data?.choices?.[0]?.message?.content;
        if (typeof rawContent === 'string' && rawContent.trim()) {
          const parsed: unknown = JSON.parse(stripJsonFence(rawContent));
          if (isRecord(parsed)) {
            if (typeof parsed.style === 'string' && parsed.style.trim()) {
              newStyle = parsed.style.trim();
            }
            if (typeof parsed.text === 'string' && parsed.text.trim()) {
              const candText = parsed.text.trim();
              const strippedLen = candText.replace(TAG_STRIP_RE, '').trim().length;
              const ratio = origText.length > 0 ? strippedLen / origText.length : 0;
              if (strippedLen > 0 && ratio >= 0.7 && ratio <= 1.5) {
                newText = candText;
                enhanced = true;
              }
            }
          }
        }
      }
    } catch {
      // Fall back silently to DEFAULT_STYLE and original text.
    }
  }

  targetPart.text = newText;
  targetPart.speechMetadata = { style: newStyle };
  console.log(
    `[tts-enhancer] enhanced=${enhanced} origLen=${origText.length} newLen=${newText.length} ms=${Date.now() - t0}`,
  );
}

export function stripAstrBotDoubleWavHeader(
  responsePayload: unknown,
  actualModel: string,
  request: Pick<FastifyRequest, 'headers'>,
): void {
  const model = String(actualModel || '').toLowerCase();
  if (!model.includes('-tts')) return;
  const ua = (headerValueToString(request?.headers?.['user-agent']) || '').toLowerCase();
  if (!ua.includes('astrbot')) return;

  if (!isRecord(responsePayload)) return;
  const candidates = responsePayload.candidates;
  if (!Array.isArray(candidates)) return;

  for (const cand of candidates) {
    if (!isRecord(cand) || !isRecord(cand.content)) continue;
    const parts = cand.content.parts;
    if (!Array.isArray(parts)) continue;
    for (const part of parts) {
      if (!isRecord(part)) continue;
      const inline = isRecord(part.inlineData)
        ? part.inlineData
        : (isRecord(part.inline_data) ? part.inline_data : null);
      if (!inline || typeof inline.data !== 'string' || !inline.data) continue;
      const buf = Buffer.from(inline.data, 'base64');
      const pcm = extractPcmFromWav(buf);
      if (pcm && pcm.length > 0) {
        inline.data = pcm.toString('base64');
        if (isRecord(part.inlineData)) {
          part.inlineData.mimeType = 'audio/L16;codec=pcm;rate=24000';
        } else if (isRecord(part.inline_data)) {
          part.inline_data.mime_type = 'audio/L16;codec=pcm;rate=24000';
        }
      }
    }
  }
}
