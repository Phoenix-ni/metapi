import { afterEach, describe, expect, it, vi } from 'vitest';

vi.mock('../../db/index.js', () => ({
  db: {
    select: () => ({ from: () => ({ where: async () => [], innerJoin: () => ({ where: () => ({ orderBy: async () => [] }) }) }) }),
  },
  schema: {
    sites: { id: 'sites.id', url: 'sites.url', platform: 'sites.platform', status: 'sites.status' },
    accounts: { id: 'accounts.id', siteId: 'accounts.site_id', apiToken: 'accounts.api_token', accessToken: 'accounts.access_token', status: 'accounts.status' },
  },
}));
import { config } from '../../config.js';
import { resolveUpstreamEndpointCandidates } from '../../services/upstreamEndpointDerivation.js';
import {
  recordUpstreamEndpointFailure,
  resetUpstreamEndpointRuntimeState,
} from '../../services/upstreamEndpointRuntimeMemory.js';
import { geminiGenerateContentInbound } from '../../transformers/gemini/generate-content/inbound.js';
import { extractGeminiGenerateContentResponseMetadata } from '../../transformers/gemini/generate-content/responseBridge.js';
import { sanitizeCloseCode } from './geminiLiveWebsocketSurface.js';
import { stripAstrBotDoubleWavHeader } from './geminiTtsEnhancer.js';

function makeFakeWav(pcmBytes: Buffer): Buffer {
  const header = Buffer.alloc(44);
  header.write('RIFF', 0, 'ascii');
  header.writeUInt32LE(36 + pcmBytes.length, 4);
  header.write('WAVE', 8, 'ascii');
  header.write('fmt ', 12, 'ascii');
  header.writeUInt32LE(16, 16);
  header.writeUInt16LE(1, 20);
  header.writeUInt16LE(1, 22);
  header.writeUInt32LE(24000, 24);
  header.writeUInt32LE(48000, 28);
  header.writeUInt16LE(2, 32);
  header.writeUInt16LE(16, 34);
  header.write('data', 36, 'ascii');
  header.writeUInt32LE(pcmBytes.length, 40);
  return Buffer.concat([header, pcmBytes]);
}

describe('gemini custom enhancements & cross-protocol fallback fix', () => {
  const origDisableFallback = config.disableCrossProtocolFallback;

  afterEach(() => {
    config.disableCrossProtocolFallback = origDisableFallback;
    resetUpstreamEndpointRuntimeState();
  });

  it('preserves speechConfig in Gemini inbound normalizeRequest and response metadata', () => {
    const speechConfig = {
      voiceConfig: {
        prebuiltVoiceConfig: { voiceName: 'Leda' },
      },
    };
    const input = {
      contents: [{ role: 'user', parts: [{ text: '你好' }] }],
      generationConfig: {
        responseModalities: ['AUDIO'],
        speechConfig,
      },
    };
    const normalized = geminiGenerateContentInbound.normalizeRequest(input, 'gemini-3.8-flash-tts');
    expect((normalized.generationConfig as Record<string, unknown>)?.speechConfig).toEqual(speechConfig);

    const metadata = extractGeminiGenerateContentResponseMetadata({}, input);
    expect(metadata.speechConfig).toEqual(speechConfig);
  });

  it('strips RIFF/WAVE header only for AstrBot user-agent on -tts models', () => {
    const pcm = Buffer.from([1, 2, 3, 4, 5, 6, 7, 8]);
    const wav = makeFakeWav(pcm);

    const astrbotPayload = {
      candidates: [
        {
          content: {
            parts: [{ inlineData: { data: wav.toString('base64'), mimeType: 'audio/wav' } }],
          },
        },
      ],
    };
    stripAstrBotDoubleWavHeader(astrbotPayload, 'gemini-3.8-flash-tts', {
      headers: { 'user-agent': 'AstrBot/4.30.5' },
    });
    const astrbotInline = astrbotPayload.candidates[0]!.content.parts[0]!.inlineData;
    expect(Buffer.from(astrbotInline.data, 'base64')).toEqual(pcm);
    expect(astrbotInline.mimeType).toBe('audio/L16;codec=pcm;rate=24000');

    const nonAstrbotPayload = {
      candidates: [
        {
          content: {
            parts: [{ inlineData: { data: wav.toString('base64'), mimeType: 'audio/wav' } }],
          },
        },
      ],
    };
    stripAstrBotDoubleWavHeader(nonAstrbotPayload, 'gemini-3.8-flash-tts', {
      headers: { 'user-agent': 'curl/8.0' },
    });
    const nonAstrbotInline = nonAstrbotPayload.candidates[0]!.content.parts[0]!.inlineData;
    expect(Buffer.from(nonAstrbotInline.data, 'base64')).toEqual(wav);
    expect(nonAstrbotInline.mimeType).toBe('audio/wav');

    const nonTtsPayload = {
      candidates: [
        {
          content: {
            parts: [{ inlineData: { data: wav.toString('base64'), mimeType: 'audio/wav' } }],
          },
        },
      ],
    };
    stripAstrBotDoubleWavHeader(nonTtsPayload, 'gemini-2.5-flash', {
      headers: { 'user-agent': 'AstrBot/4.30.5' },
    });
    expect(Buffer.from(nonTtsPayload.candidates[0]!.content.parts[0]!.inlineData.data, 'base64')).toEqual(wav);
  });

  it('sanitizes reserved WebSocket close codes', () => {
    expect(sanitizeCloseCode(1005)).toBe(1000);
    expect(sanitizeCloseCode(1006)).toBe(1000);
    expect(sanitizeCloseCode(1015)).toBe(1000);
    expect(sanitizeCloseCode(1000)).toBe(1000);
    expect(sanitizeCloseCode(1011)).toBe(1011);
    expect(sanitizeCloseCode(4001)).toBe(4001);
    expect(sanitizeCloseCode(999)).toBe(1000);
    expect(sanitizeCloseCode(undefined)).toBe(1000);
  });

  it('prevents endpoint blacklisting and cross-protocol downgrade when disableCrossProtocolFallback is true', async () => {
    config.disableCrossProtocolFallback = true;
    const write = recordUpstreamEndpointFailure({
      siteId: 1,
      endpoint: 'responses',
      downstreamFormat: 'responses',
      status: 400,
      errorText: 'unsupported responses item',
      modelName: 'gpt-6.1-sol',
    });
    expect(write).toBeNull();

    const candidates = await resolveUpstreamEndpointCandidates(
      {
        site: { id: 1, url: 'https://anyrouter.top', platform: 'anyrouter' },
        account: { id: 1 },
      },
      'gpt-6.1-sol',
      'responses',
    );
    expect(candidates).toEqual(['responses']);
  });
});
