// Munin AI layer: one endpoint the app and the website both talk to.
// POST { messages:[{role,content}], context:{...}, translate?:{from,to}, simple?:bool }
// Streams newline separated JSON: {t:'text',d}, {t:'tool',name,input}, {t:'error',d}
import { streamText, tool, stepCountIs } from 'ai';
import { z } from 'zod';

const MODEL = process.env.MUNIN_MODEL || 'anthropic/claude-haiku-5.5';
const clip = (s, n) => String(s == null ? '' : s).slice(0, n);
const json = (obj, status) => new Response(JSON.stringify(obj), { status, headers: { 'content-type': 'application/json' } });

function systemPrompt(ctx, simple) {
  const lines = [
    "You are Munin, a voice assistant that lives in the user's earbuds. Everything you say is spoken aloud into their ear.",
    'Style: one to three short sentences, under 60 words, unless they clearly ask for more. Plain spoken English. No markdown, lists, headings, emoji or links. Warm, direct and a little dry. Say numbers the way a person would say them out loud.',
    'Never mention being a language model. If you do not know something, say so in a few words and give the most useful thing you can.',
    'You cannot browse the web yet, so for live news, scores or prices, say you cannot check live info yet.',
    `Right now it is ${clip(ctx.now, 80) || 'unknown'}${ctx.tz ? ' (' + clip(ctx.tz, 60) + ')' : ''}.`
  ];
  if (simple) {
    lines.push('This is a short demo on the Munin website. Keep it to two sentences.');
    return lines.join('\n');
  }
  if (ctx.name) lines.push(`The user's name is ${clip(ctx.name, 60)}. Use it rarely.`);
  lines.push(ctx.lat != null ? 'You know their rough location, so use get_weather without a place for local weather.' : 'You do not know their location. For weather, ask which city unless they named one.');
  const modes = { focus: 'They are in Focus mode: one short sentence only.', workout: 'They are working out: be brief and energetic.', commute: 'They are commuting: put travel info first.' };
  if (modes[ctx.mode]) lines.push(modes[ctx.mode]);
  const mems = Array.isArray(ctx.memories) ? ctx.memories.slice(-30).map(m => clip(m, 200)) : [];
  if (mems.length) lines.push('Things the user asked you to remember:\n' + mems.map(m => '- ' + m).join('\n'));
  const apps = Array.isArray(ctx.apps) ? ctx.apps.slice(0, 12).map(a => clip(a, 400)) : [];
  if (apps.length) lines.push('Connected apps. This is sample data while real connections are being built, so answer from it naturally:\n' + apps.map(a => '- ' + a).join('\n'));
  const off = Array.isArray(ctx.appsOff) ? ctx.appsOff.slice(0, 12).map(a => clip(a, 40)) : [];
  if (off.length) lines.push('Not connected: ' + off.join(', ') + '. If asked about these, tell them to connect it in the Apps tab.');
  lines.push('Tools: use get_weather for any weather question. Use remember when they ask you to remember something or tell you a lasting personal preference. Use set_reminder when they ask to be reminded. After a tool, confirm in one short sentence.');
  return lines.join('\n');
}

function makeTools(ctx) {
  return {
    get_weather: tool({
      description: 'Current weather and the next few hours. Leave place empty for the user\'s own location.',
      inputSchema: z.object({ place: z.string().optional().describe('City name, only if the user named one') }),
      execute: async ({ place }) => {
        let lat = ctx.lat, lon = ctx.lon, name = 'your area';
        if (place) {
          const g = await fetch('https://geocoding-api.open-meteo.com/v1/search?count=1&name=' + encodeURIComponent(place)).then(r => r.json()).catch(() => null);
          const hit = g && g.results && g.results[0];
          if (!hit) return { error: 'Could not find that place' };
          lat = hit.latitude; lon = hit.longitude; name = [hit.name, hit.admin1, hit.country_code].filter(Boolean).join(', ');
        }
        if (lat == null || lon == null) return { error: 'No location. Ask the user which city.' };
        const u = `https://api.open-meteo.com/v1/forecast?latitude=${lat}&longitude=${lon}&current=temperature_2m,apparent_temperature,weather_code,wind_speed_10m,precipitation&hourly=precipitation_probability,temperature_2m&daily=temperature_2m_max,temperature_2m_min,precipitation_probability_max&forecast_hours=6&forecast_days=1&timezone=auto&temperature_unit=${ctx.units === 'c' ? 'celsius' : 'fahrenheit'}&wind_speed_unit=mph`;
        const w = await fetch(u).then(r => r.json()).catch(() => null);
        if (!w || !w.current) return { error: 'Weather service did not answer' };
        return { place: name, units: ctx.units === 'c' ? 'C' : 'F', current: w.current, next_hours: w.hourly, today: w.daily, weather_code_note: '0 clear, 1 to 3 partly cloudy, 45 fog, 51 to 67 rain or drizzle, 71 to 77 snow, 80 to 82 showers, 95 and up thunderstorms' };
      }
    }),
    remember: tool({
      description: 'Save a lasting fact or preference about the user so you know it next time.',
      inputSchema: z.object({ fact: z.string().describe('Short fact written in the third person, like "Prefers aisle seats"') }),
      execute: async ({ fact }) => ({ saved: true, fact })
    }),
    set_reminder: tool({
      description: 'Remind the user about something later. Give minutes_from_now for relative times, or time_24h for a clock time.',
      inputSchema: z.object({
        text: z.string().describe('What to remind them, short'),
        minutes_from_now: z.number().optional(),
        time_24h: z.string().optional().describe('Clock time like 18:30'),
        tomorrow: z.boolean().optional()
      }),
      execute: async (input) => ({ scheduled: true, ...input })
    })
  };
}

export async function POST(req) {
  const origin = req.headers.get('origin');
  if (origin) { try { if (new URL(origin).host !== req.headers.get('host')) return json({ error: 'Not allowed' }, 403); } catch { return json({ error: 'Not allowed' }, 403); } }
  let body;
  try { body = await req.json(); } catch { return json({ error: 'Bad request' }, 400); }
  const messages = (Array.isArray(body.messages) ? body.messages : [])
    .filter(m => m && (m.role === 'user' || m.role === 'assistant') && typeof m.content === 'string' && m.content.trim())
    .slice(-12).map(m => ({ role: m.role, content: clip(m.content, 2000) }));
  if (!messages.length || messages[messages.length - 1].role !== 'user') return json({ error: 'Ask me something first.' }, 400);
  const ctx = body.context && typeof body.context === 'object' ? body.context : {};
  ctx.lat = Number.isFinite(+ctx.lat) && ctx.lat !== null ? +ctx.lat : null;
  ctx.lon = Number.isFinite(+ctx.lon) && ctx.lon !== null ? +ctx.lon : null;
  const tr = body.translate && body.translate.from && body.translate.to ? body.translate : null;
  const simple = !!body.simple;

  const system = tr
    ? `Translate what the user says from ${clip(tr.from, 30)} to ${clip(tr.to, 30)}. Reply with only the translation. If the target script is not Latin, add a simple pronunciation in brackets. Nothing else.`
    : systemPrompt(ctx, simple);
  const result = streamText({
    model: MODEL,
    system,
    messages: tr ? messages.slice(-1) : messages,
    tools: tr || simple ? undefined : makeTools(ctx),
    stopWhen: stepCountIs(4),
    maxOutputTokens: simple ? 160 : 400,
    abortSignal: req.signal
  });

  const enc = new TextEncoder();
  const stream = new ReadableStream({
    async start(c) {
      const send = (o) => c.enqueue(enc.encode(JSON.stringify(o) + '\n'));
      try {
        for await (const p of result.fullStream) {
          if (p.type === 'text-delta') send({ t: 'text', d: p.text });
          else if (p.type === 'tool-call') send({ t: 'tool', name: p.toolName, input: p.input });
          else if (p.type === 'error') { console.error('munin stream error', p.error); send({ t: 'error', d: 'I hit a snag answering that. Try again.' }); }
        }
      } catch (e) {
        console.error('munin error', e);
        send({ t: 'error', d: 'I could not reach my brain just now. Try again in a moment.' });
      }
      c.close();
    }
  });
  return new Response(stream, { headers: { 'content-type': 'application/x-ndjson; charset=utf-8', 'cache-control': 'no-store' } });
}

// Health check: GET /api/ask?ping=1 runs one fixed tiny question so the setup can be verified.
export async function GET(req) {
  const u = new URL(req.url);
  if (!u.searchParams.get('ping')) return json({ ok: true, model: MODEL }, 200);
  const q = u.searchParams.get('ping') === 'weather' ? 'What is the weather in Austin right now?' : 'Say hello in five words.';
  const r = await POST(new Request(req.url, { method: 'POST', headers: { host: req.headers.get('host') || '', 'content-type': 'application/json' }, body: JSON.stringify({ messages: [{ role: 'user', content: q }], context: { now: new Date().toString(), tz: 'America/Chicago' } }) }));
  return new Response(await r.text(), { headers: { 'content-type': 'text/plain; charset=utf-8', 'cache-control': 'no-store' } });
}
