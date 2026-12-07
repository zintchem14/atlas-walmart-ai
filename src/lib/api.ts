import type {
  AnalysisPayload,
  ClassificationResult,
  CnnModelId,
  EuroSatClass,
  WalmartForecastData,
} from '../types/models';

const CLASSES: EuroSatClass[] = ['PermanentCrop', 'Residential', 'River', 'SeaLake'];

export function getApiBase(): string {
  const raw = (import.meta.env.VITE_API_URL as string | undefined)?.trim() || '';
  if (!raw) return '';
  const withProto = /^https?:\/\//i.test(raw) ? raw : `https://${raw}`;
  return withProto.replace(/\/+$/, '').replace(/\/api$/i, '');
}

function validateApiBase(base: string): void {
  if (base && /huggingface\.co\/spaces\//i.test(base)) {
    throw new Error(
      `VITE_API_URL pointe vers la page web Hugging Face (${base}) au lieu de l’URL directe du Space (*.hf.space).`,
    );
  }
}

function isHtmlPayload(text: string, contentType: string, headers?: Headers): boolean {
  return (
    text.trimStart().startsWith('<') ||
    contentType.includes('text/html') ||
    Boolean(headers?.has('x-sveltekit-page'))
  );
}

const gradioEndpointsCache = new Map<string, Promise<Set<string> | null>>();

async function getGradioEndpoints(base: string): Promise<Set<string> | null> {
  if (!base) return null;
  const cached = gradioEndpointsCache.get(base);
  if (cached) return cached;

  const probePromise = (async () => {
    try {
      const res = await fetch(`${base}/gradio_api/info`);
      if (!res.ok) return null;
      const contentType = (res.headers.get('content-type') || '').toLowerCase();
      if (!contentType.includes('application/json')) return null;
      const info = (await res.json()) as {
        named_endpoints?: Record<string, unknown>;
      };
      if (!info || typeof info !== 'object' || !info.named_endpoints) return null;
      return new Set(Object.keys(info.named_endpoints));
    } catch {
      return null;
    }
  })();

  gradioEndpointsCache.set(base, probePromise);
  return probePromise;
}

function parseGradioSse(sseText: string): unknown[] {
  const blocks = sseText.split(/\r?\n\r?\n/);
  let lastErrorMsg: string | null = null;

  for (const block of blocks) {
    if (!block.trim()) continue;
    let eventName = '';
    const dataLines: string[] = [];

    for (const rawLine of block.split(/\r?\n/)) {
      if (rawLine.startsWith('event:')) {
        eventName = rawLine.slice(6).trim();
      } else if (rawLine.startsWith('data:')) {
        dataLines.push(rawLine.slice(5).trimStart());
      }
    }

    const rawData = dataLines.join('\n').trim();
    if (eventName === 'complete' && rawData) {
      const parsed = JSON.parse(rawData) as unknown;
      return Array.isArray(parsed) ? parsed : [parsed];
    }

    if (eventName === 'error') {
      if (rawData) {
        try {
          const parsedErr = JSON.parse(rawData) as unknown;
          if (typeof parsedErr === 'string') {
            lastErrorMsg = parsedErr;
          } else if (parsedErr && typeof parsedErr === 'object') {
            const obj = parsedErr as {error?: string; detail?: string; message?: string};
            lastErrorMsg = obj.error || obj.detail || obj.message || rawData;
          }
        } catch {
          lastErrorMsg = rawData;
        }
      } else {
        lastErrorMsg = 'Erreur lors de l’exécution sur Hugging Face Gradio.';
      }
    }
  }

  if (lastErrorMsg) {
    throw new Error(lastErrorMsg);
  }
  throw new Error('Réponse Gradio incomplète : aucun événement complete reçu.');
}

async function callGradio5Endpoint<T extends unknown[]>(
  base: string,
  fnName: string,
  data: unknown[],
): Promise<T> {
  const cleanFn = fnName.replace(/^\/+/, '');
  const postRes = await fetch(`${base}/gradio_api/call/${cleanFn}`, {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({data}),
  });

  const postText = await postRes.text();
  if (!postRes.ok) {
    throw new Error(`Erreur Gradio (${cleanFn}) HTTP ${postRes.status} : ${postText || 'échec'}`);
  }

  let eventId = '';
  try {
    const parsed = JSON.parse(postText) as {event_id?: string};
    eventId = parsed.event_id || '';
  } catch {
    throw new Error(`Réponse invalide de /gradio_api/call/${cleanFn}.`);
  }

  if (!eventId) {
    throw new Error(`Aucun event_id retourné par /gradio_api/call/${cleanFn}.`);
  }

  const sseRes = await fetch(`${base}/gradio_api/call/${cleanFn}/${encodeURIComponent(eventId)}`);
  const sseText = await sseRes.text();
  if (!sseRes.ok) {
    throw new Error(`Erreur SSE Gradio (${cleanFn}) HTTP ${sseRes.status} : ${sseText}`);
  }

  return parseGradioSse(sseText) as T;
}

async function uploadGradioDataUrl(
  base: string,
  dataUrl: string,
  filename = 'satellite_64x64.png',
): Promise<string> {
  const blob = await (await fetch(dataUrl)).blob();
  const form = new FormData();
  form.append('files', blob, filename);

  const res = await fetch(`${base}/gradio_api/upload`, {
    method: 'POST',
    body: form,
  });
  const text = await res.text();
  if (!res.ok) {
    throw new Error(`Échec de l’envoi d’image vers Gradio (HTTP ${res.status}).`);
  }
  const paths = JSON.parse(text) as string[];
  if (!Array.isArray(paths) || !paths[0]) {
    throw new Error('Gradio n’a renvoyé aucun chemin de fichier après téléversement.');
  }
  return paths[0];
}

class HtmlResponseError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'HtmlResponseError';
  }
}

function extractErrorMessage(parsed: unknown): string | null {
  if (!parsed || typeof parsed !== 'object') return null;
  const errObj = parsed as {
    detail?: string | {detail?: string; error?: string; message?: string};
    error?: string | {message?: string; detail?: string};
    message?: string;
  };
  if (typeof errObj.detail === 'string' && errObj.detail) return errObj.detail;
  if (errObj.detail && typeof errObj.detail === 'object') {
    if (typeof errObj.detail.detail === 'string' && errObj.detail.detail) return errObj.detail.detail;
    if (typeof errObj.detail.message === 'string' && errObj.detail.message) return errObj.detail.message;
    if (typeof errObj.detail.error === 'string' && errObj.detail.error) return errObj.detail.error;
  }
  if (typeof errObj.error === 'string' && errObj.error) return errObj.error;
  if (errObj.error && typeof errObj.error === 'object') {
    if (typeof errObj.error.detail === 'string' && errObj.error.detail) return errObj.error.detail;
    if (typeof errObj.error.message === 'string' && errObj.error.message) return errObj.error.message;
  }
  if (typeof errObj.message === 'string' && errObj.message) return errObj.message;
  return null;
}

export async function apiFetchJson<T>(path: string, init?: RequestInit): Promise<T> {
  const base = getApiBase();
  validateApiBase(base);

  const normalizedPath = path.startsWith('/') ? path : `/${path}`;
  const url = `${base}${normalizedPath}`;

  const res = await fetch(url, init);
  const contentType = (res.headers.get('content-type') || '').toLowerCase();
  const text = await res.text();

  if (isHtmlPayload(text, contentType, res.headers)) {
    const hint = !base
      ? 'VITE_API_URL est vide au moment du build : l’appel est parti sur le frontend au lieu de l’API Python.'
      : `L’URL appelée (${url}) a renvoyé une page HTML au lieu de JSON. Vérifiez que VITE_API_URL pointe bien vers votre API FastAPI CPU.`;
    throw new HtmlResponseError(hint);
  }

  let parsed: unknown = null;
  if (text) {
    try {
      parsed = JSON.parse(text);
    } catch {
      throw new Error(`Réponse non-JSON reçue depuis ${url} (HTTP ${res.status}).`);
    }
  }

  if (!res.ok) {
    throw new Error(
      extractErrorMessage(parsed) || `Erreur API HTTP ${res.status} (${url})`,
    );
  }

  return parsed as T;
}

function validateWalmartPayload(
  payload: unknown,
): WalmartForecastData & {error?: string; detail?: string} {
  if (!payload || typeof payload !== 'object') {
    throw new Error('Réponse invalide reçue depuis le serveur de prévision.');
  }
  const obj = payload as WalmartForecastData & {error?: string; detail?: string};
  if (obj.error || obj.detail) {
    throw new Error(obj.detail || obj.error);
  }
  if (!Array.isArray(obj.forecast) || typeof obj.lastPrice !== 'number') {
    throw new Error('Réponse invalide reçue depuis le serveur de prévision.');
  }
  return obj;
}

export async function fetchWalmartForecast(): Promise<WalmartForecastData> {
  const base = getApiBase();
  validateApiBase(base);

  try {
    const json = await apiFetchJson<unknown>('/api/walmart/forecast');
    return validateWalmartPayload(json);
  } catch (err) {
    // Repli automatique uniquement si le backend externe sert l'UI HTML Gradio sur /api/*
    if (base && err instanceof HtmlResponseError) {
      const endpoints = await getGradioEndpoints(base);
      if (endpoints?.has('/gradio_walmart')) {
        const result = await callGradio5Endpoint<[unknown]>(base, 'gradio_walmart', []);
        return validateWalmartPayload(result[0]);
      }
    }
    throw err;
  }
}

interface GradioLabelOutput {
  label?: string | null;
  confidences?: Array<{label?: string | null; confidence?: number | null}> | null;
}

function mapGradioClassifyOutput(
  outputs: unknown[],
  modelId: CnnModelId,
  base: string,
): ClassificationResult {
  const first = outputs[0] as GradioLabelOutput | null | undefined;
  const probabilities: Record<EuroSatClass, number> = {
    PermanentCrop: 0,
    Residential: 0,
    River: 0,
    SeaLake: 0,
  };

  if (first?.confidences) {
    for (const entry of first.confidences) {
      const lbl = entry.label as EuroSatClass | undefined;
      if (lbl && CLASSES.includes(lbl) && typeof entry.confidence === 'number') {
        probabilities[lbl] = entry.confidence;
      }
    }
  }

  let predictedClass: EuroSatClass = CLASSES[0];
  if (first?.label && CLASSES.includes(first.label as EuroSatClass)) {
    predictedClass = first.label as EuroSatClass;
  } else {
    let best = -1;
    for (const c of CLASSES) {
      if (probabilities[c] > best) {
        best = probabilities[c];
        predictedClass = c;
      }
    }
  }

  const confidence = probabilities[predictedClass] ?? 0;
  const riverCropDiff = Math.abs(probabilities.River - probabilities.PermanentCrop);
  const riverCropConfusion =
    ((predictedClass === 'River' || predictedClass === 'PermanentCrop') && confidence < 0.78) ||
    (probabilities.River > 0.18 && probabilities.PermanentCrop > 0.18 && riverCropDiff < 0.28);
  const lowConfidenceAlert = confidence < 0.72 || riverCropConfusion;

  let gradcamBase64: string | undefined;
  let gradcamGrid: number[][] | undefined;
  const maybeCam = outputs[2];
  if (typeof maybeCam === 'string' && maybeCam.startsWith('data:image/')) {
    gradcamBase64 = maybeCam;
  } else if (maybeCam && typeof maybeCam === 'object') {
    const camObj = maybeCam as {url?: string; gradcamBase64?: string; gradcamGrid?: number[][]};
    if (typeof camObj.gradcamBase64 === 'string') {
      gradcamBase64 = camObj.gradcamBase64;
    } else if (typeof camObj.url === 'string') {
      gradcamBase64 = camObj.url.startsWith('/') && base ? `${base}${camObj.url}` : camObj.url;
    }
    if (Array.isArray(camObj.gradcamGrid)) gradcamGrid = camObj.gradcamGrid;
  }

  return {
    modelId,
    predictedClass,
    confidence,
    probabilities,
    lowConfidenceAlert,
    riverCropConfusion,
    gradcamGrid,
    gradcamBase64,
    source: 'gradio',
  };
}

export async function classifyImage(payload: {
  pixels: number[];
  width: number;
  height: number;
  modelId: CnnModelId;
  imageDataUrl: string;
}): Promise<ClassificationResult> {
  const base = getApiBase();
  validateApiBase(base);

  try {
    return await apiFetchJson<ClassificationResult>('/api/classify', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify(payload),
    });
  } catch (err) {
    if (base && err instanceof HtmlResponseError) {
      const endpoints = await getGradioEndpoints(base);
      if (endpoints?.has('/gradio_classify')) {
        const uploadedPath = await uploadGradioDataUrl(base, payload.imageDataUrl);
        const outputs = await callGradio5Endpoint<unknown[]>(base, 'gradio_classify', [
          {path: uploadedPath, meta: {_type: 'gradio.FileData'}},
          payload.modelId,
        ]);
        return mapGradioClassifyOutput(outputs, payload.modelId, base);
      }
    }
    throw err;
  }
}

export async function fetchAnalysisData(): Promise<AnalysisPayload> {
  const base = getApiBase();
  validateApiBase(base);

  try {
    return await apiFetchJson<AnalysisPayload>('/api/analysis');
  } catch (err) {
    if (base && err instanceof HtmlResponseError) {
      const endpoints = await getGradioEndpoints(base);
      if (endpoints?.has('/gradio_analysis')) {
        const outputs = await callGradio5Endpoint<[AnalysisPayload]>(base, 'gradio_analysis', []);
        return outputs[0];
      }
    }
    throw err;
  }
}
