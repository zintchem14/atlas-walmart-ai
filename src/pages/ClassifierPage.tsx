import {AlertTriangle, ImagePlus, Upload} from 'lucide-react';
import {useCallback, useEffect, useRef, useState} from 'react';
import type {ClassificationResult, CnnModelId, EuroSatClass} from '../types/models';

const API_BASE = (import.meta.env.VITE_API_URL as string | undefined)?.replace(/\/$/, '') || '';

const SAMPLES: Array<{id: EuroSatClass; label: string; src: string}> = [
  {
    id: 'PermanentCrop',
    label: 'PermanentCrop',
    src: '/src/assets/images/sat_permanent_crop_1796154562549.jpg',
  },
  {
    id: 'Residential',
    label: 'Residential',
    src: '/src/assets/images/sat_residential_1796154562643.jpg',
  },
  {
    id: 'River',
    label: 'River',
    src: '/src/assets/images/sat_river_1796154562938.jpg',
  },
  {
    id: 'SeaLake',
    label: 'SeaLake',
    src: '/src/assets/images/sat_sealake_1796154563935.jpg',
  },
];

const MODEL_OPTIONS: Array<{id: CnnModelId; title: string; subtitle: string}> = [
  {id: 'cnn1', title: 'CNN n°1', subtitle: 'ReLU · CrossEntropy · Adam'},
  {id: 'cnn2', title: 'CNN n°2', subtitle: 'GELU · Focal Loss · AdamW'},
  {id: 'cnn3', title: 'CNN n°3', subtitle: 'LeakyReLU · Label Smooth · SGD'},
];

const CLASS_ORDER: EuroSatClass[] = ['PermanentCrop', 'Residential', 'River', 'SeaLake'];

const CLASS_FR_DESC: Record<EuroSatClass, string> = {
  PermanentCrop: 'Cultures permanentes (vergers, vignobles)',
  Residential: 'Zone résidentielle dense (bâti & voirie)',
  River: 'Cours d’eau et berges ripisylves',
  SeaLake: 'Étendue d’eau libre (mer ou lac)',
};

type PerturbationMode = 'clean' | 'noise' | 'blur';

function applyPerturbationAndExtractRgb(
  img: HTMLImageElement,
  perturbation: PerturbationMode,
): {pixels: number[]; imageDataUrl: string; origW: number; origH: number} {
  const canvas = document.createElement('canvas');
  canvas.width = 64;
  canvas.height = 64;
  const ctx = canvas.getContext('2d');
  if (!ctx) throw new Error('Canvas 2D indisponible');

  if (perturbation === 'blur') {
    ctx.filter = 'blur(1.4px)';
  }
  ctx.drawImage(img, 0, 0, 64, 64);
  ctx.filter = 'none';

  const imgData = ctx.getImageData(0, 0, 64, 64);
  const data = imgData.data;

  if (perturbation === 'noise') {
    // Bruit gaussien deterministe (sigma ~ 0.06) pour tester la robustesse
    for (let i = 0; i < data.length; i += 4) {
      const seed = Math.sin(i * 12.9898) * 43758.5453;
      const u = (seed - Math.floor(seed)) * 2 - 1;
      const delta = u * 28;
      data[i] = Math.max(0, Math.min(255, data[i] + delta));
      data[i + 1] = Math.max(0, Math.min(255, data[i + 1] + delta));
      data[i + 2] = Math.max(0, Math.min(255, data[i + 2] + delta));
    }
    ctx.putImageData(imgData, 0, 0);
  }

  const pixels: number[] = [];
  for (let i = 0; i < data.length; i += 4) {
    pixels.push(data[i], data[i + 1], data[i + 2]);
  }

  return {
    pixels,
    imageDataUrl: canvas.toDataURL('image/png'),
    origW: img.naturalWidth || 64,
    origH: img.naturalHeight || 64,
  };
}

export function ClassifierPage() {
  const [selectedModel, setSelectedModel] = useState<CnnModelId>('cnn2');
  const [perturbation, setPerturbation] = useState<PerturbationMode>('clean');
  const [imageSrc, setImageSrc] = useState<string>(SAMPLES[2].src);
  const [imageLabel, setImageLabel] = useState<string>('Échantillon River');
  const [origDims, setOrigDims] = useState<{w: number; h: number} | null>(null);
  const [resizedDataUrl, setResizedDataUrl] = useState<string>('');
  const [result, setResult] = useState<ClassificationResult | null>(null);
  const [comparison, setComparison] = useState<Record<CnnModelId, ClassificationResult> | null>(null);
  const [loading, setLoading] = useState<boolean>(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [heatmapOpacity, setHeatmapOpacity] = useState<number>(0.68);
  const [dragActive, setDragActive] = useState<boolean>(false);

  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const gradcamCanvasRef = useRef<HTMLCanvasElement | null>(null);

  const runClassification = useCallback(
    async (src: string, modelId: CnnModelId, pert: PerturbationMode) => {
      setLoading(true);
      setErrorMsg(null);
      try {
        const img = new Image();
        img.crossOrigin = 'anonymous';
        await new Promise<void>((resolve, reject) => {
          img.onload = () => resolve();
          img.onerror = () => reject(new Error('Impossible de charger cette image.'));
          img.src = src;
        });

        const {pixels, imageDataUrl, origW, origH} = applyPerturbationAndExtractRgb(img, pert);
        setOrigDims({w: origW, h: origH});
        setResizedDataUrl(imageDataUrl);

        const res = await fetch(`${API_BASE}/api/classify`, {
          method: 'POST',
          headers: {'Content-Type': 'application/json'},
          body: JSON.stringify({
            pixels,
            width: 64,
            height: 64,
            modelId,
            imageDataUrl,
          }),
        });
        if (!res.ok) {
          const errPayload = (await res.json().catch(() => ({}))) as {detail?: string; error?: string};
          throw new Error(errPayload.detail || errPayload.error || `Échec de l’inférence (HTTP ${res.status}).`);
        }
        const data = (await res.json()) as ClassificationResult;
        setResult(data);
        setComparison((prev) => ({...(prev || {}), [modelId]: data}) as Record<CnnModelId, ClassificationResult>);
      } catch (err) {
        setResult(null);
        setErrorMsg(err instanceof Error ? err.message : 'Erreur inattendue');
      } finally {
        setLoading(false);
      }
    },
    [],
  );

  const runCompareAll = useCallback(async () => {
    if (!imageSrc) return;
    setLoading(true);
    setErrorMsg(null);
    try {
      const img = new Image();
      img.crossOrigin = 'anonymous';
      await new Promise<void>((resolve, reject) => {
        img.onload = () => resolve();
        img.onerror = () => reject(new Error('Image invalide'));
        img.src = imageSrc;
      });
      const {pixels, imageDataUrl} = applyPerturbationAndExtractRgb(img, perturbation);
      const responses = await Promise.all(
        (['cnn1', 'cnn2', 'cnn3'] as CnnModelId[]).map(async (mid) => {
          const r = await fetch(`${API_BASE}/api/classify`, {
            method: 'POST',
            headers: {'Content-Type': 'application/json'},
            body: JSON.stringify({pixels, width: 64, height: 64, modelId: mid, imageDataUrl}),
          });
          if (!r.ok) {
            const errPayload = (await r.json().catch(() => ({}))) as {detail?: string; error?: string};
            throw new Error(errPayload.detail || errPayload.error || `Échec comparaison (HTTP ${r.status}).`);
          }
          return (await r.json()) as ClassificationResult;
        }),
      );
      const map = {
        cnn1: responses[0],
        cnn2: responses[1],
        cnn3: responses[2],
      };
      setComparison(map);
      setResult(map[selectedModel]);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Erreur de comparaison');
    } finally {
      setLoading(false);
    }
  }, [imageSrc, perturbation, selectedModel]);

  useEffect(() => {
    runClassification(imageSrc, selectedModel, perturbation);
  }, [imageSrc, selectedModel, perturbation, runClassification]);

  // Dessine la carte Grad-CAM (zones décisives en rouge) sur le canvas 256x256
  useEffect(() => {
    const canvas = gradcamCanvasRef.current;
    if (!canvas || !resizedDataUrl || !result) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const baseImg = new Image();
    baseImg.onload = () => {
      const size = 256;
      canvas.width = size;
      canvas.height = size;
      ctx.imageSmoothingEnabled = false;
      ctx.drawImage(baseImg, 0, 0, size, size);

      if (result.gradcamBase64 && heatmapOpacity === 0.68) {
        // Si le backend FastAPI renvoie une image pré-rendue, on peut l'afficher ou utiliser la grille pour contrôler l'opacité
      }

      if (result.gradcamGrid && result.gradcamGrid.length === 64) {
        const heatCanvas = document.createElement('canvas');
        heatCanvas.width = 64;
        heatCanvas.height = 64;
        const hCtx = heatCanvas.getContext('2d');
        if (hCtx) {
          const hData = hCtx.createImageData(64, 64);
          for (let y = 0; y < 64; y++) {
            for (let x = 0; x < 64; x++) {
              const v = Math.max(0, Math.min(1, result.gradcamGrid[y][x]));
              const idx = (y * 64 + x) * 4;
              // Palette thermique rouge pour les zones décisives (rouge vif à haute activation, ambre intermédiaire)
              const r = v > 0.25 ? 235 : Math.round(v * 680);
              const g = v > 0.65 ? Math.round((1 - v) * 140) : Math.round(v * 180);
              const b = 18;
              const alpha = Math.round(Math.pow(v, 1.1) * 255 * heatmapOpacity);
              hData.data[idx] = r;
              hData.data[idx + 1] = g;
              hData.data[idx + 2] = b;
              hData.data[idx + 3] = alpha;
            }
          }
          hCtx.putImageData(hData, 0, 0);
          ctx.imageSmoothingEnabled = true;
          ctx.drawImage(heatCanvas, 0, 0, size, size);
        }
      }
    };
    baseImg.src = resizedDataUrl;
  }, [resizedDataUrl, result, heatmapOpacity]);

  const handleFile = (file: File | undefined) => {
    if (!file) return;
    if (!file.type.startsWith('image/')) {
      setErrorMsg('Veuillez sélectionner un fichier image (PNG, JPEG, WebP).');
      return;
    }
    const reader = new FileReader();
    reader.onload = () => {
      if (typeof reader.result === 'string') {
        setComparison(null);
        setImageLabel(file.name);
        setImageSrc(reader.result);
      }
    };
    reader.readAsDataURL(file);
  };

  return (
    <div className="space-y-8">
      <div className="flex flex-col lg:flex-row lg:items-end justify-between gap-4 border-b border-slate-200 pb-6">
        <div className="space-y-1.5">
          <p className="text-xs font-medium text-slate-500">
            EuroSAT 4 classes · Entrée automatique 64×64 · Explicabilité Grad-CAM
          </p>
          <h1 className="font-display text-2xl sm:text-3xl font-bold text-slate-900">
            Classification d’image satellite
          </h1>
        </div>

        {/* Sélecteur de CNN + comparaison */}
        <div className="flex flex-wrap items-center gap-3">
          <div
            role="group"
            aria-label="Choix du modèle CNN"
            className="inline-flex items-center gap-1 p-1 bg-slate-100 rounded-lg border border-slate-200"
          >
            {MODEL_OPTIONS.map((m) => {
              const active = selectedModel === m.id;
              return (
                <button
                  key={m.id}
                  type="button"
                  onClick={() => setSelectedModel(m.id)}
                  className={`px-3 py-1.5 rounded-md text-xs font-medium transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                    active
                      ? 'bg-white text-slate-900 shadow-xs font-semibold'
                      : 'text-slate-600 hover:text-slate-900'
                  }`}
                >
                  {m.title}
                </button>
              );
            })}
          </div>

          <button
            type="button"
            onClick={runCompareAll}
            disabled={loading}
            className="px-3.5 py-2 text-xs font-semibold text-blue-700 bg-blue-50 border border-blue-200 rounded-lg hover:bg-blue-100 transition-colors whitespace-nowrap shrink-0 cursor-pointer disabled:opacity-50"
          >
            Comparer les 3 CNN
          </button>
        </div>
      </div>

      {/* Grille principale : Entrée (gauche) / Résultats & Probabilités (droite) */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-8 items-start">
        {/* Colonne gauche : Dépôt image + échantillons */}
        <div className="lg:col-span-5 space-y-5 bg-white border border-slate-200 rounded-xl p-6">
          <div className="flex items-center justify-between gap-2">
            <h2 className="font-display text-base font-semibold text-slate-900">
              Image à analyser
            </h2>
            {origDims && (
              <span className="text-xs font-mono text-slate-500">
                {origDims.w}×{origDims.h} → 64×64 px
              </span>
            )}
          </div>

          <div
            onDragOver={(e) => {
              e.preventDefault();
              setDragActive(true);
            }}
            onDragLeave={() => setDragActive(false)}
            onDrop={(e) => {
              e.preventDefault();
              setDragActive(false);
              handleFile(e.dataTransfer.files?.[0]);
            }}
            onClick={() => fileInputRef.current?.click()}
            className={`border border-dashed rounded-lg p-5 text-center cursor-pointer transition-colors ${
              dragActive
                ? 'border-blue-600 bg-blue-50/50'
                : 'border-slate-300 bg-slate-50 hover:border-slate-400'
            }`}
          >
            <input
              ref={fileInputRef}
              type="file"
              accept="image/*"
              className="hidden"
              onChange={(e) => handleFile(e.target.files?.[0])}
            />
            <Upload className="w-5 h-5 text-slate-500 mx-auto mb-2" />
            <p className="text-sm font-medium text-slate-800">
              Déposez une image satellite ou cliquez pour importer
            </p>
            <p className="text-xs text-slate-500 mt-1">
              64×64 px ou résolution supérieure (redimensionnement bilinéaire automatique)
            </p>
          </div>

          {/* Échantillons rapides EuroSAT */}
          <div className="space-y-2.5">
            <div className="flex items-center justify-between text-xs text-slate-500">
              <span>Échantillons de test EuroSAT</span>
              <span className="truncate max-w-[180px] font-mono">{imageLabel}</span>
            </div>
            <div className="grid grid-cols-4 gap-2.5">
              {SAMPLES.map((s) => {
                const isSelected = imageSrc === s.src;
                return (
                  <button
                    key={s.id}
                    type="button"
                    onClick={() => {
                      setComparison(null);
                      setImageLabel(`Échantillon ${s.label}`);
                      setImageSrc(s.src);
                    }}
                    className={`text-left rounded-lg overflow-hidden border transition-colors cursor-pointer ${
                      isSelected
                        ? 'border-blue-700 ring-2 ring-blue-700/20'
                        : 'border-slate-200 hover:border-slate-300'
                    }`}
                  >
                    <div className="aspect-square bg-slate-100">
                      <img
                        src={s.src}
                        alt={s.label}
                        referrerPolicy="no-referrer"
                        className="w-full h-full object-cover"
                      />
                    </div>
                    <div className="px-1.5 py-1 text-[11px] font-medium text-slate-700 truncate bg-white">
                      {s.label}
                    </div>
                  </button>
                );
              })}
            </div>
          </div>

          {/* Test de perturbation en direct */}
          <div className="pt-4 border-t border-slate-100 space-y-2">
            <div className="text-xs font-medium text-slate-700">
              Test de robustesse à la perturbation
            </div>
            <div className="grid grid-cols-3 gap-1.5 p-1 bg-slate-100 rounded-lg">
              {(
                [
                  {id: 'clean', label: 'Originale'},
                  {id: 'noise', label: 'Bruit σ=0,06'},
                  {id: 'blur', label: 'Flou'},
                ] as Array<{id: PerturbationMode; label: string}>
              ).map((opt) => (
                <button
                  key={opt.id}
                  type="button"
                  onClick={() => {
                    setComparison(null);
                    setPerturbation(opt.id);
                  }}
                  className={`py-1.5 px-2 text-xs font-medium rounded-md transition-colors cursor-pointer whitespace-nowrap ${
                    perturbation === opt.id
                      ? 'bg-white text-slate-900 shadow-xs font-semibold'
                      : 'text-slate-600 hover:text-slate-900'
                  }`}
                >
                  {opt.label}
                </button>
              ))}
            </div>
          </div>
        </div>

        {/* Colonne droite : Classe prédite + 4 barres de probabilité + alerte */}
        <div className="lg:col-span-7 bg-white border border-slate-200 rounded-xl p-6 space-y-6">
          <div className="flex flex-wrap items-start justify-between gap-4">
            <div>
              <div className="text-xs text-slate-500">
                {MODEL_OPTIONS.find((m) => m.id === selectedModel)?.title} ·{' '}
                {MODEL_OPTIONS.find((m) => m.id === selectedModel)?.subtitle}
              </div>
              <h2 className="font-display text-2xl font-bold text-slate-900 mt-1">
                {loading && !result ? 'Inférence en cours…' : result?.predictedClass ?? '—'}
              </h2>
              {result && (
                <p className="text-sm text-slate-600 mt-0.5">
                  {CLASS_FR_DESC[result.predictedClass]}
                </p>
              )}
            </div>

            {result && (
              <div className="text-right">
                <div className="text-xs text-slate-500">Confiance</div>
                <div className="font-mono text-3xl font-bold text-slate-900 tabular-nums">
                  {(result.confidence * 100).toFixed(1)} %
                </div>
              </div>
            )}
          </div>

          {errorMsg && (
            <div className="p-3.5 rounded-lg bg-red-50 border border-red-200 text-sm text-red-800">
              {errorMsg}
            </div>
          )}

          {/* 4 barres de probabilité */}
          <div className="space-y-3.5">
            <div className="text-xs font-medium text-slate-500">
              Distribution des probabilités (4 classes)
            </div>
            {CLASS_ORDER.map((cls) => {
              const prob = result ? result.probabilities[cls] : 0;
              const pct = prob * 100;
              const isWinner = result?.predictedClass === cls;
              return (
                <div key={cls} className="space-y-1.5">
                  <div className="flex items-center justify-between text-sm">
                    <span
                      className={
                        isWinner ? 'font-semibold text-slate-900' : 'text-slate-700'
                      }
                    >
                      {cls}
                    </span>
                    <span className="font-mono text-sm font-medium text-slate-900 tabular-nums">
                      {pct.toFixed(1)} %
                    </span>
                  </div>
                  <div className="h-2.5 w-full bg-slate-100 rounded-full overflow-hidden">
                    <div
                      className={`h-full rounded-full transition-all duration-200 ${
                        isWinner ? 'bg-blue-700' : 'bg-slate-400'
                      }`}
                      style={{width: `${Math.max(1.5, pct)}%`}}
                    />
                  </div>
                </div>
              );
            })}
          </div>

          {/* Alerte confiance basse / confusion River <-> PermanentCrop */}
          {result && result.lowConfidenceAlert && (
            <div
              role="alert"
              className="p-4 rounded-lg bg-amber-50 border border-amber-200 flex items-start gap-3"
            >
              <AlertTriangle className="w-5 h-5 text-amber-700 shrink-0 mt-0.5" />
              <div className="space-y-1 text-sm text-amber-950">
                <div className="font-semibold">
                  {result.riverCropConfusion
                    ? 'Alerte d’ambiguïté : confusion fréquente entre River et PermanentCrop'
                    : 'Alerte de confiance modérée'}
                </div>
                <p className="text-amber-900/90 leading-relaxed text-xs sm:text-sm">
                  {result.riverCropConfusion
                    ? 'Les corridors ripisylves étroits et les rangées agricoles verdoyantes partagent des signatures spectrales proches en 64×64 px. Vérifiez la carte Grad-CAM ci-dessous ou comparez avec le CNN n°2 (Focal Loss).'
                    : 'La probabilité maximale reste inférieure au seuil de certitude (72 %). Inspectez la carte Grad-CAM pour valider la zone retenue par le réseau.'}
                </p>
              </div>
            </div>
          )}

          {/* Tableau comparatif des 3 CNN si déclenché */}
          {comparison && (comparison.cnn1 || comparison.cnn2 || comparison.cnn3) && (
            <div className="pt-4 border-t border-slate-100 space-y-2.5">
              <div className="text-xs font-medium text-slate-500">
                Comparaison instantanée sur cette image
              </div>
              <div className="overflow-x-auto">
                <table className="w-full text-xs">
                  <thead>
                    <tr className="border-b border-slate-200 text-slate-500">
                      <th className="py-2 text-left font-medium">Modèle</th>
                      <th className="py-2 text-left font-medium">Classe prédite</th>
                      <th className="py-2 text-right font-medium">Confiance</th>
                      <th className="py-2 text-right font-medium">P(River)</th>
                      <th className="py-2 text-right font-medium">P(PermanentCrop)</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100">
                    {MODEL_OPTIONS.map((m) => {
                      const r = comparison[m.id];
                      if (!r) return null;
                      return (
                        <tr
                          key={m.id}
                          onClick={() => setSelectedModel(m.id)}
                          className={`cursor-pointer hover:bg-slate-50 ${
                            selectedModel === m.id ? 'bg-blue-50/40 font-medium' : ''
                          }`}
                        >
                          <td className="py-2 text-slate-900">{m.title}</td>
                          <td className="py-2 text-slate-800">{r.predictedClass}</td>
                          <td className="py-2 text-right font-mono tabular-nums">
                            {(r.confidence * 100).toFixed(1)} %
                          </td>
                          <td className="py-2 text-right font-mono tabular-nums text-slate-600">
                            {(r.probabilities.River * 100).toFixed(1)} %
                          </td>
                          <td className="py-2 text-right font-mono tabular-nums text-slate-600">
                            {(r.probabilities.PermanentCrop * 100).toFixed(1)} %
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </div>
      </div>

      {/* Dessous : Carte Grad-CAM */}
      <section className="bg-white border border-slate-200 rounded-xl p-6 space-y-6">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
          <div>
            <h2 className="font-display text-lg font-semibold text-slate-900">
              Carte d’explicabilité Grad-CAM
            </h2>
            <p className="text-sm text-slate-600 mt-0.5">
              Les régions en rouge indiquent les pixels qui ont le plus contribué à la décision de
              la classe{' '}
              <span className="font-semibold text-slate-900">
                {result?.predictedClass ?? '—'}
              </span>
              .
            </p>
          </div>

          <div className="flex items-center gap-3">
            <label
              htmlFor="gradcam-opacity"
              className="text-xs font-medium text-slate-600 whitespace-nowrap"
            >
              Intensité de superposition
            </label>
            <input
              id="gradcam-opacity"
              type="range"
              min={0}
              max={1}
              step={0.05}
              value={heatmapOpacity}
              onChange={(e) => setHeatmapOpacity(Number(e.target.value))}
              className="w-28 accent-red-600 cursor-pointer"
            />
            <span className="font-mono text-xs text-slate-700 w-10 text-right tabular-nums">
              {Math.round(heatmapOpacity * 100)} %
            </span>
          </div>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 gap-8 items-start">
          <div className="space-y-2.5">
            <div className="text-xs font-medium text-slate-500">
              Entrée redimensionnée (64×64 px)
            </div>
            <div className="aspect-square max-w-[280px] rounded-lg overflow-hidden border border-slate-200 bg-slate-100 flex items-center justify-center">
              {resizedDataUrl ? (
                <img
                  src={resizedDataUrl}
                  alt="Entrée redimensionnée 64x64"
                  className="w-full h-full object-contain [image-rendering:pixelated]"
                />
              ) : (
                <ImagePlus className="w-8 h-8 text-slate-400" />
              )}
            </div>
          </div>

          <div className="space-y-2.5">
            <div className="text-xs font-medium text-slate-500">
              Superposition Grad-CAM (zones décisives en rouge)
            </div>
            <div className="aspect-square max-w-[280px] rounded-lg overflow-hidden border border-slate-200 bg-slate-100">
              <canvas
                ref={gradcamCanvasRef}
                className="w-full h-full block"
                aria-label="Carte thermique Grad-CAM superposée à l’image satellite"
              />
            </div>

            <div className="max-w-[280px] pt-1 space-y-1">
              <div
                className="h-2 w-full rounded-full"
                style={{
                  background:
                    'linear-gradient(90deg, rgba(15,23,42,0.08) 0%, rgba(245,158,11,0.75) 55%, rgba(220,38,38,0.95) 100%)',
                }}
              />
              <div className="flex justify-between text-[11px] font-mono text-slate-500">
                <span>0,0 · Neutre</span>
                <span>0,5 · Modéré</span>
                <span>1,0 · Décisif</span>
              </div>
            </div>
          </div>
        </div>
      </section>
    </div>
  );
}
