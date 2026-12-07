import {AlertCircle, ArrowRight} from 'lucide-react';
import type {PageId, WalmartForecastData} from '../types/models';

interface HomePageProps {
  onNavigate: (page: PageId) => void;
  walmartData: WalmartForecastData | null;
  walmartLoading: boolean;
  walmartError: string | null;
}

const SAMPLE_TILES = [
  {
    label: 'PermanentCrop',
    src: '/src/assets/images/sat_permanent_crop_1796154562549.jpg',
    alt: 'Vue satellite EuroSAT de cultures permanentes',
  },
  {
    label: 'Residential',
    src: '/src/assets/images/sat_residential_1796154562643.jpg',
    alt: 'Vue satellite EuroSAT de zone résidentielle',
  },
  {
    label: 'River',
    src: '/src/assets/images/sat_river_1796154562938.jpg',
    alt: 'Vue satellite EuroSAT de rivière méandreuse',
  },
  {
    label: 'SeaLake',
    src: '/src/assets/images/sat_sealake_1796154563935.jpg',
    alt: 'Vue satellite EuroSAT de mer et lac',
  },
];

function formatCoverage(val: number | string | null | undefined): string | null {
  if (val === null || val === undefined || val === '') return null;
  const num = typeof val === 'number' ? val : Number(val);
  if (!Number.isFinite(num)) return null;
  const pct = num > 0 && num <= 1 ? num * 100 : num;
  return `${pct.toFixed(1)} %`;
}

export function HomePage({onNavigate, walmartData, walmartLoading, walmartError}: HomePageProps) {
  const coverageDisplay = formatCoverage(walmartData?.model?.evaluation?.couverture_bande_80_test);
  const nllTest = walmartData?.model?.evaluation?.NLL_test;

  return (
    <div className="space-y-10">
      <section className="max-w-3xl space-y-3">
        <p className="text-xs font-medium text-slate-500">
          Vision par ordinateur EuroSAT · Prévision d’amplitude WMT · Journalisation MLflow
        </p>
        <h1 className="font-display text-3xl sm:text-4xl font-bold tracking-tight text-slate-900 [text-wrap:balance]">
          Plateforme d’inférence et d’évaluation des modèles PyTorch
        </h1>
        <p className="text-base text-slate-600 leading-relaxed">
          Explorez la classification d’images satellites par réseaux convolutifs avec cartes Grad-CAM,
          la prévision d’amplitude boursière Walmart à 20 jours par GARCH-LSTM, et la synthèse
          comparative des expériences MLflow.
        </p>
      </section>

      <section className="grid grid-cols-1 lg:grid-cols-2 gap-8 items-stretch">
        {/* Carte 1 : Images satellite */}
        <article className="bg-white border border-slate-200 rounded-xl p-6 sm:p-8 flex flex-col justify-between transition-colors hover:border-slate-300">
          <div className="space-y-6">
            <div className="flex items-baseline justify-between gap-4">
              <h2 className="font-display text-2xl font-semibold text-slate-900">
                Images satellite
              </h2>
              <span className="text-xs font-mono text-slate-500">4 classes · 64×64 px</span>
            </div>

            <div className="grid grid-cols-4 gap-2.5">
              {SAMPLE_TILES.map((tile) => (
                <div
                  key={tile.label}
                  className="aspect-square rounded-lg overflow-hidden bg-slate-100 border border-slate-200 relative"
                >
                  <img
                    src={tile.src}
                    alt={tile.alt}
                    referrerPolicy="no-referrer"
                    className="w-full h-full object-cover"
                  />
                  <span className="sr-only">{tile.label}</span>
                </div>
              ))}
            </div>

            <p className="text-sm text-slate-600 leading-relaxed">
              Déposez une image satellite pour comparer les prédictions des 3 architectures CNN
              (PermanentCrop, Residential, River, SeaLake) et inspecter les zones décisives via
              Grad-CAM.
            </p>
          </div>

          <div className="mt-8 pt-5 border-t border-slate-100 flex flex-wrap items-center justify-between gap-4">
            <div>
              <div className="text-xs text-slate-500">Précision du meilleur modèle (CNN n°2)</div>
              <div className="font-mono text-2xl font-bold text-slate-900 tabular-nums mt-0.5">
                98,48 %
                <span className="text-xs font-normal text-slate-500 ml-2">
                  GELU · Focal Loss · AdamW
                </span>
              </div>
            </div>

            <button
              type="button"
              onClick={() => onNavigate('classifier')}
              className="inline-flex items-center gap-2 px-4 py-2.5 text-sm font-semibold text-white bg-blue-700 rounded-lg hover:bg-blue-800 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
            >
              Ouvrir le classifieur
              <ArrowRight className="w-4 h-4" />
            </button>
          </div>
        </article>

        {/* Carte 2 : Bourse Walmart */}
        <article className="bg-white border border-slate-200 rounded-xl p-6 sm:p-8 flex flex-col justify-between transition-colors hover:border-slate-300">
          <div className="space-y-6">
            <div className="flex items-baseline justify-between gap-4">
              <h2 className="font-display text-2xl font-semibold text-slate-900">
                Bourse Walmart
              </h2>
              <span className="text-xs font-mono text-slate-500">
                WMT · Horizon 20 jours
              </span>
            </div>

            {/* Aperçu graphique repère plat + bande 80 % */}
            <div className="h-28 w-full bg-slate-50 border border-slate-200 rounded-lg px-4 py-3 flex items-center">
              <svg viewBox="0 0 420 90" className="w-full h-full overflow-visible">
                <line x1="0" y1="70" x2="420" y2="70" stroke="#E2E8F0" strokeWidth="1" />
                <line x1="0" y1="40" x2="420" y2="40" stroke="#E2E8F0" strokeWidth="1" />
                <line x1="275" y1="8" x2="275" y2="82" stroke="#94A3B8" strokeWidth="1" strokeDasharray="3 3" />
                {/* Bande rose à 80 % */}
                <path
                  d="M 275 34 L 410 14 L 410 54 Z"
                  fill="rgba(244, 63, 94, 0.22)"
                />
                <line x1="275" y1="34" x2="410" y2="14" stroke="#E11D48" strokeWidth="1.2" strokeDasharray="3 3" />
                <line x1="275" y1="34" x2="410" y2="54" stroke="#E11D48" strokeWidth="1.2" strokeDasharray="3 3" />
                {/* Historique */}
                <path
                  d="M 10 68 L 45 64 L 82 66 L 118 55 L 155 58 L 195 47 L 235 42 L 275 34"
                  fill="none"
                  stroke="#0F172A"
                  strokeWidth="2"
                  strokeLinejoin="round"
                />
                {/* Repère plat au dernier cours */}
                <line x1="275" y1="34" x2="410" y2="34" stroke="#DC2626" strokeWidth="1.6" strokeDasharray="5 4" />
              </svg>
            </div>

            <p className="text-sm text-slate-600 leading-relaxed">
              Historique sur 6 mois prolongé par la bande d’amplitude à 80 % autour du dernier cours
              de clôture, générée par le modèle probabiliste GARCH-LSTM avec suivi des résultats
              trimestriels.
            </p>
          </div>

          <div className="mt-8 pt-5 border-t border-slate-100 flex flex-wrap items-center justify-between gap-4">
            <div className="min-w-0">
              {walmartLoading && !walmartData && (
                <div className="text-sm text-slate-500">Chargement de la prévision WMT…</div>
              )}

              {walmartError && !walmartData && (
                <div className="flex items-start gap-2 text-xs text-red-700 max-w-xs">
                  <AlertCircle className="w-4 h-4 shrink-0 mt-0.5" />
                  <span className="leading-snug">{walmartError}</span>
                </div>
              )}

              {walmartData && (
                <>
                  <div className="text-xs text-slate-500">
                    {walmartData.model?.name
                      ? `${walmartData.model.name} · Fourchette 20j (80 %)`
                      : 'Fourchette attendue à 20 jours (80 %)'}
                  </div>
                  <div className="font-mono text-xl sm:text-2xl font-bold text-slate-900 tabular-nums mt-0.5">
                    ${walmartData.expectedRange20d.low.toFixed(2)} – ${walmartData.expectedRange20d.high.toFixed(2)}
                    <span className="text-xs font-normal text-slate-500 ml-2">
                      {coverageDisplay ? `Couv. ${coverageDisplay}` : `σ ${walmartData.dailySigmaPct.toFixed(2)} %`}
                      {typeof nllTest === 'number' ? ` · NLL ${nllTest.toFixed(2)}` : ''}
                    </span>
                  </div>
                </>
              )}
            </div>

            <button
              type="button"
              onClick={() => onNavigate('walmart')}
              className="inline-flex items-center gap-2 px-4 py-2.5 text-sm font-semibold text-white bg-blue-700 rounded-lg hover:bg-blue-800 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
            >
              Voir la prévision
              <ArrowRight className="w-4 h-4" />
            </button>
          </div>
        </article>
      </section>

      <section className="pt-4 border-t border-slate-200 flex flex-col sm:flex-row sm:items-center justify-between gap-4">
        <div className="space-y-1">
          <h2 className="font-display text-base font-semibold text-slate-900">
            Démarche expérimentale et suivi MLflow
          </h2>
          <p className="text-sm text-slate-600">
            Consultez les matrices de confusion, les tests de perturbation au bruit des 3 CNN, le
            backtest hors-échantillon Walmart et l’analyse des essais initiaux V1–V3.
          </p>
        </div>
        <button
          type="button"
          onClick={() => onNavigate('analysis')}
          className="inline-flex items-center gap-2 px-4 py-2 text-sm font-medium text-slate-900 bg-white border border-slate-300 rounded-lg hover:bg-slate-50 transition-colors whitespace-nowrap shrink-0 cursor-pointer self-start sm:self-auto"
        >
          Analyser les modèles
          <ArrowRight className="w-4 h-4" />
        </button>
      </section>
    </div>
  );
}
