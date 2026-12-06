import {AlertCircle, CalendarClock, CheckCircle2, Info, RefreshCw} from 'lucide-react';
import {WalmartChart} from '../components/WalmartChart';
import type {WalmartForecastData} from '../types/models';

interface WalmartPageProps {
  data: WalmartForecastData | null;
  loading: boolean;
  error: string | null;
  onRefresh: () => void;
}

function formatDateFr(iso: string): string {
  const [y, m, d] = iso.split('-');
  if (!y || !m || !d) return iso;
  return `${d}/${m}/${y}`;
}

function formatMetricNumber(val: number | string | null | undefined, decimals = 3): string {
  if (val === null || val === undefined || val === '') return '—';
  const num = typeof val === 'number' ? val : Number(val);
  if (!Number.isFinite(num)) return String(val);
  return num.toFixed(decimals);
}

function formatCoveragePct(val: number | string | null | undefined): string {
  if (val === null || val === undefined || val === '') return '—';
  const num = typeof val === 'number' ? val : Number(val);
  if (!Number.isFinite(num)) return String(val);
  const pct = num > 0 && num <= 1 ? num * 100 : num;
  return `${pct.toFixed(1)} %`;
}

export function WalmartPage({data, loading, error, onRefresh}: WalmartPageProps) {
  if (loading && !data) {
    return (
      <div className="space-y-6">
        <div className="h-24 bg-white border border-slate-200 rounded-xl animate-pulse" />
        <div className="h-96 bg-white border border-slate-200 rounded-xl animate-pulse" />
        <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
          <div className="h-28 bg-white border border-slate-200 rounded-xl animate-pulse" />
          <div className="h-28 bg-white border border-slate-200 rounded-xl animate-pulse" />
          <div className="h-28 bg-white border border-slate-200 rounded-xl animate-pulse" />
        </div>
      </div>
    );
  }

  if (error && !data) {
    return (
      <div role="alert" className="bg-white border border-red-200 rounded-xl p-6 space-y-4">
        <div className="flex items-center gap-2.5 text-red-700 font-semibold">
          <AlertCircle className="w-5 h-5 shrink-0" />
          <span>Prévision Walmart indisponible</span>
        </div>
        <p className="text-sm text-slate-700 leading-relaxed">{error}</p>
        <button
          type="button"
          onClick={onRefresh}
          disabled={loading}
          className="px-4 py-2 text-xs font-semibold text-white bg-slate-900 rounded-lg hover:bg-slate-800 cursor-pointer disabled:opacity-50"
        >
          Réessayer
        </button>
      </div>
    );
  }

  if (!data) return null;

  const isPositiveChange = data.dailyChangePct >= 0;
  const volColor =
    data.volatilityRegime === 'Calme'
      ? 'text-emerald-700'
      : data.volatilityRegime === 'Agité'
        ? 'text-red-700'
        : 'text-slate-900';

  const modelName = data.model?.name?.trim();
  const evalData = data.model?.evaluation;
  const disclaimerText = data.model?.disclaimer?.trim();

  return (
    <div className="space-y-8">
      {/* En-tête */}
      <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-4">
        <div className="space-y-1">
          <p className="text-xs font-medium text-slate-500">
            Walmart Inc. (NYSE : WMT)
            {modelName ? ` · Modèle ${modelName}` : ''}
          </p>
          <h1 className="font-display text-2xl sm:text-3xl font-bold text-slate-900">
            Prévision d’amplitude Walmart à 20 jours
          </h1>
        </div>

        <button
          type="button"
          onClick={onRefresh}
          disabled={loading}
          className="inline-flex items-center gap-2 px-3.5 py-2 text-xs font-medium text-slate-700 bg-white border border-slate-300 rounded-lg hover:bg-slate-50 transition-colors whitespace-nowrap shrink-0 cursor-pointer self-start sm:self-auto disabled:opacity-50"
        >
          <RefreshCw className={`w-3.5 h-3.5 ${loading ? 'animate-spin' : ''}`} />
          Actualiser les cours
        </button>
      </div>

      {error && (
        <div
          role="alert"
          className="bg-red-50 border border-red-200 rounded-xl p-4 flex items-start gap-3 text-sm text-red-900"
        >
          <AlertCircle className="w-5 h-5 text-red-700 shrink-0 mt-0.5" />
          <div className="space-y-1">
            <div className="font-semibold">Erreur lors de l’actualisation</div>
            <p>{error}</p>
          </div>
        </div>
      )}

      {/* 1. Bandeau de situation */}
      <section className="bg-white border border-slate-200 rounded-xl p-5 sm:p-6 grid grid-cols-1 md:grid-cols-3 gap-6 items-center">
        <div>
          <div className="text-xs text-slate-500">Dernier cours de clôture (WMT)</div>
          <div className="flex items-baseline gap-3 mt-1">
            <span className="font-mono text-3xl font-bold text-slate-900 tabular-nums">
              ${data.lastPrice.toFixed(2)}
            </span>
            <span
              className={`font-mono text-sm font-medium tabular-nums ${
                isPositiveChange ? 'text-emerald-700' : 'text-red-700'
              }`}
            >
              {isPositiveChange ? '+' : ''}
              {data.dailyChangePct.toFixed(2)} %
            </span>
          </div>
        </div>

        <div>
          <div className="text-xs text-slate-500">Date des dernières données</div>
          <div className="font-mono text-base font-semibold text-slate-900 tabular-nums mt-1">
            {data.usingFallbackCsv
              ? `données du ${formatDateFr(data.lastDataDate)} (CSV de secours)`
              : formatDateFr(data.lastDataDate)}
          </div>
          <div className="text-xs text-slate-500 mt-0.5">
            {data.dataSource === 'yfinance'
              ? 'Source : Yahoo Finance (cache du jour mis à jour)'
              : data.dataSource === 'cache_jour'
                ? 'Source : cache journalier Yahoo Finance'
                : data.dataSource === 'fastapi'
                  ? 'Source : serveur PyTorch FastAPI'
                  : data.dataSource === 'csv_secours'
                    ? 'Source : dernier fichier CSV sauvegardé'
                    : `Source : ${data.dataSource}`}
          </div>
        </div>

        <div>
          <div className="text-xs text-slate-500">
            Résultats trimestriels dans les 20 prochains jours
          </div>
          <div className="flex items-center gap-2 mt-1">
            {data.earningsInWindow ? (
              <>
                <CalendarClock className="w-4 h-4 text-amber-700 shrink-0" />
                <span className="text-base font-semibold text-amber-800">
                  {data.nextEarningsDate
                    ? `Oui · Publication prévue le ${formatDateFr(data.nextEarningsDate)}`
                    : 'Oui · Dans la fenêtre des 20 jours'}
                </span>
              </>
            ) : (
              <>
                <CheckCircle2 className="w-4 h-4 text-emerald-700 shrink-0" />
                <span className="text-base font-semibold text-slate-900">
                  {data.nextEarningsDate
                    ? `Non · Prochain vers le ${formatDateFr(data.nextEarningsDate)}`
                    : 'Non · Aucune date annoncée dans la fenêtre'}
                </span>
              </>
            )}
          </div>
        </div>
      </section>

      {/* 2. Graphique principal */}
      <section className="bg-white border border-slate-200 rounded-xl p-6 space-y-4">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2">
          <h2 className="font-display text-lg font-semibold text-slate-900">
            Historique 6 mois et bande d’incertitude à 80 % (20 jours de bourse)
          </h2>
          <span className="text-xs text-slate-500">
            Repère central plat au dernier cours · Survolez pour afficher la fourchette
          </span>
        </div>
        <WalmartChart mode="forecast" history={data.history} forecast={data.forecast} />
      </section>

      {/* 3. Trois cartes de chiffres */}
      <section className="grid grid-cols-1 md:grid-cols-3 gap-6">
        <div className="bg-white border border-slate-200 rounded-xl p-6 space-y-1.5">
          <div className="text-xs text-slate-500">Fourchette attendue à 20 jours (bande 80 %)</div>
          <div className="font-mono text-2xl font-bold text-rose-700 tabular-nums">
            ${data.expectedRange20d.low.toFixed(2)} – ${data.expectedRange20d.high.toFixed(2)}
          </div>
          <div className="font-mono text-xs text-slate-600 tabular-nums">
            {data.expectedRange20d.pctLow.toFixed(1)} % à +{data.expectedRange20d.pctHigh.toFixed(1)} % · Amplitude ${data.expectedRange20d.widthUsd.toFixed(2)}
          </div>
        </div>

        <div className="bg-white border border-slate-200 rounded-xl p-6 space-y-1.5">
          <div className="text-xs text-slate-500">
            Niveau de volatilité prévu comparé à la normale
          </div>
          <div className={`font-display text-2xl font-bold ${volColor}`}>
            {data.volatilityRegime}
          </div>
          <div className="font-mono text-xs text-slate-600 tabular-nums">
            Ratio {data.volatilityRatio.toFixed(2)}× par rapport à la volatilité moyenne sur 6 mois
          </div>
        </div>

        <div className="bg-white border border-slate-200 rounded-xl p-6 space-y-1.5">
          <div className="text-xs text-slate-500">Écart-type journalier prévu (σ)</div>
          <div className="font-mono text-2xl font-bold text-slate-900 tabular-nums">
            {data.dailySigmaPct.toFixed(2)} %
            <span className="text-sm font-normal text-slate-500 ml-2">
              / jour (±${data.dailySigmaUsd.toFixed(2)})
            </span>
          </div>
          <div className="text-xs text-slate-600">
            Bande calculée selon prix × exp(± z · σ · √jour)
          </div>
        </div>
      </section>

      {/* Bloc model (name + evaluation) */}
      {data.model && (
        <section className="bg-white border border-slate-200 rounded-xl p-6 space-y-4">
          <div className="flex flex-wrap items-baseline justify-between gap-4">
            <h2 className="font-display text-lg font-semibold text-slate-900">
              Évaluation du modèle{modelName ? ` : ${modelName}` : ''}
            </h2>
            <span className="text-xs text-slate-500">
              Indicateurs de calibration probabiliste hors-échantillon
            </span>
          </div>

          <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
            <div className="bg-slate-50 border border-slate-200 rounded-lg p-4">
              <div className="text-xs text-slate-500">NLL validation</div>
              <div className="font-mono text-xl font-bold text-slate-900 tabular-nums mt-1">
                {formatMetricNumber(evalData?.NLL_val)}
              </div>
            </div>
            <div className="bg-slate-50 border border-slate-200 rounded-lg p-4">
              <div className="text-xs text-slate-500">NLL test</div>
              <div className="font-mono text-xl font-bold text-blue-700 tabular-nums mt-1">
                {formatMetricNumber(evalData?.NLL_test)}
              </div>
            </div>
            <div className="bg-slate-50 border border-slate-200 rounded-lg p-4">
              <div className="text-xs text-slate-500">NLL test (réf. constante)</div>
              <div className="font-mono text-xl font-bold text-slate-700 tabular-nums mt-1">
                {formatMetricNumber(evalData?.NLL_test_constante)}
              </div>
            </div>
            <div className="bg-slate-50 border border-slate-200 rounded-lg p-4">
              <div className="text-xs text-slate-500">Couverture bande 80 % (test)</div>
              <div className="font-mono text-xl font-bold text-slate-900 tabular-nums mt-1">
                {formatCoveragePct(evalData?.couverture_bande_80_test)}
              </div>
            </div>
          </div>
        </section>
      )}

      {/* 4. Tableau des 20 jours */}
      <section className="bg-white border border-slate-200 rounded-xl p-6 space-y-4">
        <div className="flex items-baseline justify-between gap-4">
          <h2 className="font-display text-lg font-semibold text-slate-900">
            Détail des 20 jours de bourse prévus
          </h2>
          <span className="text-xs font-mono text-slate-500">Intervalle d’amplitude à 80 %</span>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-sm">
            <thead>
              <tr className="border-b border-slate-200 text-xs text-slate-500">
                <th className="py-2.5 text-left font-medium">Horizon</th>
                <th className="py-2.5 text-left font-medium">Date</th>
                <th className="py-2.5 text-right font-medium">Borne basse 80 %</th>
                <th className="py-2.5 text-right font-medium">Borne haute 80 %</th>
                <th className="py-2.5 text-right font-medium">Repère plat</th>
                <th className="py-2.5 text-right font-medium">Amplitude de bande</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 font-mono text-xs sm:text-sm tabular-nums">
              {data.forecast.map((row) => {
                const spreadPct = (((row.upper80 - row.lower80) / row.central) * 100).toFixed(1);
                return (
                  <tr key={row.day} className="hover:bg-slate-50 transition-colors">
                    <td className="py-2.5 text-slate-600">J+{row.day}</td>
                    <td className="py-2.5 text-slate-900">{formatDateFr(row.date)}</td>
                    <td className="py-2.5 text-right font-semibold text-rose-700">
                      ${row.lower80.toFixed(2)}
                    </td>
                    <td className="py-2.5 text-right font-semibold text-rose-700">
                      ${row.upper80.toFixed(2)}
                    </td>
                    <td className="py-2.5 text-right text-slate-600">
                      ${row.central.toFixed(2)}
                    </td>
                    <td className="py-2.5 text-right text-slate-500">{spreadPct} %</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </section>

      {/* 5. Bloc « Comment lire cette prévision » (en trois phrases) */}
      <section className="bg-white border border-slate-200 rounded-xl p-6 space-y-3">
        <div className="flex items-center gap-2 text-slate-900">
          <Info className="w-4 h-4 text-blue-700 shrink-0" />
          <h2 className="font-display text-base font-semibold">Comment lire cette prévision</h2>
        </div>
        <p className="text-sm text-slate-700 leading-relaxed max-w-4xl">
          La direction future de l’action Walmart n’est pas prévisible à partir des séries passées :
          le repère central reste volontairement plat au dernier cours de clôture. Ce que le modèle
          GARCH-LSTM prévoit est l’amplitude attendue des mouvements quotidiens (la volatilité
          conditionnelle σ). L’information utile réside dans la bande rose à 80 %, qui s’élargit
          selon √jour pour quantifier l’enveloppe de dispersion à 20 séances.
        </p>
      </section>

      {/* 6. Mention fixe / model.disclaimer */}
      <footer className="pt-2 pb-4 text-center">
        <p className="text-xs font-medium text-slate-500">
          {disclaimerText || 'Prévision indicative, pas un conseil d’investissement.'}
        </p>
      </footer>
    </div>
  );
}
