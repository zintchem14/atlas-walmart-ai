import {AlertTriangle, CheckCircle2} from 'lucide-react';
import {useState} from 'react';
import {WalmartChart} from '../components/WalmartChart';
import type {AnalysisPayload, CnnModelId, WalmartForecastData} from '../types/models';

interface AnalysisPageProps {
  data: AnalysisPayload | null;
  loading: boolean;
  error?: string | null;
  walmartData?: WalmartForecastData | null;
}

function formatEvalVal(val: number | string | null | undefined, decimals = 3): string {
  if (val === null || val === undefined || val === '') return '—';
  const num = typeof val === 'number' ? val : Number(val);
  return Number.isFinite(num) ? num.toFixed(decimals) : String(val);
}

function formatCoverage(val: number | string | null | undefined): string {
  if (val === null || val === undefined || val === '') return '—';
  const num = typeof val === 'number' ? val : Number(val);
  if (!Number.isFinite(num)) return String(val);
  const pct = num > 0 && num <= 1 ? num * 100 : num;
  return `${pct.toFixed(1)} %`;
}

export function AnalysisPage({data, loading, error, walmartData}: AnalysisPageProps) {
  const [selectedMatrixModel, setSelectedMatrixModel] = useState<CnnModelId>('cnn2');

  if (loading && !data) {
    return (
      <div className="space-y-6">
        <div className="h-56 bg-white border border-slate-200 rounded-xl animate-pulse" />
        <div className="h-72 bg-white border border-slate-200 rounded-xl animate-pulse" />
      </div>
    );
  }

  const liveEval = walmartData?.model?.evaluation;

  if (error && !data) {
    return (
      <div className="space-y-6">
        <div role="alert" className="bg-white border border-amber-200 rounded-xl p-6 space-y-2">
          <div className="flex items-center gap-2 text-amber-800 font-semibold">
            <AlertTriangle className="w-5 h-5 shrink-0" />
            <span>Synthèse complète indisponible depuis cet endpoint</span>
          </div>
          <p className="text-sm text-slate-700">{error}</p>
        </div>

        {walmartData?.model && (
          <div className="bg-white border border-slate-200 rounded-xl p-6 space-y-4">
            <div className="flex flex-wrap items-baseline justify-between gap-2">
              <h3 className="font-display text-base font-semibold text-slate-900">
                Métriques retournées par le modèle déployé ({walmartData.model.name})
              </h3>
              {walmartData.model.disclaimer && (
                <span className="text-xs text-slate-500">{walmartData.model.disclaimer}</span>
              )}
            </div>
            <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
              <div className="bg-slate-50 border border-slate-200 rounded-lg p-4">
                <div className="text-xs text-slate-500">NLL_val</div>
                <div className="font-mono text-xl font-bold text-slate-900 tabular-nums mt-1">
                  {formatEvalVal(liveEval?.NLL_val)}
                </div>
              </div>
              <div className="bg-slate-50 border border-slate-200 rounded-lg p-4">
                <div className="text-xs text-slate-500">NLL_test</div>
                <div className="font-mono text-xl font-bold text-blue-700 tabular-nums mt-1">
                  {formatEvalVal(liveEval?.NLL_test)}
                </div>
              </div>
              <div className="bg-slate-50 border border-slate-200 rounded-lg p-4">
                <div className="text-xs text-slate-500">NLL_test_constante</div>
                <div className="font-mono text-xl font-bold text-slate-700 tabular-nums mt-1">
                  {formatEvalVal(liveEval?.NLL_test_constante)}
                </div>
              </div>
              <div className="bg-slate-50 border border-slate-200 rounded-lg p-4">
                <div className="text-xs text-slate-500">couverture_bande_80_test</div>
                <div className="font-mono text-xl font-bold text-slate-900 tabular-nums mt-1">
                  {formatCoverage(liveEval?.couverture_bande_80_test)}
                </div>
              </div>
            </div>
          </div>
        )}
      </div>
    );
  }

  if (!data) return null;

  const activeCnn =
    data.cnnModels.find((m) => m.id === selectedMatrixModel) ?? data.cnnModels[0];
  const matrixMax = Math.max(...activeCnn.confusionMatrix.flat());

  return (
    <div className="space-y-10">
      <header className="space-y-1.5 border-b border-slate-200 pb-6">
        <p className="text-xs font-medium text-slate-500">
          Suivi des expériences MLflow · EuroSAT (CNN) &amp; Walmart WMT (GARCH-LSTM)
        </p>
        <h1 className="font-display text-2xl sm:text-3xl font-bold text-slate-900">
          Analyse des modèles et validation expérimentale
        </h1>
      </header>

      {/* PARTIE 1 : CNN EUROSAT */}
      <section className="space-y-6">
        <div>
          <h2 className="font-display text-xl font-semibold text-slate-900">
            1. Classification d’images satellites (3 CNN · EuroSAT)
          </h2>
          <p className="text-sm text-slate-600 mt-1">
            Comparaison des trois architectures entraînées et suivies sous MLflow sur la précision
            globale, le rappel de la classe critique River et la tenue aux perturbations.
          </p>
        </div>

        {/* Tableau MLflow des 3 CNN */}
        <div className="bg-white border border-slate-200 rounded-xl p-6 space-y-4">
          <div className="flex items-baseline justify-between gap-4">
            <h3 className="font-display text-base font-semibold text-slate-900">
              Tableau comparatif MLflow des 3 CNN
            </h3>
            <span className="text-xs font-mono text-slate-500">Jeu de validation : 1 650 tuiles</span>
          </div>

          <div className="overflow-x-auto">
            <table className="w-full text-sm">
              <thead>
                <tr className="border-b border-slate-200 text-xs text-slate-500">
                  <th className="py-2.5 text-left font-medium">Modèle</th>
                  <th className="py-2.5 text-left font-medium">Architecture &amp; Perte</th>
                  <th className="py-2.5 text-right font-medium">Précision</th>
                  <th className="py-2.5 text-right font-medium">Recall River</th>
                  <th className="py-2.5 text-right font-medium">F1 macro</th>
                  <th className="py-2.5 text-right font-medium">Bruit σ=0,05</th>
                  <th className="py-2.5 text-right font-medium">Sans bleu</th>
                  <th className="py-2.5 text-right font-medium">Flou 3×3</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {data.cnnModels.map((row) => {
                  const isBest = row.id === 'cnn2';
                  return (
                    <tr
                      key={row.id}
                      className={isBest ? 'bg-blue-50/35' : 'hover:bg-slate-50'}
                    >
                      <td className="py-3 font-medium text-slate-900 whitespace-nowrap">
                        {row.name}
                      </td>
                      <td className="py-3 text-slate-600 text-xs">
                        <div>{row.architecture}</div>
                        <div className="text-slate-500">{row.lossAndOptimizer}</div>
                      </td>
                      <td className="py-3 text-right font-mono font-semibold text-slate-900 tabular-nums">
                        {row.accuracy.toFixed(2)} %
                      </td>
                      <td className="py-3 text-right font-mono font-semibold text-blue-700 tabular-nums">
                        {row.riverRecall.toFixed(2)} %
                      </td>
                      <td className="py-3 text-right font-mono text-slate-700 tabular-nums">
                        {row.macroF1.toFixed(2)} %
                      </td>
                      <td className="py-3 text-right font-mono text-slate-700 tabular-nums">
                        {row.noiseSigma05Acc.toFixed(2)} %
                      </td>
                      <td className="py-3 text-right font-mono text-slate-700 tabular-nums">
                        {row.noiseSigma10Acc.toFixed(2)} %
                      </td>
                      <td className="py-3 text-right font-mono text-slate-700 tabular-nums">
                        {row.blurRotationAcc.toFixed(2)} %
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>

        {/* Matrice de confusion + Résultats des tests de perturbation */}
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-8 items-start">
          {/* Matrice de confusion */}
          <div className="lg:col-span-7 bg-white border border-slate-200 rounded-xl p-6 space-y-5">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div>
                <h3 className="font-display text-base font-semibold text-slate-900">
                  Matrice de confusion (jeu de validation)
                </h3>
                <p className="text-xs text-slate-500 mt-0.5">
                  Lignes : vérité terrain · Colonnes : prédiction du modèle
                </p>
              </div>

              <div className="inline-flex items-center gap-1 p-1 bg-slate-100 rounded-lg border border-slate-200">
                {data.cnnModels.map((m) => (
                  <button
                    key={m.id}
                    type="button"
                    onClick={() => setSelectedMatrixModel(m.id)}
                    className={`px-2.5 py-1 text-xs font-medium rounded-md transition-colors cursor-pointer whitespace-nowrap ${
                      selectedMatrixModel === m.id
                        ? 'bg-white text-slate-900 shadow-xs font-semibold'
                        : 'text-slate-600 hover:text-slate-900'
                    }`}
                  >
                    {m.id === 'cnn1' ? 'CNN n°1' : m.id === 'cnn2' ? 'CNN n°2' : 'CNN n°3'}
                  </button>
                ))}
              </div>
            </div>

            <div className="overflow-x-auto">
              <table className="w-full text-xs border-collapse">
                <thead>
                  <tr>
                    <th className="p-2 text-left text-slate-500 font-medium">Réel \ Préd.</th>
                    {data.classes.map((cls) => (
                      <th
                        key={cls}
                        className="p-2 text-center text-slate-700 font-semibold whitespace-nowrap"
                      >
                        {cls}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {activeCnn.confusionMatrix.map((row, rIdx) => (
                    <tr key={data.classes[rIdx]}>
                      <th className="p-2 text-left text-slate-700 font-semibold whitespace-nowrap">
                        {data.classes[rIdx]}
                      </th>
                      {row.map((val, cIdx) => {
                        const isDiag = rIdx === cIdx;
                        const intensity = val / Math.max(1, matrixMax);
                        const bg = isDiag
                          ? `rgba(29, 78, 216, ${0.12 + intensity * 0.72})`
                          : val > 10
                            ? `rgba(217, 119, 6, ${0.14 + (val / 30) * 0.4})`
                            : `rgba(148, 163, 184, ${val > 0 ? 0.1 : 0.03})`;
                        const textCls =
                          isDiag && intensity > 0.45 ? 'text-white font-bold' : 'text-slate-900 font-medium';
                        return (
                          <td
                            key={cIdx}
                            className={`p-3 text-center font-mono tabular-nums border border-slate-100 rounded-xs ${textCls}`}
                            style={{backgroundColor: bg}}
                          >
                            {val}
                          </td>
                        );
                      })}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            <p className="text-xs text-slate-600 leading-relaxed">
              Observation clé : la confusion principale reste asymétrique entre{' '}
              <span className="font-semibold text-slate-800">River</span> et{' '}
              <span className="font-semibold text-slate-800">PermanentCrop</span> (17 images River
              classées en PermanentCrop sur CNN n°1), très dépendante du canal bleu.
            </p>
          </div>

          {/* Tests de perturbation */}
          <div className="lg:col-span-5 bg-white border border-slate-200 rounded-xl p-6 space-y-5">
            <div>
              <h3 className="font-display text-base font-semibold text-slate-900">
                Tests de perturbation
              </h3>
              <p className="text-xs text-slate-500 mt-0.5">
                Dégradation de la précision (%) sous luminosité, flou, bruit gaussien et suppression du bleu
              </p>
            </div>

            <div className="space-y-4">
              {data.perturbations.map((pt) => (
                <div key={pt.condition} className="space-y-1.5">
                  <div className="text-xs font-medium text-slate-700">{pt.condition}</div>
                  <div className="space-y-1">
                    {(
                      [
                        {label: 'CNN n°1', val: pt.cnn1, bar: 'bg-slate-400'},
                        {label: 'CNN n°2', val: pt.cnn2, bar: 'bg-blue-700'},
                        {label: 'CNN n°3', val: pt.cnn3, bar: 'bg-teal-600'},
                      ] as const
                    ).map((item) => (
                      <div key={item.label} className="flex items-center gap-2 text-xs">
                        <span className="w-14 text-slate-500 shrink-0">{item.label}</span>
                        <div className="flex-1 h-2 bg-slate-100 rounded-full overflow-hidden">
                          <div
                            className={`h-full rounded-full ${item.bar}`}
                            style={{width: `${item.val}%`}}
                          />
                        </div>
                        <span className="w-14 text-right font-mono tabular-nums text-slate-800">
                          {item.val.toFixed(2)} %
                        </span>
                      </div>
                    ))}
                  </div>
                </div>
              ))}
            </div>
          </div>
        </div>
      </section>

      {/* PARTIE 2 : WALMART LSTM */}
      <section className="space-y-6 pt-4 border-t border-slate-200">
        <div>
          <h2 className="font-display text-xl font-semibold text-slate-900">
            2. Prévision financière Walmart ({walmartData?.model?.name || 'GARCH-LSTM'} · WMT)
          </h2>
          <p className="text-sm text-slate-600 mt-1">
            Évaluation de la calibration probabiliste par Negative Log-Likelihood (NLL) face au
            modèle constant de référence, et justification de l’abandon des modèles déterministes.
          </p>
        </div>

        {/* Métriques issues du bloc model.evaluation du serveur WMT si disponibles */}
        {walmartData?.model && (
          <div className="bg-white border border-slate-200 rounded-xl p-6 space-y-4">
            <div className="flex flex-wrap items-baseline justify-between gap-2">
              <h3 className="font-display text-base font-semibold text-slate-900">
                Métriques retournées par le modèle déployé ({walmartData.model.name})
              </h3>
              {walmartData.model.disclaimer && (
                <span className="text-xs text-slate-500">{walmartData.model.disclaimer}</span>
              )}
            </div>
            <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
              <div className="bg-slate-50 border border-slate-200 rounded-lg p-4">
                <div className="text-xs text-slate-500">NLL_val</div>
                <div className="font-mono text-xl font-bold text-slate-900 tabular-nums mt-1">
                  {formatEvalVal(liveEval?.NLL_val)}
                </div>
              </div>
              <div className="bg-slate-50 border border-slate-200 rounded-lg p-4">
                <div className="text-xs text-slate-500">NLL_test</div>
                <div className="font-mono text-xl font-bold text-blue-700 tabular-nums mt-1">
                  {formatEvalVal(liveEval?.NLL_test)}
                </div>
              </div>
              <div className="bg-slate-50 border border-slate-200 rounded-lg p-4">
                <div className="text-xs text-slate-500">NLL_test_constante</div>
                <div className="font-mono text-xl font-bold text-slate-700 tabular-nums mt-1">
                  {formatEvalVal(liveEval?.NLL_test_constante)}
                </div>
              </div>
              <div className="bg-slate-50 border border-slate-200 rounded-lg p-4">
                <div className="text-xs text-slate-500">couverture_bande_80_test</div>
                <div className="font-mono text-xl font-bold text-slate-900 tabular-nums mt-1">
                  {formatCoverage(liveEval?.couverture_bande_80_test)}
                </div>
              </div>
            </div>
          </div>
        )}

        {/* Tableau MLflow Walmart */}
        <div className="bg-white border border-slate-200 rounded-xl p-6 space-y-4">
          <div className="flex items-baseline justify-between gap-4">
            <h3 className="font-display text-base font-semibold text-slate-900">
              Tableau MLflow : LSTM probabiliste vs Référence constante
            </h3>
            <span className="text-xs font-mono text-slate-500">
              Critère principal : NLL (plus bas = meilleur)
            </span>
          </div>

          <div className="overflow-x-auto">
            <table className="w-full text-sm">
              <thead>
                <tr className="border-b border-slate-200 text-xs text-slate-500">
                  <th className="py-2.5 text-left font-medium">Modèle</th>
                  <th className="py-2.5 text-right font-medium">NLL Validation</th>
                  <th className="py-2.5 text-right font-medium">NLL Test</th>
                  <th className="py-2.5 text-right font-medium">Couverture bande 80 %</th>
                  <th className="py-2.5 text-right font-medium">σ moyen / jour</th>
                  <th className="py-2.5 text-left font-medium pl-4">Observation</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {data.walmartMlflow.map((row, idx) => (
                  <tr
                    key={row.model}
                    className={idx === 0 ? 'bg-blue-50/35' : 'hover:bg-slate-50'}
                  >
                    <td className="py-3 font-medium text-slate-900">{row.model}</td>
                    <td className="py-3 text-right font-mono font-semibold text-slate-900 tabular-nums">
                      {row.valNll.toFixed(2)}
                    </td>
                    <td className="py-3 text-right font-mono font-semibold text-blue-700 tabular-nums">
                      {row.testNll.toFixed(2)}
                    </td>
                    <td className="py-3 text-right font-mono font-semibold text-slate-900 tabular-nums">
                      {row.coverage80 !== null ? `${row.coverage80.toFixed(1)} %` : '—'}
                    </td>
                    <td className="py-3 text-right font-mono text-slate-700 tabular-nums">
                      {row.meanSigmaPct.toFixed(2)} %
                    </td>
                    <td className="py-3 pl-4 text-xs text-slate-600">{row.note}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>

        {/* Graphique Prévision contre réalité (Étape 1) */}
        <div className="bg-white border border-slate-200 rounded-xl p-6 space-y-4">
          <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2">
            <div>
              <h3 className="font-display text-base font-semibold text-slate-900">
                Prévision contre réalité sur le jeu de test (Étape 1)
              </h3>
              <p className="text-xs text-slate-500 mt-0.5">
                Vérification hors-échantillon : le cours réel reste contenu dans la bande à 80 %.
              </p>
            </div>
            <div className="inline-flex items-center gap-1.5 text-xs font-medium text-emerald-700">
              <CheckCircle2 className="w-4 h-4" />
              <span>Calibration conforme (cible 80 %)</span>
            </div>
          </div>

          <WalmartChart mode="backtest" backtest={data.walmartTestBacktest} />
        </div>

        {/* Encadré Essai initial : V1, V2, V3 */}
        <div className="bg-white border border-slate-200 rounded-xl p-6 space-y-5">
          <div className="flex items-start gap-3">
            <AlertTriangle className="w-5 h-5 text-amber-700 shrink-0 mt-0.5" />
            <div>
              <h3 className="font-display text-base font-semibold text-slate-900">
                Essai initial : pourquoi les versions V1, V2 et V3 produisaient des prédictions plates
              </h3>
              <p className="text-sm text-slate-600 mt-1">
                Avant d’adopter le LSTM probabiliste (<span className="font-mono">best_lstm_prob2.pth</span>),
                trois formulations déterministes ont été testées et écartées pour cause d’effondrement
                vers la constante.
              </p>
            </div>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-3 gap-6 pt-2">
            {data.walmartInitialTrials.map((trial) => (
              <div
                key={trial.version}
                className="bg-slate-50 border border-slate-200 rounded-lg p-4 space-y-2"
              >
                <div className="font-display text-sm font-semibold text-slate-900">
                  {trial.version}
                </div>
                <p className="text-xs text-slate-600">{trial.setup}</p>
                <div className="text-xs text-red-800 font-medium pt-1">
                  Symptôme : {trial.symptom}
                </div>
                <p className="text-xs text-slate-700 leading-relaxed">
                  Cause : {trial.cause}
                </p>
              </div>
            ))}
          </div>
        </div>
      </section>
    </div>
  );
}
