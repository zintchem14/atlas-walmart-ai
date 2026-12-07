export type PageId = 'home' | 'classifier' | 'walmart' | 'analysis';

export type CnnModelId = 'cnn1' | 'cnn2' | 'cnn3';

export type EuroSatClass = 'PermanentCrop' | 'Residential' | 'River' | 'SeaLake';

export interface ClassificationResult {
  modelId: CnnModelId;
  predictedClass: EuroSatClass;
  confidence: number;
  probabilities: Record<EuroSatClass, number>;
  lowConfidenceAlert: boolean;
  riverCropConfusion: boolean;
  gradcamGrid?: number[][]; // 64x64 normalized [0..1]
  gradcamBase64?: string;
  inferenceMs?: number;
  source?: 'fastapi' | 'gradio' | string;
}

export interface WalmartHistoryPoint {
  date: string;
  close: number;
}

export interface WalmartForecastPoint {
  day: number;
  date: string;
  central: number;
  lower80: number;
  upper80: number;
}

export interface WalmartModelEvaluation {
  NLL_val?: number;
  NLL_test?: number;
  NLL_test_constante?: number;
  couverture_bande_80_test?: number;
  [key: string]: number | string | null | undefined;
}

export interface WalmartModelInfo {
  name: string;
  evaluation: WalmartModelEvaluation;
  disclaimer: string;
}

export interface WalmartForecastData {
  ticker: string;
  model?: WalmartModelInfo;
  lastPrice: number;
  dailyChangePct: number;
  lastDataDate: string;
  dataSource: 'yfinance' | 'cache_jour' | 'csv_secours' | 'fastapi' | string;
  usingFallbackCsv: boolean;
  earningsInWindow: boolean;
  nextEarningsDate: string | null;
  dailySigmaPct: number;
  dailySigmaUsd: number;
  volatilityRegime: 'Calme' | 'Normal' | 'Agité' | string;
  volatilityRatio: number;
  expectedRange20d: {
    low: number;
    high: number;
    central: number;
    widthUsd: number;
    pctLow: number;
    pctHigh: number;
  };
  history: WalmartHistoryPoint[];
  forecast: WalmartForecastPoint[];
}

export interface CnnMlflowRow {
  id: CnnModelId;
  name: string;
  architecture: string;
  lossAndOptimizer: string;
  accuracy: number;
  riverRecall: number;
  macroF1: number;
  noiseSigma05Acc: number;
  noiseSigma10Acc: number;
  blurRotationAcc: number;
  confusionMatrix: number[][]; // rows = true, cols = predicted
}

export interface PerturbationPoint {
  condition: string;
  cnn1: number;
  cnn2: number;
  cnn3: number;
}

export interface WalmartMlflowRow {
  model: string;
  valNll: number;
  testNll: number;
  coverage80: number | null;
  meanSigmaPct: number;
  note: string;
}

export interface WalmartTestBacktestPoint {
  date: string;
  actual: number;
  central: number;
  lower80: number;
  upper80: number;
}

export interface InitialTrialNote {
  version: string;
  setup: string;
  symptom: string;
  cause: string;
}

export interface AnalysisPayload {
  classes: EuroSatClass[];
  cnnModels: CnnMlflowRow[];
  perturbations: PerturbationPoint[];
  walmartMlflow: WalmartMlflowRow[];
  walmartTestBacktest: WalmartTestBacktestPoint[];
  walmartInitialTrials: InitialTrialNote[];
}
