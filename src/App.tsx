import {useCallback, useEffect, useState} from 'react';
import {Navbar} from './components/Navbar';
import {AnalysisPage} from './pages/AnalysisPage';
import {ClassifierPage} from './pages/ClassifierPage';
import {HomePage} from './pages/HomePage';
import {WalmartPage} from './pages/WalmartPage';
import type {AnalysisPayload, PageId, WalmartForecastData} from './types/models';

const API_BASE = (import.meta.env.VITE_API_URL as string | undefined)?.replace(/\/$/, '') || '';

export default function App() {
  const [activePage, setActivePage] = useState<PageId>('home');
  const [walmartData, setWalmartData] = useState<WalmartForecastData | null>(null);
  const [walmartLoading, setWalmartLoading] = useState<boolean>(false);
  const [walmartError, setWalmartError] = useState<string | null>(null);

  const [analysisData, setAnalysisData] = useState<AnalysisPayload | null>(null);
  const [analysisLoading, setAnalysisLoading] = useState<boolean>(false);

  const fetchWalmart = useCallback(async () => {
    setWalmartLoading(true);
    setWalmartError(null);
    try {
      const res = await fetch(`${API_BASE}/api/walmart/forecast`);
      if (!res.ok) throw new Error('Erreur serveur lors de la récupération de WMT.');
      const json = (await res.json()) as WalmartForecastData;
      setWalmartData(json);
    } catch (err) {
      setWalmartError(err instanceof Error ? err.message : 'Erreur réseau');
    } finally {
      setWalmartLoading(false);
    }
  }, []);

  const fetchAnalysis = useCallback(async () => {
    setAnalysisLoading(true);
    try {
      const res = await fetch(`${API_BASE}/api/analysis`);
      if (!res.ok) return;
      const json = (await res.json()) as AnalysisPayload;
      setAnalysisData(json);
    } finally {
      setAnalysisLoading(false);
    }
  }, []);

  useEffect(() => {
    fetchWalmart();
    fetchAnalysis();
  }, [fetchWalmart, fetchAnalysis]);

  const handleNavigate = (page: PageId) => {
    setActivePage(page);
    window.scrollTo({top: 0, behavior: 'smooth'});
  };

  const handleExportReport = () => {
    const payload = {
      exportedAt: new Date().toISOString(),
      project: 'Atlas & Signal — EuroSAT CNN & Walmart LSTM',
      walmartForecast: walmartData,
      mlflowAnalysis: analysisData,
    };
    const blob = new Blob([JSON.stringify(payload, null, 2)], {type: 'application/json'});
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `bilan_modeles_${new Date().toISOString().slice(0, 10)}.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900 flex flex-col">
      <Navbar
        activePage={activePage}
        onNavigate={handleNavigate}
        onExportReport={handleExportReport}
      />

      <main className="flex-1 max-w-7xl w-full mx-auto px-4 sm:px-8 py-8 sm:py-10">
        {activePage === 'home' && (
          <HomePage onNavigate={handleNavigate} walmartData={walmartData} />
        )}
        {activePage === 'classifier' && <ClassifierPage />}
        {activePage === 'walmart' && (
          <WalmartPage
            data={walmartData}
            loading={walmartLoading}
            error={walmartError}
            onRefresh={fetchWalmart}
          />
        )}
        {activePage === 'analysis' && (
          <AnalysisPage data={analysisData} loading={analysisLoading} />
        )}
      </main>
    </div>
  );
}
