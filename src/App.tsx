import {useCallback, useEffect, useState} from 'react';
import {Navbar} from './components/Navbar';
import {fetchAnalysisData, fetchWalmartForecast} from './lib/api';
import {AnalysisPage} from './pages/AnalysisPage';
import {ClassifierPage} from './pages/ClassifierPage';
import {HomePage} from './pages/HomePage';
import {WalmartPage} from './pages/WalmartPage';
import type {AnalysisPayload, PageId, WalmartForecastData} from './types/models';

export default function App() {
  const [activePage, setActivePage] = useState<PageId>('home');
  const [walmartData, setWalmartData] = useState<WalmartForecastData | null>(null);
  const [walmartLoading, setWalmartLoading] = useState<boolean>(false);
  const [walmartError, setWalmartError] = useState<string | null>(null);

  const [analysisData, setAnalysisData] = useState<AnalysisPayload | null>(null);
  const [analysisLoading, setAnalysisLoading] = useState<boolean>(false);
  const [analysisError, setAnalysisError] = useState<string | null>(null);

  const fetchWalmart = useCallback(async () => {
    setWalmartLoading(true);
    setWalmartError(null);
    try {
      const json = await fetchWalmartForecast();
      setWalmartData(json);
    } catch (err) {
      setWalmartData(null);
      setWalmartError(
        err instanceof Error ? err.message : 'Erreur réseau lors de la récupération WMT.',
      );
    } finally {
      setWalmartLoading(false);
    }
  }, []);

  const fetchAnalysis = useCallback(async () => {
    setAnalysisLoading(true);
    setAnalysisError(null);
    try {
      const json = await fetchAnalysisData();
      setAnalysisData(json);
    } catch (err) {
      setAnalysisData(null);
      setAnalysisError(
        err instanceof Error ? err.message : 'Erreur réseau lors du chargement de l’analyse.',
      );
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
      project: 'Atlas & Signal — EuroSAT CNN & GARCH-LSTM Walmart',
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
          <HomePage
            onNavigate={handleNavigate}
            walmartData={walmartData}
            walmartLoading={walmartLoading}
            walmartError={walmartError}
          />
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
          <AnalysisPage
            data={analysisData}
            loading={analysisLoading}
            error={analysisError}
            walmartData={walmartData}
          />
        )}
      </main>
    </div>
  );
}
