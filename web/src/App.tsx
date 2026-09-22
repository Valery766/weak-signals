import { Route, Routes } from 'react-router-dom';
import { Nav } from './components/Nav';
import { SiteFooter } from './components/SiteFooter';
import { StandNotice } from './components/StandNotice';
import { JobProvider } from './JobContext';
import { ModelPage } from './pages/ModelPage';
import { ReportPage } from './pages/ReportPage';
import { ReportsPage } from './pages/ReportsPage';
import { SearchPage } from './pages/SearchPage';
import { SourcesPage } from './pages/SourcesPage';

export function App() {
  return (
    <JobProvider>
      {(api) => (
        <>
          <Nav reportJobId={api.state.result ? api.state.jobId : null} />
          <StandNotice />
          {/* Содержимое растягивается, футер прижат к низу окна даже на
              короткой странице (см. .site-main в styles.css). */}
          <main className="site-main">
            <Routes>
              <Route path="/" element={<SearchPage />} />
              <Route path="/report/:jobId" element={<ReportPage />} />
              <Route path="/reports" element={<ReportsPage />} />
              <Route path="/model" element={<ModelPage />} />
              <Route path="/sources" element={<SourcesPage />} />
              <Route path="*" element={<SearchPage />} />
            </Routes>
          </main>
          <SiteFooter />
        </>
      )}
    </JobProvider>
  );
}
