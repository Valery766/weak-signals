import { Route, Routes } from 'react-router-dom';
import { Nav } from './components/Nav';
import { JobProvider } from './JobContext';
import { ModelPage } from './pages/ModelPage';
import { ReportPage } from './pages/ReportPage';
import { SearchPage } from './pages/SearchPage';
import { SourcesPage } from './pages/SourcesPage';

export function App() {
  return (
    <JobProvider>
      {(api) => (
        <>
          <Nav reportJobId={api.state.result ? api.state.jobId : null} />
          <Routes>
            <Route path="/" element={<SearchPage />} />
            <Route path="/report/:jobId" element={<ReportPage />} />
            <Route path="/model" element={<ModelPage />} />
            <Route path="/sources" element={<SourcesPage />} />
            <Route path="*" element={<SearchPage />} />
          </Routes>
        </>
      )}
    </JobProvider>
  );
}
