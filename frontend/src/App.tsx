import { NavLink, Route, Routes } from "react-router-dom";
import { ComparePage } from "./pages/ComparePage";
import { ExperimentDetailPage } from "./pages/ExperimentDetailPage";
import { ExperimentsPage } from "./pages/ExperimentsPage";
import { RunDetailPage } from "./pages/RunDetailPage";
import { RunsPage } from "./pages/RunsPage";
import { ViewerLandingPage } from "./pages/ViewerLandingPage";
import { ViewerPage } from "./pages/ViewerPage";

export function App() {
  return (
    <div className="app-shell">
      <aside className="app-sidebar">
        <h1>SWMM Pilot</h1>
        <nav>
          <NavLink to="/experiments">Experiments</NavLink>
          <NavLink to="/runs">Runs</NavLink>
          <NavLink to="/viewer">Viewer</NavLink>
        </nav>
      </aside>
      <main className="app-content">
        <Routes>
          <Route path="/" element={<ExperimentsPage />} />
          <Route path="/experiments" element={<ExperimentsPage />} />
          <Route path="/experiments/:experimentId" element={<ExperimentDetailPage />} />
          <Route path="/runs" element={<RunsPage />} />
          <Route path="/viewer" element={<ViewerLandingPage />} />
          <Route path="/viewer/custom" element={<ViewerPage />} />
          <Route path="/compare" element={<ComparePage />} />
          <Route path="/runs/:runId" element={<RunDetailPage />} />
          <Route path="/runs/:runId/viewer" element={<ViewerPage />} />
        </Routes>
      </main>
    </div>
  );
}
