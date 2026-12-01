import { useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import { pickViewerFile } from "../api";

export function ViewerLandingPage() {
  const navigate = useNavigate();
  const [inpPath, setInpPath] = useState("");
  const [outPath, setOutPath] = useState("");
  const [csvPath, setCsvPath] = useState("");
  const [error, setError] = useState<string | null>(null);

  async function handleBrowse(kind: "inp" | "out" | "csv") {
    setError(null);
    try {
      const response = await pickViewerFile(kind);
      if (!response.path) {
        return;
      }
      if (kind === "inp") {
        setInpPath(response.path);
        return;
      }
      if (kind === "out") {
        setOutPath(response.path);
        return;
      }
      setCsvPath(response.path);
    } catch (err) {
      setError(String(err));
    }
  }

  function handleSubmit(event: React.FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!inpPath.trim() || !outPath.trim()) {
      return;
    }
    const params = new URLSearchParams();
    params.set("inp", inpPath.trim());
    params.set("out", outPath.trim());
    if (csvPath.trim()) {
      params.set("csv", csvPath.trim());
    }
    navigate(`/viewer/custom?${params.toString()}`);
  }

  return (
    <section>
      <header className="page-header">
        <h2>Viewer</h2>
      </header>
      <div className="grid-cards viewer-home-grid">
        <article className="card viewer-home-card">
          <h3>Open from a run</h3>
          <p className="muted">Select a run first, then open its viewer from the run detail page or runs table workflow.</p>
          <Link to="/runs" className="tab-button viewer-home-link">
            Go to runs
          </Link>
        </article>
        <article className="card viewer-home-card">
          <h3>Open custom files</h3>
          {error ? <p className="error-box">{error}</p> : null}
          <form className="viewer-home-form" onSubmit={handleSubmit}>
            <label>
              INP path
              <span className="path-picker-row">
                <input type="text" value={inpPath} onChange={(event) => setInpPath(event.target.value)} placeholder="C:\\path\\model.inp" />
                <button type="button" className="tab-link viewer-home-browse" onClick={() => void handleBrowse("inp")}>
                  Browse
                </button>
              </span>
            </label>
            <label>
              OUT path
              <span className="path-picker-row">
                <input type="text" value={outPath} onChange={(event) => setOutPath(event.target.value)} placeholder="C:\\path\\episode.out" />
                <button type="button" className="tab-link viewer-home-browse" onClick={() => void handleBrowse("out")}>
                  Browse
                </button>
              </span>
            </label>
            <label>
              CSV path
              <span className="path-picker-row">
                <input type="text" value={csvPath} onChange={(event) => setCsvPath(event.target.value)} placeholder="C:\\path\\episode.csv" />
                <button type="button" className="tab-link viewer-home-browse" onClick={() => void handleBrowse("csv")}>
                  Browse
                </button>
              </span>
            </label>
            <button type="submit" className="tab-button" disabled={!inpPath.trim() || !outPath.trim()}>
              Open custom viewer
            </button>
          </form>
        </article>
      </div>
    </section>
  );
}
