import { lazy, StrictMode, Suspense, useEffect, useState } from "react";
import { createRoot } from "react-dom/client";
import App from "./App";
import { ErrorBoundary } from "./ErrorBoundary";
import "./styles.css";

const ReviewDesk = lazy(() => import("./components/ReviewDesk"));

function Workspace() {
  const [review, setReview] = useState(window.location.hash === "#review");
  useEffect(() => {
    const update = () => setReview(window.location.hash === "#review");
    window.addEventListener("hashchange", update);
    return () => window.removeEventListener("hashchange", update);
  }, []);
  return review ? <Suspense fallback={<p role="status">正在打开审核工作台…</p>}><ReviewDesk /></Suspense> : <App />;
}

createRoot(document.getElementById("root")!).render(<StrictMode><ErrorBoundary><Workspace /></ErrorBoundary></StrictMode>);
