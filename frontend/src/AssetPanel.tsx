import { useEffect, useRef, useState } from "react";
import type { FileDetails } from "./useScene";

import chairRecording from "../../assets/point-e/chair/state.json";

type Phase = "none" | "running" | "ready" | "failed";
type Mesh = {status: Phase; progress?: string; vertices?: number; faces?: number; seconds?: number; error?: string};
type Candidate = {number: number; seed: number; prediction: string; points: number; mesh: Mesh};
type Run = {demo_candidate?: number; id: string; prompt: string; status: Phase; progress: string; candidates: Candidate[]; seconds?: number; error?: string};
type Mode = "mesh" | "cloud";
const base = (import.meta.env.VITE_API_BASE_URL || "/api").replace(/\/$/, "") + "/assets";
const filename = (id: string, n: number, mode: Mode) => `point-e-${id}-candidate-${n}-${mode}.ply`;
async function request<T>(path: string, options?: RequestInit, retries = 0): Promise<T> {
  // Retry only status reads for a job the server has already accepted.
  let response: Response;
  for (let attempt = 0; ; attempt++) {
    try {
      response = await fetch(base + path, {cache: "no-store", ...options});
      if (attempt >= retries || ![404, 500, 502, 503, 504].includes(response.status)) break;
    } catch (e) {
      if (attempt >= retries) throw e;
    }
    await new Promise(resolve => setTimeout(resolve, 250 * 2 ** attempt));
  }
  if (!response.ok) {
    const body = await response.json().catch(() => ({}));
    throw new Error(typeof body.detail === "string" ? body.detail : `Asset request failed (HTTP ${response.status}).`);
  }
  return response.json();
}

interface Props {
  displayed?: string;
  playing: boolean;
  onPlay: (file: string | null) => void;
  onShow: (file: File, details: FileDetails) => Promise<void>;
}

export function AssetPanel({displayed, playing, onPlay, onShow}: Props) {
  const [prompt, setPrompt] = useState("");
  const [run, setRun] = useState<Run | null>(null);
  const [selected, setSelected] = useState(1);
  const [working, setWorking] = useState(false);
  const [progress, setProgress] = useState("");
  const [error, setError] = useState("");
  const [demo, setDemo] = useState(false);
  const [retry, setRetry] = useState<"generate" | "mesh" | "demo" | "chair" | null>(null);
  const selectedRef = useRef(1);
  const viewing = useRef(0);
  const active = useRef(0);
  const chairButton = useRef<HTMLButtonElement>(null);
  const demoButton = useRef<HTMLButtonElement>(null);
  useEffect(() => {
    const name = new URLSearchParams(window.location.search).get("demo");
    if (name !== "desk" && name !== "chair") return;
    const button = name === "chair" ? chairButton : demoButton;
    const timer = window.setTimeout(() => button.current?.click(), 0);
    return () => window.clearTimeout(timer);
  }, []);
  useEffect(() => () => { active.current++; viewing.current++; }, []);
  const candidate = run?.candidates.find(c => c.number === selected);
  const cloudName = run && filename(run.id, selected, "cloud");
  const meshName = run && filename(run.id, selected, "mesh");
  const shown = displayed === cloudName || displayed === meshName;
  const meshShown = !!meshName && displayed === meshName;

  async function show(item: Run, n: number, mode: Mode) {
    const token = ++viewing.current;
    selectedRef.current = n;
    setSelected(n); onPlay(null); setError("");
    try {
      const resp = await fetch(`${base}/${item.id}/${n}/${mode}`);
      if (!resp.ok) throw new Error("Preview unavailable. Select the candidate to retry.");
      const blob = await resp.blob();
      if (token !== viewing.current) return;
      const file = new File([blob], filename(item.id,n,mode));
      await onShow(file, {name: `${item.prompt} · Candidate ${n} · ${mode === "mesh" ? "Mesh" : "Point cloud"}`,
        description: `Point-E · ${item.prompt} · candidate ${n} · ${mode === "mesh" ? "SDF triangle surface" : "4,096 generated points"}`,
        surface: mode === "mesh"});
    } catch (e) { if (token === viewing.current) setError(e instanceof Error ? e.message : "Preview failed."); }
  }

  async function perform(action: "generate" | "mesh" | "demo" | "chair") {
    if (working) return;
    const token = ++active.current;
    const n = selected;
    setWorking(true); setError(""); setRetry(null); onPlay(null);
    setProgress(action === "mesh" ? "Starting mesh reconstruction…" : (action === "demo" || action === "chair") ? "Opening saved demo…" : "Starting generation…");
    try {
      let item: Run;
      if (action === "demo" || action === "chair") {
        item = await request<Run>(action === "chair" ? "/" + chairRecording.id : "/demo");
      } else {
        const id = action === "generate"
          ? (await request<{id: string}>("", {method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({prompt:prompt.trim()})})).id
          : (await request<{id: string}>(`/${run!.id}/${n}/mesh`,{method:"POST"})).id;
        for (;;) {
          if (token !== active.current) return;
          item = await request<Run>("/"+id, undefined, 4);
          if (token !== active.current) return;
          const state = action === "generate" ? item : item.candidates[n-1].mesh;
          setProgress(state.progress || "Processing…");
          if (state.status === "failed") throw new Error(state.error || "Inference failed.");
          if (state.status === "ready") break;
          await new Promise(resolve => setTimeout(resolve,900));
        }
      }
      if (token !== active.current) return;
      setRun(item);
      if (action !== "mesh") setDemo(action === "demo" || action === "chair");
      if (action === "demo" || action === "chair") {
        const meshed = item.candidates.find(c => c.number === item.demo_candidate && c.mesh.status === "ready")
          ?? item.candidates.find(c => c.mesh.status === "ready");
        await show(item,meshed?.number ?? 1,meshed ? "mesh" : "cloud");
      } else if (action === "generate") {
        await show(item,1,"cloud");
      } else if (selectedRef.current === n) {
        await show(item,n,"mesh");
      }
    } catch (e) {
      if (token === active.current) {
        setError(e instanceof Error ? e.message : "Request failed.");
        setRetry(action);
      }
    } finally { if (token === active.current) setWorking(false); }
  }

  return <section id="asset-studio" className="asset-studio panel" aria-labelledby="asset-heading">
    <h2 id="asset-heading">Text to 3D</h2>
    <form onSubmit={e => { e.preventDefault(); void perform("generate"); }}>
      <label htmlFor="asset-prompt">Describe an object</label>
      <div className="asset-actions">
        <input id="asset-prompt" placeholder="a desk" maxLength={300} value={prompt} onChange={e=>setPrompt(e.target.value)} />
        <button className="primary" type="submit" disabled={working || !prompt.trim()}>Generate</button>
        <button ref={demoButton} type="button" disabled={working} onClick={()=>void perform("demo")}>Open saved desk demo</button>
        <button ref={chairButton} type="button" disabled={working} onClick={()=>void perform("chair")}>Open saved chair demo</button>
      </div>
    </form>
    {working && <div role="status" className="asset-progress"><progress aria-label="Point-E progress"/> {progress}</div>}
    {error && <p role="alert" className="alert error">{error} {retry && <button disabled={working} onClick={()=>void perform(retry)}>Retry</button>}</p>}
    {run && <>
      <h3>{demo ? (run.id === chairRecording.id ? "Saved chair demo" : "Saved desk demo") : run.prompt}</h3>
      <div className="asset-candidates" aria-label="Generated candidates">
        {run.candidates.map(c => <button type="button" key={run.id+c.number} aria-pressed={selected === c.number}
          aria-label={`Select candidate ${c.number}`} onClick={()=>void show(run,c.number,"cloud")}>
          <img src={`${base}/${run.id}/${c.number}/thumbnail`} alt={`Point cloud of candidate ${c.number}`}/>
          <strong>Candidate {c.number}</strong><span>Prediction · {c.prediction}</span>
        </button>)}
      </div>
      <p className="asset-caption">ModelNet10 predictions · frozen E0 with three nearest-depth views</p>
      {candidate && <div className="asset-actions">
        <button aria-pressed={displayed === cloudName} onClick={()=>void show(run,selected,"cloud")}>Point cloud</button>
        {candidate.mesh.status === "ready"
          ? <button aria-pressed={meshShown} onClick={()=>void show(run,selected,"mesh")}>Mesh</button>
          : <button disabled={working} onClick={()=>void perform("mesh")}>Create mesh</button>}
        <button disabled={!shown} aria-pressed={shown && playing} onClick={()=>onPlay(playing ? null : displayed!)}>{shown && playing ? "Pause turntable" : "Play turntable"}</button>
        {meshShown && <a className="asset-download" href={`${base}/${run.id}/${selected}/mesh`} download={meshName!}>Download mesh</a>}
      </div>}
      {meshShown && candidate && <p className="asset-caption">Candidate {selected} · {candidate.mesh.vertices?.toLocaleString()} vertices · {candidate.mesh.faces?.toLocaleString()} triangles</p>}
    </>}
  </section>;
}

