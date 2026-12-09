import React, { useEffect, useRef, useState } from 'react';
import { createRoot } from 'react-dom/client';
import { Activity, ArrowLeft, ArrowRight, Camera, CarFront, CheckCircle2, ChevronDown, CircleUserRound, Clock3, CloudUpload, FileImage, Film, Gauge, Image as ImageIcon, LayoutDashboard, LoaderCircle, Mail, Radio, ShieldCheck, Sparkles, Video, X, Zap, Tags } from 'lucide-react';
import './styles.css';

const API = (import.meta.env.VITE_API_BASE_URL || 'https://autovision-ai-k8ms.onrender.com').trim().replace(/\/$/, '');
const WS = (import.meta.env.VITE_WS_URL || `${API.replace(/^http/, 'ws')}/api/v1/live`).trim();
// Put picture.png inside the public/ folder. Vite serves it from /picture.png.
const PROFILE_IMAGE_URL = import.meta.env.VITE_PROFILE_IMAGE_URL || '/picture.png';
const VEHICLE_CLASSES = [
  'Daiatsu_Core', 'Daiatsu_Mira', 'Honda_City_aspire', 'Honda_civic_2007',
  'Honda_civic_2018', 'Suzuki_alto_2007', 'Suzuki_alto_2019',
  'Suzuki_cultus_2018', 'Suzuki_cultus_2019', 'Suzuki_highroof',
  'Suzuki_Mehran', 'Suzuki_swift', 'Suzuki_wagonR_2015', 'Toyota_Aqua',
  'Toyota_corolla_2007', 'Toyota_corolla_2011', 'Toyota_corolla_2016',
  'Toyota_Hiace_2012', 'Toyota_Passo'
];
const fmt = (v) => `${(Number(v || 0) * 100).toFixed(1)}%`;
const mediaUrl = (path) => {
  if (!path || typeof path !== 'string') return '';
  if (/^(https?:|data:|blob:)/i.test(path)) return path;
  return `${API}${path.startsWith('/') ? path : `/${path}`}`;
};

function App() {
  const [page, setPage] = useState('dashboard');
  const [mode, setMode] = useState('image');
  const [file, setFile] = useState(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const [result, setResult] = useState(null);
  const [showAll, setShowAll] = useState(false);
  const [apiStatus, setApiStatus] = useState('checking');
  const [live, setLive] = useState(false);
  const [liveDetections, setLiveDetections] = useState([]);
  const [liveFrame, setLiveFrame] = useState('');
  const [liveError, setLiveError] = useState('');
  const [cameraReady, setCameraReady] = useState(false);
  const inputRef = useRef(null);
  const videoRef = useRef(null);
  const streamRef = useRef(null);
  const socketRef = useRef(null);
  const timerRef = useRef(null);
  const busyFrameRef = useRef(false);

  useEffect(() => {
    let active = true;
    const checkApi = async () => {
      try {
        const response = await fetch(`${API}/health`, { method: 'GET', cache: 'no-store' });
        if (!response.ok) throw new Error(`Health check failed (${response.status})`);
        if (active) setApiStatus('online');
      } catch { if (active) setApiStatus('offline'); }
    };
    checkApi();
    const interval = window.setInterval(checkApi, 30000);
    return () => { active = false; window.clearInterval(interval); };
  }, []);
  useEffect(() => () => stopLive(), []);

  function stopLive() {
    setLive(false); setCameraReady(false); busyFrameRef.current = false;
    if (timerRef.current) clearInterval(timerRef.current);
    timerRef.current = null;
    if (socketRef.current) { try { socketRef.current.close(); } catch {} }
    socketRef.current = null;
    if (streamRef.current) streamRef.current.getTracks().forEach(t => t.stop());
    streamRef.current = null;
    if (videoRef.current) videoRef.current.srcObject = null;
  }

  function chooseMode(next) { if (live || streamRef.current) stopLive(); setMode(next); setFile(null); setResult(null); setError(''); setShowAll(false); setLiveError(''); }
  function onFile(e) {
    const f = e.target.files?.[0];
    if (!f) return;
    const isImage = f.type.startsWith('image/');
    const isVideo = f.type.startsWith('video/') || /\.(mp4|mov|avi|mkv|webm)$/i.test(f.name);
    if ((mode === 'image' && !isImage) || (mode === 'video' && !isVideo)) {
      setError(mode === 'image' ? 'Please select a supported image file.' : 'Please select a supported video file.');
      e.target.value = '';
      return;
    }
    setFile(f); setResult(null); setError(''); setShowAll(false);
  }

  async function processFile() {
    if (!file) return;
    setBusy(true); setError(''); setResult(null); setShowAll(false);
    try {
      const body = new FormData(); body.append('file', file);
      const endpoint = mode === 'image' ? '/api/v1/detect/image' : '/api/v1/detect/video';
      const response = await fetch(`${API}${endpoint}`, { method: 'POST', body });
      const data = await response.json().catch(() => ({}));
      if (!response.ok) {
        const detail = typeof data.detail === 'string' ? data.detail : Array.isArray(data.detail) ? data.detail.map(x => x.msg || JSON.stringify(x)).join('; ') : '';
        throw new Error(detail || data.message || `API request failed (${response.status})`);
      }
      setResult({ ...data, type: mode });
    } catch (e) {
      setError(e.name === 'TypeError' ? 'Could not reach the Render API. Check the API URL, Render service status, and CORS configuration.' : (e.message || 'Unable to process this file.'));
    }
    finally { setBusy(false); }
  }

  async function startLive() {
    setLiveError(''); setLiveDetections([]); setLiveFrame('');
    if (!window.isSecureContext || !navigator.mediaDevices?.getUserMedia) {
      setLiveError(`This page is not in a secure browser context (${window.location.origin}). On this computer, open http://localhost:5173 exactly, or open the deployed frontend using its HTTPS URL. Do not use an http:// LAN/IP address. The API being HTTPS does not make an HTTP frontend secure.`);
      return;
    }
    try {
      let stream;
      try {
        stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: { ideal: 'environment' } }, audio: false });
      } catch (firstError) {
        if (firstError.name === 'NotFoundError' || firstError.name === 'OverconstrainedError') {
          stream = await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
        } else throw firstError;
      }
      streamRef.current = stream;
      const video = videoRef.current;
      if (!video) throw new Error('Camera preview is not ready. Select Live Camera again.');
      video.srcObject = stream;
      await video.play();
      setCameraReady(true);
      const ws = new WebSocket(WS); socketRef.current = ws; ws.binaryType = 'arraybuffer';
      ws.onopen = () => { setLive(true); setCameraReady(true); timerRef.current = setInterval(sendFrame, 700); };
      ws.onmessage = (event) => {
        busyFrameRef.current = false;
        try { const data = JSON.parse(event.data); if (data.error) setLiveError(data.error); else { setLiveDetections(data.detections || []); if (data.annotated_jpeg_base64) setLiveFrame(`data:image/jpeg;base64,${data.annotated_jpeg_base64}`); } } catch {}
      };
      ws.onerror = () => { stopLive(); setLiveError('Could not connect to the live API. Check that FastAPI is running and the WebSocket URL is correct.'); };
      ws.onclose = () => {
        setLive(false);
        if (timerRef.current) clearInterval(timerRef.current);
        timerRef.current = null; busyFrameRef.current = false;
        if (streamRef.current && streamRef.current.active) setLiveError('The live connection closed. The Render service may be restarting or sleeping; start live detection again.');
      };
    } catch (e) {
      stopLive();
      const messages = {
        NotAllowedError: 'Camera permission was denied. Allow camera access in your browser site settings and try again.',
        NotFoundError: 'No camera was found. Connect a camera and try again.',
        NotReadableError: 'The camera is already being used by another application. Close that application and retry.',
        SecurityError: 'The browser blocked camera access. Use localhost or HTTPS.'
      };
      setLiveError(messages[e.name] || e.message || 'Camera permission was denied or the camera is unavailable.');
    }
  }

  function sendFrame() {
    const ws = socketRef.current, video = videoRef.current;
    if (!ws || ws.readyState !== WebSocket.OPEN || !video || video.readyState < 2 || busyFrameRef.current || !video.videoWidth) return;
    const canvas = document.createElement('canvas'); canvas.width = video.videoWidth; canvas.height = video.videoHeight;
    const ctx = canvas.getContext('2d'); ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
    busyFrameRef.current = true;
    canvas.toBlob(blob => { if (blob && socketRef.current?.readyState === WebSocket.OPEN) socketRef.current.send(blob); else busyFrameRef.current = false; }, 'image/jpeg', 0.78);
  }

  const detections = result?.detections || [];
  const shown = showAll ? detections : detections.slice(0, 4);
  const previewUrl = result?.type === 'image' ? mediaUrl(result.annotated_image_url) : mediaUrl(result?.annotated_video_url);
  const pageTitle = page === 'dashboard' ? 'Detection dashboard' : page === 'profile' ? 'Profile' : 'Vehicle categories';

  return <div className="app-shell">
    <aside className="sidebar">
      <div className="brand"><div className="brand-mark"><CarFront size={23}/></div><div><strong>AutoVision AI</strong><span>VEHICLE INTELLIGENCE</span></div></div>
      <div className="side-label">WORKSPACE</div>
      <button className={`nav-item ${page === 'dashboard' ? 'active' : ''}`} onClick={() => setPage('dashboard')}><LayoutDashboard size={18}/> Dashboard</button>
      <button className={`nav-item ${page === 'categories' ? 'active' : ''}`} onClick={() => setPage('categories')}><Tags size={18}/> Categories</button>
      <button className={`nav-item ${page === 'profile' ? 'active' : ''}`} onClick={() => setPage('profile')}><CircleUserRound size={18}/> Profile</button>
      <div className="sidebar-bottom"><div className="api-card"><div className="api-top"><span className={`status-dot ${apiStatus}`}></span><span>API STATUS</span><strong>{apiStatus === 'checking' ? 'Checking' : apiStatus === 'online' ? 'Connected' : 'Offline'}</strong></div><p>{apiStatus === 'online' ? 'Render FastAPI service is reachable.' : 'The deployed API is not responding. Check Render and retry.'}</p></div><div className="user-mini"><div className="avatar"><ProfileAvatar/></div><div><b>Haseeb</b><span>Computer Vision Engineer</span></div><button title="Open profile" onClick={() => setPage('profile')}><ArrowRight size={16}/></button></div></div>
    </aside>

    <main className="main-content">
      <header className="topbar"><div className="breadcrumb">AutoVision AI <span>/</span> <b>{pageTitle}</b></div><div className="top-actions"><div className="secure-pill"><ShieldCheck size={15}/> Render API</div><button className="top-avatar" onClick={() => setPage('profile')} aria-label="Open profile"><ProfileAvatar/></button></div></header>
      {page === 'profile' ? <Profile onBack={() => setPage('dashboard')}/> : page === 'categories' ? <Categories onBack={() => setPage('dashboard')}/> : <>
        <section className="welcome-row"><div><div className="eyebrow"><Sparkles size={14}/> DEEP LEARNING · COMPUTER VISION</div><h1>Intelligent vehicle<br/><span>recognition.</span></h1><p className="welcome-copy">AutoVision AI identifies vehicle makes and models across daytime and nighttime conditions using a trained ResNet50 model.</p></div><div className="hero-stat"><div className="stat-icon"><Gauge size={20}/></div><div><span>CLASSIFICATION THRESHOLD</span><strong>70%</strong><small>Minimum accepted confidence</small></div></div></section>
        <section className="project-intro"><p>AutoVision AI is an intelligent vehicle recognition system that leverages Deep Learning and Computer Vision to identify vehicle makes and models under both daytime and nighttime conditions. Using a trained ResNet50 model, it analyzes vehicle images and automatically classifies them into 19 vehicle categories, enabling reliable visual identification across varying lighting conditions. The system demonstrates the application of AI in intelligent transportation, automated surveillance, and smart traffic monitoring.</p><button className="text-btn" onClick={() => setPage('categories')}>Explore all 19 vehicle categories <ArrowRight size={15}/></button></section>
        <section className="mode-section"><div className="section-heading"><div><h2>Choose detection mode</h2><p>Select an input source to start analyzing vehicles.</p></div><div className="threshold-tag"><span></span> 70% confidence filter active</div></div>
          <div className="mode-grid">
            <ModeCard active={mode === 'image'} onClick={() => chooseMode('image')} icon={<ImageIcon/>} title="Image analysis" desc="Upload a photo to identify vehicles." tag="JPG · PNG · WEBP"/>
            <ModeCard active={mode === 'video'} onClick={() => chooseMode('video')} icon={<Film/>} title="Video analysis" desc="Analyze a clip up to 60 seconds." tag="MP4 · MOV · AVI · MKV"/>
            <ModeCard active={mode === 'live'} onClick={() => chooseMode('live')} icon={<Radio/>} title="Live camera" desc="Run detection from your camera." tag="REAL-TIME STREAM"/>
          </div>
        </section>
        <section className="work-grid">
          <div className="panel input-panel"><div className="panel-title"><div><span className="step-label">01 / INPUT</span><h2>{mode === 'image' ? 'Upload an image' : mode === 'video' ? 'Upload a video' : 'Live camera feed'}</h2></div><div className="panel-icon">{mode === 'image' ? <FileImage/> : mode === 'video' ? <Video/> : <Camera/>}</div></div>
            {mode !== 'live' ? <><input ref={inputRef} type="file" accept={mode === 'image' ? 'image/*' : 'video/mp4,video/quicktime,video/x-msvideo,video/x-matroska,video/webm'} hidden onChange={onFile}/>
              <button className={`dropzone ${file ? 'has-file' : ''}`} onClick={() => inputRef.current?.click()}><div className="upload-icon">{file ? <CheckCircle2/> : <CloudUpload/>}</div><b>{file ? file.name : 'Drop your file here'}</b><span>{file ? `${(file.size / (1024 * 1024)).toFixed(2)} MB · Ready to analyze` : 'or click to browse from your device'}</span><small>{mode === 'image' ? 'Supported: JPG, PNG, WEBP' : 'Supported: MP4, MOV, AVI, MKV, WEBM · Max 60 sec'}</small></button>
              <button className="primary-btn" disabled={!file || busy || apiStatus !== 'online'} onClick={processFile}>{busy ? <><LoaderCircle className="spin" size={17}/> Analyzing...</> : <><Zap size={17}/> Analyze {mode === 'image' ? 'image' : 'video'} <ArrowRight size={17}/></>}</button>
            </> : <div className="live-wrap"><div className="live-screen"><video ref={videoRef} muted playsInline autoPlay className="camera-video"/>{liveFrame && <img className="live-annotated" src={liveFrame} alt="Annotated live camera stream"/>}{!cameraReady && !liveFrame && <div className="camera-placeholder"><div><Camera size={30}/><span>Camera preview will appear here</span></div></div>}</div><div className="live-actions">{!live ? <button className="primary-btn" disabled={apiStatus !== 'online'} onClick={startLive}><Radio size={17}/> Start live detection</button> : <button className="stop-btn" onClick={stopLive}><span/> Stop live detection</button>}<span className="live-caption">Use localhost or HTTPS and allow camera access</span></div>{liveError && <div className="error-msg"><X size={15}/>{liveError}</div>}</div>}
            {error && <div className="error-msg"><X size={16}/>{error}</div>}
            <div className="input-note"><ShieldCheck size={15}/><span>Only predictions at or above <b>70% classifier confidence</b> are shown. Uploaded files are processed by your API.</span></div>
          </div>
          <div className="panel output-panel"><div className="panel-title"><div><span className="step-label">02 / RESULTS</span><h2>Detection results</h2></div><div className="panel-icon"><Activity/></div></div>
            {mode === 'live' ? <><div className="result-summary"><div><span>DETECTIONS IN CURRENT FRAME</span><strong>{liveDetections.length}</strong></div><div><span>STATUS</span><strong className="small-status">{live ? 'Live' : 'Idle'}</strong></div></div><DetectionList detections={liveDetections} empty="Start the live camera to see vehicle predictions."/></> : result ? <><div className="result-summary"><div><span>VEHICLE DETECTION EVENTS</span><strong>{result.detection_count ?? result.detection_events ?? detections.length}</strong></div><div><span>INPUT TYPE</span><strong className="small-status">{result.type === 'image' ? 'Image' : 'Video'}</strong></div></div><div className="result-preview">{result.type === 'image' ? <img src={previewUrl} alt="Annotated detection result"/> : <video src={previewUrl} controls/>}</div><div className="result-list-heading">{result.type === 'video' ? 'Identified vehicle crops' : 'Identified vehicles'}<span>{detections.length} results</span></div><DetectionList detections={shown} empty="No vehicles met the 70% confidence threshold."/><div className="result-footer">{detections.length > 4 && <button className="text-btn" onClick={() => setShowAll(v => !v)}>{showAll ? 'Show fewer' : `View all ${detections.length} detections`} <ChevronDown size={15}/></button>}<a className="report-link" href={mediaUrl(result.report_url)} target="_blank" rel="noreferrer">Open JSON report <ArrowRight size={14}/></a></div></> : <div className="empty-state"><div className="empty-illustration"><CarFront size={36}/><span><Sparkles size={14}/></span></div><b>Your results will appear here</b><p>Upload an image or video and run detection to view identified vehicles, confidence scores, thumbnails, and timestamps.</p><div className="empty-hint"><span>01</span> Select a mode <i/> <span>02</span> Add your media <i/> <span>03</span> Analyze</div></div>}
          </div>
        </section>
        <footer className="page-footer"><span>AutoVision AI <b>·</b> Intelligent Vehicle Recognition</span><span><ShieldCheck size={13}/> 19 vehicle classes <b>·</b> 70% confidence threshold</span></footer>
      </>}
    </main>
  </div>;
}

function ModeCard({ active, onClick, icon, title, desc, tag }) { return <button className={`mode-card ${active ? 'selected' : ''}`} onClick={onClick}><div className="mode-card-top"><div className="mode-icon">{icon}</div><span className="radio-indicator">{active && <i/>}</span></div><b>{title}</b><p>{desc}</p><small>{tag}</small></button>; }
function DetectionList({ detections, empty }) {
  if (!detections?.length) return <div className="detection-empty">{empty}</div>;
  return <div className="detection-list">{detections.map((d, i) => <div className="detection-row" key={`${d.crop_url || d.detection_time || 'live'}-${i}`}>
    <div className="car-thumb">{d.crop_url ? <img src={mediaUrl(d.crop_url)} alt={`${d.make_model || 'Vehicle'} crop`} loading="lazy"/> : <CarFront size={19}/>}</div>
    <div className="detection-name"><b>{(d.make_model || 'Vehicle').replaceAll('_', ' ')}</b><span><Clock3 size={12}/> {d.video_timestamp_seconds != null ? `Video ${Number(d.video_timestamp_seconds).toFixed(1)}s` : d.detection_time ? new Date(d.detection_time).toLocaleTimeString() : 'Current frame'}</span></div>
    <div className="confidence"><b>{fmt(d.classification_confidence)}</b><span>CONFIDENCE</span></div>
  </div>)}</div>;
}
function ProfileAvatar() {
  const [imageFailed, setImageFailed] = useState(false);
  if (imageFailed || !PROFILE_IMAGE_URL) return <span className="avatar-fallback">H</span>;
  return <img className="avatar-photo" src={PROFILE_IMAGE_URL} alt="Haseeb profile" onError={() => setImageFailed(true)}/>;
}
function Profile({ onBack }) {
  return <section className="profile-page"><button className="back-btn" onClick={onBack}><ArrowLeft size={16}/> Back to dashboard</button>
    <div className="profile-card profile-card-centered"><div className="profile-cover"><div className="cover-orbit orbit-one"/><div className="cover-orbit orbit-two"/><div className="profile-avatar"><ProfileAvatar/></div></div>
      <div className="profile-info"><span className="eyebrow"></span><h1>Haseeb</h1>
        <p className="profile-role">Computer Vision Engineer | Deep Learning | Machine Learning | AI Solutions</p>
        <h2 className="profile-headline">Transforming Real-World Challenges into Intelligent AI Solutions.</h2>
        <p className="profile-bio">I build practical AI solutions using Deep Learning and Computer Vision — from image classification and object detection to intelligent image and video analysis. My focus is turning complex real-world challenges into reliable, scalable systems that create business value.</p>
        <div className="profile-tags"><span>Computer Vision</span><span>Deep Learning</span><span>Machine Learning</span><span>AI Solutions</span></div>
        <a className="profile-email" href="mailto:haseebchaudhary.dev@gmail.com"><Mail size={16}/> haseebchaudhary.dev@gmail.com</a>
        <p className="profile-cta">Let's Build Something Intelligent Together.</p>
        <button className="primary-btn profile-back" onClick={onBack}>Return to dashboard <ArrowRight size={17}/></button>
      </div>
    </div>
  </section>;
}
function Categories({ onBack }) {
  const groups = ['Daiatsu', 'Honda', 'Suzuki', 'Toyota'].map(make => ({ make, items: VEHICLE_CLASSES.filter(name => name.startsWith(`${make}_`)) }));
  return <section className="categories-page"><button className="back-btn" onClick={onBack}><ArrowLeft size={16}/> Back to dashboard</button>
    <div className="categories-heading"><span className="eyebrow"><Tags size={14}/> MODEL CLASSIFICATION</span><h1>Vehicle categories</h1><p>All 19 make-and-model classes supported by the AutoVision AI classifier, shown with their exact project class names.</p><div className="category-count"><strong>19</strong><span>VEHICLE CLASSES</span></div></div>
    <div className="category-groups">{groups.map(group => <section className="category-group" key={group.make}><div className="category-group-title"><h2>{group.make}</h2><span>{group.items.length} {group.items.length === 1 ? 'model' : 'models'}</span></div><div className="category-grid">{group.items.map((name, i) => <article className="category-card" key={name}><div className="category-card-icon"><CarFront size={19}/></div><div><span>CLASS {String(VEHICLE_CLASSES.indexOf(name) + 1).padStart(2, '0')}</span><b>{name}</b></div></article>)}</div></section>)}</div>
  </section>;
}

createRoot(document.getElementById('root')).render(<App/>);
