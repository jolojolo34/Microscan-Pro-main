
import React, { useState } from 'react';
import { DepthResult, CapturedImage, DepthMethod, GridDimensions, ScanSettings } from '../types';
import { Activity, RefreshCw, Map, CheckCircle, Clock, FolderDown, Download, Thermometer, FileText, Play, ArrowLeft, Combine, Trash2, FileOutput, RotateCcw, Loader2 } from 'lucide-react';
import JSZip from 'jszip';
import StitchingView from './StitchingView';
import { getInterpolatedData } from '../services/gcodeService';
import { stitchDepthToXYZ } from '../services/depthStitcher';

interface Props {
  results: Record<string, DepthResult>;
  capturedImages: Record<string, CapturedImage[]>;
  onTriggerDepth: (
    label: string,
    images: CapturedImage[],
    method: DepthMethod,
    lastPeakFraction: number,
    bimodalThreshold: number,
    bimodalSpatialRadius: number,
    bimodalMinProminence: number,
    bimodalMinSeparation: number,
    bimodalMinDynamicRange: number,
    zSmoothSigma: number,
    surfaceSupportRadiusUm: number,
    surfaceRegularizationUm: number,
    surfaceVoidSensitivity: number,
    surfaceZSmoothing: number,
  ) => Promise<void>;
  onClearDepth: (label: string) => void;
  grid: GridDimensions;
  settings: ScanSettings;
  rotateFrames: boolean;
  setRotateFrames: React.Dispatch<React.SetStateAction<boolean>>;
}

const LAST_PEAK_PRESETS = [
  { label: 'OFF', value: 0.0 },
  { label: 'Convex', value: 0.12 },
  { label: 'Crater', value: 0.40 },
] as const;

const DepthLab: React.FC<Props> = ({ results, capturedImages, onTriggerDepth, onClearDepth, grid, settings, rotateFrames, setRotateFrames }) => {
  const sortedLabels = Object.keys(capturedImages).sort();
  const [selectedMethod, setSelectedMethod] = useState<DepthMethod>('tenengrad_adaptive');
  const [lastPeakFraction, setLastPeakFraction] = useState<number>(0.0);
  const [bimodalThreshold, setBimodalThreshold] = useState<number>(0.80);
  const [bimodalSpatialRadius, setBimodalSpatialRadius] = useState<number>(1);
  const [bimodalMinProminence, setBimodalMinProminence] = useState<number>(0.15);
  const [bimodalMinSeparation, setBimodalMinSeparation] = useState<number>(3);
  const [bimodalMinDynamicRange, setBimodalMinDynamicRange] = useState<number>(1.0);
  const [zSmoothSigma, setZSmoothSigma] = useState<number>(2.5);
  const [surfaceSupportRadiusUm, setSurfaceSupportRadiusUm] = useState<number>(140);
  const [surfaceRegularizationUm, setSurfaceRegularizationUm] = useState<number>(180);
  const [surfaceVoidSensitivity, setSurfaceVoidSensitivity] = useState<number>(0.35);
  const [surfaceZSmoothing, setSurfaceZSmoothing] = useState<number>(1.0);
  const [showAdvancedGates, setShowAdvancedGates] = useState<boolean>(true);
  const [isStitchingXYZ, setIsStitchingXYZ] = useState(false);
  const finishedCount = (Object.values(results) as DepthResult[]).filter(r => r.dataUrl && !r.isProcessing).length;

  const handleAnalyzeAll = async () => {
    const labels = sortedLabels.filter(l => !results[l] || !results[l].dataUrl);
    for (const label of labels) {
      await onTriggerDepth(
        label,
        capturedImages[label],
        selectedMethod,
        lastPeakFraction,
        bimodalThreshold,
        bimodalSpatialRadius,
        bimodalMinProminence,
        bimodalMinSeparation,
        bimodalMinDynamicRange,
        zSmoothSigma,
        surfaceSupportRadiusUm,
        surfaceRegularizationUm,
        surfaceVoidSensitivity,
        surfaceZSmoothing,
      );
    }
  };

  const generateCSV = (result: DepthResult) => {
    const { depthValues, width, height } = result;
    let csv = "";
    // Header: Column indices
    const header = Array.from({ length: width }, (_, i) => i).join(",");
    csv += "," + header + "\n";

    for (let y = 0; y < height; y++) {
      const row = [];
      row.push(y); // Row index as first column
      for (let x = 0; x < width; x++) {
        const val = depthValues[y * width + x];
        row.push(val.toFixed(4));
      }
      csv += row.join(",") + "\n";
    }
    return csv;
  };

  const handleDownloadCSV = (label: string) => {
    const result = results[label];
    if (!result || result.isProcessing) return;
    const csv = generateCSV(result);
    const blob = new Blob([csv], { type: 'text/csv' });
    const link = document.createElement('a');
    link.href = URL.createObjectURL(blob);
    link.download = `Depth_Data_${label}.csv`;
    link.click();
  };

  const handleDownloadXYZ = (label: string) => {
    const result = results[label];
    if (!result || result.isProcessing) return;

    const { depthValues, width, height } = result;
    const specs = getInterpolatedData(settings.magnification);
    const pixelSizeUm = (specs.fovX * 1000) / width;

    const blobParts: string[] = ["X_um\tY_um\tZ_um\n"];
    let currentChunk: string[] = [];
    
    for (let y = 0; y < height; y++) {
      const yUm = (y * pixelSizeUm).toFixed(4);
      for (let x = 0; x < width; x++) {
        const xUm = (x * pixelSizeUm).toFixed(4);
        const zUm = depthValues[y * width + x].toFixed(4);
        currentChunk.push(`${xUm}\t${yUm}\t${zUm}\n`);
        
        if (currentChunk.length > 50000) {
          blobParts.push(currentChunk.join(""));
          currentChunk = [];
        }
      }
    }
    
    if (currentChunk.length > 0) {
      blobParts.push(currentChunk.join(""));
    }
    
    const blob = new Blob(blobParts, { type: 'text/plain' });
    const link = document.createElement('a');
    link.href = URL.createObjectURL(blob);
    link.download = `Depth_Data_${label}.xyz`;
    link.click();
  };

  const handleDownloadStitchedXYZ = async () => {
    if (isStitchingXYZ) return;
    setIsStitchingXYZ(true);
    try {
      await new Promise<void>(resolve => setTimeout(resolve, 0));
      const blob = stitchDepthToXYZ(results, grid, settings, rotateFrames);
      const url = URL.createObjectURL(blob);
      const link = document.createElement('a');
      link.href = url;
      link.download = `Depth_Stitched_${Date.now()}.xyz`;
      link.click();
      setTimeout(() => URL.revokeObjectURL(url), 100);
    } catch (err) {
      console.error("Stitched XYZ export failed:", err);
    } finally {
      setIsStitchingXYZ(false);
    }
  };

  const handleDownloadAllDepths = async () => {
    const finished = (Object.values(results) as DepthResult[]).filter(r => r.dataUrl && !r.isProcessing);
    if (finished.length === 0) return;
    
    const zip = new JSZip();
    finished.forEach(res => {
      zip.file(`Heatmap_${res.label}.jpg`, res.dataUrl.split(',')[1], { base64: true });
      zip.file(`Data_${res.label}.csv`, generateCSV(res));
      
      // Generate XYZ for the zip
      const specs = getInterpolatedData(settings.magnification);
      const pixelSizeUm = (specs.fovX * 1000) / res.width;
      const xyzRows = ["X_um\tY_um\tZ_um\n"];
      for (let y = 0; y < res.height; y++) {
        const yUm = (y * pixelSizeUm).toFixed(4);
        for (let x = 0; x < res.width; x++) {
          const xUm = (x * pixelSizeUm).toFixed(4);
          const zUm = res.depthValues[y * res.width + x].toFixed(4);
          xyzRows.push(`${xUm}\t${yUm}\t${zUm}\n`);
        }
      }
      zip.file(`Data_${res.label}.xyz`, xyzRows.join(""));
    });
    
    const content = await zip.generateAsync({ type: "blob" });
    const link = document.createElement('a');
    link.href = URL.createObjectURL(content);
    link.download = `Depth_Estimation_Project_${Date.now()}.zip`;
    link.click();
  };

  const [showStitching, setShowStitching] = useState(false);

  if (showStitching) {
    const finishedResults = (Object.values(results) as DepthResult[]).filter(r => r.dataUrl && !r.isProcessing);
    const globalMinMm = finishedResults.length > 0 ? Math.min(...finishedResults.map(r => r.minZ)) : 0;
    const globalMaxMm = finishedResults.length > 0 ? Math.max(...finishedResults.map(r => r.maxZ)) : 1;

    return (
      <div className="space-y-6">
        <button
          onClick={() => setShowStitching(false)}
          className="px-4 py-2 bg-slate-800 text-white rounded-xl text-xs font-bold flex items-center gap-2 hover:bg-slate-700 transition-all"
        >
          <ArrowLeft className="w-4 h-4" /> Back to Lab
        </button>
        <StitchingView
          images={[]}
          stackedResults={Object.fromEntries(Object.entries(results).map(([k, v]) => [k, { label: k, dataUrl: v.dataUrl, isProcessing: v.isProcessing, sliceCount: 0 }]))}
          grid={grid}
          settings={settings}
          title="Depth Topography Stitching"
          depthDecoration={{ minMm: globalMinMm, maxMm: globalMaxMm }}
        />
      </div>
    );
  }

  return (
    <div className="animate-in fade-in duration-500 space-y-8">
      <div className="flex flex-col md:flex-row justify-between items-start md:items-end gap-6">
        <div>
          <h2 className="text-2xl font-black text-white flex items-center gap-3">
            Topographic Depth Lab
            <span className="px-2 py-0.5 bg-cyan-500/10 border border-cyan-500/30 text-cyan-400 text-[10px] rounded-full font-black uppercase tracking-widest">Post-Process</span>
          </h2>
          <p className="text-xs text-slate-500 uppercase tracking-widest mt-1">Gaussian focus peak estimation for 3D surface reconstruction</p>
        </div>
        
        <div className="flex flex-wrap items-center gap-4">
          <div className="flex flex-col gap-1">
            <label className="text-[10px] font-black text-slate-500 uppercase tracking-widest ml-1">Focus Metric</label>
            <select
              value={selectedMethod}
              onChange={(e) => setSelectedMethod(e.target.value as DepthMethod)}
              className="bg-slate-900 border border-slate-800 text-white text-xs font-bold rounded-xl px-4 py-2.5 focus:ring-2 focus:ring-cyan-500/50 outline-none transition-all"
            >
              <option value="tenengrad_adaptive">Tenengrad — Adaptive</option>
              <option value="surface_inference">Surface Inference Experimental</option>
              <option value="laplacian">Modified Laplacian</option>
              <option value="tenengrad">Tenengrad (Sobel)</option>
              <option value="wav1">WAV1 (Wavelet Sum)</option>
              <option value="tenengrad_last_peak">Tenengrad — Last Peak</option>
            </select>
          </div>

          {selectedMethod === 'tenengrad_last_peak' && (
            <div className="flex flex-col gap-1.5">
              <div className="flex items-center justify-between ml-1">
                <label className="text-[10px] font-black text-slate-500 uppercase tracking-widest">
                  Late-Peak Sensitivity
                </label>
                <span className={`text-[10px] font-black uppercase tracking-widest ${lastPeakFraction === 0 ? 'text-rose-400' : 'text-cyan-400'}`}>
                  {lastPeakFraction === 0 ? 'OFF' : lastPeakFraction.toFixed(2)}
                </span>
              </div>
              <input
                type="range"
                min={0} max={0.5} step={0.01}
                value={lastPeakFraction}
                onChange={(e) => setLastPeakFraction(parseFloat(e.target.value))}
                className="w-full accent-cyan-500"
              />
              <div className="flex gap-1.5">
                {LAST_PEAK_PRESETS.map(p => (
                  <button
                    key={p.label}
                    onClick={() => setLastPeakFraction(p.value)}
                    className={`flex-1 py-1 rounded-lg text-[9px] font-black uppercase tracking-widest border transition-all ${
                      lastPeakFraction === p.value
                        ? 'bg-cyan-500 text-slate-900 border-cyan-400'
                        : 'bg-slate-800 text-slate-400 border-slate-700 hover:text-white'
                    }`}
                  >
                    {p.label}
                  </button>
                ))}
              </div>
            </div>
          )}

          {selectedMethod === 'tenengrad_adaptive' && (
            <div className="flex flex-col gap-1.5">
              <div className="flex items-center justify-between ml-1">
                <label className="text-[10px] font-black text-slate-500 uppercase tracking-widest">
                  Bimodal Threshold
                </label>
                <span className="text-[10px] font-black text-violet-400 uppercase tracking-widest">
                  {bimodalThreshold.toFixed(2)}
                </span>
              </div>
              <input
                type="range"
                min={0.05} max={0.95} step={0.01}
                value={bimodalThreshold}
                onChange={(e) => setBimodalThreshold(parseFloat(e.target.value))}
                className="w-full accent-violet-500"
              />
              <div className="flex gap-1.5">
                {([{ label: 'Sensitive', value: 0.15 }, { label: 'Balanced', value: 0.30 }, { label: 'Strict', value: 0.50 }] as const).map(p => (
                  <button
                    key={p.label}
                    onClick={() => setBimodalThreshold(p.value)}
                    className={`flex-1 py-1 rounded-lg text-[9px] font-black uppercase tracking-widest border transition-all ${
                      bimodalThreshold === p.value
                        ? 'bg-violet-500 text-white border-violet-400'
                        : 'bg-slate-800 text-slate-400 border-slate-700 hover:text-white'
                    }`}
                  >
                    {p.label}
                  </button>
                ))}
              </div>
              <p className="text-[9px] text-slate-600 ml-1">Lower = more pixels corrected for specular glints</p>

              <div className="flex items-center justify-between ml-1 mt-2">
                <label className="text-[10px] font-black text-slate-500 uppercase tracking-widest">
                  Z Curve Smoothing
                </label>
                <span className="text-[10px] font-black text-violet-400 uppercase tracking-widest">
                  σ {zSmoothSigma.toFixed(1)}
                </span>
              </div>
              <input
                type="range"
                min={0.5} max={5.0} step={0.5}
                value={zSmoothSigma}
                onChange={(e) => setZSmoothSigma(parseFloat(e.target.value))}
                className="w-full accent-violet-500"
              />
              <p className="text-[9px] text-slate-600 ml-1">Gaussian σ on focus curves before peak detection — higher kills noise bumps, blurs Z accuracy</p>

              <div className="flex items-center justify-between ml-1 mt-2">
                <label className="text-[10px] font-black text-slate-500 uppercase tracking-widest">
                  Spatial Cleanup
                </label>
                <span className="text-[10px] font-black text-violet-400 uppercase tracking-widest">
                  {bimodalSpatialRadius === 0 ? 'OFF' : `${2 * bimodalSpatialRadius + 1}×${2 * bimodalSpatialRadius + 1}`}
                </span>
              </div>
              <div className="flex gap-1.5">
                {([{ label: 'Off', value: 0 }, { label: '3×3', value: 1 }, { label: '5×5', value: 2 }, { label: '7×7', value: 3 }, { label: '9×9', value: 4 }] as const).map(p => (
                  <button
                    key={p.label}
                    onClick={() => setBimodalSpatialRadius(p.value)}
                    className={`flex-1 py-1 rounded-lg text-[9px] font-black uppercase tracking-widest border transition-all ${
                      bimodalSpatialRadius === p.value
                        ? 'bg-violet-500 text-white border-violet-400'
                        : 'bg-slate-800 text-slate-400 border-slate-700 hover:text-white'
                    }`}
                  >
                    {p.label}
                  </button>
                ))}
              </div>
              <p className="text-[9px] text-slate-600 ml-1">Morphological open on bimodal mask — removes isolated false triggers</p>

              <button
                type="button"
                onClick={() => setShowAdvancedGates(v => !v)}
                className="text-[10px] font-black text-slate-400 uppercase tracking-widest mt-3 hover:text-violet-400 transition-all text-left"
              >
                {showAdvancedGates ? '▼' : '▶'} Advanced Bimodality Gates
              </button>

              {showAdvancedGates && (
                <div className="flex flex-col gap-3 ml-2 mt-1 pl-3 border-l border-slate-800">
                  <div className="flex gap-1.5">
                    <button
                      onClick={() => {
                        setBimodalMinProminence(0.15);
                        setBimodalMinSeparation(3);
                        setBimodalMinDynamicRange(1.5);
                      }}
                      className="flex-1 py-1 rounded-lg text-[9px] font-black uppercase tracking-widest border bg-violet-500 text-white border-violet-400 hover:bg-violet-400 transition-all"
                    >
                      Strict Preset
                    </button>
                    <button
                      onClick={() => {
                        setBimodalMinProminence(0.0);
                        setBimodalMinSeparation(0);
                        setBimodalMinDynamicRange(1.0);
                      }}
                      className="flex-1 py-1 rounded-lg text-[9px] font-black uppercase tracking-widest border bg-slate-800 text-slate-400 border-slate-700 hover:text-white transition-all"
                    >
                      All Off
                    </button>
                  </div>

                  <div>
                    <div className="flex items-center justify-between ml-1">
                      <label className="text-[10px] font-black text-slate-500 uppercase tracking-widest">
                        Min Prominence
                      </label>
                      <span className="text-[10px] font-black text-violet-400 uppercase tracking-widest">
                        {bimodalMinProminence === 0 ? 'OFF' : bimodalMinProminence.toFixed(2)}
                      </span>
                    </div>
                    <input
                      type="range"
                      min={0.0} max={0.5} step={0.01}
                      value={bimodalMinProminence}
                      onChange={(e) => setBimodalMinProminence(parseFloat(e.target.value))}
                      className="w-full accent-violet-500"
                    />
                    <p className="text-[9px] text-slate-600 ml-1">Valley depth required between peaks — kills shallow noise bumps</p>
                  </div>

                  <div>
                    <div className="flex items-center justify-between ml-1">
                      <label className="text-[10px] font-black text-slate-500 uppercase tracking-widest">
                        Min Z-Separation
                      </label>
                      <span className="text-[10px] font-black text-violet-400 uppercase tracking-widest">
                        {bimodalMinSeparation === 0 ? 'OFF' : `${bimodalMinSeparation} frames`}
                      </span>
                    </div>
                    <input
                      type="range"
                      min={0} max={10} step={1}
                      value={bimodalMinSeparation}
                      onChange={(e) => setBimodalMinSeparation(parseInt(e.target.value, 10))}
                      className="w-full accent-violet-500"
                    />
                    <p className="text-[9px] text-slate-600 ml-1">Minimum frames between peaks — kills adjacent-frame noise</p>
                  </div>

                  <div>
                    <div className="flex items-center justify-between ml-1">
                      <label className="text-[10px] font-black text-slate-500 uppercase tracking-widest">
                        Min Dynamic Range
                      </label>
                      <span className="text-[10px] font-black text-violet-400 uppercase tracking-widest">
                        {bimodalMinDynamicRange <= 1.0 ? 'OFF' : `${bimodalMinDynamicRange.toFixed(1)}×`}
                      </span>
                    </div>
                    <input
                      type="range"
                      min={1.0} max={3.0} step={0.1}
                      value={bimodalMinDynamicRange}
                      onChange={(e) => setBimodalMinDynamicRange(parseFloat(e.target.value))}
                      className="w-full accent-violet-500"
                    />
                    <p className="text-[9px] text-slate-600 ml-1">Peak/mean ratio required — gates adaptive OFF on rough terrain</p>
                  </div>
                </div>
              )}
            </div>
          )}

          {selectedMethod === 'surface_inference' && (
            <div className="flex flex-col gap-3 min-w-[280px] max-w-[360px]">
              <div className="flex items-center justify-between ml-1">
                <label className="text-[10px] font-black text-slate-500 uppercase tracking-widest">
                  Evidence Radius
                </label>
                <span className="text-[10px] font-black text-emerald-400 uppercase tracking-widest">
                  {surfaceSupportRadiusUm.toFixed(0)} um
                </span>
              </div>
              <input
                type="range"
                min={40} max={220} step={10}
                value={surfaceSupportRadiusUm}
                onChange={(e) => setSurfaceSupportRadiusUm(parseFloat(e.target.value))}
                className="w-full accent-emerald-500"
              />

              <div className="flex items-center justify-between ml-1">
                <label className="text-[10px] font-black text-slate-500 uppercase tracking-widest">
                  Surface Regularization
                </label>
                <span className="text-[10px] font-black text-emerald-400 uppercase tracking-widest">
                  {surfaceRegularizationUm.toFixed(0)} um
                </span>
              </div>
              <input
                type="range"
                min={40} max={300} step={10}
                value={surfaceRegularizationUm}
                onChange={(e) => setSurfaceRegularizationUm(parseFloat(e.target.value))}
                className="w-full accent-emerald-500"
              />

              <div className="flex items-center justify-between ml-1">
                <label className="text-[10px] font-black text-slate-500 uppercase tracking-widest">
                  Void Sensitivity
                </label>
                <span className="text-[10px] font-black text-emerald-400 uppercase tracking-widest">
                  {surfaceVoidSensitivity.toFixed(2)}
                </span>
              </div>
              <input
                type="range"
                min={0.10} max={0.80} step={0.05}
                value={surfaceVoidSensitivity}
                onChange={(e) => setSurfaceVoidSensitivity(parseFloat(e.target.value))}
                className="w-full accent-emerald-500"
              />

              <div className="flex items-center justify-between ml-1">
                <label className="text-[10px] font-black text-slate-500 uppercase tracking-widest">
                  Z Evidence Smoothing
                </label>
                <span className="text-[10px] font-black text-emerald-400 uppercase tracking-widest">
                  sigma {surfaceZSmoothing.toFixed(1)}
                </span>
              </div>
              <input
                type="range"
                min={0} max={3.0} step={0.25}
                value={surfaceZSmoothing}
                onChange={(e) => setSurfaceZSmoothing(parseFloat(e.target.value))}
                className="w-full accent-emerald-500"
              />

              <div className="flex gap-1.5">
                <button
                  onClick={() => {
                    setSurfaceSupportRadiusUm(140);
                    setSurfaceRegularizationUm(180);
                    setSurfaceVoidSensitivity(0.35);
                    setSurfaceZSmoothing(1.0);
                  }}
                  className="flex-1 py-1 rounded-lg text-[9px] font-black uppercase tracking-widest border bg-emerald-500 text-slate-950 border-emerald-400 hover:bg-emerald-400 transition-all"
                >
                  Balanced
                </button>
                <button
                  onClick={() => {
                    setSurfaceSupportRadiusUm(180);
                    setSurfaceRegularizationUm(240);
                    setSurfaceVoidSensitivity(0.45);
                    setSurfaceZSmoothing(1.5);
                  }}
                  className="flex-1 py-1 rounded-lg text-[9px] font-black uppercase tracking-widest border bg-slate-800 text-slate-400 border-slate-700 hover:text-white transition-all"
                >
                  Strict
                </button>
              </div>
            </div>
          )}

          <div className="flex gap-2 mt-auto">
            <button 
              onClick={handleAnalyzeAll}
              className="px-6 py-3 bg-slate-800 text-white rounded-2xl font-black text-xs border border-slate-700 hover:bg-slate-700 transition-all flex items-center gap-2"
            >
              <Play className="w-4 h-4" /> Analyze All
            </button>
            <button 
              onClick={() => setShowStitching(true)}
              className="px-6 py-3 bg-indigo-600 text-white rounded-2xl font-black text-xs shadow-xl flex items-center gap-2 hover:bg-indigo-500 transition-all"
            >
              <Combine className="w-4 h-4" /> Stitch Depth Map
            </button>
            <button
              onClick={handleDownloadAllDepths}
              className="px-6 py-3 bg-cyan-500 text-slate-900 rounded-2xl font-black text-xs shadow-xl flex items-center gap-2 hover:bg-cyan-400 transition-all active:scale-95"
            >
              <FolderDown className="w-4 h-4" /> Export All Data
            </button>
            <button
              onClick={() => setRotateFrames(r => !r)}
              title="Toggle 180° frame rotation correction for stitched XYZ export"
              className={`px-4 py-3 rounded-2xl font-black text-xs border flex items-center gap-2 transition-all ${
                rotateFrames
                  ? 'bg-violet-500 text-white border-violet-400 shadow-lg shadow-violet-500/30'
                  : 'bg-slate-800 text-slate-400 border-slate-700 hover:text-white'
              }`}
            >
              <RotateCcw className="w-4 h-4" />
              180° {rotateFrames ? 'ON' : 'OFF'}
            </button>
            <button
              onClick={handleDownloadStitchedXYZ}
              disabled={isStitchingXYZ || finishedCount === 0}
              title="Stitch all tile depth data into one XYZ file"
              className="px-6 py-3 bg-amber-500 text-slate-900 rounded-2xl font-black text-xs shadow-xl flex items-center gap-2 hover:bg-amber-400 transition-all disabled:opacity-30"
            >
              {isStitchingXYZ ? <Loader2 className="w-4 h-4 animate-spin" /> : <FileOutput className="w-4 h-4" />}
              Export Stitched XYZ
            </button>
          </div>
        </div>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-3 gap-6">
        {sortedLabels.length === 0 ? (
          <div className="col-span-full py-24 flex flex-col items-center justify-center bg-slate-900/30 rounded-[3rem] border-2 border-dashed border-slate-800">
             <Map className="w-16 h-16 text-slate-800 mb-4" />
             <p className="text-slate-500 font-black uppercase tracking-widest text-xs">Waiting for complete Z-stacks...</p>
          </div>
        ) : (
          sortedLabels.map(label => {
            const result = results[label];
            const images = capturedImages[label];

            return (
              <div key={label} className="bg-slate-900/50 border border-slate-800 rounded-[2rem] p-6 space-y-4 hover:border-cyan-500/30 transition-all group">
                <div className="flex justify-between items-center">
                   <div className="flex items-center gap-3">
                      <div className="w-10 h-10 bg-slate-800 rounded-xl flex items-center justify-center text-cyan-400 font-black border border-slate-700">{label}</div>
                      <div>
                         <p className="text-[10px] font-black text-slate-500 uppercase">Surface Data</p>
                         <p className="text-xs font-bold text-white">{images.length} Focus Points</p>
                      </div>
                   </div>
                   
                   {result?.isProcessing ? (
                     <div className="px-3 py-1 bg-cyan-500/10 text-cyan-500 rounded-full text-[9px] font-black uppercase border border-cyan-500/20 flex items-center gap-2 animate-pulse">
                        <RefreshCw className="w-3 h-3 animate-spin" /> Computing
                     </div>
                   ) : result?.dataUrl ? (
                     <div className="flex items-center gap-2">
                       <div className="px-3 py-1 bg-emerald-500/10 text-emerald-400 rounded-full text-[9px] font-black uppercase border border-emerald-500/20 flex items-center gap-2">
                         <CheckCircle className="w-3 h-3" /> {result.method.toUpperCase()}
                       </div>
                       <button
                         onClick={() => onClearDepth(label)}
                         title="Clear result to re-analyze"
                         className="p-1.5 bg-rose-500/10 text-rose-400 rounded-lg hover:bg-rose-500 hover:text-white transition-all border border-rose-500/20"
                       >
                         <Trash2 className="w-3 h-3" />
                       </button>
                     </div>
                   ) : (
                     <button
                       onClick={() => onTriggerDepth(
                         label,
                         images,
                         selectedMethod,
                         lastPeakFraction,
                         bimodalThreshold,
                         bimodalSpatialRadius,
                         bimodalMinProminence,
                         bimodalMinSeparation,
                         bimodalMinDynamicRange,
                         zSmoothSigma,
                         surfaceSupportRadiusUm,
                         surfaceRegularizationUm,
                         surfaceVoidSensitivity,
                         surfaceZSmoothing,
                       )}
                       className="px-3 py-1 bg-cyan-500 text-slate-900 rounded-full text-[9px] font-black uppercase border border-cyan-500/20 flex items-center gap-2 hover:bg-cyan-400 transition-all"
                     >
                        <Play className="w-3 h-3 fill-current" /> Analyze
                     </button>
                   )}
                </div>

                <div className="relative aspect-video rounded-2xl overflow-hidden bg-black border border-slate-800">
                   {result?.dataUrl ? (
                     <img 
                       src={result.dataUrl} 
                       className="w-full h-full object-cover transition-transform duration-700 group-hover:scale-105" 
                       alt="Depth Map"
                       referrerPolicy="no-referrer"
                     />
                   ) : images.length > 0 ? (
                     <div className="w-full h-full relative">
                        <img src={images[images.length - 1].dataUrl} className="w-full h-full object-cover blur-sm opacity-40" />
                        <div className="absolute inset-0 flex flex-col items-center justify-center gap-3">
                           <Activity className="w-8 h-8 text-slate-700" />
                           <p className="text-[10px] font-black text-slate-600 uppercase">Ready for Analysis</p>
                        </div>
                     </div>
                   ) : null}
                   
                   {result?.dataUrl && (
                     <div className="absolute top-3 left-3 px-3 py-1 bg-black/60 backdrop-blur-md rounded-lg border border-white/10 text-[9px] font-mono text-cyan-400 flex items-center gap-2">
                        <Thermometer className="w-3 h-3" /> {result.minZ.toFixed(3)}mm - {result.maxZ.toFixed(3)}mm
                     </div>
                   )}
                   
                   {result?.dataUrl && (
                     <div className="absolute bottom-3 right-3 flex gap-2 opacity-0 group-hover:opacity-100 transition-opacity">
                        <button
                          onClick={() => handleDownloadCSV(label)}
                          className="p-3 bg-slate-800 text-cyan-400 rounded-xl hover:bg-slate-700 transition-all shadow-xl border border-white/10"
                          title="Download CSV Data"
                        >
                          <FileText className="w-4 h-4" />
                        </button>
                        <button 
                          onClick={() => handleDownloadXYZ(label)}
                          className="p-3 bg-slate-800 text-amber-400 rounded-xl hover:bg-slate-700 transition-all shadow-xl border border-white/10"
                          title="Download Gwyddion XYZ"
                        >
                          <FileOutput className="w-4 h-4" />
                        </button>
                        <button 
                          onClick={() => { const link = document.createElement('a'); link.href = result.dataUrl; link.download = `Depth_${label}.jpg`; link.click(); }}
                          className="p-3 bg-cyan-500 text-slate-900 rounded-xl hover:bg-cyan-400 transition-all shadow-xl"
                          title="Download Heatmap"
                        >
                          <Download className="w-4 h-4" />
                        </button>
                     </div>
                   )}
                </div>

                {result?.dataUrl && (
                  <div className="flex justify-between items-center px-2">
                    <div className="flex items-center gap-2">
                        <div className="w-3 h-3 rounded-full bg-blue-900" />
                        <span className="text-[8px] font-bold text-slate-500 uppercase">Deep</span>
                    </div>
                    <div className="flex-1 h-1 mx-4 bg-gradient-to-r from-blue-900 via-cyan-500 via-emerald-500 via-yellow-400 to-rose-600 rounded-full" />
                    <div className="flex items-center gap-2">
                        <span className="text-[8px] font-bold text-slate-500 uppercase">Shallow</span>
                        <div className="w-3 h-3 rounded-full bg-rose-600" />
                    </div>
                  </div>
                )}
              </div>
            );
          })
        )}
      </div>
    </div>
  );
};

export default DepthLab;
