import { useState, useRef, useEffect } from 'react';
import { Users, Upload, Video, X, Loader2, Download } from 'lucide-react';
import { Button } from './ui/button';
import { apiService } from '../api/service';

interface PeopleCountingPageProps {
  selectedStore: string;
}

interface PeopleAnalyticsView {
  total_in: number;
  total_out: number;
  current_occupancy: number;
  events_count: number;
  fps?: number;
  processed_frames?: number;
}

export function PeopleCountingPage({ selectedStore }: PeopleCountingPageProps) {
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [isUploading, setIsUploading] = useState(false);
  const [uploadStatus, setUploadStatus] = useState('');
  const [isProcessing, setIsProcessing] = useState(false);
  const [processingProgress, setProcessingProgress] = useState(0);
  const [jobId, setJobId] = useState<string | null>(null);
  const [analytics, setAnalytics] = useState<PeopleAnalyticsView | null>(null);
  const [annotatedAvailable, setAnnotatedAvailable] = useState(false);
  const [lineParam, setLineParam] = useState<string>('');
  const [frameStride, setFrameStride] = useState<number>(1);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const pollingIntervalRef = useRef<NodeJS.Timeout | null>(null);

  const handleFileSelect = (event: React.ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0];
    if (file && file.type.startsWith('video/')) {
      setSelectedFile(file);
      setAnalytics(null);
      setJobId(null);
      setUploadStatus('');
    }
  };

  const handleDrop = (event: React.DragEvent<HTMLDivElement>) => {
    event.preventDefault();
    const file = event.dataTransfer.files?.[0];
    if (file && file.type.startsWith('video/')) {
      setSelectedFile(file);
      setAnalytics(null);
      setJobId(null);
      setUploadStatus('');
    }
  };

  const handleDragOver = (event: React.DragEvent<HTMLDivElement>) => {
    event.preventDefault();
  };

  const reset = () => {
    setSelectedFile(null);
    setIsUploading(false);
    setUploadStatus('');
    setIsProcessing(false);
    setProcessingProgress(0);
    setJobId(null);
    setAnalytics(null);
    setAnnotatedAvailable(false);
    if (pollingIntervalRef.current) {
      clearInterval(pollingIntervalRef.current);
      pollingIntervalRef.current = null;
    }
  };

  const formatFileSize = (bytes: number): string => {
    if (!bytes) return '0 Bytes';
    const k = 1024;
    const sizes = ['Bytes', 'KB', 'MB', 'GB'];
    const i = Math.floor(Math.log(bytes) / Math.log(k));
    return parseFloat((bytes / Math.pow(k, i)).toFixed(2)) + ' ' + sizes[i];
  };

  const handleUpload = async () => {
    if (!selectedFile) return;

    setIsUploading(true);
    setUploadStatus('Starting upload...');
    setAnalytics(null);
    setJobId(null);
    setAnnotatedAvailable(false);

    try {
      const uploadResult = await apiService.uploadPeople({
        file: selectedFile,
        confidence_threshold: 0.35,
        line: lineParam.trim() || undefined,
        frame_stride: frameStride || 1,
        return_annotated: true,
      });

      setJobId(uploadResult.job_id);
      setUploadStatus('Upload successful, processing video for people counting...');
      setIsProcessing(true);
      setProcessingProgress(0);

      if (pollingIntervalRef.current) {
        clearInterval(pollingIntervalRef.current);
      }

      pollingIntervalRef.current = setInterval(async () => {
        try {
          const status = await apiService.getPeopleStatus(uploadResult.job_id);
          setProcessingProgress(status.progress);
          setUploadStatus(status.message || `Processing: ${Math.round(status.progress)}%`);

          if (status.status === 'completed') {
            if (pollingIntervalRef.current) {
              clearInterval(pollingIntervalRef.current);
              pollingIntervalRef.current = null;
            }

            const result = await apiService.getPeopleResult(uploadResult.job_id);
            const a = result.analytics || {};
            const events = Array.isArray(a.events) ? a.events : [];

            setAnalytics({
              total_in: a.total_in ?? 0,
              total_out: a.total_out ?? 0,
              current_occupancy: a.current_occupancy ?? 0,
              events_count: events.length,
              fps: a.fps,
              processed_frames: a.processed_frames ?? a.processedFrames,
            });

            if (result.annotated_video_path || a.annotated_video_path) {
              setAnnotatedAvailable(true);
            }

            setIsProcessing(false);
            setUploadStatus('People counting complete!');
          } else if (status.status === 'error') {
            if (pollingIntervalRef.current) {
              clearInterval(pollingIntervalRef.current);
              pollingIntervalRef.current = null;
            }
            setIsProcessing(false);
            setUploadStatus(`Error: ${status.message || 'Processing failed'}`);
          }
        } catch (error) {
          console.error('Error polling people status:', error);
          if (pollingIntervalRef.current) {
            clearInterval(pollingIntervalRef.current);
            pollingIntervalRef.current = null;
          }
          setIsProcessing(false);
          setUploadStatus('Error getting processing status');
        }
      }, 1000);
    } catch (error) {
      console.error('Error during people upload and analysis:', error);
      setUploadStatus(`Upload error: ${error instanceof Error ? error.message : 'Unknown error'}`);
      setJobId(null);
      setIsProcessing(false);
    } finally {
      setIsUploading(false);
    }
  };

  useEffect(() => {
    return () => {
      if (pollingIntervalRef.current) {
        clearInterval(pollingIntervalRef.current);
      }
    };
  }, []);

  const handleDownloadAnnotated = () => {
    if (!jobId) return;
    // Access private baseUrl via indexer to avoid changing ApiService interface
    const baseUrl = (apiService as any).baseUrl || '';
    window.open(`${baseUrl}/people/download/${jobId}`, '_blank');
  };

  return (
    <div className="max-w-4xl mx-auto space-y-6">
      <div>
        <h2 className="text-white mb-2 flex items-center gap-2">
          <Users className="w-5 h-5 text-blue-400" />
          People Counting (Entry / Exit)
        </h2>
        <p className="text-slate-400">
          Upload CCTV footage to detect humans with YOLO and count how many people enter and exit across a virtual line.
        </p>
      </div>

      <div className="bg-slate-800/50 border border-slate-700 rounded-xl p-8 space-y-6">
        <div className="mb-4">
          <p className="text-white text-center mb-1">Analyzing footage for:</p>
          <p className="text-blue-400 text-center">{selectedStore}</p>
        </div>

        {/* Line & settings */}
        <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
          <div>
            <label className="block text-sm text-slate-300 mb-1">
              Custom counting line (optional)
            </label>
            <input
              type="text"
              value={lineParam}
              onChange={(e) => setLineParam(e.target.value)}
              placeholder="x1,y1,x2,y2  (leave empty for default mid-line)"
              className="w-full bg-slate-900 text-white border border-slate-600 rounded-lg px-3 py-2 text-sm focus:outline-none focus:ring-2 focus:ring-blue-500"
            />
          </div>
          <div>
            <label className="block text-sm text-slate-300 mb-1">
              Frame stride
            </label>
            <input
              type="number"
              min={1}
              value={frameStride}
              onChange={(e) => setFrameStride(Math.max(1, Number(e.target.value) || 1))}
              className="w-full bg-slate-900 text-white border border-slate-600 rounded-lg px-3 py-2 text-sm focus:outline-none focus:ring-2 focus:ring-blue-500"
            />
            <p className="text-xs text-slate-500 mt-1">
              Process every Nth frame (1 = all frames). Higher values are faster but less precise.
            </p>
          </div>
        </div>

        {!selectedFile && !analytics && !isProcessing && (
          <div
            onDrop={handleDrop}
            onDragOver={handleDragOver}
            onClick={() => fileInputRef.current?.click()}
            className="border-2 border-dashed border-slate-600 rounded-xl p-10 text-center hover:border-slate-500 transition-colors cursor-pointer"
          >
            <div className="flex flex-col items-center gap-4">
              <div className="bg-slate-700/50 p-4 rounded-full">
                <Upload className="w-8 h-8 text-slate-400" />
              </div>
              <div>
                <p className="text-white mb-1">Choose CCTV Video File</p>
                <p className="text-slate-400 text-sm">
                  Supports: MP4, AVI, MOV, MKV, WEBM
                </p>
                <p className="text-slate-500 text-sm">
                  Recommended: max 2–3 minutes for quicker analysis
                </p>
              </div>
            </div>
            <input
              ref={fileInputRef}
              type="file"
              accept="video/*"
              onChange={handleFileSelect}
              className="hidden"
            />
          </div>
        )}

        {selectedFile && !isProcessing && !analytics && (
          <div className="space-y-4">
            <div className="bg-slate-700/50 rounded-lg p-6 flex items-center justify-between">
              <div className="flex items-center gap-4">
                <Video className="w-8 h-8 text-blue-400" />
                <div>
                  <p className="text-white">{selectedFile.name}</p>
                  <p className="text-slate-400 text-sm">
                    {formatFileSize(selectedFile.size)}
                  </p>
                </div>
              </div>
              <button
                onClick={reset}
                disabled={isUploading}
                className="text-slate-400 hover:text-white transition-colors disabled:opacity-50"
              >
                <X className="w-5 h-5" />
              </button>
            </div>
            <div className="flex gap-3">
              <Button
                onClick={reset}
                variant="outline"
                disabled={isUploading}
                className="flex-1 border-slate-600 text-slate-300 hover:bg-slate-700 disabled:opacity-50"
              >
                Cancel
              </Button>
              <Button
                onClick={handleUpload}
                disabled={isUploading}
                className="flex-1 bg-blue-600 hover:bg-blue-700 text-white disabled:opacity-50"
              >
                {isUploading ? (
                  <>
                    <Loader2 className="w-4 h-4 mr-2 animate-spin" />
                    Uploading...
                  </>
                ) : (
                  <>
                    <Upload className="w-4 h-4 mr-2" />
                    Upload & Count People
                  </>
                )}
              </Button>
            </div>
          </div>
        )}

        {isProcessing && (
          <div className="space-y-4">
            <div className="bg-slate-700/50 rounded-lg p-6">
              <div className="flex items-center justify-between mb-2">
                <p className="text-white">Processing Video</p>
                <p className="text-slate-300">{Math.round(processingProgress)}%</p>
              </div>
              <div className="w-full bg-slate-600 rounded-full h-2.5">
                <div
                  className="bg-blue-500 h-2.5 rounded-full transition-all duration-300"
                  style={{ width: `${processingProgress}%` }}
                ></div>
              </div>
              <p className="text-slate-400 text-sm mt-2">{uploadStatus}</p>
            </div>
            <div className="flex gap-3">
              <Button
                onClick={reset}
                variant="outline"
                className="flex-1 border-slate-600 text-slate-300 hover:bg-slate-700"
              >
                Cancel
              </Button>
            </div>
          </div>
        )}

        {analytics && !isProcessing && (
          <div className="space-y-6">
            <div className="bg-slate-700/50 rounded-lg p-6">
              <div className="flex items-center justify-between mb-4">
                <h3 className="text-white text-lg">People Counting Results</h3>
                <span className="text-green-400">Completed</span>
              </div>

              <div className="grid grid-cols-1 md:grid-cols-4 gap-4 mb-4">
                <div className="bg-slate-600/30 rounded-lg p-4">
                  <p className="text-slate-400 text-sm">Entries (In)</p>
                  <p className="text-white text-2xl font-bold">{analytics.total_in}</p>
                </div>
                <div className="bg-slate-600/30 rounded-lg p-4">
                  <p className="text-slate-400 text-sm">Exits (Out)</p>
                  <p className="text-white text-2xl font-bold">{analytics.total_out}</p>
                </div>
                <div className="bg-slate-600/30 rounded-lg p-4">
                  <p className="text-slate-400 text-sm">Current Occupancy</p>
                  <p className="text-white text-2xl font-bold">
                    {analytics.current_occupancy}
                  </p>
                </div>
                <div className="bg-slate-600/30 rounded-lg p-4">
                  <p className="text-slate-400 text-sm">Crossing Events</p>
                  <p className="text-white text-2xl font-bold">{analytics.events_count}</p>
                </div>
              </div>

              {(analytics.fps || analytics.processed_frames) && (
                <div className="flex flex-wrap gap-4 text-sm text-slate-300">
                  {analytics.fps && (
                    <span>
                      Avg FPS:&nbsp;
                      <span className="text-white font-mono">
                        {analytics.fps.toFixed(2)}
                      </span>
                    </span>
                  )}
                  {analytics.processed_frames && (
                    <span>
                      Processed Frames:&nbsp;
                      <span className="text-white font-mono">
                        {analytics.processed_frames}
                      </span>
                    </span>
                  )}
                </div>
              )}
            </div>

            <div className="flex gap-3">
              <Button
                onClick={reset}
                variant="outline"
                className="flex-1 border-slate-600 text-slate-300 hover:bg-slate-700"
              >
                Analyze Another Video
              </Button>
              {annotatedAvailable && jobId && (
                <Button
                  variant="outline"
                  className="border-slate-600 text-slate-300 hover:bg-slate-700"
                  onClick={handleDownloadAnnotated}
                >
                  <Download className="w-4 h-4 mr-2" />
                  Download Annotated Video
                </Button>
              )}
            </div>
          </div>
        )}
      </div>
    </div>
  );
}





