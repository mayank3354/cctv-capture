import { useState, useRef, useEffect } from 'react';
import { Play, Pause, Camera, Users, Calendar, TrendingUp } from 'lucide-react';
import { Card } from './ui/card';
import { Button } from './ui/button';
import { apiService } from '../api/service';

interface RealTimeAnalysisResult {
  timestamp: string;
  detection_count: number;
  detections: Array<{
    face_id: number;
    bounding_box: {
      x: number;
      y: number;
      width: number;
      height: number;
    };
    age: {
      range: string;
      confidence: number;
    };
    gender: {
      prediction: string;
      confidence: number;
    };
    overall_confidence: number;
  }>;
  analytics: {
    totalFaces: number;
    ageDistribution: Record<string, number>;
    genderDistribution: {
      male: number;
      female: number;
    };
    averageFaces: number;
  };
}

export function RealTimeAnalysis() {
  const [isStreaming, setIsStreaming] = useState(false);
  const [isAnalyzing, setIsAnalyzing] = useState(false);
  const isAnalyzingRef = useRef(isAnalyzing); // Ref to hold the current value of isAnalyzing

  // Update the ref whenever isAnalyzing state changes
  useEffect(() => {
    isAnalyzingRef.current = isAnalyzing;
  }, [isAnalyzing]);
  const [selectedStore, setSelectedStore] = useState('Mumbai Central Store - Mumbai, Maharashtra');
  const [realTimeResult, setRealTimeResult] = useState<RealTimeAnalysisResult | null>(null);
  const [fps, setFps] = useState(0);
  const [error, setError] = useState<string | null>(null);
  const [isProcessingFrame, setIsProcessingFrame] = useState(false); // Prevent overlapping API calls

  const videoRef = useRef<HTMLVideoElement>(null);
  const processingCanvasRef = useRef<HTMLCanvasElement>(null);
  const displayCanvasRef = useRef<HTMLCanvasElement>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const frameCountRef = useRef(0);
  const lastTimeRef = useRef(0);
  const frameIntervalRef = useRef<number | null>(null);
  const animationFrameRef = useRef<number | null>(null);
  const lastProcessedTimeRef = useRef<number>(0);
  const PROCESSING_INTERVAL = 200; // Process every 200ms (5 FPS) to not overload the backend

  // Initialize webcam and start streaming
  const startStreaming = async () => {
    try {
      setError(null);

      // Check if getUserMedia is supported
      if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        setError('Camera access is not supported on this browser. Please use a modern browser like Chrome or Firefox.');
        return;
      }

      // Check for HTTPS on mobile (required for camera access)
      const isMobile = /iPhone|iPad|iPod|Android/i.test(navigator.userAgent);
      if (isMobile && window.location.protocol !== 'https:' && window.location.hostname !== 'localhost') {
        setError('🔒 Mobile cameras require HTTPS.\n\nOptions:\n1. Use the Upload tab to analyze photos/videos\n2. Access via HTTPS for live camera');
        return;
      }

      let stream: MediaStream | null = null;

      // Try different camera configurations (fallback approach)
      const cameraConfigs = [
        // Try front camera first (mobile selfie)
        { video: { facingMode: 'user', width: { ideal: 1280 }, height: { ideal: 720 } }, audio: false },
        // Try back/environment camera
        { video: { facingMode: 'environment', width: { ideal: 1280 }, height: { ideal: 720 } }, audio: false },
        // Try simple video (any camera)
        { video: true, audio: false },
        // Last resort - just video with minimal constraints
        { video: { width: 640, height: 480 }, audio: false }
      ];

      for (const config of cameraConfigs) {
        try {
          stream = await navigator.mediaDevices.getUserMedia(config);
          if (stream) break; // Success!
        } catch (e) {
          // Try next config
          continue;
        }
      }

      if (!stream) {
        throw new Error('NotFoundError');
      }

      streamRef.current = stream;
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        await videoRef.current.play();
        setIsStreaming(true);
      }

      // Start the drawing loop to display the video
      startDrawingLoop();
    } catch (err: any) {
      console.error('Error accessing webcam:', err);

      let errorMessage = '';

      // Provide helpful error messages
      if (err.name === 'NotAllowedError' || err.message?.includes('Permission denied')) {
        errorMessage = '🚫 Camera Permission Denied\n\nPlease:\n1. Click the camera icon in your browser\'s address bar\n2. Allow camera access\n3. Refresh this page';
      } else if (err.name === 'NotFoundError' || err.message === 'NotFoundError') {
        errorMessage = '📷 No Camera Detected\n\nPossible causes:\n• No camera on this device\n• Camera in use by another app\n• Browser cannot access camera\n\nTry the Upload tab instead!';
      } else if (err.name === 'NotReadableError') {
        errorMessage = '⚠️ Camera Busy\n\nYour camera is being used by another app.\n\nClose other apps using the camera and try again.';
      } else if (err.name === 'OverconstrainedError') {
        errorMessage = '📹 Camera Error\n\nYour camera doesn\'t support the requested settings.\n\nTrying simpler settings...';
      } else {
        errorMessage = '❌ Camera Error\n\n' + (err.message || 'Unknown error') + '\n\nTry the Upload tab instead!';
      }

      setError(errorMessage);
      setIsStreaming(false);
    }
  };

  // Start the drawing loop to continuously update the display canvas
  const startDrawingLoop = () => {
    const drawVideoFrame = () => {
      if (videoRef.current && displayCanvasRef.current) {
        const video = videoRef.current;
        const displayCanvas = displayCanvasRef.current;
        const displayCtx = displayCanvas.getContext('2d');

        if (displayCtx && !isNaN(video.videoWidth) && !isNaN(video.videoHeight) && video.videoWidth > 0 && video.videoHeight > 0) {
          // Only set canvas dimensions if they've changed
          if (displayCanvas.width !== video.videoWidth || displayCanvas.height !== video.videoHeight) {
            displayCanvas.width = video.videoWidth;
            displayCanvas.height = video.videoHeight;
          }

          // Draw the video frame
          displayCtx.drawImage(video, 0, 0, displayCanvas.width, displayCanvas.height);

          // Only draw detections if we're analyzing
          if (isAnalyzing && realTimeResult) {
            drawDetectionsOnCanvas(displayCtx, realTimeResult.detections);
          }
        }
      }
      animationFrameRef.current = requestAnimationFrame(drawVideoFrame);
    };

    animationFrameRef.current = requestAnimationFrame(drawVideoFrame);
  };

  // Stop streaming and clean up
  const stopStreaming = () => {
    if (streamRef.current) {
      streamRef.current.getTracks().forEach(track => track.stop());
      streamRef.current = null;
    }
    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }

    if (frameIntervalRef.current) {
      clearInterval(frameIntervalRef.current);
      frameIntervalRef.current = null;
    }

    if (animationFrameRef.current) {
      cancelAnimationFrame(animationFrameRef.current);
      animationFrameRef.current = null;
    }

    setIsStreaming(false);
    setIsAnalyzing(false);
    setRealTimeResult(null);
    setIsProcessingFrame(false);
  };

  // Start real-time analysis
  const startAnalysis = async () => {
    console.log('Attempting to start analysis...');
    if (!isStreaming) {
      console.log('Not streaming, attempting to start streaming first...');
      await startStreaming();
      if (!isStreaming) {
        console.log('Streaming failed to start, aborting analysis.');
        return;
      }
    }

    setIsAnalyzing(true);
    frameCountRef.current = 0;
    lastTimeRef.current = performance.now();
    lastProcessedTimeRef.current = performance.now();
    console.log('Analysis started. Setting interval for processFrame...');
    // Process frames at a reasonable rate to not overload the backend
    frameIntervalRef.current = window.setInterval(processFrame, PROCESSING_INTERVAL) as unknown as number;
  };

  // Stop real-time analysis
  const stopAnalysis = () => {
    setIsAnalyzing(false);
    setIsProcessingFrame(false);

    if (frameIntervalRef.current) {
      clearInterval(frameIntervalRef.current);
      frameIntervalRef.current = null;
    }
  };

  // Process a single frame from the video feed
  const processFrame = async () => {
    if (!isAnalyzingRef.current) { // Use the ref here
      console.log('processFrame: Not analyzing (via ref), returning early.');
      return;
    }
    if (isProcessingFrame) {
      console.log('processFrame: Already processing a frame, returning early.');
      return;
    }

    const now = performance.now();
    if (now - lastProcessedTimeRef.current < PROCESSING_INTERVAL - 50) {
      console.log('processFrame: Throttling, returning early.');
      return;
    }

    if (!videoRef.current) {
      console.log('processFrame: videoRef.current is null, returning early.');
      return;
    }
    if (!processingCanvasRef.current) {
      console.log('processFrame: processingCanvasRef.current is null, returning early.');
      return;
    }

    const video = videoRef.current;
    const processingCanvas = processingCanvasRef.current;
    const processingCtx = processingCanvas.getContext('2d');

    if (!processingCtx) {
      console.log('processFrame: processingCtx is null, returning early.');
      return;
    }

    // Only set canvas dimensions if the video has valid dimensions
    if (isNaN(video.videoWidth) || isNaN(video.videoHeight) || video.videoWidth === 0 || video.videoHeight === 0) {
      console.log(`processFrame: Invalid video dimensions (width: ${video.videoWidth}, height: ${video.videoHeight}), returning early.`);
      return;
    }

    // Set canvas dimensions to match video
    processingCanvas.width = video.videoWidth;
    processingCanvas.height = video.videoHeight;

    // Draw current video frame to processing canvas
    processingCtx.drawImage(video, 0, 0, processingCanvas.width, processingCanvas.height);

    try {
      setIsProcessingFrame(true); // Prevent concurrent processing
      console.log('Processing frame and sending to backend...');

      // Convert processing canvas to base64 image
      const imageData = processingCanvas.toDataURL('image/jpeg', 0.7); // Lower quality for faster processing

      // Send to backend for real-time analysis
      const result = await apiService.realtimeAnalyze({
        image: imageData,
        confidence_threshold: 0.7,
        return_annotated_image: false // Don't return annotated image for real-time to save bandwidth
      });

      // Update results
      setRealTimeResult(result);
      lastProcessedTimeRef.current = now;

      // Calculate and update FPS
      frameCountRef.current++;
      const currentTime = performance.now();
      if (currentTime - lastTimeRef.current >= 1000) { // Update every second
        setFps(Math.round((frameCountRef.current * 1000) / (currentTime - lastTimeRef.current)));
        frameCountRef.current = 0;
        lastTimeRef.current = currentTime;
      }
    } catch (err) {
      console.error('Error analyzing frame:', err);
      // Continue processing even if one frame fails
    } finally {
      setIsProcessingFrame(false);
    }
  };

  // Draw detection boxes on the canvas
  const drawDetectionsOnCanvas = (
    ctx: CanvasRenderingContext2D,
    detections: Array<{
      face_id: number;
      bounding_box: {
        x: number;
        y: number;
        width: number;
        height: number;
      };
      age: {
        range: string;
        confidence: number;
      };
      gender: {
        prediction: string;
        confidence: number;
      };
      overall_confidence: number;
    }>
  ) => {
    // Clear previous drawings that are just detection boxes (but not the video feed)
    // We'll redraw everything on the canvas, which is ok since we're using requestAnimationFrame

    // Draw bounding boxes
    detections.forEach(detection => {
      const { x, y, width, height } = detection.bounding_box;

      // Draw rectangle
      ctx.strokeStyle = '#10B981'; // Green color for good visibility
      ctx.lineWidth = 2;
      ctx.strokeRect(x, y, width, height);

      // Draw label background
      const label = `${detection.gender.prediction}, ${detection.age.range}y`;
      ctx.fillStyle = 'rgba(16, 185, 129, 0.8)'; // Green background
      const textMetrics = ctx.measureText(label);
      ctx.fillRect(x, Math.max(0, y - 20), textMetrics.width + 10, 20);

      // Draw label text
      ctx.fillStyle = 'white';
      ctx.font = '14px Arial';
      ctx.fillText(label, x + 5, Math.max(14, y - 7));
    });
  };

  // Cleanup on unmount
  useEffect(() => {
    return () => {
      stopStreaming();
    };
  }, []);

  return (
    <div className="space-y-4 sm:space-y-6">
      <div>
        <h2 className="text-white mb-2 text-lg sm:text-xl">Real-time CCTV Analysis</h2>
        <p className="text-slate-400 text-sm sm:text-base">Analyze live camera feed for face detection and analytics</p>

        {/* Mobile Warning */}
        {window.location.protocol !== 'https:' && (
          <div className="mt-3 bg-amber-900/30 border border-amber-700 rounded-lg p-3 text-sm">
            <p className="text-amber-400 font-medium">📱 Mobile Note:</p>
            <p className="text-amber-300 text-xs mt-1">Camera requires HTTPS on mobile. Use Upload feature instead, or access via HTTPS.</p>
          </div>
        )}
      </div>

      <div className="bg-slate-800/50 border border-slate-700 rounded-xl p-4 sm:p-8">
        <div className="mb-4 sm:mb-6">
          <p className="text-white text-center mb-2 text-sm sm:text-base">Analyzing from:</p>
          <p className="text-blue-400 text-center text-sm sm:text-base">{selectedStore}</p>
        </div>

        <div className="flex flex-col lg:flex-row gap-4 sm:gap-8 justify-center">
          <div className="flex-1">
            <div className="relative bg-black rounded-lg overflow-hidden aspect-video mx-auto mb-4" style={{ maxHeight: '60vh' }}>
              <video
                ref={videoRef}
                autoPlay
                playsInline
                muted
                className="hidden"
              />
              <canvas
                ref={displayCanvasRef}
                className="w-full h-full object-contain"
              />

              {isAnalyzing && (
                <div className="absolute top-2 right-2 sm:top-4 sm:right-4 bg-red-600 text-white px-2 py-1 sm:px-3 sm:py-1 rounded-full flex items-center gap-2 text-xs sm:text-sm">
                  <div className="w-2 h-2 bg-white rounded-full animate-pulse" />
                  Analyzing
                </div>
              )}

              {isStreaming && !isAnalyzing && (
                <div className="absolute top-2 right-2 sm:top-4 sm:right-4 bg-yellow-600 text-white px-2 py-1 sm:px-3 sm:py-1 rounded-full text-xs sm:text-sm">
                  Live
                </div>
              )}
            </div>

            <div className="mt-4 flex flex-wrap gap-2 sm:gap-3">
              {!isStreaming ? (
                <Button
                  onClick={startStreaming}
                  className="flex-1 min-w-[140px] bg-green-600 hover:bg-green-700 text-white touch-manipulation h-11 sm:h-10 text-sm sm:text-base"
                >
                  <Camera className="w-4 h-4 mr-2" />
                  Start Camera
                </Button>
              ) : !isAnalyzing ? (
                <Button
                  onClick={startAnalysis}
                  className="flex-1 min-w-[140px] bg-blue-600 hover:bg-blue-700 text-white touch-manipulation h-11 sm:h-10 text-sm sm:text-base"
                >
                  <Play className="w-4 h-4 mr-2" />
                  Start Analysis
                </Button>
              ) : (
                <Button
                  onClick={stopAnalysis}
                  className="flex-1 min-w-[140px] bg-red-600 hover:bg-red-700 text-white touch-manipulation h-11 sm:h-10 text-sm sm:text-base"
                >
                  <Pause className="w-4 h-4 mr-2" />
                  Stop Analysis
                </Button>
              )}

              <Button
                onClick={stopStreaming}
                variant="outline"
                className="flex-1 min-w-[140px] border-slate-600 text-slate-300 hover:bg-slate-700 touch-manipulation h-11 sm:h-10 text-sm sm:text-base"
              >
                Stop Camera
              </Button>
            </div>
          </div>

          <div className="w-full lg:w-80 space-y-3 sm:space-y-4">
            <div className="bg-slate-700/30 rounded-lg p-3 sm:p-4">
              <h3 className="text-white mb-2">Current Status</h3>
              <div className="space-y-2">
                <div className="flex justify-between">
                  <span className="text-slate-400">Status:</span>
                  <span className={isAnalyzing ? 'text-green-400' : isStreaming ? 'text-yellow-400' : 'text-red-400'}>
                    {isAnalyzing ? 'Analyzing' : isStreaming ? 'Live' : 'Stopped'}
                  </span>
                </div>
                <div className="flex justify-between">
                  <span className="text-slate-400">Processing FPS:</span>
                  <span className="text-white">{fps}</span>
                </div>
                <div className="flex justify-between">
                  <span className="text-slate-400">Faces Detected:</span>
                  <span className="text-white font-bold">{realTimeResult ? realTimeResult.analytics.totalFaces : 0}</span>
                </div>
              </div>
            </div>

            {realTimeResult && (
              <>
                {/* Gender Distribution */}
                <Card className="bg-slate-700/30 border-slate-600 p-4">
                  <h3 className="text-white mb-3">Gender Distribution</h3>
                  <div className="space-y-3">
                    <div className="flex items-center justify-between">
                      <div className="flex items-center gap-3">
                        <div className="bg-blue-500/20 p-2 rounded-lg">
                          <Users className="w-4 h-4 text-blue-400" />
                        </div>
                        <div>
                          <p className="text-slate-300 font-medium">Male</p>
                          <p className="text-slate-400 text-xs">
                            {realTimeResult.analytics.totalFaces > 0
                              ? `${Math.round((realTimeResult.analytics.genderDistribution.male / realTimeResult.analytics.totalFaces) * 100)}%`
                              : '0%'}
                          </p>
                        </div>
                      </div>
                      <span className="text-white text-xl font-bold">{realTimeResult.analytics.genderDistribution.male}</span>
                    </div>

                    <div className="flex items-center justify-between">
                      <div className="flex items-center gap-3">
                        <div className="bg-purple-500/20 p-2 rounded-lg">
                          <Users className="w-4 h-4 text-purple-400" />
                        </div>
                        <div>
                          <p className="text-slate-300 font-medium">Female</p>
                          <p className="text-slate-400 text-xs">
                            {realTimeResult.analytics.totalFaces > 0
                              ? `${Math.round((realTimeResult.analytics.genderDistribution.female / realTimeResult.analytics.totalFaces) * 100)}%`
                              : '0%'}
                          </p>
                        </div>
                      </div>
                      <span className="text-white text-xl font-bold">{realTimeResult.analytics.genderDistribution.female}</span>
                    </div>
                  </div>
                </Card>

                {/* Age Distribution */}
                {Object.keys(realTimeResult.analytics.ageDistribution).length > 0 && (
                  <Card className="bg-slate-700/30 border-slate-600 p-4">
                    <h3 className="text-white mb-3">Age Distribution</h3>
                    <div className="space-y-2">
                      {Object.entries(realTimeResult.analytics.ageDistribution)
                        .sort(([a], [b]) => parseInt(a) - parseInt(b))
                        .map(([age, count]) => (
                          <div key={age} className="flex justify-between items-center">
                            <span className="text-slate-300 text-sm">{age} years</span>
                            <div className="flex items-center gap-2">
                              <div className="w-20 h-2 bg-slate-600 rounded-full overflow-hidden">
                                <div
                                  className="h-full bg-gradient-to-r from-blue-500 to-purple-500"
                                  style={{
                                    width: `${(count / realTimeResult.analytics.totalFaces) * 100}%`
                                  }}
                                />
                              </div>
                              <span className="text-white text-sm font-medium w-6">{count}</span>
                            </div>
                          </div>
                        ))}
                    </div>
                  </Card>
                )}

                {/* Recent Detections */}
                <Card className="bg-slate-700/30 border-slate-600 p-4">
                  <h3 className="text-white mb-3">Current Frame Detections</h3>
                  <div className="max-h-60 overflow-y-auto">
                    {realTimeResult.detections.length > 0 ? (
                      <div className="space-y-2">
                        {realTimeResult.detections.map((detection) => (
                          <div key={detection.face_id} className="bg-slate-600/30 rounded p-2 flex justify-between items-center">
                            <div className="flex items-center gap-2">
                              <div className="bg-blue-500/20 px-2 py-1 rounded text-blue-400 text-xs font-medium">
                                #{detection.face_id}
                              </div>
                              <div>
                                <p className="text-slate-200 text-sm font-medium">{detection.gender.prediction}</p>
                                <p className="text-slate-400 text-xs">{detection.age.range} years old</p>
                              </div>
                            </div>
                            <div className="text-right">
                              <p className="text-slate-300 text-xs">{Math.round(detection.overall_confidence * 100)}%</p>
                              <p className="text-slate-500 text-xs">confidence</p>
                            </div>
                          </div>
                        ))}
                      </div>
                    ) : (
                      <div className="text-center py-6">
                        <Users className="w-8 h-8 text-slate-600 mx-auto mb-2" />
                        <p className="text-slate-400 text-sm">No faces detected in current frame</p>
                      </div>
                    )}
                  </div>
                </Card>
              </>
            )}
          </div>
        </div>

        {error && (
          <div className="mt-4 p-3 sm:p-4 bg-red-900/30 border border-red-700 rounded-lg">
            <div className="flex items-start gap-2">
              <div className="text-red-400 text-xl">⚠️</div>
              <div className="flex-1">
                <p className="text-red-300 font-medium text-sm sm:text-base mb-1">Camera Access Error</p>
                <p className="text-red-200 text-xs sm:text-sm whitespace-pre-line">{error}</p>
              </div>
            </div>
          </div>
        )}
      </div>

      {/* Hidden canvas for frame processing */}
      <canvas ref={processingCanvasRef} className="hidden" />
    </div>
  );
}