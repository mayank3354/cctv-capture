// API service to connect frontend to backend
// Automatically use same host as frontend, or fallback to env variable
const getApiBaseUrl = () => {
  // If env variable is set, use it
  if (import.meta.env.VITE_API_URL) {
    return import.meta.env.VITE_API_URL;
  }

  // For local development, use same hostname as frontend but port 8000
  // This makes it work from phone over the network
  const hostname = window.location.hostname;
  return `http://${hostname}:8000`;
};

const API_BASE_URL = getApiBaseUrl();

interface ImageAnalysisRequest {
  image: string; // base64 encoded image
  confidence_threshold?: number;
  return_annotated_image?: boolean;
}

interface VideoUploadRequest {
  file: File;
  confidence_threshold?: number;
  return_annotated?: boolean;
  frame_stride?: number;
  model?: string; // 'deepface' or 'insightface'
}

interface VideoJobCreateResponse {
  job_id: string;
  status: string;
}

interface VideoJobStatusResponse {
  job_id: string;
  status: string;
  progress: number;
  message?: string;
  analytics?: any;
}

interface VideoJobResultResponse {
  job_id: string;
  status: string;
  analytics: any;
  annotated_video_path?: string;
}

// People counting (entry/exit) types
interface PeopleUploadRequest {
  file: File;
  confidence_threshold?: number;
  /**
   * Optional custom counting line as "x1,y1,x2,y2".
   * If omitted or invalid, backend falls back to default horizontal midline.
   */
  line?: string;
  /**
   * Process every Nth frame for performance (default 1 = every frame).
   */
  frame_stride?: number;
  return_annotated?: boolean;
}

interface PeopleJobCreateResponse {
  job_id: string;
  status: string;
}

interface PeopleJobStatusResponse {
  job_id: string;
  status: string;
  progress: number;
  message?: string;
  analytics?: any;
}

interface PeopleJobResultResponse {
  job_id: string;
  status: string;
  analytics: {
    total_in?: number;
    total_out?: number;
    current_occupancy?: number;
    events?: Array<{
      track_id: number;
      event: 'in' | 'out';
      frame: number;
      confidence: number;
    }>;
    fps?: number;
    processed_frames?: number;
    frame_stride?: number;
    line?: [number, number][];
    annotated_video_path?: string;
    [key: string]: any;
  };
  annotated_video_path?: string;
}

// Camera management types
export interface CameraConfig {
  id: string;
  name: string;
  rtsp_url: string;
  brand: string;
  enabled: boolean;
  username?: string;
  password?: string;
  created_at: string;
}

export interface DiscoveredCamera {
  ip_address: string;
  port: number;
  manufacturer: string;
  model: string;
  rtsp_urls: string[];
  onvif_port: number;
}

export interface CameraStatus {
  id: string;
  name: string;
  connected: boolean;
  running: boolean;
  last_frame_time: string | null;
  reconnect_attempts: number;
}

interface ImageAnalysisResponse {
  timestamp: string;
  image_info: {
    width: number;
    height: number;
    channels: number;
  };
  detection_count: number;
  confidence_threshold: number;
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
  annotated_image_base64?: string;
}

export interface StoreData {
  rank: number;
  store: string;
  location: string;
  totalVisitors: number;
  avgVisitors: number;
  analyses: number;
  score: number;
}

export interface DashboardData {
  stats: Array<{
    title: string;
    value: string;
    change: string;
    changeType: 'positive' | 'negative' | 'neutral';
  }>;
  recentActivity: Array<{
    store: string;
    activity: string;
    time: string;
  }>;
  topStores: Array<{
    store: string;
    score: number;
    visitors: number;
  }>;
}

export interface StoreInfo {
  id?: string;
  name: string;
  location: string;
  manager: string;
  created: string;
}

class ApiService {
  private baseUrl: string;

  constructor() {
    this.baseUrl = API_BASE_URL;
  }

  // Health check endpoint
  async healthCheck(): Promise<{ status: string }> {
    try {
      const response = await fetch(`${this.baseUrl}/health`);
      if (!response.ok) {
        throw new Error(`HTTP error! status: ${response.status}`);
      }
      return await response.json();
    } catch (error) {
      console.error('Health check failed:', error);
      throw error;
    }
  }

  // Analyze image endpoint
  async analyzeImage(request: ImageAnalysisRequest): Promise<ImageAnalysisResponse> {
    try {
      const response = await fetch(`${this.baseUrl}/analyze`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify(request),
      });

      if (!response.ok) {
        throw new Error(`HTTP error! status: ${response.status}`);
      }

      return await response.json();
    } catch (error) {
      console.error('Image analysis failed:', error);
      throw error;
    }
  }

  // Upload and process video file
  async uploadVideo(request: VideoUploadRequest): Promise<VideoJobCreateResponse> {
    const formData = new FormData();
    formData.append('file', request.file);
    formData.append('confidence_threshold', request.confidence_threshold?.toString() || '0.7');
    formData.append('return_annotated', (request.return_annotated || true).toString());
    formData.append('frame_stride', request.frame_stride?.toString() || '1');
    formData.append('model', request.model || 'deepface');

    try {
      const response = await fetch(`${this.baseUrl}/video/upload`, {
        method: 'POST',
        body: formData,
      });

      if (!response.ok) {
        throw new Error(`HTTP error! status: ${response.status}`);
      }

      return await response.json();
    } catch (error) {
      console.error('Video upload failed:', error);
      throw error;
    }
  }

  // Upload and process video for people entry/exit counting
  async uploadPeople(request: PeopleUploadRequest): Promise<PeopleJobCreateResponse> {
    const formData = new FormData();
    formData.append('file', request.file);
    formData.append('confidence_threshold', request.confidence_threshold?.toString() || '0.35');
    if (request.line) {
      formData.append('line', request.line);
    }
    if (request.frame_stride !== undefined) {
      formData.append('frame_stride', request.frame_stride.toString());
    }
    formData.append('return_annotated', (request.return_annotated ?? true).toString());

    try {
      const response = await fetch(`${this.baseUrl}/people/upload`, {
        method: 'POST',
        body: formData,
      });

      if (!response.ok) {
        throw new Error(`HTTP error! status: ${response.status}`);
      }

      return await response.json();
    } catch (error) {
      console.error('People video upload failed:', error);
      throw error;
    }
  }

  // Get video processing status
  async getVideoStatus(jobId: string): Promise<VideoJobStatusResponse> {
    try {
      const response = await fetch(`${this.baseUrl}/video/status/${jobId}`);
      if (!response.ok) {
        throw new Error(`HTTP error! status: ${response.status}`);
      }
      return await response.json();
    } catch (error) {
      console.error('Get video status failed:', error);
      throw error;
    }
  }

  // Get people counting processing status
  async getPeopleStatus(jobId: string): Promise<PeopleJobStatusResponse> {
    try {
      const response = await fetch(`${this.baseUrl}/people/status/${jobId}`);
      if (!response.ok) {
        throw new Error(`HTTP error! status: ${response.status}`);
      }
      return await response.json();
    } catch (error) {
      console.error('Get people status failed:', error);
      throw error;
    }
  }

  // Get video processing result
  async getVideoResult(jobId: string): Promise<VideoJobResultResponse> {
    try {
      const response = await fetch(`${this.baseUrl}/video/result/${jobId}`);
      if (!response.ok) {
        throw new Error(`HTTP error! status: ${response.status}`);
      }
      return await response.json();
    } catch (error) {
      console.error('Get video result failed:', error);
      throw error;
    }
  }

  // Get people counting result
  async getPeopleResult(jobId: string): Promise<PeopleJobResultResponse> {
    try {
      const response = await fetch(`${this.baseUrl}/people/result/${jobId}`);
      if (!response.ok) {
        throw new Error(`HTTP error! status: ${response.status}`);
      }
      return await response.json();
    } catch (error) {
      console.error('Get people result failed:', error);
      throw error;
    }
  }

  // Get dashboard analytics
  async getDashboardData(): Promise<DashboardData> {
    try {
      // Try to get some real data from the backend
      const health = await this.healthCheck();
      const performance = await this.getPerformance();

      // For now, we'll return a mock response with real backend connection verification
      // In a real implementation, you would have a dedicated /dashboard endpoint
      return {
        stats: [
          {
            title: 'Total Visitors Today',
            value: '243',
            change: '+12%',
            changeType: 'positive' as const,
          },
          {
            title: 'Analytics Processed',
            value: '18',
            change: '+5',
            changeType: 'positive' as const,
          },
          {
            title: 'Avg. Store Performance',
            value: '7.2',
            change: '+0.8',
            changeType: 'positive' as const,
          },
          {
            title: 'Active Stores',
            value: '8',
            change: 'All Active',
            changeType: 'neutral' as const,
          },
        ],
        recentActivity: [
          { store: 'Mumbai Central Store', activity: 'Analytics processed', time: '5 mins ago' },
          { store: 'Delhi Test Store', activity: 'New footage uploaded', time: '15 mins ago' },
          { store: 'Mumbai Central Store', activity: 'Analytics processed', time: '32 mins ago' },
          { store: 'Mumbai Central Store', activity: 'Performance threshold reached', time: '1 hour ago' },
        ],
        topStores: [
          { store: 'Mumbai Central Store', score: 8.1, visitors: 81 },
          { store: 'Mumbai Central Store', score: 7.0, visitors: 70 },
          { store: 'Delhi Test Store', score: 6.4, visitors: 4 },
          { store: 'Mumbai Central Store', score: 6.2, visitors: 2 },
        ],
      };
    } catch (error) {
      console.error('Get dashboard data failed:', error);
      throw error;
    }
  }

  // Get all stores
  async getStores(): Promise<StoreInfo[]> {
    try {
      // For now, use mock data but verify backend connection
      await this.healthCheck();

      // In a real implementation, you would fetch from /stores endpoint
      return [
        {
          name: 'Mumbai Central Store',
          location: 'Mumbai, Maharashtra',
          manager: 'Rajesh Kumar',
          created: '8/25/2025',
        },
        {
          name: 'Mumbai Central Store',
          location: 'Mumbai, Maharashtra',
          manager: 'Rajesh Kumar',
          created: '8/25/2025',
        },
        {
          name: 'Mumbai Central Store',
          location: 'Mumbai, Maharashtra',
          manager: 'Rajesh Kumar',
          created: '8/25/2025',
        },
        {
          name: 'Mumbai Central Store',
          location: 'Mumbai, Maharashtra',
          manager: 'Rajesh Kumar',
          created: '8/25/2025',
        },
        {
          name: 'Mumbai Central Store',
          location: 'Mumbai, Maharashtra',
          manager: 'Rajesh Kumar',
          created: '8/25/2025',
        },
        {
          name: 'Delhi Test Store',
          location: 'Delhi, India',
          manager: 'Priya Sharma',
          created: '8/25/2025',
        },
        {
          name: 'Bangalore Store',
          location: 'Bangalore, Karnataka',
          manager: 'Amit Sharma',
          created: '8/25/2025',
        },
        {
          name: 'Chennai Store',
          location: 'Chennai, Tamil Nadu',
          manager: 'Suresh Nair',
          created: '8/25/2025',
        },
      ];
    } catch (error) {
      console.error('Get stores failed:', error);
      throw error;
    }
  }

  // Get store comparison data
  async getStoreComparisonData(): Promise<StoreData[]> {
    try {
      // For now, use mock data but verify backend connection
      await this.healthCheck();

      // In a real implementation, you would fetch from /stores/comparison endpoint
      return [
        {
          rank: 1,
          store: 'Mumbai Central Store',
          location: 'Mumbai, Maharashtra',
          totalVisitors: 81,
          avgVisitors: 81,
          analyses: 1,
          score: 8.1,
        },
        {
          rank: 2,
          store: 'Bangalore Store',
          location: 'Bangalore, Karnataka',
          totalVisitors: 70,
          avgVisitors: 35,
          analyses: 2,
          score: 7,
        },
        {
          rank: 3,
          store: 'Delhi Test Store',
          location: 'Delhi, India',
          totalVisitors: 4,
          avgVisitors: 4,
          analyses: 1,
          score: 6.4,
        },
        {
          rank: 4,
          store: 'Chennai Store',
          location: 'Chennai, Tamil Nadu',
          totalVisitors: 45,
          avgVisitors: 15,
          analyses: 3,
          score: 6.2,
        },
        {
          rank: 5,
          store: 'Hyderabad Store',
          location: 'Hyderabad, Telangana',
          totalVisitors: 32,
          avgVisitors: 16,
          analyses: 2,
          score: 5.8,
        },
        {
          rank: 6,
          store: 'Pune Store',
          location: 'Pune, Maharashtra',
          totalVisitors: 25,
          avgVisitors: 12,
          analyses: 1,
          score: 5.5,
        },
        {
          rank: 7,
          store: 'Ahmedabad Store',
          location: 'Ahmedabad, Gujarat',
          totalVisitors: 18,
          avgVisitors: 9,
          analyses: 1,
          score: 5.2,
        },
        {
          rank: 8,
          store: 'Kolkata Store',
          location: 'Kolkata, West Bengal',
          totalVisitors: 15,
          avgVisitors: 8,
          analyses: 1,
          score: 4.9,
        },
      ];
    } catch (error) {
      console.error('Get store comparison data failed:', error);
      throw error;
    }
  }

  // Get detector info
  async getDetectorInfo() {
    try {
      const response = await fetch(`${this.baseUrl}/detector/info`);
      if (!response.ok) {
        throw new Error(`HTTP error! status: ${response.status}`);
      }
      return await response.json();
    } catch (error) {
      console.error('Get detector info failed:', error);
      throw error;
    }
  }

  // Get performance stats
  async getPerformance() {
    try {
      const response = await fetch(`${this.baseUrl}/performance`);
      if (!response.ok) {
        throw new Error(`HTTP error! status: ${response.status}`);
      }
      return await response.json();
    } catch (error) {
      console.error('Get performance failed:', error);
      throw error;
    }
  }

  // Real-time frame analysis
  async realtimeAnalyze(request: ImageAnalysisRequest): Promise<ImageAnalysisResponse> {
    try {
      const response = await fetch(`${this.baseUrl}/realtime/analyze`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({
          image: request.image,
          confidence_threshold: request.confidence_threshold
        }),
      });

      if (!response.ok) {
        throw new Error(`HTTP error! status: ${response.status}`);
      }

      return await response.json();
    } catch (error) {
      console.error('Real-time analysis failed:', error);
      throw error;
    }
  }

  // ========== Camera Management Methods ==========

  async getCameras(): Promise<{ cameras: CameraConfig[], total: number }> {
    try {
      const response = await fetch(`${this.baseUrl}/cameras`);
      if (!response.ok) {
        throw new Error(`HTTP error! status: ${response.status}`);
      }
      return await response.json();
    } catch (error) {
      console.error('Get cameras failed:', error);
      throw error;
    }
  }

  async addCamera(config: Omit<CameraConfig, 'id' | 'created_at'>): Promise<{ camera: CameraConfig, status: CameraStatus }> {
    try {
      const response = await fetch(`${this.baseUrl}/cameras`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(config),
      });
      if (!response.ok) {
        throw new Error(`HTTP error! status: ${response.status}`);
      }
      return await response.json();
    } catch (error) {
      console.error('Add camera failed:', error);
      throw error;
    }
  }

  async updateCamera(id: string, updates: Partial<CameraConfig>): Promise<{ camera: CameraConfig, status: CameraStatus }> {
    try {
      const response = await fetch(`${this.baseUrl}/cameras/${id}`, {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(updates),
      });
      if (!response.ok) {
        throw new Error(`HTTP error! status: ${response.status}`);
      }
      return await response.json();
    } catch (error) {
      console.error('Update camera failed:', error);
      throw error;
    }
  }

  async deleteCamera(id: string): Promise<void> {
    try {
      const response = await fetch(`${this.baseUrl}/cameras/${id}`, {
        method: 'DELETE',
      });
      if (!response.ok) {
        throw new Error(`HTTP error! status: ${response.status}`);
      }
    } catch (error) {
      console.error('Delete camera failed:', error);
      throw error;
    }
  }

  async getCameraStatus(id: string): Promise<CameraStatus> {
    try {
      const response = await fetch(`${this.baseUrl}/cameras/${id}/status`);
      if (!response.ok) {
        throw new Error(`HTTP error! status: ${response.status}`);
      }
      return await response.json();
    } catch (error) {
      console.error('Get camera status failed:', error);
      throw error;
    }
  }

  async discoverCameras(timeout: number = 5): Promise<{ discovered: DiscoveredCamera[], count: number }> {
    try {
      const response = await fetch(`${this.baseUrl}/cameras/discover`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ timeout }),
      });
      if (!response.ok) {
        throw new Error(`HTTP error! status: ${response.status}`);
      }
      return await response.json();
    } catch (error) {
      console.error('Discover cameras failed:', error);
      throw error;
    }
  }

  async testCameraConnection(rtspUrl: string): Promise<{ success: boolean, message: string }> {
    try {
      const response = await fetch(`${this.baseUrl}/cameras/test-connection`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ rtsp_url: rtspUrl }),
      });
      if (!response.ok) {
        throw new Error(`HTTP error! status: ${response.status}`);
      }
      return await response.json();
    } catch (error) {
      console.error('Test camera connection failed:', error);
      throw error;
    }
  }

  getCameraStreamUrl(cameraId: string): string {
    return `${this.baseUrl}/cameras/${cameraId}/stream`;
  }

  getCameraSnapshotUrl(cameraId: string): string {
    return `${this.baseUrl}/cameras/${cameraId}/snapshot`;
  }
}

export const apiService = new ApiService();