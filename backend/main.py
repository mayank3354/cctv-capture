#!/usr/bin/env python3
"""
FastAPI Backend for CCTV Stores Analytics
Simplified standalone version with DeepFace MTCNN detector
"""

from fastapi import FastAPI, HTTPException
from fastapi import UploadFile, File, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse
from fastapi import WebSocket, WebSocketDisconnect
import cv2
import numpy as np
import io
from PIL import Image
import logging
import base64
from datetime import datetime
from pydantic import BaseModel
from typing import List, Optional, Dict, Tuple
import os
import uuid
import asyncio
import threading

from deepface_detector import DeepFaceMTCNNDetector, FaceTracker
from insightface_detector import InsightFaceDetector
from image_annotation import draw_face_detection_results, draw_detection_summary, annotate_video_frame
from people_counter import PeopleCounter
from camera_manager import camera_manager, CameraConfig, RTSPCamera
from onvif_discovery import discover_onvif_cameras, get_rtsp_url_template, test_rtsp_connection

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="CCTV Stores Analytics API",
    description="Face detection and analytics using DeepFace MTCNN",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://localhost:3001",
        "http://127.0.0.1:3000",
        "http://127.0.0.1:3001",
        "http://localhost:5173", # Added for Vite development server
        "*"  # Allow all for development
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize detectors
detector = DeepFaceMTCNNDetector()  # Global detector for legacy endpoints
people_counter = PeopleCounter()
logger.info("Initializing DeepFace MTCNN detector...")
if detector.initialize():
    logger.info("✅ Detector initialized successfully")
    # Warmup detector
    logger.info("Warming up detector...")
    detector.warmup()
else:
    logger.error("❌ Failed to initialize detector")

# Detector factory function
def create_detector(model_name: str = 'deepface'):
    """
    Factory function to create face detectors based on model name
    
    Args:
        model_name: 'deepface' or 'insightface'
        
    Returns:
        Initialized detector instance
    """
    if model_name.lower() == 'insightface':
        logger.info("Creating InsightFace detector...")
        detector_instance = InsightFaceDetector(model_pack='buffalo_l', det_size=(640, 640))
    else:
        logger.info("Creating DeepFace MTCNN detector...")
        detector_instance = DeepFaceMTCNNDetector()
    
    if detector_instance.initialize():
        logger.info(f"✅ {model_name} detector initialized successfully")
        # Warmup detector
        logger.info(f"Warming up {model_name} detector...")
        detector_instance.warmup()
        return detector_instance
    else:
        logger.error(f"❌ Failed to initialize {model_name} detector")
        raise RuntimeError(f"Failed to initialize {model_name} detector")

# Pydantic models
class ImageAnalysisRequest(BaseModel):
    image: str  # Base64 encoded image
    confidence_threshold: float = 0.7
    return_annotated_image: bool = False

class RealTimeAnalysisRequest(BaseModel):
    image: str  # Base64 encoded image
    confidence_threshold: float = 0.7

class DetectionResponse(BaseModel):
    face_id: int
    bounding_box: dict
    age: dict
    gender: dict
    overall_confidence: float

class RealTimeAnalysisResponse(BaseModel):
    timestamp: str
    image_info: dict
    detection_count: int
    confidence_threshold: float
    detections: List[DetectionResponse]
    analytics: dict

class VideoJobCreateResponse(BaseModel):
    job_id: str
    status: str

class PeopleJobCreateResponse(BaseModel):
    job_id: str
    status: str

class VideoJobStatusResponse(BaseModel):
    job_id: str
    status: str
    progress: float
    message: Optional[str] = None
    analytics: Optional[dict] = None

class PeopleJobStatusResponse(BaseModel):
    job_id: str
    status: str
    progress: float
    message: Optional[str] = None
    analytics: Optional[dict] = None

class VideoJobResultResponse(BaseModel):
    job_id: str
    status: str
    analytics: dict
    annotated_video_path: Optional[str]

class PeopleJobResultResponse(BaseModel):
    job_id: str
    status: str
    analytics: dict
    annotated_video_path: Optional[str]

# WebSocket connection management
active_connections: Dict[str, WebSocket] = {}

# Simple in-memory job store
JOBS: Dict[str, dict] = {}
TMP_DIR = os.path.join(os.path.dirname(__file__), "tmp")
os.makedirs(TMP_DIR, exist_ok=True)
PEOPLE_TMP_DIR = os.path.join(TMP_DIR, "people")
os.makedirs(PEOPLE_TMP_DIR, exist_ok=True)
PEOPLE_JOBS: Dict[str, dict] = {}

def parse_line_param(line_param: Optional[str]) -> Optional[List[Tuple[int, int]]]:
    """
    Parse a line definition from a comma-separated string: x1,y1,x2,y2.

    Returns:
        A list of two (x, y) tuples if parsing succeeds, otherwise None.
        When None is returned, the PeopleCounter will fall back to its
        internal default counting line.
    """
    if not line_param:
        return None
    try:
        parts = [int(float(x.strip())) for x in line_param.split(",")]
        if len(parts) != 4:
            return None
        # Ignore degenerate lines where both points are identical
        if parts[0] == parts[2] and parts[1] == parts[3]:
            return None
        return [(parts[0], parts[1]), (parts[2], parts[3])]
    except Exception:
        return None


class ConnectionManager:
    def __init__(self):
        self.active_connections: Dict[str, WebSocket] = {}

    async def connect(self, websocket: WebSocket, job_id: str):
        await websocket.accept()
        self.active_connections[job_id] = websocket
        logger.info(f"WebSocket connected for job {job_id}")

    def disconnect(self, job_id: str):
        if job_id in self.active_connections:
            del self.active_connections[job_id]
            logger.info(f"WebSocket disconnected for job {job_id}")

    async def send_personal_message(self, message: str, job_id: str):
        if job_id in self.active_connections:
            try:
                await self.active_connections[job_id].send_text(message)
            except:
                # Remove connection if sending fails
                self.disconnect(job_id)

manager = ConnectionManager()

@app.websocket("/ws/{job_id}")
async def websocket_endpoint(websocket: WebSocket, job_id: str):
    await manager.connect(websocket, job_id)
    try:
        while True:
            # Keep the connection alive
            data = await websocket.receive_text()
            # Optionally handle client messages for heartbeat or other commands
            if data == "ping":
                await websocket.send_text("pong")
    except WebSocketDisconnect:
        manager.disconnect(job_id)


@app.get("/")
async def root():
    """Root endpoint with API information"""
    return {
        "message": "CCTV Stores Analytics API",
        "version": "1.0.0",
        "detector": "DeepFace MTCNN",
        "endpoints": {
            "GET /": "API information",
            "GET /health": "Health check",
            "POST /analyze": "Analyze base64 image for face detection",
            "POST /analyze/file": "Analyze uploaded image file",
            "POST /analyze/batch": "Analyze multiple images in batch",
            "POST /video/upload": "Upload and process video file",
            "GET /video/status/{job_id}": "Get video processing status",
            "GET /video/result/{job_id}": "Get video processing results",
            "GET /video/download/{job_id}": "Download annotated video",
            "DELETE /video/cleanup": "Cleanup old jobs and temporary files",
            "GET /detector/info": "Get detector information",
            "GET /performance": "Get performance statistics",
            "POST /realtime/analyze": "Analyze single frame in real-time",
            "WS /ws/{job_id}": "WebSocket for real-time updates",
            "POST /people/upload": "Upload video for people entry/exit counting",
            "GET /people/status/{job_id}": "Get people counting job status",
            "GET /people/result/{job_id}": "Get people counting job result",
            "GET /people/download/{job_id}": "Download annotated people counting video"
        }
    }

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    is_ready = detector.is_ready()
    performance = detector.get_performance_stats()
    
    return {
        "status": "healthy" if is_ready else "initializing",
        "timestamp": datetime.now().isoformat(),
        "detector": {
            "name": detector.name,
            "initialized": detector.initialized,
            "ready": is_ready,
            "performance": performance
        }
    }

@app.get("/detector/info")
async def detector_info():
    """Get detector information"""
    return {
        "detector": detector.get_model_info(),
        "performance": detector.get_performance_stats()
    }

@app.post("/analyze")
async def analyze_image(request: ImageAnalysisRequest):
    """
    Analyze base64 encoded image for face detection
    
    Args:
        request: JSON request containing base64 image data
    
    Returns:
        JSON response with detection results
    """
    try:
        # Decode base64 image
        try:
            if request.image.startswith('data:image'):
                image_data = base64.b64decode(request.image.split(',')[1])
            else:
                image_data = base64.b64decode(request.image)
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Invalid base64 image data: {str(e)}")
        
        # Process image
        image = Image.open(io.BytesIO(image_data))
        
        # Convert PIL to OpenCV format
        frame = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
        
        # Detect faces
        if not detector.is_ready():
            raise HTTPException(status_code=503, detail="Detector not ready")
        
        detection_results = detector.detect_faces(frame)
        
        # Convert DetectionResult objects to dictionaries
        results = [result.to_dict() for result in detection_results]
        
        # Filter by confidence threshold
        filtered_results = [
            r for r in results 
            if r['confidence'] >= request.confidence_threshold
        ]
        
        # Prepare response
        response_data = {
            "timestamp": datetime.now().isoformat(),
            "image_info": {
                "width": frame.shape[1],
                "height": frame.shape[0],
                "channels": frame.shape[2] if len(frame.shape) > 2 else 1
            },
            "detection_count": len(filtered_results),
            "confidence_threshold": request.confidence_threshold,
            "detections": []
        }
        
        # Process each detection
        for i, result in enumerate(filtered_results):
            detection = {
                "face_id": i + 1,
                "bounding_box": {
                    "x": int(result['bbox'][0]),
                    "y": int(result['bbox'][1]),
                    "width": int(result['bbox'][2]),
                    "height": int(result['bbox'][3])
                },
                "age": {
                    "range": result['age'],
                    "confidence": float(result['confidence'])
                },
                "gender": {
                    "prediction": result['gender'],
                    "confidence": float(result['confidence'])
                },
                "overall_confidence": float(result['confidence'])
            }
            response_data["detections"].append(detection)
        
        # Calculate analytics
        analytics = {
            "totalFaces": len(filtered_results),
            "ageDistribution": {},
            "genderDistribution": {"male": 0, "female": 0},
            "averageFaces": len(filtered_results)
        }
        
        for result in filtered_results:
            age = result['age']
            gender = result['gender'].lower()
            
            if age not in analytics["ageDistribution"]:
                analytics["ageDistribution"][age] = 0
            analytics["ageDistribution"][age] += 1
            
            if 'male' in gender and 'female' not in gender:
                analytics["genderDistribution"]["male"] += 1
            elif 'female' in gender:
                analytics["genderDistribution"]["female"] += 1
        
        response_data["analytics"] = analytics
        
        # Add annotated image if requested
        if request.return_annotated_image:
            try:
                # Convert filtered_results to format expected by annotation function
                faces_for_annotation = []
                for result in filtered_results:
                    faces_for_annotation.append({
                        'bounding_box': {
                            'x': int(result['bbox'][0]),
                            'y': int(result['bbox'][1]),
                            'width': int(result['bbox'][2]),
                            'height': int(result['bbox'][3])
                        },
                        'age': result['age'],
                        'gender': result['gender'],
                        'confidence': result['confidence']
                    })
                
                # Draw face detections
                annotated_frame = draw_face_detection_results(frame, faces_for_annotation)
                
                # Add detection summary
                annotated_frame = draw_detection_summary(
                    annotated_frame,
                    len(filtered_results),
                    analytics
                )
                
                # Convert annotated image to base64
                _, buffer = cv2.imencode('.jpg', annotated_frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
                annotated_base64 = base64.b64encode(buffer).decode('utf-8')
                response_data['annotated_image_base64'] = annotated_base64
                
            except Exception as e:
                logger.error(f"Error creating annotated image: {e}", exc_info=True)
        
        return JSONResponse(content=response_data)
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error processing image: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Error processing image: {str(e)}")

@app.post("/analyze/file")
async def analyze_image_file(
    file: UploadFile = File(...),
    confidence_threshold: float = 0.7,
    return_annotated_image: bool = False
):
    """
    Analyze uploaded image file for age and gender detection
    
    Args:
        file: Uploaded image file
        confidence_threshold: Minimum confidence for detections (0.1-1.0)
        return_annotated_image: Whether to return annotated image
    
    Returns:
        JSON response with detection results
    """
    try:
        # Validate file type
        if file.content_type and not file.content_type.startswith('image/'):
            raise HTTPException(status_code=400, detail="File must be an image")
        
        # Read image data
        image_data = await file.read()
        
        # Process image
        image = Image.open(io.BytesIO(image_data))
        
        # Convert PIL to OpenCV format
        frame = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
        
        # Detect faces
        if not detector.is_ready():
            raise HTTPException(status_code=503, detail="Detector not ready")
        
        detection_results = detector.detect_faces(frame)
        
        # Convert DetectionResult objects to dictionaries
        results = [result.to_dict() for result in detection_results]
        
        # Filter by confidence threshold
        filtered_results = [
            r for r in results 
            if r['confidence'] >= confidence_threshold
        ]
        
        # Prepare response
        response_data = {
            "timestamp": datetime.now().isoformat(),
            "filename": file.filename,
            "image_info": {
                "width": frame.shape[1],
                "height": frame.shape[0],
                "channels": frame.shape[2] if len(frame.shape) > 2 else 1
            },
            "detection_count": len(filtered_results),
            "confidence_threshold": confidence_threshold,
            "detections": []
        }
        
        # Process each detection
        for i, result in enumerate(filtered_results):
            detection = {
                "face_id": i + 1,
                "bounding_box": {
                    "x": int(result['bbox'][0]),
                    "y": int(result['bbox'][1]),
                    "width": int(result['bbox'][2]),
                    "height": int(result['bbox'][3])
                },
                "age": {
                    "range": result['age'],
                    "confidence": float(result['confidence'])
                },
                "gender": {
                    "prediction": result['gender'],
                    "confidence": float(result['confidence'])
                },
                "overall_confidence": float(result['confidence'])
            }
            response_data["detections"].append(detection)
        
        # Calculate analytics
        analytics = {
            "totalFaces": len(filtered_results),
            "ageDistribution": {},
            "genderDistribution": {"male": 0, "female": 0},
            "averageFaces": len(filtered_results)
        }
        
        for result in filtered_results:
            age = str(result['age'])
            gender = result['gender'].lower()
            
            if age not in analytics["ageDistribution"]:
                analytics["ageDistribution"][age] = 0
            analytics["ageDistribution"][age] += 1
            
            if 'male' in gender and 'female' not in gender:
                analytics["genderDistribution"]["male"] += 1
            elif 'female' in gender:
                analytics["genderDistribution"]["female"] += 1
        
        response_data["analytics"] = analytics
        
        # Add annotated image if requested
        if return_annotated_image:
            try:
                # Convert filtered_results to format expected by annotation function
                faces_for_annotation = []
                for result in filtered_results:
                    faces_for_annotation.append({
                        'bounding_box': {
                            'x': int(result['bbox'][0]),
                            'y': int(result['bbox'][1]),
                            'width': int(result['bbox'][2]),
                            'height': int(result['bbox'][3])
                        },
                        'age': result['age'],
                        'gender': result['gender'],
                        'confidence': result['confidence']
                    })
                
                # Draw face detections
                annotated_frame = draw_face_detection_results(frame, faces_for_annotation)
                
                # Add detection summary
                annotated_frame = draw_detection_summary(
                    annotated_frame,
                    len(filtered_results),
                    analytics
                )
                
                # Convert annotated image to base64
                _, buffer = cv2.imencode('.jpg', annotated_frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
                annotated_base64 = base64.b64encode(buffer).decode('utf-8')
                response_data['annotated_image_base64'] = annotated_base64
                
            except Exception as e:
                logger.error(f"Error creating annotated image: {e}", exc_info=True)
        
        return JSONResponse(content=response_data)
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error processing image file: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Error processing image file: {str(e)}")

@app.post("/analyze/batch")
async def analyze_batch(
    files: List[UploadFile] = File(...),
    confidence_threshold: float = 0.7,
    return_annotated_images: bool = False
):
    """
    Analyze multiple images in batch
    
    Args:
        files: List of uploaded image files (max 10)
        confidence_threshold: Minimum confidence for detections
        return_annotated_images: Whether to return annotated images
    
    Returns:
        JSON response with batch detection results
    """
    try:
        if len(files) > 10:  # Limit batch size
            raise HTTPException(status_code=400, detail="Maximum 10 images per batch")
        
        if not detector.is_ready():
            raise HTTPException(status_code=503, detail="Detector not ready")
        
        batch_results = []
        
        for file in files:
            try:
                # Validate file type
                if file.content_type and not file.content_type.startswith('image/'):
                    batch_results.append({
                        "filename": file.filename,
                        "error": "File must be an image",
                        "detection_count": 0
                    })
                    continue
                
                # Process each image
                image_data = await file.read()
                image = Image.open(io.BytesIO(image_data))
                frame = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
                
                # Detect faces
                detection_results = detector.detect_faces(frame)
                results = [result.to_dict() for result in detection_results]
                
                filtered_results = [
                    r for r in results 
                    if r['confidence'] >= confidence_threshold
                ]
                
                # Calculate analytics for this image
                image_analytics = {
                    "totalFaces": len(filtered_results),
                    "ageDistribution": {},
                    "genderDistribution": {"male": 0, "female": 0}
                }
                
                for r in filtered_results:
                    age = str(r.get('age', 'N/A'))
                    gender = (r.get('gender') or '').lower()
                    
                    if age not in image_analytics["ageDistribution"]:
                        image_analytics["ageDistribution"][age] = 0
                    image_analytics["ageDistribution"][age] += 1
                    
                    if 'male' in gender and 'female' not in gender:
                        image_analytics["genderDistribution"]["male"] += 1
                    elif 'female' in gender:
                        image_analytics["genderDistribution"]["female"] += 1
                
                # Prepare result
                result_entry = {
                    "filename": file.filename,
                    "detection_count": len(filtered_results),
                    "detections": [
                        {
                            "face_id": i + 1,
                            "bounding_box": {
                                "x": int(r['bbox'][0]),
                                "y": int(r['bbox'][1]),
                                "width": int(r['bbox'][2]),
                                "height": int(r['bbox'][3])
                            },
                            "age": {"range": r['age'], "confidence": float(r['confidence'])},
                            "gender": {"prediction": r['gender'], "confidence": float(r['confidence'])},
                            "overall_confidence": float(r['confidence'])
                        }
                        for i, r in enumerate(filtered_results)
                    ],
                    "analytics": image_analytics
                }
                
                # Add annotated image if requested
                if return_annotated_images and filtered_results:
                    try:
                        faces_for_annotation = []
                        for r in filtered_results:
                            faces_for_annotation.append({
                                'bounding_box': {
                                    'x': int(r['bbox'][0]),
                                    'y': int(r['bbox'][1]),
                                    'width': int(r['bbox'][2]),
                                    'height': int(r['bbox'][3])
                                },
                                'age': r['age'],
                                'gender': r['gender'],
                                'confidence': r['confidence']
                            })
                        
                        annotated_frame = draw_face_detection_results(frame, faces_for_annotation)
                        annotated_frame = draw_detection_summary(
                            annotated_frame,
                            len(filtered_results),
                            image_analytics
                        )
                        
                        _, buffer = cv2.imencode('.jpg', annotated_frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
                        annotated_base64 = base64.b64encode(buffer).decode('utf-8')
                        result_entry['annotated_image_base64'] = annotated_base64
                        
                    except Exception as e:
                        logger.error(f"Error creating annotated image for {file.filename}: {e}")
                
                batch_results.append(result_entry)
                
            except Exception as e:
                logger.error(f"Error processing {file.filename}: {e}")
                batch_results.append({
                    "filename": file.filename,
                    "error": str(e),
                    "detection_count": 0
                })
        
        # Calculate overall analytics
        overall_analytics = {
            "totalFaces": sum(r.get("detection_count", 0) for r in batch_results),
            "ageDistribution": {},
            "genderDistribution": {"male": 0, "female": 0},
            "totalImages": len(files),
            "successfulImages": len([r for r in batch_results if "error" not in r])
        }
        
        for result in batch_results:
            if "analytics" in result:
                analytics = result["analytics"]
                # Merge age distribution
                for age, count in analytics.get("ageDistribution", {}).items():
                    overall_analytics["ageDistribution"][age] = \
                        overall_analytics["ageDistribution"].get(age, 0) + count
                
                # Merge gender distribution
                gender_dist = analytics.get("genderDistribution", {})
                overall_analytics["genderDistribution"]["male"] += gender_dist.get("male", 0)
                overall_analytics["genderDistribution"]["female"] += gender_dist.get("female", 0)
        
        return {
            "timestamp": datetime.now().isoformat(),
            "batch_size": len(files),
            "confidence_threshold": confidence_threshold,
            "overall_analytics": overall_analytics,
            "results": batch_results
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error processing batch: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Error processing batch: {str(e)}")

@app.get("/performance")
async def get_performance():
    """Get detector performance statistics"""
    return {
        "performance": detector.get_performance_stats(),
        "timestamp": datetime.now().isoformat()
    }

@app.post("/realtime/analyze", response_model=RealTimeAnalysisResponse)
async def realtime_analyze(request: RealTimeAnalysisRequest):
    """
    Real-time frame analysis for live camera feeds
    This endpoint is optimized for quick processing of individual frames
    """
    try:
        # Decode base64 image
        try:
            if request.image.startswith('data:image'):
                image_data = base64.b64decode(request.image.split(',')[1])
            else:
                image_data = base64.b64decode(request.image)
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Invalid base64 image data: {str(e)}")
        
        # Process image
        image = Image.open(io.BytesIO(image_data))
        
        # Convert PIL to OpenCV format
        frame = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
        
        # Detect faces
        if not detector.is_ready():
            raise HTTPException(status_code=503, detail="Detector not ready")
        
        detection_results = detector.detect_faces(frame)
        
        # Convert DetectionResult objects to dictionaries
        results = [result.to_dict() for result in detection_results]
        
        # Filter by confidence threshold
        filtered_results = [
            r for r in results 
            if r['confidence'] >= request.confidence_threshold
        ]
        
        # Prepare response
        response_data = {
            "timestamp": datetime.now().isoformat(),
            "image_info": {
                "width": frame.shape[1],
                "height": frame.shape[0],
                "channels": frame.shape[2] if len(frame.shape) > 2 else 1
            },
            "detection_count": len(filtered_results),
            "confidence_threshold": request.confidence_threshold,
            "detections": []
        }
        
        # Process each detection
        for i, result in enumerate(filtered_results):
            detection = {
                "face_id": i + 1,
                "bounding_box": {
                    "x": int(result['bbox'][0]),
                    "y": int(result['bbox'][1]),
                    "width": int(result['bbox'][2]),
                    "height": int(result['bbox'][3])
                },
                "age": {
                    "range": result['age'],
                    "confidence": float(result['confidence'])
                },
                "gender": {
                    "prediction": result['gender'],
                    "confidence": float(result['confidence'])
                },
                "overall_confidence": float(result['confidence'])
            }
            response_data["detections"].append(detection)
        
        # Calculate analytics
        analytics = {
            "totalFaces": len(filtered_results),
            "ageDistribution": {},
            "genderDistribution": {"male": 0, "female": 0},
            "averageFaces": len(filtered_results)
        }
        
        for result in filtered_results:
            age = result['age']
            gender = result['gender'].lower()
            
            if age not in analytics["ageDistribution"]:
                analytics["ageDistribution"][age] = 0
            analytics["ageDistribution"][age] += 1
            
            if 'male' in gender and 'female' not in gender:
                analytics["genderDistribution"]["male"] += 1
            elif 'female' in gender:
                analytics["genderDistribution"]["female"] += 1
        
        response_data["analytics"] = analytics
        
        return response_data
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error processing real-time frame: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Error processing frame: {str(e)}")

def _process_video_job(
    job_id: str,
    input_path: str,
    confidence_threshold: float = 0.7,
    return_annotated: bool = True,
    frame_stride: int = 1,
    model: str = 'deepface',
):
    """
    Process video file with face detection and annotation
    
    Args:
        job_id: Unique job identifier
        input_path: Path to input video file
        confidence_threshold: Minimum confidence for detections
        return_annotated: Whether to generate annotated video
    """
    try:
        job = JOBS[job_id]
        job["status"] = "processing"
        
        # Send initial status update
        queue_websocket_update(job_id, {
            "status": "processing",
            "progress": 0.0,
            "message": "Starting video processing"
        })
        
        cap = cv2.VideoCapture(input_path)
        if not cap.isOpened():
            JOBS[job_id].update(status="error", message="Failed to open video")
            queue_websocket_update(job_id, {
                "status": "error",
                "message": "Failed to open video"
            })
            return

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 360)

        out_path = os.path.join(TMP_DIR, f"{job_id}_annotated.mp4") if return_annotated else None
        if return_annotated:
            # Use H.264 codec for better compatibility
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(out_path, fourcc, fps, (width, height))
            if not writer.isOpened():
                logger.warning("Failed to open video writer, trying alternative codec")
                fourcc = cv2.VideoWriter_fourcc(*"XVID")
                writer = cv2.VideoWriter(out_path, fourcc, fps, (width, height))
        else:
            writer = None

        # Create detector based on model selection
        try:
            detector_instance = create_detector(model)
        except Exception as e:
            logger.error(f"Failed to create detector: {e}")
            JOBS[job_id].update(status="error", message=f"Failed to initialize {model} detector")
            queue_websocket_update(job_id, {
                "status": "error",
                "message": f"Failed to initialize {model} detector"
            })
            cap.release()
            return
        
        # Decide how densely to sample frames:
        # - If caller passes frame_stride > 1, honor it.
        # - Otherwise, automatically derive a stride so we process at most ~60 frames,
        #   similar to people counting (good trade-off between speed and accuracy).
        if frame_stride and frame_stride > 1:
            sample_stride = frame_stride
        else:
            TARGET_MAX_SAMPLES = 60
            if total_frames > 0:
                sample_stride = max(1, total_frames // TARGET_MAX_SAMPLES)
            else:
                sample_stride = 1

        # Initialize face tracker
        # Use embeddings for InsightFace (more accurate), spatial for DeepFace
        # Higher thresholds = more conservative = fewer duplicate IDs
        use_embeddings = (model.lower() == 'insightface')
        face_tracker = FaceTracker(
            iou_threshold=0.5,  # Higher threshold (0.5 instead of 0.3) - requires more overlap to match
            max_frames_missing=15,  # Shorter memory (15 frames instead of 30)
            embedding_threshold=0.6,  # Higher similarity required for embedding match
            use_embeddings=use_embeddings
        )
        
        analytics = {
            "totalFaces": 0,
            "ageDistribution": {},
            "genderDistribution": {"male": 0, "female": 0},
            "averageFaces": 0,
            "processedFrames": 0,
            "frame_stride": sample_stride,
        }

        frame_idx = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_idx += 1
            
            # Skip frames if stride > 1 (for performance)
            if frame_idx % sample_stride != 0:
                if writer is not None:
                    writer.write(frame)  # Write original frame
                continue

            if not detector_instance.is_ready():
                JOBS[job_id].update(status="error", message="Detector not ready")
                queue_websocket_update(job_id, {
                    "status": "error",
                    "message": "Detector not ready"
                })
                break

            # Use face detection with embeddings if InsightFace, otherwise simple detection
            try:
                if use_embeddings and hasattr(detector_instance, 'get_face_embeddings'):
                    # Try to get embeddings for better tracking (InsightFace)
                    try:
                        face_data_list = detector_instance.get_face_embeddings(frame)
                        
                        # Track using embeddings
                        current_frame_faces = []
                        for face_data in face_data_list:
                            if face_data.get('confidence', 0) >= confidence_threshold:
                                face_data['frame_idx'] = frame_idx
                                bbox = face_data['bbox']
                                embedding = face_data.get('embedding')
                                
                                face_id = face_tracker.track_face_with_embedding(
                                    embedding, bbox, face_data
                                )
                                
                                current_frame_faces.append({
                                    'face_id': face_id,
                                    'bbox': bbox,
                                    'age': face_data.get('age', 'Unknown'),
                                    'gender': face_data.get('gender', 'Unknown'),
                                    'confidence': face_data.get('confidence', 0.5)
                                })
                                
                                # Log detected face demographics for debugging
                                if frame_idx % (sample_stride * 10) == 0:  # Log every 10th processed frame
                                    logger.info(f"Frame {frame_idx}: Face ID {face_id} - Age: {face_data.get('age')}, Gender: {face_data.get('gender')}, Confidence: {face_data.get('confidence', 0):.2f}")
                    except Exception as embedding_error:
                        logger.warning(f"Embedding tracking failed, falling back to spatial: {embedding_error}")
                        # Fallback to simple detection
                        detection_results = detector_instance.detect_faces(frame)
                        results_dict = [r.to_dict() for r in detection_results]
                        filtered = [r for r in results_dict if r.get('confidence', 0) >= confidence_threshold]
                        
                        current_frame_faces = []
                        for result in filtered:
                            bbox = result.get('bbox', [0, 0, 0, 0])
                            face_data = {
                                'bbox': bbox,
                                'age': result.get('age', 'Unknown'),
                                'gender': result.get('gender', 'Unknown'),
                                'confidence': result.get('confidence', 0.5),
                                'frame_idx': frame_idx
                            }
                            face_id = face_tracker.track_face_spatial(bbox, face_data)
                            current_frame_faces.append({
                                'face_id': face_id,
                                'bbox': bbox,
                                'age': face_data['age'],
                                'gender': face_data['gender'],
                                'confidence': face_data['confidence']
                            })
                            
                            # Log detected face demographics for debugging
                            if frame_idx % (sample_stride * 10) == 0:  # Log every 10th processed frame
                                logger.info(f"Frame {frame_idx}: Face ID {face_id} (fallback) - Age: {face_data['age']}, Gender: {face_data['gender']}, Confidence: {face_data['confidence']:.2f}")
                        
                        # Log detected face demographics for debugging
                        if frame_idx % (sample_stride * 10) == 0:  # Log every 10th processed frame
                            logger.info(f"Frame {frame_idx}: Face ID {face_id} - Age: {face_data['age']}, Gender: {face_data['gender']}, Confidence: {face_data['confidence']:.2f}")
                else:
                    # Simple spatial tracking for DeepFace
                    detection_results = detector_instance.detect_faces(frame)
                    results_dict = [r.to_dict() for r in detection_results]
                    filtered = [r for r in results_dict if r.get('confidence', 0) >= confidence_threshold]
                
                # Track unique faces using spatial overlap (simpler and more reliable)
                current_frame_faces = []
                for result in filtered:
                    bbox = result.get('bbox', [0, 0, 0, 0])
                    age = result.get('age', 'Unknown')
                    gender = result.get('gender', 'Unknown')
                    confidence = result.get('confidence', 0.5)
                    
                    # Create face data for tracking
                    face_data = {
                        'bbox': bbox,
                        'age': age,
                        'gender': gender,
                        'confidence': confidence,
                        'frame_idx': frame_idx
                    }
                    
                    # Track using spatial overlap
                    face_id = face_tracker.track_face_spatial(bbox, face_data)
                    
                    current_frame_faces.append({
                        'face_id': face_id,
                        'bbox': bbox,
                        'age': age,
                        'gender': gender,
                        'confidence': confidence
                    })
                    
            except Exception as e:
                logger.error(f"Face detection failed for frame {frame_idx}: {e}")
                current_frame_faces = []

            analytics["processedFrames"] += 1

            # Annotate frame if writer is available
            if writer is not None:
                if current_frame_faces:
                    # Prepare detections for annotation with face IDs
                    timestamp = frame_idx / fps if fps > 0 else 0
                    faces_for_annotation = []
                    for face in current_frame_faces:
                        bbox = face['bbox']
                        faces_for_annotation.append({
                            'bounding_box': {
                                'x': int(bbox[0]),
                                'y': int(bbox[1]),
                                'width': int(bbox[2]),
                                'height': int(bbox[3])
                            },
                            'age': face['age'],
                            'gender': face['gender'],
                            'confidence': face['confidence'],
                            'face_id': face['face_id']
                        })
                    
                    # Draw face detections with IDs
                    annotated_frame = draw_face_detection_results(frame, faces_for_annotation)
                    
                    # Add face IDs on bounding boxes
                    for face in faces_for_annotation:
                        bbox = face['bounding_box']
                        x, y = bbox['x'], bbox['y']
                        face_id = face.get('face_id', '?')
                        cv2.putText(
                            annotated_frame,
                            f"ID:{face_id}",
                            (x, y - 10),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.5,
                            (0, 255, 255),  # Yellow for face IDs
                            2
                        )
                    
                    # Add frame info overlay
                    info_text = f"Frame {frame_idx} | t={timestamp:.2f}s"
                    cv2.putText(
                        annotated_frame,
                        info_text,
                        (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (255, 255, 255),
                        2
                    )
                    
                    # Add unique faces count
                    unique_count = len(face_tracker.tracked_faces)
                    count_text = f"Unique Faces: {unique_count} | This Frame: {len(current_frame_faces)}"
                    cv2.putText(
                        annotated_frame,
                        count_text,
                        (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (255, 255, 255),
                        2
                    )
                    
                    writer.write(annotated_frame)
                else:
                    # No detections, write original frame
                    writer.write(frame)

            # Update progress and send real-time update every few frames
            if total_frames > 0:
                progress = min(99.0, 100.0 * frame_idx / total_frames)
                JOBS[job_id]["progress"] = progress
                
                # Send real-time update every 10 frames to avoid too many messages
                if frame_idx % 10 == 0:
                    queue_websocket_update(job_id, {
                        "status": "processing",
                        "progress": progress,
                        "message": f"Processing frame {frame_idx}/{total_frames}",
                        "current_frame": frame_idx,
                        "total_frames": total_frames,
                        "faces_in_frame": len(current_frame_faces),
                        "timestamp": datetime.now().isoformat()
                    })
                
                logger.info(f"Job {job_id}: Processed {frame_idx}/{total_frames} frames ({progress:.1f}%)")

        cap.release()
        if writer is not None:
            writer.release()
            logger.info(f"Annotated video saved to: {out_path}")

        # Log all tracked faces before cleanup
        logger.info(f"Total tracked faces before cleanup: {len(face_tracker.tracked_faces)}")
        for fid, fdata in face_tracker.tracked_faces.items():
            ages = fdata.get('ages', [])
            genders = fdata.get('genders', [])
            det_count = fdata.get('detection_count', 0)
            logger.info(f"  Face ID {fid}: {det_count} detections, ages={ages}, genders={genders}")
        
        # Cleanup stale faces before computing analytics
        if hasattr(face_tracker, 'cleanup_stale_faces'):
            face_tracker.cleanup_stale_faces(frame_idx)
            logger.info(f"Cleaned up stale faces, remaining: {len(face_tracker.tracked_faces)}")
        
        # Finalize analytics using face tracker data
        tracker_analytics = face_tracker.get_analytics()
        analytics.update({
            "totalFaces": tracker_analytics["totalFaces"],
            "ageDistribution": tracker_analytics["ageDistribution"],
            "genderDistribution": tracker_analytics["genderDistribution"],
            "averageFaces": tracker_analytics["totalFaces"],  # For unique faces, total = average
            "uniqueFacesList": tracker_analytics["uniqueFacesList"]
        })
        
        # Log final analytics for debugging
        logger.info(f"Final analytics for job {job_id}:")
        logger.info(f"  - Unique faces: {analytics['totalFaces']}")
        logger.info(f"  - Male: {analytics['genderDistribution']['male']}, Female: {analytics['genderDistribution']['female']}")
        logger.info(f"  - Age distribution: {analytics['ageDistribution']}")
        logger.info(f"  - Processed {analytics['processedFrames']} frames with stride {sample_stride}")

        JOBS[job_id].update(status="completed", progress=100.0, analytics=analytics)
        if out_path and os.path.exists(out_path):
            JOBS[job_id]["annotated_video_path"] = out_path
            logger.info(f"Job {job_id} completed successfully")
            
            queue_websocket_update(job_id, {
                "status": "completed",
                "progress": 100.0,
                "analytics": analytics,
                "annotated_video_path": out_path,
                "message": "Video processing completed",
                "timestamp": datetime.now().isoformat()
            })

    except Exception as e:
        logger.exception("Video job processing failed")
        JOBS[job_id].update(status="error", message=str(e))
        queue_websocket_update(job_id, {
            "status": "error",
            "message": str(e),
            "timestamp": datetime.now().isoformat()
        })


def _run_async_update(job_id: str, data: dict):
    """
    Helper function to run async WebSocket update from a thread
    """
    import asyncio
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    try:
        loop.run_until_complete(send_websocket_update(job_id, data))
    finally:
        loop.close()

def queue_websocket_update(job_id: str, data: dict):
    """
    Schedule a websocket update without relying on existing event loops.
    """
    if job_id not in manager.active_connections:
        return
    thread = threading.Thread(target=_run_async_update, args=(job_id, data), daemon=True)
    thread.start()

async def send_websocket_update(job_id: str, data: dict):
    """
    Send real-time updates via WebSocket to connected client
    
    Args:
        job_id: Unique job identifier
        data: Data to send to the client
    """
    import json
    try:
        if job_id in manager.active_connections:
            message = {
                "job_id": job_id,
                "data": data
            }
            await manager.active_connections[job_id].send_text(json.dumps(message))
    except Exception as e:
        logger.error(f"Error sending WebSocket update for job {job_id}: {e}")
        # Disconnect if there's an error
        manager.disconnect(job_id)


@app.post("/video/upload", response_model=VideoJobCreateResponse)
async def upload_video(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    confidence_threshold: float = 0.7,
    return_annotated: bool = True,
    frame_stride: int = 1,
    model: str = 'deepface',  # 'deepface' or 'insightface'
):
    if not file.filename:
        raise HTTPException(status_code=400, detail="Missing filename")
    suffix = os.path.splitext(file.filename)[1].lower()
    if suffix not in [".mp4", ".mov", ".avi", ".mkv", ".webm"]:
        raise HTTPException(status_code=400, detail="Unsupported video format")

    job_id = str(uuid.uuid4())
    input_path = os.path.join(TMP_DIR, f"{job_id}{suffix}")
    with open(input_path, "wb") as f:
        f.write(await file.read())

    JOBS[job_id] = {
        "status": "queued",
        "progress": 0.0,
        "message": None,
        "created_at": datetime.now().isoformat(),
        "input_path": input_path,
    }

    background_tasks.add_task(
        _process_video_job,
        job_id,
        input_path,
        confidence_threshold,
        return_annotated,
        frame_stride,
        model,
    )
    return VideoJobCreateResponse(job_id=job_id, status="queued")


@app.get("/video/status/{job_id}", response_model=VideoJobStatusResponse)
async def get_video_status(job_id: str):
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return VideoJobStatusResponse(
        job_id=job_id,
        status=job.get("status", "unknown"),
        progress=float(job.get("progress", 0.0)),
        message=job.get("message"),
        analytics=job.get("analytics"),
    )


@app.get("/video/result/{job_id}", response_model=VideoJobResultResponse)
async def get_video_result(job_id: str):
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    if job.get("status") != "completed":
        raise HTTPException(status_code=409, detail="Job not completed")
    return VideoJobResultResponse(
        job_id=job_id,
        status=job.get("status"),
        analytics=job.get("analytics") or {},
        annotated_video_path=job.get("annotated_video_path"),
    )


@app.delete("/video/cleanup")
async def cleanup_old_jobs(older_than_hours: int = 24):
    """
    Cleanup old completed/failed jobs and their temporary files
    
    Args:
        older_than_hours: Cleanup jobs older than this many hours (default: 24)
    
    Returns:
        Cleanup statistics
    """
    try:
        from datetime import timedelta
        cutoff_time = datetime.now() - timedelta(hours=older_than_hours)
        
        cleaned_jobs = []
        cleaned_files = 0
        
        for job_id, job in list(JOBS.items()):
            created_at = job.get("created_at")
            if created_at:
                try:
                    job_time = datetime.fromisoformat(created_at.replace('Z', '+00:00'))
                    if job_time < cutoff_time and job.get("status") in ["completed", "error"]:
                        # Delete associated files
                        input_path = job.get("input_path")
                        if input_path and os.path.exists(input_path):
                            os.remove(input_path)
                            cleaned_files += 1
                        
                        annotated_path = job.get("annotated_video_path")
                        if annotated_path and os.path.exists(annotated_path):
                            os.remove(annotated_path)
                            cleaned_files += 1
                        
                        cleaned_jobs.append(job_id)
                        del JOBS[job_id]
                except Exception as e:
                    logger.warning(f"Error cleaning job {job_id}: {e}")
        
        return {
            "status": "success",
            "cleaned_jobs": len(cleaned_jobs),
            "cleaned_files": cleaned_files,
            "remaining_jobs": len(JOBS),
            "timestamp": datetime.now().isoformat()
        }
    except Exception as e:
        logger.error(f"Error cleaning up jobs: {e}")
        raise HTTPException(status_code=500, detail=f"Cleanup error: {str(e)}")

@app.get("/video/download/{job_id}")
async def download_video(job_id: str):
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    path = job.get("annotated_video_path")
    if not path or not os.path.exists(path):
        raise HTTPException(status_code=404, detail="Annotated video not found")
    return FileResponse(path, media_type="video/mp4", filename=os.path.basename(path))


# ----------------------------
# People counting (entry/exit)
# ----------------------------


def _process_people_job(job_id: str, input_path: str, confidence_threshold: float = 0.35, line_param: Optional[str] = None,
                        frame_stride: int = 1, return_annotated: bool = True):
    try:
        PEOPLE_JOBS[job_id]["status"] = "processing"
        PEOPLE_JOBS[job_id]["progress"] = 10.0
        parsed_line = parse_line_param(line_param)

        analytics = people_counter.process_video(
            input_path=input_path,
            out_dir=PEOPLE_TMP_DIR,
            confidence_threshold=confidence_threshold,
            line=parsed_line,
            frame_stride=frame_stride,
            return_annotated=return_annotated,
        )

        PEOPLE_JOBS[job_id].update(
            status="completed",
            progress=100.0,
            analytics=analytics,
            annotated_video_path=analytics.get("annotated_video_path"),
        )
    except Exception as e:
        logger.exception("People counting job failed")
        PEOPLE_JOBS[job_id].update(status="error", message=str(e))


@app.post("/people/upload", response_model=PeopleJobCreateResponse)
async def upload_people(background_tasks: BackgroundTasks, file: UploadFile = File(...),
                        confidence_threshold: float = 0.35,
                        line: Optional[str] = None,
                        frame_stride: int = 1,
                        return_annotated: bool = True):
    if not file.filename:
        raise HTTPException(status_code=400, detail="Missing filename")
    suffix = os.path.splitext(file.filename)[1].lower()
    if suffix not in [".mp4", ".mov", ".avi", ".mkv", ".webm"]:
        raise HTTPException(status_code=400, detail="Unsupported video format")

    job_id = str(uuid.uuid4())
    input_path = os.path.join(PEOPLE_TMP_DIR, f"{job_id}{suffix}")
    with open(input_path, "wb") as f:
        f.write(await file.read())

    PEOPLE_JOBS[job_id] = {
        "status": "queued",
        "progress": 0.0,
        "message": None,
        "created_at": datetime.now().isoformat(),
        "input_path": input_path,
    }

    background_tasks.add_task(_process_people_job, job_id, input_path, confidence_threshold, line, frame_stride, return_annotated)
    return PeopleJobCreateResponse(job_id=job_id, status="queued")


@app.get("/people/status/{job_id}", response_model=PeopleJobStatusResponse)
async def get_people_status(job_id: str):
    job = PEOPLE_JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return PeopleJobStatusResponse(
        job_id=job_id,
        status=job.get("status", "unknown"),
        progress=float(job.get("progress", 0.0)),
        message=job.get("message"),
        analytics=job.get("analytics"),
    )


@app.get("/people/result/{job_id}", response_model=PeopleJobResultResponse)
async def get_people_result(job_id: str):
    job = PEOPLE_JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    if job.get("status") != "completed":
        raise HTTPException(status_code=409, detail="Job not completed")
    return PeopleJobResultResponse(
        job_id=job_id,
        status=job.get("status"),
        analytics=job.get("analytics") or {},
        annotated_video_path=job.get("annotated_video_path"),
    )


@app.get("/people/download/{job_id}")
async def download_people_video(job_id: str):
    job = PEOPLE_JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    path = job.get("annotated_video_path")
    if not path or not os.path.exists(path):
        raise HTTPException(status_code=404, detail="Annotated video not found")
    return FileResponse(path, media_type="video/mp4", filename=os.path.basename(path))


# ============================================================================
# CAMERA MANAGEMENT ENDPOINTS
# ============================================================================

@app.get("/cameras")
async def get_cameras():
    """Get all configured cameras"""
    try:
        cameras = camera_manager.get_all_cameras()
        return {
            "cameras": [camera.model_dump() for camera in cameras],
            "total": len(cameras)
        }
    except Exception as e:
        logger.error(f"Error getting cameras: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/cameras")
async def add_camera(config: CameraConfig):
    """Add a new camera"""
    try:
        camera = camera_manager.add_camera(config)
        return {
            "message": "Camera added successfully",
            "camera": camera.config.model_dump(),
            "status": camera.get_status()
        }
    except Exception as e:
        logger.error(f"Error adding camera: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/cameras/{camera_id}")
async def get_camera(camera_id: str):
    """Get camera by ID"""
    camera = camera_manager.get_camera(camera_id)
    if not camera:
        raise HTTPException(status_code=404, detail="Camera not found")
    
    return {
        "camera": camera.config.model_dump(),
        "status": camera.get_status()
    }


@app.put("/cameras/{camera_id}")
async def update_camera(camera_id: str, updates: Dict):
    """Update camera configuration"""
    try:
        camera = camera_manager.update_camera(camera_id, updates)
        if not camera:
            raise HTTPException(status_code=404, detail="Camera not found")
        
        return {
            "message": "Camera updated successfully",
            "camera": camera.config.model_dump(),
            "status": camera.get_status()
        }
    except Exception as e:
        logger.error(f"Error updating camera: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/cameras/{camera_id}")
async def delete_camera(camera_id: str):
    """Remove a camera"""
    try:
        success = camera_manager.remove_camera(camera_id)
        if not success:
            raise HTTPException(status_code=404, detail="Camera not found")
        
        return {"message": "Camera removed successfully"}
    except Exception as e:
        logger.error(f"Error removing camera: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/cameras/{camera_id}/status")
async def get_camera_status(camera_id: str):
    """Get camera connection status"""
    camera = camera_manager.get_camera(camera_id)
    if not camera:
        raise HTTPException(status_code=404, detail="Camera not found")
    
    return camera.get_status()


@app.get("/cameras/status/all")
async def get_all_camera_statuses():
    """Get status of all cameras"""
    return {
        "statuses": camera_manager.get_all_statuses(),
        "timestamp": datetime.now().isoformat()
    }


@app.get("/cameras/{camera_id}/stream")
async def stream_camera(camera_id: str):
    """
    Stream live video from camera as MJPEG
    Use with <img> tag: <img src="/cameras/{id}/stream">
    """
    camera = camera_manager.get_camera(camera_id)
    if not camera:
        raise HTTPException(status_code=404, detail="Camera not found")
    
    if not camera.is_connected:
        raise HTTPException(status_code=503, detail="Camera not connected")
    
    from fastapi.responses import StreamingResponse
    
    async def generate():
        """Generate MJPEG stream"""
        while camera.is_connected and camera.is_running:
            frame = camera.get_frame()
            if frame is not None:
                try:
                    # Encode frame as JPEG
                    _, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
                    
                    # Yield frame in MJPEG format
                    yield (b'--frame\r\n'
                           b'Content-Type: image/jpeg\r\n\r\n' + 
                           buffer.tobytes() + b'\r\n')
                    
                    # Control frame rate (~30 FPS)
                    await asyncio.sleep(0.033)
                except Exception as e:
                    logger.error(f"Error encoding frame: {e}")
            else:
                await asyncio.sleep(0.1)
    
    return StreamingResponse(
        generate(),
        media_type="multipart/x-mixed-replace; boundary=frame"
    )


@app.get("/cameras/{camera_id}/snapshot")
async def get_camera_snapshot(camera_id: str):
    """Get a single frame snapshot from camera"""
    camera = camera_manager.get_camera(camera_id)
    if not camera:
        raise HTTPException(status_code=404, detail="Camera not found")
    
    frame = camera.get_frame()
    if frame is None:
        raise HTTPException(status_code=503, detail="No frame available")
    
    # Encode frame as JPEG
    _, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
    encoded = base64.b64encode(buffer).decode('utf-8')
    
    return {
        "camera_id": camera_id,
        "timestamp": datetime.now().isoformat(),
        "image_base64": encoded,
        "width": frame.shape[1],
        "height": frame.shape[0]
    }


@app.post("/cameras/discover")
async def discover_cameras(timeout: int = 5):
    """
    Discover ONVIF cameras on the local network
    
    Args:
        timeout: Discovery timeout in seconds (default 5)
    """
    try:
        logger.info(f"Starting camera discovery (timeout: {timeout}s)")
        discovered = discover_onvif_cameras(timeout=timeout)
        
        # Add suggested RTSP URLs for each discovered camera
        for camera in discovered:
            suggested_urls = []
            manufacturer_lower = camera.manufacturer.lower()
            
            if "hikvision" in manufacturer_lower:
                suggested_urls.append(
                    get_rtsp_url_template("hikvision", camera.ip_address)
                )
            elif "dahua" in manufacturer_lower:
                suggested_urls.append(
                    get_rtsp_url_template("dahua", camera.ip_address)
                )
            elif "cp" in manufacturer_lower and "plus" in manufacturer_lower:
                suggested_urls.append(
                    get_rtsp_url_template("cpplus", camera.ip_address)
                )
            else:
                suggested_urls.append(
                    get_rtsp_url_template("generic", camera.ip_address)
                )
            
            camera.rtsp_urls = suggested_urls
        
        return {
            "discovered": [cam.to_dict() for cam in discovered],
            "count": len(discovered),
            "timeout": timeout
        }
    except Exception as e:
        logger.error(f"Error discovering cameras: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/cameras/test-connection")
async def test_camera_connection(rtsp_url: str):
    """
    Test if an RTSP URL is accessible
    
    Args:
        rtsp_url: Full RTSP URL with credentials
    """
    try:
        success = test_rtsp_connection(rtsp_url, timeout=5)
        return {
            "success": success,
            "rtsp_url": rtsp_url.split('@')[-1] if '@' in rtsp_url else rtsp_url,  # Hide credentials
            "message": "Connection successful" if success else "Connection failed"
        }
    except Exception as e:
        logger.error(f"Error testing connection: {e}")
        return {
            "success": False,
            "message": str(e)
        }


@app.post("/cameras/{camera_id}/analyze")
async def analyze_camera_stream(camera_id: str, duration: int = 10):
    """
    Run analytics on camera stream for specified duration
    
    Args:
        camera_id: Camera ID
        duration: Analysis duration in seconds (default 10)
    """
    camera = camera_manager.get_camera(camera_id)
    if not camera:
        raise HTTPException(status_code=404, detail="Camera not found")
    
    if not camera.is_connected:
        raise HTTPException(status_code=503, detail="Camera not connected")
    
    # Collect faces over duration
    face_tracker = FaceTracker()
    start_time = time.time()
    frame_count = 0
    
    while time.time() - start_time < duration:
        frame = camera.get_frame()
        if frame is not None:
            # Detect faces
            detections = detector.detect_faces(frame)
            
            # Track unique faces
            for detection in detections:
                # Get embedding if available
                embedding = None
                if hasattr(detection, 'embedding'):
                    embedding = detection.embedding
                
                face_tracker.track_face_with_embedding(
                    embedding=embedding,
                    bbox=[detection.bbox[0], detection.bbox[1], 
                          detection.bbox[2], detection.bbox[3]],
                    face_data={
                        'age': detection.age,
                        'gender': detection.gender,
                        'confidence': detection.confidence
                    }
                )
            
            frame_count += 1
            face_tracker.cleanup_stale_faces(frame_count)
        
        await asyncio.sleep(0.1)
    
    # Get analytics
    analytics = face_tracker.get_analytics()
    analytics['duration_seconds'] = duration
    analytics['frames_analyzed'] = frame_count
    analytics['fps'] = frame_count / duration if duration > 0 else 0
    
    return {
        "camera_id": camera_id,
        "camera_name": camera.config.name,
        "analytics": analytics,
        "timestamp": datetime.now().isoformat()
    }


@app.get("/cameras/{camera_id}/start")
async def start_camera(camera_id: str):
    """Start a camera (if stopped)"""
    camera = camera_manager.get_camera(camera_id)
    if not camera:
        raise HTTPException(status_code=404, detail="Camera not found")
    
    if camera.is_running:
        return {"message": "Camera already running", "status": camera.get_status()}
    
    success = camera.start()
    return {
        "message": "Camera started" if success else "Failed to start camera",
        "status": camera.get_status()
    }


@app.get("/cameras/{camera_id}/stop")
async def stop_camera(camera_id: str):
    """Stop a camera"""
    camera = camera_manager.get_camera(camera_id)
    if not camera:
        raise HTTPException(status_code=404, detail="Camera not found")
    
    camera.stop()
    return {
        "message": "Camera stopped",
        "status": camera.get_status()
    }

@app.on_event("shutdown")
async def shutdown_event():
    """Cleanup camera resources on shutdown"""
    logger.info("Closing all camera streams...")
    camera_manager.shutdown()

if __name__ == "__main__":
    import uvicorn
    logger.info("🚀 Starting CCTV Stores Analytics API")
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="info")
