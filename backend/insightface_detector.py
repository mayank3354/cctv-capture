#!/usr/bin/env python3
"""
InsightFace detector implementation for face detection and analysis
More accurate than DeepFace MTCNN for age and gender detection
"""

import cv2
import numpy as np
import time
import logging
from typing import List, Dict, Optional
from .base_detector import BaseDetector, DetectionResult

logger = logging.getLogger(__name__)

class InsightFaceDetector(BaseDetector):
    """Face detector using InsightFace library"""
    
    def __init__(self, model_pack: str = 'buffalo_l', det_size: tuple = (640, 640)):
        """
        Initialize InsightFace detector
        
        Args:
            model_pack: Model pack name (buffalo_l, buffalo_s, antelopev2)
            det_size: Detection size for input images
        """
        super().__init__(name="insightface")
        self.model_pack = model_pack
        self.det_size = det_size
        self.app = None
        
    def initialize(self) -> bool:
        """Initialize InsightFace models"""
        try:
            logger.info(f"🔄 Initializing InsightFace with {self.model_pack} model pack...")
            
            # Import InsightFace (lazy import)
            try:
                from insightface.app import FaceAnalysis
            except ImportError:
                logger.error("❌ InsightFace not installed! Install with: pip install insightface")
                return False
            
            # Initialize FaceAnalysis
            # Try GPU first, fallback to CPU
            try:
                self.app = FaceAnalysis(
                    name=self.model_pack,
                    providers=['CUDAExecutionProvider', 'CPUExecutionProvider']
                )
                logger.info("Using GPU acceleration (CUDA)")
            except Exception as gpu_error:
                logger.warning(f"GPU initialization failed: {gpu_error}, falling back to CPU")
                self.app = FaceAnalysis(
                    name=self.model_pack,
                    providers=['CPUExecutionProvider']
                )
                logger.info("Using CPU for inference")
            
            # Prepare the model with ctx_id (-1 for CPU, 0+ for GPU)
            # ctx_id is automatically determined by providers
            self.app.prepare(ctx_id=-1, det_size=self.det_size)
            
            self.model_loaded = True
            self.initialized = True
            
            logger.info("✅ InsightFace detector initialized successfully")
            return True
            
        except Exception as e:
            logger.error(f"❌ InsightFace initialization failed: {e}")
            import traceback
            logger.error(traceback.format_exc())
            return False
    
    def detect_faces(self, frame: np.ndarray) -> List[DetectionResult]:
        """
        Detect faces and extract attributes using InsightFace
        
        Args:
            frame: Input frame (BGR format from OpenCV)
            
        Returns:
            List of DetectionResult objects
        """
        if not self.can_detect():
            raise RuntimeError("InsightFace detector not ready!")
        
        start_time = time.time()
        detection_results = []
        
        try:
            # InsightFace expects RGB format
            if len(frame.shape) == 3 and frame.shape[2] == 3:
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            else:
                frame_rgb = frame
            
            # Get faces with all attributes
            faces = self.app.get(frame_rgb)
            
            if not faces:
                logger.debug("No faces detected in frame")
                return []
            
            # Process each detected face
            for i, face in enumerate(faces):
                try:
                    # Extract bounding box
                    bbox = face.bbox.astype(int)
                    x, y, x2, y2 = bbox
                    w, h = x2 - x, y2 - y
                    
                    # Skip invalid bounding boxes
                    if w <= 0 or h <= 0:
                        logger.warning(f"Invalid bbox for face {i}: {bbox}")
                        continue
                    
                    # Extract attributes
                    age = int(face.age) if hasattr(face, 'age') else None
                    
                    # Gender: InsightFace returns 0 for male, 1 for female
                    if hasattr(face, 'gender'):
                        gender = 'Female' if face.gender == 1 else 'Male'
                    else:
                        gender = 'Unknown'
                    
                    # Detection confidence score
                    confidence = float(face.det_score) if hasattr(face, 'det_score') else 0.9
                    
                    # Create detection result
                    detection_result = DetectionResult(
                        bbox=(int(x), int(y), int(w), int(h)),
                        age=str(age) if age is not None else 'Unknown',
                        gender=gender,
                        confidence=confidence,
                        model_type='insightface'
                    )
                    
                    detection_results.append(detection_result)
                    
                    logger.debug(f"Face {i}: age={age}, gender={gender}, confidence={confidence:.2f}")
                    
                except Exception as face_error:
                    logger.warning(f"Error processing face {i}: {face_error}")
                    continue
            
            if detection_results:
                logger.info(f"✅ Detected {len(detection_results)} faces with InsightFace")
            
            # Update performance stats
            processing_time = time.time() - start_time
            self.update_performance_stats(processing_time)
            
            return detection_results
            
        except Exception as e:
            logger.error(f"❌ InsightFace detection failed: {e}")
            import traceback
            logger.error(traceback.format_exc())
            return []
    
    def get_model_info(self) -> Dict:
        """Get information about the loaded model"""
        base_info = super().get_model_info()
        base_info.update({
            "model_pack": self.model_pack,
            "det_size": self.det_size,
            "library": "insightface"
        })
        return base_info
    
    def get_face_embeddings(self, frame: np.ndarray) -> List[Dict]:
        """
        Get face embeddings for face tracking
        
        Args:
            frame: Input frame (BGR format)
            
        Returns:
            List of dictionaries with face data including embeddings
        """
        if not self.can_detect():
            raise RuntimeError("InsightFace detector not ready!")
        
        try:
            # Convert to RGB
            if len(frame.shape) == 3 and frame.shape[2] == 3:
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            else:
                frame_rgb = frame
            
            # Get faces with embeddings
            faces = self.app.get(frame_rgb)
            
            if not faces:
                return []
            
            face_data_list = []
            for face in faces:
                try:
                    # Extract bounding box
                    bbox = face.bbox.astype(int)
                    x, y, x2, y2 = bbox
                    w, h = x2 - x, y2 - y
                    
                    if w <= 0 or h <= 0:
                        continue
                    
                    # Get embedding (InsightFace provides normed_embedding or embedding)
                    embedding = face.normed_embedding if hasattr(face, 'normed_embedding') else face.embedding
                    
                    # Get attributes
                    age = int(face.age) if hasattr(face, 'age') else 25
                    gender = 'Female' if (hasattr(face, 'gender') and face.gender == 1) else 'Male'
                    confidence = float(face.det_score) if hasattr(face, 'det_score') else 0.9
                    
                    face_data = {
                        'bbox': [int(x), int(y), int(w), int(h)],
                        'embedding': np.array(embedding),
                        'age': age,
                        'gender': gender,
                        'confidence': confidence
                    }
                    
                    face_data_list.append(face_data)
                    
                except Exception as e:
                    logger.warning(f"Error extracting face embedding: {e}")
                    continue
            
            return face_data_list
            
        except Exception as e:
            logger.error(f"InsightFace embedding extraction failed: {e}")
            return []
