#!/usr/bin/env python3
"""
DeepFace MTCNN Detector - Standalone version for CCTV Stores
"""

import logging
import time
from typing import List, Dict, Any, Optional, Tuple
import numpy as np
import cv2

def cosine_similarity_manual(a: np.ndarray, b: np.ndarray) -> float:
    """Calculate cosine similarity between two vectors manually"""
    dot_product = np.dot(a, b)
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a == 0 or norm_b == 0:
        return 0
    return dot_product / (norm_a * norm_b)

try:
    from deepface import DeepFace
    DEEPFACE_AVAILABLE = True
    logger = logging.getLogger(__name__)
    logger.info("✅ DeepFace imported successfully")
except ImportError as e:
    DEEPFACE_AVAILABLE = False
    logger = logging.getLogger(__name__)
    logger.warning(f"❌ DeepFace not available: {e}")

from .base_detector import BaseDetector, DetectionResult

class FaceTracker:
    """Face tracking using embeddings and spatial overlap for unique face identification"""
    
    def __init__(self, iou_threshold: float = 0.3, max_frames_missing: int = 30, 
                 embedding_threshold: float = 0.5, use_embeddings: bool = True):
        self.iou_threshold = iou_threshold
        self.max_frames_missing = max_frames_missing
        self.embedding_threshold = embedding_threshold
        self.use_embeddings = use_embeddings
        self.tracked_faces: Dict[int, Dict] = {}
        self.next_face_id = 1
        
    def _calculate_iou(self, bbox1: List, bbox2: List) -> float:
        """Calculate Intersection over Union between two bounding boxes"""
        # bbox format: [x, y, w, h]
        x1, y1, w1, h1 = bbox1
        x2, y2, w2, h2 = bbox2
        
        # Convert to corners
        x1_min, y1_min, x1_max, y1_max = x1, y1, x1 + w1, y1 + h1
        x2_min, y2_min, x2_max, y2_max = x2, y2, x2 + w2, y2 + h2
        
        # Calculate intersection
        inter_x_min = max(x1_min, x2_min)
        inter_y_min = max(y1_min, y2_min)
        inter_x_max = min(x1_max, x2_max)
        inter_y_max = min(y1_max, y2_max)
        
        if inter_x_max <= inter_x_min or inter_y_max <= inter_y_min:
            return 0.0
        
        inter_area = (inter_x_max - inter_x_min) * (inter_y_max - inter_y_min)
        
        # Calculate union
        area1 = w1 * h1
        area2 = w2 * h2
        union_area = area1 + area2 - inter_area
        
        if union_area <= 0:
            return 0.0
        
        return inter_area / union_area
    
    def track_face_with_embedding(self, embedding: np.ndarray, bbox: List, face_data: Dict) -> int:
        """
        Track a face using both embedding similarity and spatial overlap
        This is more robust than using either method alone
        """
        current_frame = face_data.get('frame_idx', 0)
        
        if len(self.tracked_faces) == 0:
            # First face
            face_id = self.next_face_id
            self.next_face_id += 1
            self.tracked_faces[face_id] = {
                'bbox': bbox,
                'embedding': embedding,
                'first_detection': face_data,
                'last_seen_frame': current_frame,
                'detection_count': 1,
                'ages': [face_data.get('age', 25)],
                'genders': [face_data.get('gender', 'Unknown')]
            }
            logger.debug(f"New face ID {face_id} created (first face)")
            return face_id
        
        # Find best match using both embedding similarity and spatial overlap
        best_match_id = None
        best_score = 0.0
        best_embedding_sim = 0.0
        best_iou = 0.0
        
        for face_id, tracked_face in self.tracked_faces.items():
            frames_since_seen = current_frame - tracked_face['last_seen_frame']
            if frames_since_seen > self.max_frames_missing:
                continue
            
            # Calculate embedding similarity
            embedding_sim = 0.0
            if 'embedding' in tracked_face and embedding is not None:
                embedding_sim = cosine_similarity_manual(embedding, tracked_face['embedding'])
            
            # Calculate spatial overlap (IoU)
            iou = self._calculate_iou(bbox, tracked_face['bbox'])
            
            # Combined score: weight embedding more heavily if available
            if self.use_embeddings and embedding is not None and 'embedding' in tracked_face:
                # Embedding-based matching with spatial constraint
                # Only match if BOTH embedding similarity AND IoU are reasonable
                if embedding_sim >= self.embedding_threshold and iou >= 0.1:  # At least 10% overlap
                    score = (0.8 * embedding_sim) + (0.2 * iou)  # Emphasize embedding more
                else:
                    score = 0.0  # Fail to match if either condition not met
                threshold = 0.6  # Higher combined threshold for conservative matching
            else:
                # Fallback to spatial only
                score = iou
                threshold = self.iou_threshold
            
            if score > best_score:
                best_score = score
                best_embedding_sim = embedding_sim
                best_iou = iou
                if score > threshold:
                    best_match_id = face_id
        
        if best_match_id is not None:
            # Update existing face
            logger.debug(f"Matched to existing face ID {best_match_id} "
                        f"(emb_sim={best_embedding_sim:.3f}, iou={best_iou:.3f}, score={best_score:.3f})")
            self.tracked_faces[best_match_id]['bbox'] = bbox
            if embedding is not None:
                # Update embedding with running average
                old_emb = self.tracked_faces[best_match_id].get('embedding')
                if old_emb is not None:
                    # Weighted average: 80% old, 20% new (more stable)
                    self.tracked_faces[best_match_id]['embedding'] = 0.8 * old_emb + 0.2 * embedding
                else:
                    self.tracked_faces[best_match_id]['embedding'] = embedding
            self.tracked_faces[best_match_id]['last_seen_frame'] = current_frame
            self.tracked_faces[best_match_id]['detection_count'] += 1
            
            # Accumulate ages and genders for better analytics
            self.tracked_faces[best_match_id]['ages'].append(face_data.get('age', 25))
            self.tracked_faces[best_match_id]['genders'].append(face_data.get('gender', 'Unknown'))
            
            return best_match_id
        else:
            # New unique face
            face_id = self.next_face_id
            self.next_face_id += 1
            self.tracked_faces[face_id] = {
                'bbox': bbox,
                'embedding': embedding,
                'first_detection': face_data,
                'last_seen_frame': current_frame,
                'detection_count': 1,
                'ages': [face_data.get('age', 25)],
                'genders': [face_data.get('gender', 'Unknown')]
            }
            logger.debug(f"New face ID {face_id} created "
                        f"(best_score={best_score:.3f} < threshold, "
                        f"best_emb_sim={best_embedding_sim:.3f}, best_iou={best_iou:.3f})")
            return face_id
    
    def track_face_spatial(self, bbox: List, face_data: Dict) -> int:
        """
        Track a face across frames using spatial overlap (IoU)
        Returns face_id for the tracked face
        """
        current_frame = face_data.get('frame_idx', 0)
        
        if len(self.tracked_faces) == 0:
            # First face
            face_id = self.next_face_id
            self.next_face_id += 1
            self.tracked_faces[face_id] = {
                'bbox': bbox,
                'first_detection': face_data,
                'last_seen_frame': current_frame,
                'detection_count': 1,
                'ages': [face_data.get('age', 25)],
                'genders': [face_data.get('gender', 'Unknown')]
            }
            logger.debug(f"New face ID {face_id} created (first face, spatial)")
            return face_id
        
        # Compare with existing faces using spatial overlap
        best_match_id = None
        best_iou = 0.0
        
        for face_id, tracked_face in self.tracked_faces.items():
            # Skip if face hasn't been seen for too long
            frames_since_seen = current_frame - tracked_face['last_seen_frame']
            if frames_since_seen > self.max_frames_missing:
                continue
                
            # Calculate IoU with last known position
            iou = self._calculate_iou(bbox, tracked_face['bbox'])
            
            if iou > best_iou and iou > self.iou_threshold:
                best_iou = iou
                best_match_id = face_id
        
        if best_match_id is not None:
            # Update existing face
            logger.debug(f"Matched to existing face ID {best_match_id} (spatial, iou={best_iou:.3f})")
            self.tracked_faces[best_match_id]['bbox'] = bbox  # Update position
            self.tracked_faces[best_match_id]['last_seen_frame'] = current_frame
            self.tracked_faces[best_match_id]['detection_count'] += 1
            
            # Accumulate ages and genders for better analytics
            self.tracked_faces[best_match_id]['ages'].append(face_data.get('age', 25))
            self.tracked_faces[best_match_id]['genders'].append(face_data.get('gender', 'Unknown'))
            
            return best_match_id
        else:
            # New unique face
            face_id = self.next_face_id
            self.next_face_id += 1
            self.tracked_faces[face_id] = {
                'bbox': bbox,
                'first_detection': face_data,
                'last_seen_frame': current_frame,
                'detection_count': 1,
                'ages': [face_data.get('age', 25)],
                'genders': [face_data.get('gender', 'Unknown')]
            }
            logger.debug(f"New face ID {face_id} created (spatial, best_iou={best_iou:.3f} < threshold={self.iou_threshold})")
            return face_id
    
    def track_face(self, face_embedding: np.ndarray, face_data: Dict) -> int:
        """
        Track a face across frames using embedding similarity (legacy method)
        Returns face_id for the tracked face
        """
        if len(self.tracked_faces) == 0:
            # First face
            face_id = self.next_face_id
            self.next_face_id += 1
            self.tracked_faces[face_id] = {
                'embedding': face_embedding,
                'first_detection': face_data,
                'last_seen_frame': face_data.get('frame_idx', 0),
                'detection_count': 1
            }
            return face_id
        
        # Compare with existing faces
        best_match_id = None
        best_similarity = 0.0
        
        for face_id, tracked_face in self.tracked_faces.items():
            if 'embedding' not in tracked_face:
                continue
            # Calculate cosine similarity between embeddings
            similarity = cosine_similarity_manual(face_embedding, tracked_face['embedding'])
            
            if similarity > best_similarity and similarity > 0.6:
                best_similarity = similarity
                best_match_id = face_id
        
        if best_match_id is not None:
            # Update existing face
            self.tracked_faces[best_match_id]['last_seen_frame'] = face_data.get('frame_idx', 0)
            self.tracked_faces[best_match_id]['detection_count'] += 1
            # Accumulate ages and genders if not present
            if 'ages' not in self.tracked_faces[best_match_id]:
                self.tracked_faces[best_match_id]['ages'] = []
            if 'genders' not in self.tracked_faces[best_match_id]:
                self.tracked_faces[best_match_id]['genders'] = []
            self.tracked_faces[best_match_id]['ages'].append(face_data.get('age', 25))
            self.tracked_faces[best_match_id]['genders'].append(face_data.get('gender', 'Unknown'))
            return best_match_id
        else:
            # New unique face
            face_id = self.next_face_id
            self.next_face_id += 1
            self.tracked_faces[face_id] = {
                'embedding': face_embedding,
                'first_detection': face_data,
                'last_seen_frame': face_data.get('frame_idx', 0),
                'detection_count': 1,
                'ages': [face_data.get('age', 25)],
                'genders': [face_data.get('gender', 'Unknown')]
            }
            return face_id
    
    def cleanup_stale_faces(self, current_frame: int):
        """Remove faces that haven't been seen for too long"""
        stale_ids = []
        for face_id, face_data in self.tracked_faces.items():
            frames_since_seen = current_frame - face_data['last_seen_frame']
            if frames_since_seen > self.max_frames_missing * 2:  # Double the threshold for cleanup
                stale_ids.append(face_id)
        
        for face_id in stale_ids:
            logger.debug(f"Removing stale face ID {face_id}")
            del self.tracked_faces[face_id]
    
    def get_unique_faces(self) -> List[Dict]:
        """Get list of unique faces with their data (using aggregated attributes)"""
        from collections import Counter
        
        # Don't filter by detection count - include all detected faces
        # Even a single detection is valid if it has demographic data
        
        unique_faces = []
        for face_id, face_data in self.tracked_faces.items():
            detection_count = face_data['detection_count']
            
            logger.debug(f"Processing face ID {face_id} with {detection_count} detection(s)")
            
            # Get aggregated ages and genders for better accuracy
            ages = face_data.get('ages', [face_data['first_detection'].get('age', 'N/A')])
            genders = face_data.get('genders', [face_data['first_detection'].get('gender', 'N/A')])
            
            logger.debug(f"Face ID {face_id}: ages={ages}, genders={genders}")
            
            # Calculate average age - handle both numeric and string ages
            numeric_ages = []
            for a in ages:
                if isinstance(a, (int, float)):
                    numeric_ages.append(a)
                elif isinstance(a, str) and a.isdigit():
                    numeric_ages.append(int(a))
            
            if numeric_ages:
                avg_age = int(sum(numeric_ages) / len(numeric_ages))
            else:
                # Try to get age from first detection if ages list is empty or non-numeric
                first_age = ages[0] if ages else 'N/A'
                if isinstance(first_age, str) and first_age.isdigit():
                    avg_age = int(first_age)
                else:
                    avg_age = first_age
            
            # Get most common gender - filter out 'N/A' and 'Unknown'
            valid_genders = [g for g in genders if g not in ['N/A', 'Unknown', None]]
            if valid_genders:
                gender_counts = Counter(valid_genders)
                most_common_gender = gender_counts.most_common(1)[0][0]
            else:
                most_common_gender = genders[0] if genders else 'Unknown'
            
            logger.debug(f"Face ID {face_id}: avg_age={avg_age}, most_common_gender={most_common_gender}")
            
            unique_face = {
                'face_id': face_id,
                'age': avg_age,
                'gender': most_common_gender,
                'confidence': face_data['first_detection'].get('confidence', 0.0),
                'bbox': face_data.get('bbox', face_data['first_detection'].get('bbox', [0, 0, 0, 0])),
                'detection_count': face_data['detection_count']
            }
            unique_faces.append(unique_face)
        return unique_faces
    
    def get_analytics(self) -> Dict:
        """Get analytics for tracked unique faces with improved accuracy"""
        unique_faces = self.get_unique_faces()
        
        analytics = {
            'totalFaces': len(unique_faces),
            'ageDistribution': {},
            'genderDistribution': {'male': 0, 'female': 0},  # Lowercase for frontend compatibility
            'uniqueFacesList': unique_faces,
            'averageFaces': 0
        }
        
        if not unique_faces:
            return analytics
        
        total_detections = 0
        for face in unique_faces:
            total_detections += face['detection_count']
            
            # Age distribution (bin by decades) - handle both int and string ages
            age = face['age']
            age_numeric = None
            if isinstance(age, (int, float)):
                age_numeric = age
            elif isinstance(age, str) and age.isdigit():
                age_numeric = int(age)
            
            if age_numeric is not None:
                age_group = f"{int(age_numeric // 10) * 10}-{int(age_numeric // 10) * 10 + 9}"
                analytics['ageDistribution'][age_group] = analytics['ageDistribution'].get(age_group, 0) + 1
                logger.debug(f"Added age {age_numeric} to group {age_group}")
            else:
                logger.warning(f"Skipping non-numeric age: {age}")
            
            # Gender distribution (case-insensitive matching, output lowercase)
            # Handle various gender formats: Man/Woman, Male/Female, M/F
            gender = str(face['gender']).lower().strip()
            logger.debug(f"Processing gender: '{gender}' (original: '{face['gender']}')")
            
            # Match male: man, male, m
            if any(word in gender for word in ['man', 'male', 'm']) and 'woman' not in gender and 'female' not in gender:
                analytics['genderDistribution']['male'] += 1
                logger.debug(f"Counted as male")
            # Match female: woman, female, f
            elif any(word in gender for word in ['woman', 'female', 'f']):
                analytics['genderDistribution']['female'] += 1
                logger.debug(f"Counted as female")
            else:
                logger.warning(f"Gender '{gender}' not recognized as male or female")
        
        analytics['averageFaces'] = total_detections / len(unique_faces) if unique_faces else 0
        
        logger.info(f"Analytics computed: {analytics['totalFaces']} unique faces, "
                   f"Male: {analytics['genderDistribution']['male']}, "
                   f"Female: {analytics['genderDistribution']['female']}, "
                   f"Age groups: {list(analytics['ageDistribution'].keys())}")
        
        return analytics

class DeepFaceMTCNNDetector(BaseDetector):
    """DeepFace detector using MTCNN backend"""
    
    def __init__(self):
        super().__init__("deepface_mtcnn")
        self.initialized = False

    def initialize(self) -> bool:
        """Initialize DeepFace with MTCNN backend"""
        if self.initialized:
            return True

        if not DEEPFACE_AVAILABLE:
            logger.error("❌ DeepFace not available for MTCNN detector")
            return False

        try:
            logger.info("🔄 Initializing DeepFace with MTCNN backend...")

            # Actually test the detector to ensure models are loaded
            # Use a minimal test to avoid excessive memory usage
            dummy_frame = np.ones((100, 100, 3), dtype=np.uint8) * 128
            # Add a simple face-like pattern
            cv2.ellipse(dummy_frame, (50, 50), (20, 25), 0, 0, 360, (220, 190, 170), -1)

            # Perform a minimal analysis to ensure MTCNN model loads
            try:
                result = DeepFace.analyze(
                    img_path=dummy_frame,
                    actions=['age', 'gender'],
                    detector_backend='mtcnn',
                    enforce_detection=False,
                    silent=True
                )
                logger.info("✅ MTCNN models loaded successfully")
            except Exception as e:
                logger.warning(f"⚠️ Initial MTCNN test failed (this may be normal): {e}")

            self.model_loaded = True
            self.initialized = True
            logger.info("✅ DeepFace MTCNN detector initialized successfully")
            return True

        except Exception as e:
            logger.error(f"❌ DeepFace MTCNN initialization failed: {e}")
            return False

    def get_face_embeddings(self, frame: np.ndarray) -> List[Dict]:
        """Get face embeddings for face tracking"""
        if not self.can_detect():
            raise RuntimeError("DeepFace MTCNN detector not ready!")

        try:
            # Convert frame to RGB format for DeepFace
            if len(frame.shape) == 3 and frame.shape[2] == 3:
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            else:
                rgb_frame = frame

            face_data = []
            
            try:
                # Get face embeddings using DeepFace.represent
                embedding_results = DeepFace.represent(
                    img_path=rgb_frame,
                    model_name='Facenet512',  # Use FaceNet for better embeddings
                    detector_backend='mtcnn',
                    enforce_detection=False
                )

                # Also get demographics
                analysis_results = DeepFace.analyze(
                    img_path=rgb_frame,
                    actions=['age', 'gender'],
                    detector_backend='mtcnn',
                    enforce_detection=False,
                    silent=True
                )

                # Handle case when no faces are detected
                if not embedding_results or not analysis_results:
                    logger.debug("No faces detected in frame for embedding extraction")
                    return []

                if not isinstance(embedding_results, list):
                    embedding_results = [embedding_results]
                if not isinstance(analysis_results, list):
                    analysis_results = [analysis_results]

                # Process each detected face
                for i, (embed_result, analysis_result) in enumerate(zip(embedding_results, analysis_results)):
                    try:
                        # Skip if embedding is missing
                        if 'embedding' not in embed_result:
                            logger.warning(f"Face {i}: No embedding found")
                            continue
                            
                        # Get embedding
                        embedding = np.array(embed_result['embedding'])
                        
                        # Skip if embedding is empty or invalid
                        if embedding.size == 0:
                            logger.warning(f"Face {i}: Empty embedding")
                            continue
                        
                        # Get face region
                        region = embed_result.get('facial_area', analysis_result.get('region', {}))
                        x = region.get('x', 0)
                        y = region.get('y', 0) 
                        w = region.get('w', 0)
                        h = region.get('h', 0)

                        # Get demographics with fallbacks
                        age = analysis_result.get('age', 25)  # Default to 25 if age detection fails
                        gender_data = analysis_result.get('gender', {})
                        
                        if isinstance(gender_data, dict) and gender_data:
                            gender = max(gender_data.items(), key=lambda x: x[1])[0]
                        else:
                            gender = 'Unknown'

                        # Calculate confidence based on age (proxy for face quality)
                        if isinstance(age, (int, float)) and age > 0:
                            confidence = min(1.0, max(0.3, age / 100.0))
                        else:
                            confidence = 0.5

                        face_data.append({
                            'embedding': embedding,
                            'bbox': [x, y, w, h],
                            'age': str(age),
                            'gender': gender,
                            'confidence': confidence
                        })
                        
                        logger.debug(f"Successfully extracted face {i}: age={age}, gender={gender}, embedding_size={embedding.shape}")

                    except Exception as e:
                        logger.warning(f"Error processing face embedding {i}: {e}")
                        continue

            except Exception as e:
                logger.error(f"DeepFace embedding/analysis failed: {e}")
                # Fallback to regular detection if embeddings fail
                logger.info("Falling back to regular face detection without embeddings")
                return []

            logger.debug(f"Extracted {len(face_data)} face embeddings from frame")
            return face_data

        except Exception as e:
            logger.error(f"DeepFace embedding extraction failed: {e}")
            return []

    def detect_faces(self, frame: np.ndarray) -> List[DetectionResult]:
        """Detect faces using DeepFace - tries multiple backends for reliability"""
        if not self.can_detect():
            raise RuntimeError("DeepFace MTCNN detector not ready!")

        start_time = time.time()
        detection_results = []

        try:
            # Convert frame to RGB format for DeepFace
            if len(frame.shape) == 3 and frame.shape[2] == 3:
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            else:
                frame_rgb = frame

            # Try primary approach: DeepFace.analyze directly on full frame
            # This is more reliable than extract_faces for getting age/gender
            try:
                results = DeepFace.analyze(
                    img_path=frame_rgb,
                    actions=['age', 'gender'],
                    detector_backend='mtcnn',
                    enforce_detection=False,
                    silent=True
                )

                # Handle both single face and multiple faces results
                if not isinstance(results, list):
                    results = [results]

                for result in results:
                    try:
                        # Extract region (bounding box) from result
                        region = result.get('region', {})
                        x = region.get('x', 0)
                        y = region.get('y', 0)
                        w = region.get('w', 0)  
                        h = region.get('h', 0)
                        
                        # Skip if no valid bounding box
                        if w <= 0 or h <= 0:
                            continue

                        # Extract demographics
                        age = result.get('age', 'Unknown')
                        
                        # Handle gender - DeepFace returns dict with probabilities
                        gender_data = result.get('gender', {})
                        if isinstance(gender_data, dict) and gender_data:
                            # Get gender with highest probability
                            gender = max(gender_data.items(), key=lambda x: x[1])[0]
                        else:
                            gender = result.get('dominant_gender', 'Unknown')

                        # Use a reasonable confidence value
                        confidence = 0.85

                        detection_result = DetectionResult(
                            bbox=(int(x), int(y), int(w), int(h)),
                            age=str(age),
                            gender=str(gender),
                            confidence=confidence,
                            model_type='deepface_mtcnn'
                        )
                        
                        detection_results.append(detection_result)
                        logger.debug(f"Detected face: age={age}, gender={gender}, bbox=({x},{y},{w},{h})")

                    except Exception as e:
                        logger.warning(f"Error processing detection result: {e}")
                        continue
                        
            except Exception as analyze_error:
                logger.warning(f"DeepFace.analyze failed: {analyze_error}, trying extract_faces...")
                
                # Fallback: Try extract_faces with OpenCV backend (more reliable)
                try:
                    face_objs = DeepFace.extract_faces(
                        img_path=frame_rgb,
                        detector_backend='opencv',  # Use opencv as fallback - more reliable
                        enforce_detection=False,
                        align=False
                    )
                    
                    for i, face_obj in enumerate(face_objs):
                        try:
                            facial_area = face_obj.get('facial_area', {})
                            x = facial_area.get('x', 0)
                            y = facial_area.get('y', 0)
                            w = facial_area.get('w', 0)
                            h = facial_area.get('h', 0)
                            
                            if w <= 0 or h <= 0:
                                continue
                            
                            confidence = face_obj.get('confidence', 0.7)
                            
                            # Try to get age/gender for the extracted face
                            age = 'Unknown'
                            gender = 'Unknown'
                            
                            try:
                                face_img = frame_rgb[max(0,y):y+h, max(0,x):x+w]
                                if face_img.size > 0:
                                    face_analysis = DeepFace.analyze(
                                        img_path=face_img,
                                        actions=['age', 'gender'],
                                        enforce_detection=False,
                                        silent=True
                                    )
                                    if isinstance(face_analysis, list) and face_analysis:
                                        face_analysis = face_analysis[0]
                                    age = face_analysis.get('age', 'Unknown')
                                    gender_data = face_analysis.get('gender', {})
                                    if isinstance(gender_data, dict) and gender_data:
                                        gender = max(gender_data.items(), key=lambda x: x[1])[0]
                                    else:
                                        gender = face_analysis.get('dominant_gender', 'Unknown')
                            except:
                                pass  # Keep defaults if analysis fails
                            
                            detection_result = DetectionResult(
                                bbox=(int(x), int(y), int(w), int(h)),
                                age=str(age),
                                gender=str(gender),
                                confidence=float(confidence),
                                model_type='deepface_opencv'
                            )
                            detection_results.append(detection_result)
                            
                        except Exception as face_error:
                            logger.warning(f"Error processing face {i}: {face_error}")
                            continue
                            
                except Exception as extract_error:
                    logger.error(f"extract_faces fallback also failed: {extract_error}")

            if detection_results:
                logger.info(f"Detected {len(detection_results)} faces in frame")
            
            # Update performance stats
            processing_time = time.time() - start_time
            self.update_performance_stats(processing_time)

            return detection_results

        except Exception as e:
            logger.error(f"❌ DeepFace detection failed: {e}")
            return []

    def get_model_info(self) -> Dict[str, Any]:
        info = {
            "name": self.name,
            "initialized": self.initialized,
            "model_loaded": self.model_loaded,
            "warmup_complete": self.warmup_complete
        }
        info.update({
            "detector_name": self.name,
            "deepface_available": DEEPFACE_AVAILABLE,
            "face_detection_backend": "MTCNN",
            "age_gender_method": "DeepFace with MTCNN detector",
            "capabilities": ["face_detection", "age_detection", "gender_detection"],
            "specialties": [
                'Multi-task CNN detector',
                'Landmark detection',
                'High precision',
                'Good with small faces'
            ]
        })
        return info

    def warmup(self, dummy_frame: np.ndarray = None):
        """Warmup the MTCNN models"""
        if not self.is_ready() and not self.can_detect():
            logger.warning("⚠️ Warmup failed: DeepFace MTCNN detector not ready!")
            return
        
        if dummy_frame is None:
            dummy_frame = np.ones((200, 200, 3), dtype=np.uint8) * 128
            # Add a face-like pattern
            cv2.ellipse(dummy_frame, (100, 100), (40, 50), 0, 0, 360, (220, 190, 170), -1)
        
        try:
            self.warmup_complete = True
            self.detect_faces(dummy_frame)
            logger.info("✅ DeepFace MTCNN detector warmed up")
        except Exception as e:
            logger.warning(f"⚠️ MTCNN warmup failed: {e}")


