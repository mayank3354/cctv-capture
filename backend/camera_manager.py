#!/usr/bin/env python3
"""
Camera Manager - RTSP Camera Management and Streaming
Handles IP camera connections, RTSP streaming, and frame capture
"""

import cv2
import numpy as np
import threading
import time
import logging
import json
import os
from typing import Dict, Optional, List, Tuple
from datetime import datetime
from pydantic import BaseModel, Field
import uuid

logger = logging.getLogger(__name__)


class CameraConfig(BaseModel):
    """Camera configuration model"""
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    name: str
    rtsp_url: str
    brand: str = "generic"  # hikvision, dahua, generic
    enabled: bool = True
    username: Optional[str] = None
    password: Optional[str] = None
    created_at: str = Field(default_factory=lambda: datetime.now().isoformat())
    
    class Config:
        json_schema_extra = {
            "example": {
                "name": "Front Door Camera",
                "rtsp_url": "rtsp://192.168.1.100:554/stream",
                "brand": "hikvision",
                "enabled": True
            }
        }


class RTSPCamera:
    """
    RTSP Camera handler with thread-safe frame capture
    Runs capture in background thread for non-blocking operation
    """
    
    def __init__(self, config: CameraConfig):
        self.config = config
        self.capture: Optional[cv2.VideoCapture] = None
        self.latest_frame: Optional[np.ndarray] = None
        self.is_connected = False
        self.is_running = False
        self.thread: Optional[threading.Thread] = None
        self.lock = threading.Lock()
        self.last_frame_time: Optional[datetime] = None
        self.reconnect_attempts = 0
        self.max_reconnect_attempts = 5
        
    def start(self) -> bool:
        """Start the camera capture thread"""
        if self.is_running:
            logger.warning(f"Camera {self.config.name} is already running")
            return True
            
        logger.info(f"Starting camera: {self.config.name}")
        self.is_running = True
        self.thread = threading.Thread(target=self._capture_loop, daemon=True)
        self.thread.start()
        
        # Wait for initial connection (max 5 seconds)
        start_time = time.time()
        while not self.is_connected and time.time() - start_time < 5:
            time.sleep(0.1)
            
        return self.is_connected
    
    def stop(self):
        """Stop the camera capture thread"""
        logger.info(f"Stopping camera: {self.config.name}")
        self.is_running = False
        
        if self.thread and self.thread.is_alive():
            self.thread.join(timeout=2.0)
        
        if self.capture:
            self.capture.release()
            self.capture = None
        
        self.is_connected = False
    
    def _connect(self) -> bool:
        """Connect to RTSP stream"""
        try:
            logger.info(f"Connecting to camera: {self.config.rtsp_url}")
            
            # Release existing capture if any
            if self.capture:
                self.capture.release()
            
            # OpenCV RTSP connection with optimizations
            self.capture = cv2.VideoCapture(self.config.rtsp_url, cv2.CAP_FFMPEG)
            
            # Set buffer size to reduce latency
            self.capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            
            # Try to read first frame
            ret, frame = self.capture.read()
            
            if ret and frame is not None:
                with self.lock:
                    self.latest_frame = frame
                    self.last_frame_time = datetime.now()
                self.is_connected = True
                self.reconnect_attempts = 0
                logger.info(f"✅ Camera {self.config.name} connected successfully")
                return True
            else:
                logger.error(f"Failed to read frame from {self.config.name}")
                self.is_connected = False
                return False
                
        except Exception as e:
            logger.error(f"Error connecting to camera {self.config.name}: {e}")
            self.is_connected = False
            return False
    
    def _capture_loop(self):
        """Background thread for continuous frame capture"""
        while self.is_running:
            try:
                # Connect if not connected
                if not self.is_connected:
                    if self.reconnect_attempts >= self.max_reconnect_attempts:
                        logger.error(f"Max reconnection attempts reached for {self.config.name}")
                        time.sleep(10)  # Wait before resetting counter
                        self.reconnect_attempts = 0
                        continue
                    
                    if not self._connect():
                        self.reconnect_attempts += 1
                        logger.warning(f"Reconnection attempt {self.reconnect_attempts}/{self.max_reconnect_attempts}")
                        time.sleep(2)
                        continue
                
                # Read frame
                ret, frame = self.capture.read()
                
                if ret and frame is not None:
                    with self.lock:
                        self.latest_frame = frame
                        self.last_frame_time = datetime.now()
                    
                    # Small delay to control frame rate (~30 FPS)
                    time.sleep(0.033)
                else:
                    # Connection lost
                    logger.warning(f"Frame read failed for {self.config.name}")
                    self.is_connected = False
                    
            except Exception as e:
                logger.error(f"Error in capture loop for {self.config.name}: {e}")
                self.is_connected = False
                time.sleep(1)
    
    def get_frame(self) -> Optional[np.ndarray]:
        """Get latest frame (thread-safe)"""
        with self.lock:
            if self.latest_frame is not None:
                return self.latest_frame.copy()
        return None
    
    def get_status(self) -> Dict:
        """Get camera status information"""
        return {
            "id": self.config.id,
            "name": self.config.name,
            "connected": self.is_connected,
            "running": self.is_running,
            "last_frame_time": self.last_frame_time.isoformat() if self.last_frame_time else None,
            "reconnect_attempts": self.reconnect_attempts
        }


class CameraManager:
    """
    Singleton manager for all cameras
    Handles camera lifecycle and storage
    """
    
    _instance = None
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(CameraManager, cls).__new__(cls)
            cls._instance._initialized = False
        return cls._instance
    
    def __init__(self):
        if self._initialized:
            return
            
        self.cameras: Dict[str, RTSPCamera] = {}
        self.storage_file = os.path.join(
            os.path.dirname(__file__), 
            "cameras.json"
        )
        self._load_cameras()
        self._initialized = True
        logger.info("CameraManager initialized")
    
    def _load_cameras(self):
        """Load camera configurations from JSON file"""
        try:
            if os.path.exists(self.storage_file):
                with open(self.storage_file, 'r') as f:
                    data = json.load(f)
                    
                for camera_data in data.get("cameras", []):
                    config = CameraConfig(**camera_data)
                    camera = RTSPCamera(config)
                    self.cameras[config.id] = camera
                    
                    # Auto-start enabled cameras
                    if config.enabled:
                        camera.start()
                        
                logger.info(f"Loaded {len(self.cameras)} cameras from storage")
        except Exception as e:
            logger.error(f"Error loading cameras: {e}")
    
    def _save_cameras(self):
        """Save camera configurations to JSON file"""
        try:
            data = {
                "cameras": [
                    camera.config.model_dump() 
                    for camera in self.cameras.values()
                ]
            }
            
            with open(self.storage_file, 'w') as f:
                json.dump(data, f, indent=2)
                
            logger.info(f"Saved {len(self.cameras)} cameras to storage")
        except Exception as e:
            logger.error(f"Error saving cameras: {e}")
    
    def add_camera(self, config: CameraConfig) -> RTSPCamera:
        """Add a new camera"""
        camera = RTSPCamera(config)
        self.cameras[config.id] = camera
        
        if config.enabled:
            camera.start()
        
        self._save_cameras()
        logger.info(f"Added camera: {config.name}")
        return camera
    
    def remove_camera(self, camera_id: str) -> bool:
        """Remove a camera"""
        if camera_id not in self.cameras:
            return False
        
        camera = self.cameras[camera_id]
        camera.stop()
        del self.cameras[camera_id]
        
        self._save_cameras()
        logger.info(f"Removed camera: {camera.config.name}")
        return True
    
    def get_camera(self, camera_id: str) -> Optional[RTSPCamera]:
        """Get camera by ID"""
        return self.cameras.get(camera_id)
    
    def get_all_cameras(self) -> List[CameraConfig]:
        """Get all camera configurations"""
        return [camera.config for camera in self.cameras.values()]
    
    def update_camera(self, camera_id: str, updates: Dict) -> Optional[RTSPCamera]:
        """Update camera configuration"""
        camera = self.cameras.get(camera_id)
        if not camera:
            return None
        
        # Update config
        for key, value in updates.items():
            if hasattr(camera.config, key):
                setattr(camera.config, key, value)
        
        # Restart if RTSP URL changed
        if "rtsp_url" in updates:
            camera.stop()
            if camera.config.enabled:
                camera.start()
        
        self._save_cameras()
        return camera
    
    def get_all_statuses(self) -> List[Dict]:
        """Get status of all cameras"""
        return [camera.get_status() for camera in self.cameras.values()]
    
    def shutdown(self):
        """Shutdown all cameras"""
        logger.info("Shutting down all cameras")
        for camera in self.cameras.values():
            camera.stop()


# Global camera manager instance
camera_manager = CameraManager()
