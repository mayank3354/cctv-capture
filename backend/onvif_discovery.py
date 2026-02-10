#!/usr/bin/env python3
"""
ONVIF Discovery - Auto-discover IP cameras on local network
Uses WS-Discovery to find ONVIF-compliant cameras
"""

import logging
from typing import List, Dict, Optional
from dataclasses import dataclass

logger = logging.getLogger(__name__)

try:
    from onvif import ONVIFCamera
    from wsdiscovery.discovery import ThreadedWSDiscovery as WSDiscovery
    from wsdiscovery.scope import Scope
    ONVIF_AVAILABLE = True
    logger.info("✅ ONVIF libraries imported successfully")
except ImportError as e:
    ONVIF_AVAILABLE = False
    logger.warning(f"❌ ONVIF libraries not available: {e}")


@dataclass
class DiscoveredCamera:
    """Discovered camera information"""
    ip_address: str
    port: int = 80
    manufacturer: str = "Unknown"
    model: str = "Unknown"
    rtsp_urls: List[str] = None
    onvif_port: int = 80
    
    def to_dict(self) -> Dict:
        return {
            "ip_address": self.ip_address,
            "port": self.port,
            "manufacturer": self.manufacturer,
            "model": self.model,
            "rtsp_urls": self.rtsp_urls or [],
            "onvif_port": self.onvif_port
        }


def discover_onvif_cameras(timeout: int = 5) -> List[DiscoveredCamera]:
    """
    Discover ONVIF cameras on the local network using WS-Discovery
    
    Args:
        timeout: Discovery timeout in seconds
        
    Returns:
        List of discovered cameras
    """
    if not ONVIF_AVAILABLE:
        logger.error("ONVIF libraries not installed")
        return []
    
    discovered = []
    
    try:
        logger.info(f"Starting ONVIF camera discovery (timeout: {timeout}s)...")
        
        # Start WS-Discovery
        wsd = WSDiscovery()
        wsd.start()
        
        # Search for ONVIF devices
        services = wsd.searchServices(timeout=timeout)
        
        logger.info(f"Found {len(services)} potential ONVIF devices")
        
        for service in services:
            try:
                # Extract IP address from service endpoint
                ip_address = extract_ip_from_service(service)
                if not ip_address:
                    continue
                
                # Extract manufacturer and model from scopes
                manufacturer = "Unknown"
                model = "Unknown"
                
                if hasattr(service, 'scopes') and service.scopes:
                    for scope in service.scopes:
                        scope_str = str(scope)
                        if 'hardware' in scope_str.lower():
                            # Extract manufacturer from scope
                            parts = scope_str.split('/')
                            if len(parts) > 3:
                                manufacturer = parts[-1]
                        if 'name' in scope_str.lower():
                            # Extract model name
                            parts = scope_str.split('/')
                            if len(parts) > 3:
                                model = parts[-1]
                
                camera_info = DiscoveredCamera(
                    ip_address=ip_address,
                    manufacturer=manufacturer,
                    model=model,
                    onvif_port=80  # Default ONVIF port
                )
                
                discovered.append(camera_info)
                logger.info(f"Discovered camera: {ip_address} ({manufacturer} - {model})")
                
            except Exception as e:
                logger.warning(f"Error processing service: {e}")
                continue
        
        wsd.stop()
        
    except Exception as e:
        logger.error(f"Error during ONVIF discovery: {e}")
    
    return discovered


def extract_ip_from_service(service) -> Optional[str]:
    """Extract IP address from WS-Discovery service"""
    try:
        if hasattr(service, 'xaddrs') and service.xaddrs:
            # XAddrs contains the device endpoint URL
            for xaddr in service.xaddrs:
                # Format: http://192.168.1.100:80/onvif/device_service
                if '://' in xaddr:
                    # Extract IP between :// and :
                    parts = xaddr.split('://')
                    if len(parts) > 1:
                        addr_part = parts[1].split(':')[0].split('/')[0]
                        return addr_part
        
        if hasattr(service, 'epr'):
            # Endpoint reference might contain IP
            epr_str = str(service.epr)
            if '://' in epr_str:
                parts = epr_str.split('://')
                if len(parts) > 1:
                    addr_part = parts[1].split(':')[0].split('/')[0]
                    return addr_part
    except Exception as e:
        logger.debug(f"Error extracting IP: {e}")
    
    return None


def get_camera_rtsp_urls(
    ip_address: str, 
    port: int = 80, 
    username: str = "admin", 
    password: str = "admin"
) -> List[str]:
    """
    Get RTSP URLs from an ONVIF camera
    
    Args:
        ip_address: Camera IP address
        port: ONVIF port (default 80)
        username: Camera username
        password: Camera password
        
    Returns:
        List of RTSP URLs (main stream, substreams, etc.)
    """
    if not ONVIF_AVAILABLE:
        logger.error("ONVIF libraries not installed")
        return []
    
    rtsp_urls = []
    
    try:
        logger.info(f"Connecting to ONVIF camera at {ip_address}:{port}")
        
        # Create ONVIF camera instance
        camera = ONVIFCamera(ip_address, port, username, password)
        
        # Get media service
        media_service = camera.create_media_service()
        
        # Get profiles (each profile might have different streams)
        profiles = media_service.GetProfiles()
        
        for profile in profiles:
            try:
                # Get stream URI for this profile
                stream_setup = {
                    'Stream': 'RTP-Unicast',
                    'Transport': {'Protocol': 'RTSP'}
                }
                
                uri_response = media_service.GetStreamUri({
                    'StreamSetup': stream_setup,
                    'ProfileToken': profile.token
                })
                
                if hasattr(uri_response, 'Uri'):
                    rtsp_url = uri_response.Uri
                    rtsp_urls.append(rtsp_url)
                    logger.info(f"Found RTSP URL: {rtsp_url}")
                    
            except Exception as e:
                logger.warning(f"Error getting stream URI for profile {profile.token}: {e}")
        
    except Exception as e:
        logger.error(f"Error connecting to ONVIF camera: {e}")
    
    return rtsp_urls


def get_rtsp_url_template(brand: str, ip: str, channel: int = 1, substream: bool = False) -> str:
    """
    Generate RTSP URL template based on camera brand
    
    Args:
        brand: Camera brand (hikvision, dahua, cpplus, generic)
        ip: Camera IP address
        channel: Channel number (default 1)
        substream: Use substream instead of main stream
        
    Returns:
        RTSP URL template (user needs to replace username/password)
    """
    brand = brand.lower()
    
    if brand == "hikvision":
        # Hikvision format: rtsp://user:pass@ip:554/Streaming/Channels/XYZ
        stream_id = f"{channel}0{2 if substream else 1}"
        return f"rtsp://[username]:[password]@{ip}:554/Streaming/Channels/{stream_id}"
    
    elif brand == "dahua":
        # Dahua format: rtsp://user:pass@ip:554/cam/realmonitor?channel=X&subtype=Y
        subtype = 1 if substream else 0
        return f"rtsp://[username]:[password]@{ip}:554/cam/realmonitor?channel={channel}&subtype={subtype}"
    
    elif brand in ["cpplus", "cp plus", "cp-plus"]:
        # CP Plus format (multiple possible formats, most common ones)
        # Format 1 (most common): rtsp://user:pass@ip:554/cam/realmonitor?channel=X&subtype=Y
        # Format 2: rtsp://user:pass@ip/stream1 or rtsp://user:pass@ip/stream2
        # Using Dahua-compatible format as CP Plus often uses Dahua firmware
        subtype = 1 if substream else 0
        return f"rtsp://[username]:[password]@{ip}:554/cam/realmonitor?channel={channel}&subtype={subtype}"
    
    else:
        # Generic ONVIF
        return f"rtsp://[username]:[password]@{ip}:554/live/0/main"


def test_rtsp_connection(rtsp_url: str, timeout: int = 5) -> bool:
    """
    Test if an RTSP URL is accessible
    
    Args:
        rtsp_url: Full RTSP URL with credentials
        timeout: Connection timeout in seconds
        
    Returns:
        True if connection successful, False otherwise
    """
    import cv2
    
    try:
        logger.info(f"Testing RTSP connection...")
        
        cap = cv2.VideoCapture(rtsp_url)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        
        # Try to read a frame
        ret, frame = cap.read()
        cap.release()
        
        if ret and frame is not None:
            logger.info("✅ RTSP connection successful")
            return True
        else:
            logger.warning("❌ RTSP connection failed: Could not read frame")
            return False
            
    except Exception as e:
        logger.error(f"❌ RTSP connection test failed: {e}")
        return False
