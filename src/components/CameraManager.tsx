import React, { useState, useEffect } from 'react';
import { apiService, CameraConfig, CameraStatus, DiscoveredCamera } from '../api/service';
import { Video, Plus, Trash2, Eye, Radio, Search, X } from 'lucide-react';

export function CameraManager() {
    const [cameras, setCameras] = useState<CameraConfig[]>([]);
    const [statuses, setStatuses] = useState<Map<string, CameraStatus>>(new Map());
    const [loading, setLoading] = useState(true);
    const [showAddForm, setShowAddForm] = useState(false);
    const [discovering, setDiscovering] = useState(false);
    const [discovered, setDiscovered] = useState<DiscoveredCamera[]>([]);
    const [viewingCamera, setViewingCamera] = useState<string | null>(null);

    // Form state
    const [formData, setFormData] = useState({
        name: '',
        rtsp_url: '',
        brand: 'generic',
        ip: '',
        channel: '1',
        username: 'admin',
        password: '',
        enabled: true,
    });

    const getRtspTemplate = (brand: string, ip: string, channel: string) => {
        const addr = ip || '[IP]';
        switch (brand.toLowerCase()) {
            case 'hikvision':
                return `rtsp://[username]:[password]@${addr}:554/Streaming/Channels/${channel}01`;
            case 'dahua':
            case 'cpplus':
                return `rtsp://[username]:[password]@${addr}:554/cam/realmonitor?channel=${channel}&subtype=0`;
            default:
                return `rtsp://[username]:[password]@${addr}:554/live/0/main`;
        }
    };

    // Auto-update RTSP URL when IP, Brand or Channel changes (if empty or matches template)
    useEffect(() => {
        if (formData.brand !== 'generic') {
            const template = getRtspTemplate(formData.brand, formData.ip, formData.channel);
            const finalUrl = template
                .replace('[username]', formData.username || 'admin')
                .replace('[password]', formData.password || 'password');

            setFormData(prev => ({ ...prev, rtsp_url: finalUrl }));
        }
    }, [formData.brand, formData.ip, formData.channel, formData.username, formData.password]);

    useEffect(() => {
        loadCameras();
        const interval = setInterval(updateStatuses, 3000); // Update statuses every 3s
        return () => clearInterval(interval);
    }, []);

    const loadCameras = async () => {
        try {
            const response = await apiService.getCameras();
            setCameras(response.cameras);
            await updateStatuses();
        } catch (error) {
            console.error('Failed to load cameras:', error);
        } finally {
            setLoading(false);
        }
    };

    const updateStatuses = async () => {
        try {
            const statusMap = new Map<string, CameraStatus>();
            for (const camera of cameras) {
                const status = await apiService.getCameraStatus(camera.id);
                statusMap.set(camera.id, status);
            }
            setStatuses(statusMap);
        } catch (error) {
            console.error('Failed to update statuses:', error);
        }
    };

    const handleAddCamera = async (e: React.FormEvent) => {
        e.preventDefault();
        try {
            await apiService.addCamera(formData);
            await loadCameras();
            setShowAddForm(false);
            setFormData({
                name: '',
                rtsp_url: '',
                brand: 'generic',
                username: '',
                password: '',
                enabled: true,
            });
        } catch (error) {
            console.error('Failed to add camera:', error);
            alert('Failed to add camera: ' + (error as Error).message);
        }
    };

    const handleDeleteCamera = async (id: string) => {
        if (!confirm('Are you sure you want to delete this camera?')) return;

        try {
            await apiService.deleteCamera(id);
            await loadCameras();
        } catch (error) {
            console.error('Failed to delete camera:', error);
            alert('Failed to delete camera');
        }
    };

    const handleDiscover = async () => {
        setDiscovering(true);
        try {
            const response = await apiService.discoverCameras(10);
            setDiscovered(response.discovered);
            if (response.count === 0) {
                alert('No cameras discovered. Make sure cameras are on the same network.');
            }
        } catch (error) {
            console.error('Discovery failed:', error);
            alert('Discovery failed: ' + (error as Error).message);
        } finally {
            setDiscovering(false);
        }
    };

    const handleAddDiscoveredCamera = (camera: DiscoveredCamera) => {
        setFormData({
            name: `${camera.manufacturer} ${camera.model}`,
            rtsp_url: camera.rtsp_urls[0] || '',
            brand: camera.manufacturer.toLowerCase(),
            username: 'admin',
            password: '',
            enabled: true,
        });
        setShowAddForm(true);
        setDiscovered([]);
    };

    if (loading) {
        return (
            <div className="min-h-screen bg-gradient-to-br from-gray-900 via-purple-900 to-gray-900 p-8">
                <div className="text-white text-center">Loading cameras...</div>
            </div>
        );
    }

    return (
        <div className="min-h-screen bg-gradient-to-br from-gray-900 via-purple-900 to-gray-900 p-8">
            <div className="max-w-6xl mx-auto">
                {/* Header */}
                <div className="flex items-center justify-between mb-8">
                    <div className="flex items-center gap-3">
                        <Video className="w-8 h-8 text-purple-400" />
                        <h1 className="text-3xl font-bold text-white">Camera Manager</h1>
                    </div>
                    <div className="flex gap-3">
                        <button
                            onClick={handleDiscover}
                            disabled={discovering}
                            className="flex items-center gap-2 px-4 py-2 bg-blue-600 hover:bg-blue-700 text-white rounded-lg transition-colors disabled:opacity-50"
                        >
                            <Search className="w-4 h-4" />
                            {discovering ? 'Discovering...' : 'Discover Cameras'}
                        </button>
                        <button
                            onClick={() => setShowAddForm(true)}
                            className="flex items-center gap-2 px-4 py-2 bg-purple-600 hover:bg-purple-700 text-white rounded-lg transition-colors"
                        >
                            <Plus className="w-4 h-4" />
                            Add Camera
                        </button>
                    </div>
                </div>

                {/* Discovered Cameras */}
                {discovered.length > 0 && (
                    <div className="bg-gray-800/50 backdrop-blur-sm rounded-xl p-6 mb-6 border border-gray-700">
                        <h2 className="text-xl font-semibold text-white mb-4">
                            Discovered Cameras ({discovered.length})
                        </h2>
                        <div className="space-y-3">
                            {discovered.map((camera, idx) => (
                                <div
                                    key={idx}
                                    className="flex items-center justify-between bg-gray-700/50 rounded-lg p-4"
                                >
                                    <div>
                                        <div className="text-white font-medium">
                                            {camera.manufacturer} {camera.model}
                                        </div>
                                        <div className="text-sm text-gray-400">
                                            {camera.ip_address}:{camera.port}
                                        </div>
                                    </div>
                                    <button
                                        onClick={() => handleAddDiscoveredCamera(camera)}
                                        className="px-3 py-1 bg-green-600 hover:bg-green-700 text-white text-sm rounded transition-colors"
                                    >
                                        Add
                                    </button>
                                </div>
                            ))}
                        </div>
                        <button
                            onClick={() => setDiscovered([])}
                            className="mt-4 text-sm text-gray-400 hover:text-white"
                        >
                            Clear
                        </button>
                    </div>
                )}

                {/* Add Camera Form */}
                {showAddForm && (
                    <div className="bg-gray-800/50 backdrop-blur-sm rounded-xl p-6 mb-6 border border-gray-700">
                        <div className="flex items-center justify-between mb-4">
                            <h2 className="text-xl font-semibold text-white">Add New Camera</h2>
                            <button
                                onClick={() => setShowAddForm(false)}
                                className="text-gray-400 hover:text-white"
                            >
                                <X className="w-5 h-5" />
                            </button>
                        </div>
                        <form onSubmit={handleAddCamera} className="space-y-4">
                            <div>
                                <label className="block text-sm font-medium text-gray-300 mb-1">
                                    Camera Name
                                </label>
                                <input
                                    type="text"
                                    value={formData.name}
                                    onChange={(e) => setFormData({ ...formData, name: e.target.value })}
                                    className="w-full px-3 py-2 bg-gray-700 border border-gray-600 rounded-lg text-white focus:ring-2 focus:ring-purple-500"
                                    placeholder="Front Door Camera"
                                    required
                                />
                            </div>
                            <div>
                                <label className="block text-sm font-medium text-gray-300 mb-1">
                                    RTSP URL
                                </label>
                                <input
                                    type="text"
                                    value={formData.rtsp_url}
                                    onChange={(e) => setFormData({ ...formData, rtsp_url: e.target.value })}
                                    className="w-full px-3 py-2 bg-gray-700 border border-gray-600 rounded-lg text-white focus:ring-2 focus:ring-purple-500 font-mono text-sm"
                                    placeholder="rtsp://admin:password@192.168.1.100:554/stream"
                                    required
                                />
                                <p className="text-xs text-gray-400 mt-1">
                                    Format: rtsp://username:password@ip:port/path
                                </p>
                            </div>
                            <div className="grid grid-cols-2 gap-4">
                                <div>
                                    <label className="block text-sm font-medium text-gray-300 mb-1">
                                        Brand
                                    </label>
                                    <select
                                        value={formData.brand}
                                        onChange={(e) => setFormData({ ...formData, brand: e.target.value })}
                                        className="w-full px-3 py-2 bg-gray-700 border border-gray-600 rounded-lg text-white focus:ring-2 focus:ring-purple-500"
                                    >
                                        <option value="generic">Generic/ONVIF</option>
                                        <option value="hikvision">Hikvision</option>
                                        <option value="dahua">Dahua</option>
                                        <option value="cpplus">CP Plus</option>
                                    </select>
                                </div>
                                {formData.brand !== 'generic' && (
                                    <div>
                                        <label className="block text-sm font-medium text-gray-300 mb-1">
                                            Channel Number
                                        </label>
                                        <input
                                            type="number"
                                            value={formData.channel}
                                            onChange={(e) => setFormData({ ...formData, channel: e.target.value })}
                                            className="w-full px-3 py-2 bg-gray-700 border border-gray-600 rounded-lg text-white focus:ring-2 focus:ring-purple-500"
                                            min="1"
                                            max="64"
                                        />
                                    </div>
                                )}
                            </div>

                            {formData.brand !== 'generic' && (
                                <div>
                                    <label className="block text-sm font-medium text-gray-300 mb-1">
                                        Camera IP Address
                                    </label>
                                    <input
                                        type="text"
                                        value={formData.ip}
                                        onChange={(e) => setFormData({ ...formData, ip: e.target.value })}
                                        className="w-full px-3 py-2 bg-gray-700 border border-gray-600 rounded-lg text-white focus:ring-2 focus:ring-purple-500"
                                        placeholder="192.168.1.100"
                                    />
                                </div>
                            )}

                            <div className="grid grid-cols-2 gap-4">
                                <div>
                                    <label className="block text-sm font-medium text-gray-300 mb-1">
                                        Username
                                    </label>
                                    <input
                                        type="text"
                                        value={formData.username}
                                        onChange={(e) => setFormData({ ...formData, username: e.target.value })}
                                        className="w-full px-3 py-2 bg-gray-700 border border-gray-600 rounded-lg text-white focus:ring-2 focus:ring-purple-500"
                                        placeholder="admin"
                                    />
                                </div>
                                <div>
                                    <label className="block text-sm font-medium text-gray-300 mb-1">
                                        Password
                                    </label>
                                    <input
                                        type="password"
                                        value={formData.password}
                                        onChange={(e) => setFormData({ ...formData, password: e.target.value })}
                                        className="w-full px-3 py-2 bg-gray-700 border border-gray-600 rounded-lg text-white focus:ring-2 focus:ring-purple-500"
                                        placeholder="password"
                                    />
                                </div>
                            </div>
                            <div className="flex gap-4">
                                <button
                                    type="submit"
                                    className="flex-1 px-4 py-2 bg-purple-600 hover:bg-purple-700 text-white rounded-lg transition-colors"
                                >
                                    Add Camera
                                </button>
                                <button
                                    type="button"
                                    onClick={() => setShowAddForm(false)}
                                    className="flex-1 px-4 py-2 bg-gray-600 hover:bg-gray-700 text-white rounded-lg transition-colors"
                                >
                                    Cancel
                                </button>
                            </div>
                        </form>
                    </div>
                )}

                {/* Camera List */}
                <div className="space-y-4">
                    <h2 className="text-xl font-semibold text-white">
                        Cameras ({cameras.length})
                    </h2>
                    {cameras.length === 0 ? (
                        <div className="bg-gray-800/50 backdrop-blur-sm rounded-xl p-12 border border-gray-700 text-center">
                            <Video className="w-16 h-16 text-gray-600 mx-auto mb-4" />
                            <p className="text-gray-400 mb-4">No cameras configured</p>
                            <button
                                onClick={() => setShowAddForm(true)}
                                className="px-4 py-2 bg-purple-600 hover:bg-purple-700 text-white rounded-lg transition-colors"
                            >
                                Add Your First Camera
                            </button>
                        </div>
                    ) : (
                        cameras.map((camera) => {
                            const status = statuses.get(camera.id);
                            const isConnected = status?.connected ?? false;

                            return (
                                <div
                                    key={camera.id}
                                    className="bg-gray-800/50 backdrop-blur-sm rounded-xl p-6 border border-gray-700 hover:border-gray-600 transition-colors"
                                >
                                    <div className="flex items-start justify-between">
                                        <div className="flex-1">
                                            <div className="flex items-center gap-3 mb-2">
                                                <div className={`w-3 h-3 rounded-full ${isConnected ? 'bg-green-500' : 'bg-red-500'}`} />
                                                <h3 className="text-lg font-semibold text-white">
                                                    {camera.name}
                                                </h3>
                                                <span className="px-2 py-1 bg-gray-700 text-gray-300 text-xs rounded">
                                                    {camera.brand}
                                                </span>
                                            </div>
                                            <div className="text-sm text-gray-400 space-y-1">
                                                <div>Status: {isConnected ? '🟢 Connected' : '🔴 Offline'}</div>
                                                {status?.last_frame_time && (
                                                    <div>Last frame: {new Date(status.last_frame_time).toLocaleTimeString()}</div>
                                                )}
                                            </div>
                                        </div>
                                        <div className="flex gap-2">
                                            <button
                                                onClick={() => setViewingCamera(camera.id)}
                                                disabled={!isConnected}
                                                className="flex items-center gap-2 px-3 py-2 bg-blue-600 hover:bg-blue-700 text-white rounded-lg transition-colors disabled:opacity-50 disabled:cursor-not-allowed"
                                            >
                                                <Eye className="w-4 h-4" />
                                                View
                                            </button>
                                            <button
                                                onClick={() => handleDeleteCamera(camera.id)}
                                                className="p-2 bg-red-600 hover:bg-red-700 text-white rounded-lg transition-colors"
                                            >
                                                <Trash2 className="w-4 h-4" />
                                            </button>
                                        </div>
                                    </div>
                                </div>
                            );
                        })
                    )}
                </div>

                {/* Live View Modal */}
                {viewingCamera && (
                    <div className="fixed inset-0 bg-black/80 flex items-center justify-center z-50 p-8">
                        <div className="bg-gray-900 rounded-xl max-w-4xl w-full max-h-full overflow-auto">
                            <div className="flex items-center justify-between p-6 border-b border-gray-700">
                                <h3 className="text-xl font-semibold text-white">
                                    {cameras.find(c => c.id === viewingCamera)?.name}
                                </h3>
                                <button
                                    onClick={() => setViewingCamera(null)}
                                    className="text-gray-400 hover:text-white"
                                >
                                    <X className="w-6 h-6" />
                                </button>
                            </div>
                            <div className="p-6">
                                <img
                                    src={apiService.getCameraStreamUrl(viewingCamera)}
                                    alt="Live camera feed"
                                    className="w-full rounded-lg"
                                />
                            </div>
                        </div>
                    </div>
                )}
            </div>
        </div>
    );
}
