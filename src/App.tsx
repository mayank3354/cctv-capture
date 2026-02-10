import { useState } from 'react';
import { Video, Upload, BarChart3, Store, Camera, Users } from 'lucide-react';
import { Dashboard } from './components/Dashboard';
import { UploadPage } from './components/UploadPage';
import { ComparisonPage } from './components/ComparisonPage';
import { StoresPage } from './components/StoresPage';
import { RealTimeAnalysis } from './components/RealTimeAnalysis';
import { PeopleCountingPage } from './components/PeopleCountingPage';
import { CameraManager } from './components/CameraManager';

type TabType = 'dashboard' | 'upload' | 'comparison' | 'stores' | 'realtime' | 'people' | 'cameras';

export default function App() {
  const [activeTab, setActiveTab] = useState<TabType>('stores');
  const [selectedStore, setSelectedStore] = useState('Mumbai Central Store - Mumbai, Maharashtra');

  return (
    <div className="min-h-screen bg-gradient-to-br from-slate-800 via-slate-700 to-slate-900">
      {/* Header - Mobile Responsive */}
      <header className="bg-slate-900/50 border-b border-slate-700 px-3 sm:px-6 py-3 sm:py-4">
        <div className="flex items-center justify-between gap-2 sm:gap-4">
          <div className="flex items-center gap-2 sm:gap-3">
            <div className="bg-gradient-to-br from-blue-500 to-purple-600 p-1.5 sm:p-2 rounded-lg">
              <Video className="w-4 h-4 sm:w-6 sm:h-6 text-white" />
            </div>
            <div>
              <h1 className="text-white text-sm sm:text-base font-semibold">CCTV Analytics</h1>
              <p className="text-slate-400 text-xs hidden sm:block">Mobile Store Intelligence Platform</p>
            </div>
          </div>
          <select
            value={selectedStore}
            onChange={(e) => setSelectedStore(e.target.value)}
            className="bg-slate-700 text-white px-2 sm:px-4 py-1.5 sm:py-2 rounded-lg border border-slate-600 focus:outline-none focus:ring-2 focus:ring-blue-500 text-xs sm:text-sm max-w-[140px] sm:max-w-none"
          >
            <option>Mumbai Central Store - Mumbai, Maharashtra</option>
            <option>Delhi Test Store - Delhi, India</option>
            <option>Bangalore Store - Bangalore, Karnataka</option>
          </select>
        </div>
      </header>

      {/* Navigation - Mobile Scrollable */}
      <nav className="bg-slate-800/50 border-b border-slate-700 overflow-x-auto">
        <div className="flex gap-1 sm:gap-4 px-2 sm:px-6 min-w-max">
          <button
            onClick={() => setActiveTab('dashboard')}
            className={`py-3 sm:py-4 px-3 sm:px-4 border-b-2 transition-colors whitespace-nowrap touch-manipulation ${activeTab === 'dashboard'
              ? 'border-blue-500 text-white'
              : 'border-transparent text-slate-400 hover:text-slate-200'
              }`}
          >
            <div className="flex items-center gap-2">
              <BarChart3 className="w-4 h-4" />
              <span className="text-xs sm:text-sm">Dashboard</span>
            </div>
          </button>
          <button
            onClick={() => setActiveTab('upload')}
            className={`py-3 sm:py-4 px-3 sm:px-4 border-b-2 transition-colors whitespace-nowrap touch-manipulation ${activeTab === 'upload'
              ? 'border-blue-500 text-white'
              : 'border-transparent text-slate-400 hover:text-slate-200'
              }`}
          >
            <div className="flex items-center gap-2">
              <Upload className="w-4 h-4" />
              <span className="text-xs sm:text-sm">Upload</span>
            </div>
          </button>
          <button
            onClick={() => setActiveTab('people')}
            className={`py-3 sm:py-4 px-3 sm:px-4 border-b-2 transition-colors whitespace-nowrap touch-manipulation ${activeTab === 'people'
              ? 'border-blue-500 text-white'
              : 'border-transparent text-slate-400 hover:text-slate-200'
              }`}
          >
            <div className="flex items-center gap-2">
              <Users className="w-4 h-4" />
              <span className="text-xs sm:text-sm">People</span>
            </div>
          </button>
          <button
            onClick={() => setActiveTab('cameras')}
            className={`py-3 sm:py-4 px-3 sm:px-4 border-b-2 transition-colors whitespace-nowrap touch-manipulation ${activeTab === 'cameras'
              ? 'border-blue-500 text-white'
              : 'border-transparent text-slate-400 hover:text-slate-200'
              }`}
          >
            <div className="flex items-center gap-2">
              <Video className="w-4 h-4" />
              <span className="text-xs sm:text-sm">Cameras</span>
            </div>
          </button>
          <button
            onClick={() => setActiveTab('comparison')}
            className={`py-3 sm:py-4 px-3 sm:px-4 border-b-2 transition-colors whitespace-nowrap touch-manipulation ${activeTab === 'comparison'
              ? 'border-blue-500 text-white'
              : 'border-transparent text-slate-400 hover:text-slate-200'
              }`}
          >
            <div className="flex items-center gap-2">
              <BarChart3 className="w-4 h-4" />
              <span className="text-xs sm:text-sm">Compare</span>
            </div>
          </button>
          <button
            onClick={() => setActiveTab('stores')}
            className={`py-3 sm:py-4 px-3 sm:px-4 border-b-2 transition-colors whitespace-nowrap touch-manipulation ${activeTab === 'stores'
              ? 'border-blue-500 text-white'
              : 'border-transparent text-slate-400 hover:text-slate-200'
              }`}
          >
            <div className="flex items-center gap-2">
              <Store className="w-4 h-4" />
              <span className="text-xs sm:text-sm">Stores</span>
            </div>
          </button>
          <button
            onClick={() => setActiveTab('realtime')}
            className={`py-3 sm:py-4 px-3 sm:px-4 border-b-2 transition-colors whitespace-nowrap touch-manipulation ${activeTab === 'realtime'
              ? 'border-blue-500 text-white'
              : 'border-transparent text-slate-400 hover:text-slate-200'
              }`}
          >
            <div className="flex items-center gap-2">
              <Camera className="w-4 h-4" />
              <span className="text-xs sm:text-sm">Live</span>
            </div>
          </button>
        </div>
      </nav>

      {/* Main Content - Responsive Padding */}
      <main className="p-3 sm:p-6">
        {activeTab === 'dashboard' && <Dashboard />}
        {activeTab === 'upload' && <UploadPage selectedStore={selectedStore} />}
        {activeTab === 'people' && <PeopleCountingPage selectedStore={selectedStore} />}
        {activeTab === 'cameras' && <CameraManager />}
        {activeTab === 'comparison' && <ComparisonPage />}
        {activeTab === 'stores' && <StoresPage />}
        {activeTab === 'realtime' && <RealTimeAnalysis />}
      </main>
    </div>
  );
}
