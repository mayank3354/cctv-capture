#!/bin/bash

# Get network IP address
IP=$(ip addr show | grep "inet " | grep -v 127.0.0.1 | awk '{print $2}' | cut -d/ -f1 | head -1)

echo "=================================================="
echo "🚀 SafeEye CCTV Analytics - Network Server Startup"
echo "=================================================="
echo ""
echo "📱 Your Network IP: $IP"
echo ""
echo "🔧 Backend will run on:"
echo "   - Local:   http://localhost:8000"
echo "   - Network: http://$IP:8000"
echo ""
echo "🎨 Frontend will run on:"
echo "   - Local:   http://localhost:3000"
echo "   - Network: http://$IP:3000"
echo ""
echo "📱 On your phone, open: http://$IP:3000"
echo ""
echo "=================================================="
echo ""
echo "Starting servers in 3 seconds..."
sleep 3

# Start backend in background
echo "🔧 Starting backend..."
cd backend
python3 main.py --host 0.0.0.0 --port 8000 &
BACKEND_PID=$!
cd ..

# Wait for backend to start
sleep 3

# Start frontend
echo "🎨 Starting frontend..."
npm run dev -- --host 0.0.0.0

# Cleanup on exit
trap "kill $BACKEND_PID; exit" INT TERM
