import React, { useEffect, useRef, useState } from 'react';
import axios from 'axios';

function CameraView() {
  const videoRef = useRef(null);
  const canvasRef = useRef(null);
  const [confidences, setConfidences] = useState([]);
  const [currentTime, setCurrentTime] = useState('');
  const [cameraInfo, setCameraInfo] = useState('HD User Facing (0408:a061)');
  const [violentAction, setViolentAction] = useState('Hành động...');

  // Cập nhật thời gian real-time
  useEffect(() => {
    const updateTime = () => {
      const now = new Date();
      const timeString = now.toLocaleString('vi-VN', {
        day: '2-digit',
        month: '2-digit', 
        year: 'numeric',
        hour: '2-digit',
        minute: '2-digit',
        second: '2-digit'
      });
      setCurrentTime(timeString);
    };

    updateTime();
    const timeInterval = setInterval(updateTime, 1000);
    
    return () => clearInterval(timeInterval);
  }, []);

  useEffect(() => {
    const getCamera = async () => {
      try {
        const stream = await navigator.mediaDevices.getUserMedia({ video: true });
        if (videoRef.current) {
          videoRef.current.srcObject = stream;
          
          // Lấy thông tin camera
          const track = stream.getVideoTracks()[0];
          if (track && track.label) {
            setCameraInfo(track.label);
          }
        }
      } catch (error) {
        console.error("Error accessing the camera: ", error);
      }
    };
    getCamera();

    const videoElement = videoRef.current;
    const canvas = document.createElement('canvas');
    canvasRef.current = canvas;
    canvas.style.position = 'absolute';
    canvas.style.top = '0';
    canvas.style.left = '0';
    canvas.style.width = '100%';
    canvas.style.height = '100%';
    videoElement.parentElement.appendChild(canvas);

    // Hàm xác định action dựa trên confidence
    const getAction = (confidence) => {
      console.log('Confidence value:', confidence, 'Type:', typeof confidence);
      
      const confNum = parseFloat(confidence);
      const THRESHOLD = 0.9; 
      
      return confNum >= THRESHOLD ? 'normal' : 'violent';
    };

    const sendFrame = async () => {
      if (!videoElement || videoElement.readyState < 2) return;

      const width = videoElement.videoWidth;
      const height = videoElement.videoHeight;
      canvas.width = width;
      canvas.height = height;

      const ctx = canvas.getContext('2d');
      ctx.clearRect(0, 0, width, height);
      ctx.drawImage(videoElement, 0, 0, width, height);

      const base64Image = canvas.toDataURL('image/jpeg').split(',')[1];

      try {
        const response = await axios.post('http://127.0.0.1:8000/api/detect/', {
          image: base64Image
        });

        const results = response.data.results;
        
        // Xử lý kết quả với cùng một logic
        const processedResults = results.map(person => ({
          ...person,
          action: getAction(person.confidence)
        }));

        drawResults(ctx, processedResults);

        // Kiểm tra có hành động violent không
        const hasViolent = processedResults.some(p => p.action === 'violent');
        if (hasViolent) {
          const now = new Date();
          const violentTime = now.toLocaleString('vi-VN', {
            day: '2-digit',
            month: '2-digit',
            year: 'numeric',
            hour: '2-digit',
            minute: '2-digit',
            second: '2-digit'
          });
          // Clear hành động violent cũ và ghi violent mới
          setViolentAction(`Violent - ${violentTime}`);
        }

        // Cập nhật danh sách confidence
        setConfidences(processedResults.map(p => ({
          id: p.id || p.bbox.join(','),
          confidence: p.confidence,
          action: p.action
        })));

      } catch (err) {
        console.error("Error sending frame:", err);
      }
    };

    const drawResults = (ctx, results) => {
      if (!results) return;
      results.forEach(person => {
        const [x1, y1, x2, y2] = person.bbox;
        const color = person.action === 'violent' ? 'red' : 'green';
        
        ctx.strokeStyle = color;
        ctx.lineWidth = 3;
        ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);

        ctx.fillStyle = color;
        ctx.font = '16px Arial';
        ctx.fillText(`${person.action} (${person.confidence.toFixed(2)})`, x1 + 2, y1 - 5);
      });
    };

    const intervalId = setInterval(sendFrame, 500);

    return () => {
      if (videoElement && videoElement.srcObject) {
        videoElement.srcObject.getTracks().forEach(track => track.stop());
      }
      clearInterval(intervalId);
      if (canvas && canvas.parentElement) canvas.parentElement.removeChild(canvas);
    };
  }, []);

  return (
    <div style={{ display: 'flex', width: '100vw', height: '100vh', backgroundColor: '#f0f0f0' }}>
      {/* Camera View */}
      <div className='camera-view' style={{ 
        position: 'relative', 
        flex: '1', 
        backgroundColor: '#000',
        border: '2px solid #ccc'
      }}>
        <video
          ref={videoRef}
          autoPlay
          playsInline
          style={{ width: '100%', height: '100%', objectFit: 'cover' }}
        />
        
        {/* Hiển thị danh sách confidence trên video */}
        <div style={{ 
          position: 'absolute', 
          top: '10px', 
          left: '10px', 
          color: 'yellow', 
          background: 'rgba(0,0,0,0.7)', 
          padding: '8px',
          borderRadius: '4px',
          fontSize: '14px'
        }}>
          {confidences.map(p => (
            <div key={p.id} style={{ marginBottom: '2px' }}>
              {p.id}: {p.action} ({p.confidence.toFixed(2)})
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}

export default CameraView;