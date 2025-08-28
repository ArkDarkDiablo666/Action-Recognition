import React, { useEffect, useState } from 'react';
import './Style.css';

function InforPanel() {
  const [time, setTime] = useState(new Date());
  const [cameraInfo, setCameraInfo] = useState("Đang tải...");

  useEffect(() => {
    // cập nhật thời gian mỗi giây
    const timer = setInterval(() => setTime(new Date()), 1000);
    return () => clearInterval(timer);
  }, []);

  // Lấy thông tin camera
  useEffect(() => {
    async function getCameraInfo() {
      try {
        // Yêu cầu quyền camera
        const stream = await navigator.mediaDevices.getUserMedia({ video: true });
        
        // Lấy danh sách thiết bị
        const devices = await navigator.mediaDevices.enumerateDevices();
        const videoDevices = devices.filter(d => d.kind === "videoinput");

        if (videoDevices.length > 0) {
          setCameraInfo(videoDevices[0].label || "Camera không rõ tên");
        } else {
          setCameraInfo("Không tìm thấy camera");
        }

        // Tắt stream để tránh camera bật liên tục
        stream.getTracks().forEach(track => track.stop());

      } catch (error) {
        setCameraInfo("Không truy cập được camera");
        console.error(error);
      }
    }

    getCameraInfo();
  }, []);

  // Format datetime
  const formatDateTime = (date) => {
    const day = String(date.getDate()).padStart(2, '0');
    const month = String(date.getMonth() + 1).padStart(2, '0');
    const year = date.getFullYear();
    const hours = String(date.getHours()).padStart(2, '0');
    const minutes = String(date.getMinutes()).padStart(2, '0');
    const seconds = String(date.getSeconds()).padStart(2, '0');
    return `${day}/${month}/${year} ${hours}:${minutes}:${seconds}`;
  };

  return (
    <div className='info-panel'>
      <div className='frame'>
        {/* Thời gian */}
        <p className='text-wrapper'>Thời gian:</p>
        <div className='div-wrapper'>
          <p className='text-wrapper-2'>{formatDateTime(time)}</p>
        </div>

        {/* Thông tin camera */}
        <p className='text-wrapper'>Thông tin camera:</p>
        <div className='div-wrapper'>
          <p className='text-wrapper-2'>{cameraInfo}</p>
        </div>

        {/* Hành động */}
        <p className='text-wrapper'>Hành động:</p>
        <div className='div-wrapper'>
          <p className='text-wrapper-2'>Hành động...</p>
        </div>
                {/* Live status indicator */}
        <div style={{ 
          display: 'flex', 
          alignItems: 'center', 
          gap: '8px',
          marginTop: 'auto'
        }}>
        <div style={{ 
          width: '12px', 
          height: '12px', 
          backgroundColor: '#4caf50', 
          borderRadius: '50%',
          animation: 'pulse 1.5s infinite'
        }}></div>
        <span style={{ fontSize: '14px', color: '#4caf50', fontWeight: 'bold' }}>
          LIVE
        </span>
        </div>
      </div>
    </div>
  );
}

export default InforPanel;
