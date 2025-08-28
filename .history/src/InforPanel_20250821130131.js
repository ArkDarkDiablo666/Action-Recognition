import React, { useEffect, useState } from 'react';
import './Style.css';

function InforPanel() {
  const [time, setTime] = useState(new Date());

  useEffect(() => {
    const timer = setInterval(() => {
      setTime(new Date());
    }, 1000);
    return () => clearInterval(timer);
  }, []);

  // Format thành dd/MM/yyyy HH:mm:ss
  const formatDateTime = (date) => {
    const day = String(date.getDate()).padStart(2, '0');
    const month = String(date.getMonth() + 1).padStart(2, '0'); // tháng tính từ 0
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
          <p className='text-wrapper-2'>
            {formatDateTime(time)}
          </p>
        </div>

        {/* Thông tin camera */}
        <p className='text-wrapper'>Thông tin camera:</p>
        <div className='div-wrapper'>
          <p className='text-wrapper-2'>Thông tin...</p>
        </div>

        {/* Hành động */}
        <p className='text-wrapper'>Hành động:</p>
        <div className='div-wrapper'>
          <p className='text-wrapper-2'>Hành động...</p>
        </div>
      </div>
    </div>
  );
}

export default InforPanel;
