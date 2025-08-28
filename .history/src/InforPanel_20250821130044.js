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

  return (
    <div className='info-panel'>
      <div className='frame'>
        {/* Thời gian */}
        <p className='text-wrapper'>Thời gian:</p>
        <div className='div-wrapper'>
          <p className='text-wrapper-2'>
            {time.toLocaleTimeString('vi-VN')}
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
