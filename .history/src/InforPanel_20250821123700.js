import React from 'react';
import './Style.css';

function InforPanel() {
  return (
    <div className='info-panel'>
      <div className='frame'>
        <p className='text-wrapper'>Thời gian:</p>
        <div className='div-wrapper'>
          <p className='text-wrapper-2'>Thời gian...</p>
        </div>
        <p className='text-wrapper'>Thông tin camera:</p>
        <div className='div-wrapper'>
          <p className='text-wrapper-2'>Thông tin...</p>
        </div>
        <p className='text-wrapper'>Hành động:</p>
        <div className='div-wrapper'>
          <p className='text-wrapper-2'>Hành động...</p>
        </div>
      </div>
    </div>
  );
}

export default InforPanel;