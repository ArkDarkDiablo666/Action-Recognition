import React from 'react';
import './Style.css';

function InforPanel() {
  return (
    <div className='info-panel'>
      <div className='frame'>
        <p className='text-wrapper'>Thời gian:</p>
        <div className='div-wrapper'>
          <p className='text-wrapper-2'>real time</p>
        </div>
        <p className='text-wrapper'>Thời gian:</p>
        <p className='text-wrapper'>Thời gian:</p>
      </div>
    </div>
  );
}

export default InforPanel;