import React from 'react';
import './Style.css';

function InforPanel() {
  return (
    <div className='info-panel'>
      <p>Thời gian:</p>
      <p type='text' className='div-wrapper'>real time</p>
      <p>Thông tin camera:</p>
      <p type='text' className='div-wrapper'>real time</p>
      <p>Hành động:</p>
      <p type='text' className='text-wrapper-2'>real time</p>
    </div>
  );
}

export default InforPanel;