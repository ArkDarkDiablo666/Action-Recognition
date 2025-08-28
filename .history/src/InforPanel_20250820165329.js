import React from "react";
import "./InforPanel.css";

export const InfoPanel = () => {
  return (
    <div className="info-panel">
      <div className="frame">
        <div className="div">
          <div className="text-wrapper">Thời gian</div>

          <div className="div-wrapper">
            <div className="text-wrapper-2" type="text">Nhập thời gian</div>
          </div>
        </div>

        <div className="div">
          <div className="text-wrapper">Thông tin camera</div>

          <div className="div-wrapper">
            <div className="text-wrapper-2" type="text">Nhập thông tin</div>
          </div>
        </div>

        <div className="div">
          <div className="text-wrapper">Hành động</div>

          <div className="div-wrapper">
            <div className="text-wrapper-2" type="text">Nhập tên hành động</div>
          </div>
        </div>
      </div>
    </div>
  );
};
