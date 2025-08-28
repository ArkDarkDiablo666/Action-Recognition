import { CameraView } from './CameraView';
import { InfoPanel } from './InforPanel'; 

function App() {
  return (
    <div className="flex h-screen">
      {/* Camera chiếm 2/3, nền vàng */}
      <div className="flex-2 w-2/3 bg-yellow-100">
        <CameraView />
      </div>

      {/* Info chiếm 1/3, nền trắng */}
      <div className="flex-1 w-1/3 bg-white p-4">
        <InfoPanel />
      </div>
    </div>
  );
}

export default App;
