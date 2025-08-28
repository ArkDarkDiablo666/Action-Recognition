import { CameraView } from './CameraView';
import { InfoPanel } from './InforPanel'; 

function App() {
  return (
    <div className="flex">
      <div className="w-2/3">
        <CameraView />
      </div>
      <div className="w-1/3">
        <InfoPanel />
      </div>
    </div>
  );
}

export default App;
