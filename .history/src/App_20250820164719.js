import { CameraView } from './CameraView';
import { InfoPanel } from './InforPanel'; 

function App() {
  return (
    <div className="flex flex-row">
      <CameraView />
      <InfoPanel />
    </div>
  );
}

export default App;
