import { create } from 'zustand';

interface VehicleState {
  // Real-time Data
  engineRUL: number;
  engineTemp: number;
  brakesHealth: number; // 0-1 probability of failure
  batteryVoltage: number;
  batteryTemp: number;
  tirePressure: [number, number, number, number]; // FL, FR, RL, RR
  
  // Status
  isEngineRunning: boolean;
  
  // Actions to update state (simulated or from API)
  updateData: (data: Partial<VehicleState>) => void;
  reset: () => void;
}

export const useVehicleStore = create<VehicleState>((set) => ({
  engineRUL: 100,
  engineTemp: 90,
  brakesHealth: 0.05,
  batteryVoltage: 12.6,
  batteryTemp: 25,
  tirePressure: [32, 32, 32, 32],
  isEngineRunning: true,
  
  updateData: (data) => set((state) => ({ ...state, ...data })),
  reset: () => set({
    engineRUL: 100,
    engineTemp: 90,
    brakesHealth: 0.05,
    batteryVoltage: 12.6,
    tirePressure: [32, 32, 32, 32]
  })
}));
