"use client";
import React, { Suspense } from 'react';
import { Canvas } from '@react-three/fiber';
import { OrbitControls, Environment, ContactShadows } from '@react-three/drei';
import CarModel from './CarModel';

const DigitalTwinCanvas = () => {
    return (
        <div className="w-full h-full min-h-[500px] bg-slate-950 rounded-lg overflow-hidden relative">
            <div className="absolute top-4 left-4 z-10 p-2 bg-black/50 text-white rounded backdrop-blur-sm">
                <h3 className="font-bold">Digital Twin Viewer</h3>
                <p className="text-xs text-gray-300">Interact to rotate/zoom</p>
            </div>

            <Canvas shadows camera={{ position: [5, 5, 5], fov: 45 }}>
                <Suspense fallback={null}>
                    <Environment preset="city" />

                    <CarModel />

                    <ContactShadows position={[0, 0, 0]} opacity={0.4} scale={10} blur={2.5} far={4} />
                    <OrbitControls minPolarAngle={0} maxPolarAngle={Math.PI / 2} />
                </Suspense>
            </Canvas>
        </div>
    );
};

export default DigitalTwinCanvas;
