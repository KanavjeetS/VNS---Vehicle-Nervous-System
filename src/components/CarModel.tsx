"use client";
import React, { useRef } from 'react';
import { useFrame } from '@react-three/fiber';
import { useVehicleStore } from '@/store/useVehicleStore';
import { Group } from 'three';
import { RoundedBox, Box } from '@react-three/drei';

const CarModel = () => {
    // Refs for animation
    const chassisRef = useRef<Group>(null);
    const flWheel = useRef<Group>(null);
    const frWheel = useRef<Group>(null);
    const rlWheel = useRef<Group>(null);
    const rrWheel = useRef<Group>(null);

    // State
    const { engineRUL, brakesHealth, batteryTemp, tirePressure } = useVehicleStore();

    // --- Dynamic Materials Logic ---
    // Engine: Glows from internal engine bay
    const engineColor = engineRUL < 20 ? '#ff0000' : (engineRUL < 50 ? '#ffa500' : '#444444');
    const engineEmissive = engineRUL < 50 ? 2 : 0;

    // Brakes: Disc glows red hot if failing
    const brakeColor = brakesHealth > 0.5 ? '#ff2200' : '#888888';
    const brakeEmissive = brakesHealth > 0.5 ? 3 : 0;

    // Battery: Underbody glow
    const batteryColor = batteryTemp > 40 ? '#ff0000' : '#00aaff';

    // Tires: Sidewall warning color
    const getTireColor = (pressure: number) => pressure < 28 ? '#ff0000' : '#111111';

    useFrame((state, delta) => {
        // Rotate wheels
        const speed = delta * 5;
        if (flWheel.current) flWheel.current.rotation.x += speed;
        if (frWheel.current) frWheel.current.rotation.x += speed;
        if (rlWheel.current) rlWheel.current.rotation.x += speed;
        if (rrWheel.current) rrWheel.current.rotation.x += speed;

        // Chassis Suspension Float
        if (chassisRef.current) {
            chassisRef.current.position.y = Math.sin(state.clock.elapsedTime * 2) * 0.005;
            // Subtle body roll simulates movement
            chassisRef.current.rotation.z = Math.sin(state.clock.elapsedTime) * 0.002;
        }
    });

    const Wheel = ({ position, rotation, pressure, refLink }: any) => (
        <group ref={refLink} position={position} rotation={rotation}>
            {/* Tire Rubber */}
            <mesh rotation={[0, 0, Math.PI / 2]}>
                <cylinderGeometry args={[0.35, 0.35, 0.25, 32]} />
                <meshStandardMaterial color={getTireColor(pressure)} roughness={0.8} />
            </mesh>
            {/* Rim */}
            <mesh rotation={[0, 0, Math.PI / 2]}>
                <cylinderGeometry args={[0.2, 0.2, 0.26, 16]} />
                <meshStandardMaterial color="#dddddd" metalness={0.9} roughness={0.1} />
            </mesh>
            {/* Brake Disc (Inside) */}
            <mesh position={[-0.1, 0, 0]} rotation={[0, 0, Math.PI / 2]}>
                <cylinderGeometry args={[0.25, 0.25, 0.05, 32]} />
                <meshStandardMaterial color={brakeColor} emissive={brakeColor} emissiveIntensity={brakeEmissive} />
            </mesh>
        </group>
    );

    return (
        <group dispose={null}>
            <group ref={chassisRef}>
                {/* --- CAR BODY --- */}
                {/* Main Fuselage (Cyberpunk/Sporty Shape) */}
                <RoundedBox args={[1.8, 0.4, 4]} radius={0.1} smoothness={4} position={[0, 0.6, 0]}>
                    <meshPhysicalMaterial
                        color="#1c1c1c"
                        metalness={0.8}
                        roughness={0.2}
                        clearcoat={1}
                        clearcoatRoughness={0.1}
                    />
                </RoundedBox>

                {/* Cabin / Glass Area */}
                <RoundedBox args={[1.4, 0.35, 2]} radius={0.3} smoothness={4} position={[0, 1.0, -0.2]}>
                    <meshPhysicalMaterial
                        color="#111"
                        metalness={0.9}
                        roughness={0}
                        transmission={0.4} // Glass-like
                        thickness={1}
                    />
                </RoundedBox>

                {/* --- ENGINE BAY (Rear/Mid) --- */}
                {/* Transparent cover to see engine */}
                <Box args={[1, 0.05, 1]} position={[0, 0.81, 1.2]}>
                    <meshPhysicalMaterial
                        color="#333"
                        transmission={0.8}
                        opacity={0.5}
                        transparent
                        roughness={0.1}
                    />
                </Box>
                {/* The Engine Itself */}
                <RoundedBox args={[0.8, 0.3, 0.8]} position={[0, 0.6, 1.2]} radius={0.05} smoothness={2}>
                    <meshStandardMaterial
                        color={engineColor}
                        emissive={engineColor}
                        emissiveIntensity={engineEmissive}
                        metalness={0.8}
                    />
                </RoundedBox>

                {/* --- BATTERY PACK (Underbody) --- */}
                {/* Glowing strips along the bottom */}
                <Box args={[1.6, 0.05, 3]} position={[0, 0.35, 0]}>
                    <meshStandardMaterial
                        color="#111"
                        emissive={batteryColor}
                        emissiveIntensity={2}
                    />
                </Box>

                {/* --- LIGHTS --- */}
                {/* Headlights */}
                <Box args={[1.6, 0.1, 0.1]} position={[0, 0.6, -1.95]}>
                    <meshStandardMaterial color="#ccffff" emissive="#ccffff" emissiveIntensity={5} />
                </Box>
                {/* Taillights */}
                <Box args={[1.6, 0.1, 0.1]} position={[0, 0.65, 1.95]}>
                    <meshStandardMaterial color="#ff0000" emissive="#ff0000" emissiveIntensity={3} />
                </Box>
            </group>

            {/* --- WHEELS --- */}
            <Wheel refLink={flWheel} position={[-0.9, 0.35, -1.4]} pressure={tirePressure[0]} rotation={[0, 0, 0]} />
            <Wheel refLink={frWheel} position={[0.9, 0.35, -1.4]} pressure={tirePressure[1]} rotation={[0, Math.PI, 0]} />
            <Wheel refLink={rlWheel} position={[-0.9, 0.35, 1.4]} pressure={tirePressure[2]} rotation={[0, 0, 0]} />
            <Wheel refLink={rrWheel} position={[0.9, 0.35, 1.4]} pressure={tirePressure[3]} rotation={[0, Math.PI, 0]} />
        </group>
    );
};

export default CarModel;
