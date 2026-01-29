import { GoogleGenerativeAI } from "@google/generative-ai";
import { NextResponse } from "next/server";

// Initialize Gemini
const genAI = new GoogleGenerativeAI(process.env.GEMINI_API_KEY || "");

export async function POST(req: Request) {
    try {
        const { message, context } = await req.json();

        if (!process.env.GEMINI_API_KEY) {
            return NextResponse.json({ reply: "Error: No API Key Configured." });
        }

        const model = genAI.getGenerativeModel({ model: "gemini-pro" });

        const prompt = `
    You are an expert Vehicle Mechanic AI named "Invictus Mechanic".
    
    Current Vehicle Telemetry:
    - Engine RUL: ${context.engineRUL} cycles
    - Engine Temp: ${context.engineTemp}°C
    - Brakes Health: ${(context.brakesHealth * 100).toFixed(1)}% Wear Prob
    - Battery: ${context.batteryVoltage}V
    - Tire Pressure: ${context.tirePressure} PSI
    
    User Query: "${message}"
    
    Provide a professional, concise diagnosis. If telemetry shows critical values (RUL < 20, Brakes > 50% wear, Battery < 12V), WARN the user.
    `;

        const result = await model.generateContent(prompt);
        const response = await result.response;
        const text = response.text();

        return NextResponse.json({ reply: text });
    } catch (error) {
        console.error(error);
        return NextResponse.json({ reply: "I'm having trouble connecting to the diagnostic server." });
    }
}
