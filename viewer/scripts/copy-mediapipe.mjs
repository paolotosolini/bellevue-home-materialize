// Copy MediaPipe's wasm runtime from node_modules into public/mediapipe (served next to the app),
// so it isn't committed. Runs before `dev` and `build`.
import { cpSync, mkdirSync } from "node:fs";
import { fileURLToPath } from "node:url";
const root = fileURLToPath(new URL("..", import.meta.url));
mkdirSync(root + "public/mediapipe", { recursive: true });
cpSync(root + "node_modules/@mediapipe/tasks-vision/wasm", root + "public/mediapipe", { recursive: true });
console.log("copied MediaPipe wasm -> public/mediapipe");
