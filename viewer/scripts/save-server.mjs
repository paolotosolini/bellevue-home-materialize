// Dev-only receiver for bake-lod.html: POST /save/<file> writes the body to public/scans/<file>.
// Listens on 127.0.0.1 only. Run: node viewer/scripts/save-server.mjs
import http from "node:http";
import { writeFileSync } from "node:fs";
const dir = new URL("../public/scans/", import.meta.url);
http.createServer((req, res) => {
  res.setHeader("Access-Control-Allow-Origin", "*");
  res.setHeader("Access-Control-Allow-Methods", "POST, OPTIONS");
  if (req.method === "OPTIONS") return res.end();
  const m = req.url.match(/^\/save\/(\w+(?:\.\w+)*)$/); // a plain file name, no paths
  if (req.method !== "POST" || !m) { res.statusCode = 404; return res.end(); }
  const chunks = [];
  req.on("data", (c) => chunks.push(c));
  req.on("end", () => {
    const buf = Buffer.concat(chunks);
    writeFileSync(new URL(m[1], dir), buf);
    console.log(`saved ${m[1]} ${buf.length} bytes`);
    res.end(String(buf.length));
  });
}).listen(5199, "127.0.0.1", () => console.log("listening on 127.0.0.1:5199"));
