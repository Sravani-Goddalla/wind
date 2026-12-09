// ===============================
// index.js - Node Backend Gateway
// ===============================
const express = require("express");
const cors = require("cors");
const multer = require("multer");
const fs = require("fs");
const path = require("path");
const axios = require("axios");
const FormData = require("form-data");

const app = express();
const PORT = 3000;

// Enable CORS for all routes
app.use(cors());
app.use(express.json());

// Folder to temporarily store uploads
const upload = multer({ dest: "uploads/" });

// FastAPI endpoint (adjust if remote)
const FASTAPI_URL = "http://localhost:5000";

// ==========================================
// ROUTE: Upload Image -> Forward to FastAPI
// ==========================================
app.post("/api/upload", upload.single("file"), async (req, res) => {
  try {
    if (!req.file) {
      return res.status(400).json({ error: "No file uploaded" });
    }

    const filePath = req.file.path;
    const fileName = req.file.originalname;
    console.log(`📤 Received file from Angular: ${fileName}`);

    // Prepare multipart form for FastAPI
    const formData = new FormData();
    formData.append("file", fs.createReadStream(filePath));

    console.log("➡️ Forwarding file to FastAPI /predict ...");

    const response = await axios.post(`${FASTAPI_URL}/predict`, formData, {
      headers: formData.getHeaders(),
      maxBodyLength: Infinity,
    });

    console.log("✅ Response received from FastAPI");

    // Delete temporary file
    fs.unlink(filePath, (err) => {
      if (err) console.warn("⚠️ Could not delete temp file:", err.message);
    });

    // Return response to Angular
    res.json(response.data);
  } catch (error) {
    console.error("❌ Error forwarding to FastAPI:", error.message);
    res
      .status(500)
      .json({ error: "Error processing file", details: error.message });
  }
});

// ==========================================
// ROUTE: Proxy for other FastAPI calls
// ==========================================
// (optional helper if Angular calls Node only)
app.use("/api", async (req, res, next) => {
  try {
    const fastapiUrl = `${FASTAPI_URL}${req.originalUrl.replace("/api", "")}`;
    const method = req.method.toLowerCase();

    const options = {
      method,
      url: fastapiUrl,
      data: req.body,
      headers: { "Content-Type": "application/json" },
    };

    const { data } = await axios(options);
    res.json(data);
  } catch (err) {
    console.error("❌ FastAPI proxy error:", err.message);
    res.status(500).json({ error: "Proxy error", details: err.message });
  }
});

// ==========================================
// START SERVER
// ==========================================
app.listen(PORT, () => {
  console.log(`🚀 Node server running on http://localhost:${PORT}`);
  console.log(`Proxying FastAPI backend at ${FASTAPI_URL}`);
});
