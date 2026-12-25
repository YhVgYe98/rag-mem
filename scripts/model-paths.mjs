import os from "node:os";
import path from "node:path";

// The plugin's default cache. Scripts honor the same environment override as
// install.sh so they can run against a packed/alternate model directory.
export const MODELS_DIR = process.env.RAG_MEM_MODELS_DIR ?? process.env.DSH_MEMORY_MODELS_DIR ?? path.join(os.homedir(), ".cache/rag-mem/models");
export const EMBED_DIR = process.env.EMBED_DIR ?? path.join(MODELS_DIR, "hs-embed-1-onnx");
export const RERANK_DIR = process.env.RERANK_DIR ?? path.join(MODELS_DIR, "hs-rerank-1");
