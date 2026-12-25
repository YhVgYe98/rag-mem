import path from "node:path";
import { openStore, stats } from "../lib/store.mjs";

// One-line health check: how much history is captured, chunked and embedded.
const storageDir = process.env.MEMORY_DIR ?? path.join(process.env.HOME ?? "", ".dsh/storages/memory");
const db = openStore(path.join(storageDir, "memory.db"));
const byHarness = db.prepare("SELECT harness, COUNT(*) AS turns, SUM(chars) AS chars FROM turn WHERE state = 'active' GROUP BY harness ORDER BY turns DESC").all();
console.log(JSON.stringify({ ...stats(db), byHarness }, null, 1));
