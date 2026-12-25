import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { execFileSync } from "node:child_process";
import { fileURLToPath } from "node:url";
import { openStore } from "../lib/store.mjs";
import { insertKnowledge } from "../lib/knowledge.mjs";

const REPO = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const SCRIPT = path.join(REPO, "scripts/knowledge.mjs");

test("knowledge CLI export and list read past the library 500-row page cap", (t) => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "dsh-knowledge-cli-"));
  t.after(() => fs.rmSync(dir, { recursive: true, force: true }));
  const db = openStore(path.join(dir, "memory.db"));
  const vector = new Float32Array([1, 0, 0, 0]);
  for (let i = 0; i < 600; i += 1) {
    insertKnowledge(db, { scope: "global", text: "atom " + i, type: "fact", embedding: vector, embedVer: "v1" });
  }
  db.close();

  const exported = execFileSync(process.execPath, [SCRIPT, "export", "--storage", dir], { cwd: REPO, encoding: "utf8" });
  assert.equal(exported.trim().split("\n").length, 600);

  const listed = execFileSync(process.execPath, [SCRIPT, "list", "--storage", dir, "--limit", "1000"], { cwd: REPO, encoding: "utf8" });
  assert.match(listed, /600 atom\(s\)/);
});
